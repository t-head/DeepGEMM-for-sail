# Ported from DeepGEMM 5081f851 (MIT); backend and architecture gate adapted for PPU.
from contextlib import contextmanager
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

import deep_gemm
from deep_gemm.testing import (
    assert_bitwise_equal,
    bench_kineto,
    calc_diff,
    count_bytes,
    get_arch_major,
    test_filter,
)
from utils import get_arch_version

NUM_TOPK = 6
NUM_SHARED_EXPERTS = 1
ROUTED_SCALING_FACTOR = 1.5
VLLM_NUM_EXTRA_EXPERTS = 32


@contextmanager
def _env_vars(**values: str | None):
    saved = {name: os.environ.get(name) for name in values}
    try:
        for name, value in values.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

GATE_CONFIGS = (
    (64, 2, 6), (72, 1, 6), (96, 2, 6), (108, 2, 6), (128, 2, 6), (144, 2, 6),
    (256, 1, 6), (256, 2, 8), (384, 1, 6), (384, 1, 9), (512, 1, 6),
)


def enumerate_cases():
    yield from ((num_tokens, hidden, 384)
                for num_tokens in (1, 3, 16, 128, 512, 1024, 2048, 4096, 8192, 16384, 32768)
                for hidden in (4096, 5120, 7168))
    yield from (
        (512, 4096, 128), (1024, 4096, 128), (4096, 5120, 128), (32768, 7168, 128),
        (128, 4096, 256), (8192, 4352, 264), (4200, 7168, 256), (8192, 7168, 256),
        (128, 7168, 512), (8192, 4096, 512), (32768, 7168, 512),
        # 4 waves with a K loop that is not a multiple of the pipeline depth: carries the stage position across blocks
        (32768, 4096, 512),
    )


def make_physical_map(num_logical_experts: int) -> tuple[torch.Tensor, torch.Tensor]:
    to_physical_map = torch.full(
        (num_logical_experts, VLLM_NUM_EXTRA_EXPERTS + 1), -1, dtype=torch.int32, device='cuda')
    logical_count = torch.ones((num_logical_experts,), dtype=torch.int32, device='cuda')
    to_physical_map[:, 0] = torch.arange(num_logical_experts, dtype=torch.int32, device='cuda')
    num_duplicated_experts = min(num_logical_experts, VLLM_NUM_EXTRA_EXPERTS)
    to_physical_map[:num_duplicated_experts, 1] = (
        num_logical_experts + torch.arange(num_duplicated_experts, dtype=torch.int32, device='cuda'))
    logical_count[:num_duplicated_experts] = 2
    return to_physical_map, logical_count


def normalized_weights(selected: torch.Tensor, *, sigmoid: bool, scale: float = ROUTED_SCALING_FACTOR) -> torch.Tensor:
    total = selected.sum(dim=-1, keepdim=True)
    denominator = torch.where(total > 0, total, 1.0) if sigmoid else total + 1e-20
    return selected / denominator * scale


def make_inputs(num_tokens: int, hidden: int, num_routed_experts: int,
                use_shared_as_routed: bool = False, with_bias: bool = True,
                with_image_bias: bool = False, with_mask: bool = False,
                with_physical_map: bool = True,
                num_shared_experts: int = NUM_SHARED_EXPERTS) -> dict[str, Any]:
    num_logical_experts = num_routed_experts + (num_shared_experts if use_shared_as_routed else 0)
    mask = torch.rand((num_tokens,), device='cuda') >= 0.25 if with_mask else None
    if mask is not None:
        mask[0] = True
    to_physical_map, logical_count = make_physical_map(num_logical_experts) if with_physical_map else (None, None)
    return dict(
        x=torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda'),
        weight=torch.randn((num_routed_experts, hidden), dtype=torch.bfloat16, device='cuda').mul_(hidden ** -0.5),
        mask=mask,
        bias=torch.randn((num_routed_experts,), dtype=torch.float32, device='cuda') if with_bias else None,
        image_bias=torch.randn((num_routed_experts,), dtype=torch.float32, device='cuda') if with_image_bias else None,
        image_token_mask=torch.rand((num_tokens,), device='cuda') < 0.5 if with_image_bias else None,
        to_physical_map=to_physical_map,
        logical_count=logical_count,
    )


def make_outputs(inputs: dict[str, Any], use_shared_as_routed: bool = False,
                 with_unmapped_topk_idx: bool = False, num_topk: int = NUM_TOPK,
                 num_shared_experts: int = NUM_SHARED_EXPERTS) -> dict[str, torch.Tensor | None]:
    shape = (inputs['x'].shape[0], num_topk + (num_shared_experts if use_shared_as_routed else 0))
    return dict(
        topk_idx=torch.empty(shape, dtype=torch.int64, device='cuda'),
        topk_weights=torch.empty(shape, dtype=torch.float32, device='cuda'),
        unmapped_topk_idx=(torch.empty((shape[0], num_topk), dtype=torch.int64, device='cuda')
                           if with_unmapped_topk_idx else None),
    )


def run_mega_gate(inputs: dict[str, Any], outputs: dict[str, torch.Tensor | None],
                  use_shared_as_routed: bool = False,
                  num_topk: int = NUM_TOPK, num_shared_experts: int = NUM_SHARED_EXPERTS,
                  routed_scaling_factor: float = ROUTED_SCALING_FACTOR, ep_rank: int = 0,
                  **overrides: Any) -> tuple[torch.Tensor, torch.Tensor]:
    kwargs = {**inputs, **overrides}
    x, weight = kwargs.pop('x'), kwargs.pop('weight')
    return deep_gemm.bf16_mega_gate(
        x, weight, num_topk, use_shared_as_routed, num_shared_experts, routed_scaling_factor, ep_rank,
        unmapped_topk_idx=outputs['unmapped_topk_idx'],
        out=(outputs['topk_idx'], outputs['topk_weights']), **kwargs)


def run_reference_gemm(inputs: dict[str, Any]) -> torch.Tensor:
    logits = torch.empty(
        (inputs['x'].shape[0], inputs['weight'].shape[0]), dtype=torch.float32, device='cuda')
    deep_gemm.acblaslt_gemm_nt(inputs['x'], inputs['weight'], logits)
    return logits


def check_topk_weights(inputs: dict[str, Any], outputs: dict[str, torch.Tensor | None], logits: torch.Tensor,
                       mask: torch.Tensor | None = None,
                       force_random: torch.Tensor | None = None,
                       fix_routing_mask: torch.Tensor | None = None,
                       num_topk: int = NUM_TOPK,
                       routed_scaling_factor: float = ROUTED_SCALING_FACTOR, scoring_func: str = 'sqrtsoftplus') -> float:
    fused_idx, fused_weights = outputs['topk_idx'], outputs['topk_weights']
    num_tokens, num_routed_experts = logits.shape
    active = mask if mask is not None else torch.ones((num_tokens,), dtype=torch.bool, device='cuda')
    score_based = active if force_random is None else active & ~force_random
    weight_diff = 0.0

    if score_based.any():
        use_sigmoid = scoring_func == 'sigmoid'
        use_softmax = scoring_func == 'softmax'
        use_unbiased_softmax = (
            use_softmax and inputs['bias'] is None and inputs['image_token_mask'] is None
        )
        if use_softmax:
            scores = logits.softmax(dim=-1)
        elif use_sigmoid:
            scores = logits.sigmoid()
        else:
            scores = F.softplus(logits).sqrt()
        logical_topk_idx = outputs['unmapped_topk_idx']
        if logical_topk_idx is None:
            logical_topk_idx = fused_idx[:, :num_topk]
            to_physical_map = inputs['to_physical_map']
            if to_physical_map is not None:
                logical_topk_idx = torch.where(
                    logical_topk_idx < to_physical_map.shape[0],
                    logical_topk_idx, logical_topk_idx - to_physical_map.shape[0])

        selected_idx = logical_topk_idx[score_based]
        assert torch.all((selected_idx >= 0) & (selected_idx < num_routed_experts)).item()

        ranking_bias = (inputs['bias'] if inputs['bias'] is not None
                        else torch.zeros((num_routed_experts,), dtype=torch.float32, device='cuda'))
        if inputs['image_token_mask'] is not None:
            ranking_bias = torch.where(
                inputs['image_token_mask'][:, None], inputs['image_bias'], ranking_bias)
        ranking = logits if use_unbiased_softmax else scores + ranking_bias

        def reference_weights(row_mask: torch.Tensor, topk_idx: torch.Tensor) -> torch.Tensor:
            if use_unbiased_softmax:
                return logits[row_mask].gather(1, topk_idx).softmax(dim=-1) * routed_scaling_factor
            topk_scores = scores[row_mask].gather(1, topk_idx)
            ref = normalized_weights(topk_scores, sigmoid=use_sigmoid or use_softmax, scale=routed_scaling_factor)
            if use_softmax and fix_routing_mask is not None:
                fixed_in_mask = fix_routing_mask[row_mask]
                if fixed_in_mask.any():
                    fixed_logits = logits[row_mask][fixed_in_mask].gather(1, topk_idx[fixed_in_mask])
                    ref[fixed_in_mask] = fixed_logits.softmax(dim=-1) * routed_scaling_factor
            return ref

        weight_diff = float(calc_diff(fused_weights[score_based, :num_topk],
                                      reference_weights(score_based, selected_idx)))
        assert weight_diff < 1e-11, f'{weight_diff=}'

        ranked = score_based if fix_routing_mask is None else score_based & ~fix_routing_mask
        if ranked.any():
            ranked_idx = logical_topk_idx[ranked]
            sorted_idx = ranked_idx.sort(dim=1).values
            assert torch.all(sorted_idx[:, 1:] != sorted_idx[:, :-1]).item()

            selected_ranking = ranking[ranked].gather(1, ranked_idx)
            unselected_max = ranking[ranked].scatter(1, ranked_idx, float('-inf')).max(dim=1).values
            crossing = unselected_max - selected_ranking.min(dim=1).values
            tolerance = 1e-5 + 1e-5 * ranking[ranked].abs().amax(dim=1)
            assert torch.all(crossing <= tolerance).item(), \
                f'top-k selection beyond numerical ties: {crossing.max().item()=}'

            ref_idx = ranking[ranked].argsort(dim=1, descending=True, stable=True)[:, :num_topk]
            same_experts = (sorted_idx == ref_idx.sort(dim=1).values).all(dim=1)
            # Numerical ties in biased ranking may select different experts with
            # different unbiased weights. Their selected weights and ranking
            # bounds were checked above; compare reference weights for equal sets.
            if same_experts.any():
                ref_weights = reference_weights(ranked, ref_idx)
                ranked_diff = float(calc_diff(fused_weights[ranked, :num_topk][same_experts].sort(dim=1).values,
                                              ref_weights[same_experts].sort(dim=1).values))
                assert ranked_diff < 1e-11, f'{ranked_diff=}'
                weight_diff = max(weight_diff, ranked_diff)

        if fused_weights.shape[1] > num_topk:
            assert torch.all(fused_weights[score_based, num_topk:] == 1.0).item()

    if (~active).any():
        assert torch.all(fused_idx[~active] == -1).item()
        assert torch.all(fused_weights[~active] == 0).item()
        if outputs['unmapped_topk_idx'] is not None:
            assert torch.all(outputs['unmapped_topk_idx'][~active] == -1).item()

    return weight_diff


def check_correctness(inputs: dict[str, Any], outputs: dict[str, torch.Tensor | None],
                      use_shared_as_routed: bool = False,
                      num_topk: int = NUM_TOPK,
                      num_shared_experts: int = NUM_SHARED_EXPERTS,
                      num_repeats: int = 10,
                      scoring_func: str = 'sqrtsoftplus',
                      **gate_kwargs: Any) -> float:
    logits = run_reference_gemm(inputs)
    run_mega_gate(inputs, outputs, use_shared_as_routed, num_topk=num_topk,
                  num_shared_experts=num_shared_experts, scoring_func=scoring_func, **gate_kwargs)
    weight_diff = check_topk_weights(inputs, outputs, logits, inputs['mask'], num_topk=num_topk,
                                     scoring_func=scoring_func)

    # The split reduction is order-fixed, so every launch must be bitwise identical
    expected = {name: tensor.clone() for name, tensor in outputs.items() if tensor is not None}
    for _ in range(num_repeats):
        run_mega_gate(inputs, outputs, use_shared_as_routed, num_topk=num_topk,
                      num_shared_experts=num_shared_experts, scoring_func=scoring_func, **gate_kwargs)
        for name, tensor in expected.items():
            assert_bitwise_equal(outputs[name], tensor, name)
    return weight_diff


def check_case(num_tokens: int, hidden: int, num_routed_experts: int,
               use_shared_as_routed: bool = False,
               num_topk: int = NUM_TOPK, num_shared_experts: int = NUM_SHARED_EXPERTS,
               with_unmapped_topk_idx: bool = False, **input_options: Any) -> None:
    inputs = make_inputs(num_tokens, hidden, num_routed_experts, use_shared_as_routed,
                         num_shared_experts=num_shared_experts, **input_options)
    outputs = make_outputs(inputs, use_shared_as_routed, with_unmapped_topk_idx, num_topk, num_shared_experts)
    check_correctness(inputs, outputs, use_shared_as_routed, num_topk, num_shared_experts)


@test_filter(lambda: get_arch_major() >= 8)
@torch.no_grad()
def test_mega_gate() -> None:
    torch.manual_seed(0)

    print('Testing BF16 GEMM + MoE top-k gate:')
    for num_tokens, hidden, num_routed_experts in enumerate_cases():
        inputs = make_inputs(num_tokens, hidden, num_routed_experts)
        outputs = make_outputs(inputs)
        weight_diff = check_correctness(inputs, outputs)

        fused_t = bench_kineto(
            lambda: run_mega_gate(inputs, outputs),
            'mega_gate', suppress_kineto_output=True)
        num_flops = 2 * num_tokens * num_routed_experts * hidden
        num_bytes = count_bytes(*inputs.values(), *outputs.values())
        print(f' > Perf (m={num_tokens:6}, n={num_routed_experts:4}, k={hidden:4}, topk={NUM_TOPK}): '
              f'{fused_t * 1e6:7.1f} us | '
              f'{num_flops / fused_t / 1e12:4.0f} TFLOPS | '
              f'{num_bytes / fused_t / 1e9:4.0f} GB/s | '
              f'diff {weight_diff:.1e}')
    print()


def check_routing_controls() -> None:
    num_tokens, hidden, num_routed_experts = 512, 4096, 384
    inputs = make_inputs(num_tokens, hidden, num_routed_experts, use_shared_as_routed=True, with_image_bias=True)
    outputs = make_outputs(inputs, use_shared_as_routed=True, with_unmapped_topk_idx=True)
    logits = run_reference_gemm(inputs)

    token_idx = torch.arange(num_tokens, device='cuda')
    mask, fix_routing_mask, force_random = token_idx % 11 != 0, token_idx % 3 == 0, token_idx % 5 == 0
    fixed_topk_idx = torch.randint(
        0, num_routed_experts, (num_tokens, NUM_TOPK), dtype=torch.int64, device='cuda')
    unmapped_topk_idx = outputs['unmapped_topk_idx']
    unmapped_topk_idx.copy_(fixed_topk_idx)

    fused_idx, fused_weights = run_mega_gate(
        inputs, outputs, True, mask=mask, fix_routing_mask=fix_routing_mask, force_random=force_random)
    check_topk_weights(inputs, outputs, logits, mask, force_random, fix_routing_mask)

    active_force_random = force_random & mask
    fixed = fix_routing_mask & mask & ~force_random
    assert torch.equal(unmapped_topk_idx[fixed], fixed_topk_idx[fixed])
    random_idx, random_weights = fused_idx[active_force_random], fused_weights[active_force_random]
    assert torch.all((random_idx >= 0) & (random_idx < inputs['logical_count'].sum())).item()
    assert torch.all(random_weights > 0).item()
    sorted_random_idx = random_idx.sort(dim=1).values
    assert torch.all(sorted_random_idx[:, 1:] != sorted_random_idx[:, :-1]).item()
    assert torch.all(unmapped_topk_idx[active_force_random] == -1).item()


@test_filter(lambda: get_arch_major() >= 8)
@torch.no_grad()
def test_mega_gate_api_contract() -> None:
    torch.manual_seed(2)

    for num_routed_experts, num_shared_experts, num_topk in GATE_CONFIGS:
        can_route_shared = (
            num_topk % num_shared_experts == 0 and
            num_routed_experts % (num_topk // num_shared_experts) == 0)
        for use_shared_as_routed in ((False, True) if can_route_shared else (False,)):
            check_case(16, 4096, num_routed_experts, use_shared_as_routed=use_shared_as_routed,
                       num_topk=num_topk, num_shared_experts=num_shared_experts)

    check_case(16, 4096, 128, with_bias=False, with_physical_map=False)
    check_case(129, 4352, 260, with_image_bias=True, with_mask=True, with_unmapped_topk_idx=True)

    inputs = make_inputs(16, 4096, 1028, with_bias=False, with_physical_map=False)
    try:
        run_mega_gate(inputs, make_outputs(inputs))
    except RuntimeError as exc:
        assert 'kMaxRoutedExperts' in str(exc)
    else:
        raise AssertionError('Expected rejection for more than 1024 routed experts')

    # Masked rows may hold non-finite values (e.g. CUDA graph padding)
    for num_tokens, num_routed_experts in ((16, 256), (129, 384), (1024, 384)):
        inputs = make_inputs(num_tokens, 4096, num_routed_experts, with_image_bias=True, with_mask=True)
        masked_idx = (~inputs['mask']).nonzero().flatten()
        inputs['x'][masked_idx[0::2]] = float('nan')
        inputs['x'][masked_idx[1::2]] = float('inf')
        check_correctness(inputs, make_outputs(inputs, with_unmapped_topk_idx=True))

    inputs = make_inputs(128, 4096, 384, with_image_bias=True)
    inputs['bias'].fill_(1e8)
    inputs['image_bias'].fill_(-1e8)
    check_correctness(inputs, make_outputs(inputs))

    check_routing_controls()

    num_topk = 8
    inputs = make_inputs(8, 4096, 128, with_bias=False, with_physical_map=False)
    inputs['x'].zero_()
    inputs['weight'].zero_()
    topk_idx, _ = run_mega_gate(inputs, make_outputs(inputs, num_topk=num_topk), num_topk=num_topk)
    assert torch.equal(topk_idx, torch.arange(num_topk, dtype=torch.int64, device='cuda').expand(8, -1))

    inputs = make_inputs(16, 4096, 128, with_physical_map=False)
    outputs = make_outputs(inputs, with_unmapped_topk_idx=True, num_topk=num_topk)
    unmapped_storage = torch.empty((16, num_topk + 3), dtype=torch.int64, device='cuda')
    outputs['unmapped_topk_idx'] = unmapped_storage[:, :num_topk]
    assert outputs['unmapped_topk_idx'].stride() == (num_topk + 3, 1)
    check_correctness(inputs, outputs, num_topk=num_topk)

    inputs = make_inputs(32, 4096, 128, with_physical_map=False)
    outputs = make_outputs(inputs, with_unmapped_topk_idx=True, num_topk=num_topk)
    force_random = torch.ones((32,), dtype=torch.bool, device='cuda')
    topk_idx, topk_weights = run_mega_gate(inputs, outputs, num_topk=num_topk, force_random=force_random)
    assert torch.all((topk_idx >= 0) & (topk_idx < 128)).item()
    assert torch.all(topk_weights > 0).item()
    sorted_topk_idx = topk_idx.sort(dim=1).values
    assert torch.all(sorted_topk_idx[:, 1:] != sorted_topk_idx[:, :-1]).item()
    assert torch.all(outputs['unmapped_topk_idx'] == -1).item()

    inputs = make_inputs(0, 4096, 128, with_physical_map=False)
    topk_idx, topk_weights = run_mega_gate(inputs, make_outputs(inputs, num_topk=num_topk), num_topk=num_topk)
    assert topk_idx.shape == (0, num_topk) and topk_weights.shape == (0, num_topk)

    # Deterministic mode never splits K (batch invariance)
    deep_gemm.use_deterministic_algorithms(True)
    try:
        for num_tokens, hidden, num_routed_experts in ((16, 4096, 256), (8192, 5120, 384)):
            check_case(num_tokens, hidden, num_routed_experts, with_unmapped_topk_idx=True)
    finally:
        deep_gemm.use_deterministic_algorithms(False)


@test_filter(lambda: get_arch_major() >= 8)
@torch.no_grad()
def test_mega_gate_scoring_modes() -> None:
    # Make the dot products exact. Only one hidden channel contributes.
    for rows in (1, 129):
        inputs = make_inputs(rows, 6144, 256, with_physical_map=False)
        inputs['x'].zero_()
        inputs['x'][:, 0] = 1
        weight = inputs['weight']
        weight.zero_()
        weight[:4, 0] = torch.arange(4, device='cuda') - 2
        weight[8:12, 0] = 2
        bias = inputs['bias']
        bias.fill_(-8)
        bias[:4] = 4
        bias[4:8] = 0.4
        bias[8:12] = 0
        logits = weight[:, 0].float()
        # Interleave activations with identical shapes to exercise JIT cache reuse.
        for mode in (None, 'sigmoid', 'softmax', 'sqrtsoftplus', 'sigmoid', 'softmax'):
            outputs = make_outputs(inputs, num_topk=8)
            kwargs = {} if mode is None else {'scoring_func': mode}
            ids, weights = run_mega_gate(inputs, outputs, num_topk=8, **kwargs)
            if mode == 'softmax':
                scores = logits.softmax(dim=-1)
            elif mode == 'sigmoid':
                scores = logits.sigmoid()
            else:
                scores = F.softplus(logits).sqrt()
            expected_ids = (scores + bias).topk(8).indices.sort().values
            assert torch.equal(ids.sort(dim=1).values, expected_ids.expand(rows, -1))
            selected = scores[ids]
            expected_weights = normalized_weights(selected, sigmoid=mode in ('sigmoid', 'softmax'))
            torch.testing.assert_close(weights, expected_weights, rtol=3e-4, atol=2e-5)

        # Bias fixes the winning set while all eight unbiased scores are tiny or zero.
        bias.zero_()
        bias[:8] = 1
        expected_ids = torch.arange(8, device='cuda').expand(rows, -1)
        for logit in (-50, -128):
            weight[:, 0] = logit
            for mode in ('sigmoid', 'sqrtsoftplus'):
                outputs = make_outputs(inputs, num_topk=8)
                ids, weights = run_mega_gate(inputs, outputs, num_topk=8, scoring_func=mode)
                assert torch.equal(ids.sort(dim=1).values, expected_ids)
                selected_logits = weight[:, 0].float()[ids]
                scores = selected_logits.sigmoid() if mode == 'sigmoid' else F.softplus(selected_logits).sqrt()
                expected = normalized_weights(scores, sigmoid=mode == 'sigmoid')
                torch.testing.assert_close(weights, expected, rtol=3e-4, atol=0)

        # All FP32 sigmoid scores round to one; the documented tie break is lowest ID.
        inputs['bias'] = None
        weight[:, 0] = 32
        weight[8:, 0] = 48
        outputs = make_outputs(inputs, num_topk=8)
        ids, weights = run_mega_gate(inputs, outputs, num_topk=8, scoring_func='sigmoid')
        expected_ids = torch.arange(8, device='cuda').expand(rows, -1)
        assert torch.equal(ids, expected_ids)
        torch.testing.assert_close(weights, torch.full_like(weights, ROUTED_SCALING_FACTOR / 8))

        # Exercise the GLM sigmoid specialization with non-finite graph padding.
        mask = torch.arange(rows, device='cuda') % 3 == 0
        inputs['x'][1::3] = float('nan')
        inputs['x'][2::3] = float('inf')
        ids, weights = run_mega_gate(inputs, outputs, num_topk=8, scoring_func='sigmoid', mask=mask)
        assert torch.equal(ids[mask], expected_ids[mask])
        torch.testing.assert_close(weights[mask], torch.full_like(weights[mask], ROUTED_SCALING_FACTOR / 8))
        assert (ids[~mask] == -1).all().item() and (weights[~mask] == 0).all().item()

        # Exercise unbiased softmax with large shifted logits and non-finite graph padding.
        weight[:, 0] = 80
        weight[:8, 0] = 100 + torch.arange(8, device='cuda', dtype=torch.bfloat16)
        ids, weights = run_mega_gate(inputs, outputs, num_topk=8, scoring_func='softmax', mask=mask)
        expected_softmax_ids = torch.arange(7, -1, -1, device='cuda').expand(rows, -1)
        expected_softmax_w = weight[:8, 0].float().flip(0).softmax(dim=-1) * ROUTED_SCALING_FACTOR
        assert torch.equal(ids[mask], expected_softmax_ids[mask])
        torch.testing.assert_close(weights[mask],
                                   expected_softmax_w.expand(mask.sum().item(), -1),
                                   rtol=3e-4, atol=2e-5)
        assert (ids[~mask] == -1).all().item() and (weights[~mask] == 0).all().item()


@test_filter(lambda: get_arch_major() >= 8)
@torch.no_grad()
def test_mega_gate_vlm_image_mask() -> None:
    torch.manual_seed(3)
    # DSV4.1 VLM routing passes image_bias + image_token_mask at decode (128) and prefill (16384).
    for num_tokens, num_routed_experts, num_topk, with_mask in (
        (128, 384, 6, False), (128, 384, 6, True), (128, 128, 3, False),
        (16384, 384, 6, False), (16384, 384, 6, True),
    ):
        inputs = make_inputs(num_tokens, 5120, num_routed_experts, with_bias=True,
                             with_image_bias=True, with_mask=with_mask, with_physical_map=True)
        outputs = make_outputs(inputs, num_topk=num_topk, with_unmapped_topk_idx=True)
        check_correctness(inputs, outputs, num_topk=num_topk)

    # Decode BS=128 config with image mask and no physical map.
    inputs = make_inputs(128, 5120, 384, with_bias=True, with_image_bias=True,
                         with_mask=True, with_physical_map=False)
    check_correctness(inputs, make_outputs(inputs, with_unmapped_topk_idx=True))


@test_filter(lambda: get_arch_major() >= 8)
@torch.no_grad()
def test_mega_gate_sigmoid_bn288() -> None:
    inputs = make_inputs(4097, 4096, 288, with_mask=True, with_physical_map=False)
    inputs['x'].random_(-4, 5)
    inputs['weight'].random_(-4, 5).mul_(1 / 256)
    inputs['mask'][-2] = False
    inputs['mask'][-1] = True
    # On the final partial tile, experts 286 and 287 tie for the last slot.
    inputs['x'][-1].zero_()
    inputs['bias'].zero_()
    inputs['bias'][279:286] = 1.0
    inputs['bias'][286:] = 0.125

    outputs = make_outputs(inputs, num_topk=8)
    ids, _ = run_mega_gate(inputs, outputs, num_topk=8, scoring_func='sigmoid')
    check_topk_weights(inputs, outputs, run_reference_gemm(inputs), inputs['mask'],
                       num_topk=8, scoring_func='sigmoid')
    assert torch.equal(ids[-1].sort().values, torch.arange(279, 287, device='cuda'))


@test_filter(lambda: get_arch_major() >= 8)
@torch.no_grad()
def test_mega_gate_sigmoid_routing_controls() -> None:
    inputs = make_inputs(2, 6144, 132, with_physical_map=False)
    x, weight = inputs['x'], inputs['weight']
    x.zero_()
    x[:, 0] = 1
    weight.zero_()
    weight[:8, 0] = torch.arange(-4, 4, device='cuda')
    inputs['bias'].zero_()
    inputs['bias'][8:] = 4  # Learned ranking would choose different experts.
    fixed_ids = torch.tensor([7, 2, 4, 0, 5, 1, 6, 3], device='cuda')
    fixed = torch.tensor([True, False], device='cuda')
    expected = normalized_weights(weight[fixed_ids, 0].float().sigmoid(), sigmoid=True)
    try:
        for deterministic in (True, False):
            deep_gemm.use_deterministic_algorithms(deterministic)
            outputs = make_outputs(inputs, with_unmapped_topk_idx=True, num_topk=8)
            logical = outputs['unmapped_topk_idx']
            logical.copy_(fixed_ids.expand_as(logical))
            ids, weights = run_mega_gate(inputs, outputs, num_topk=8, scoring_func='sigmoid',
                                         fix_routing_mask=fixed, force_random=~fixed)
            assert torch.equal(ids[0], fixed_ids) and torch.equal(logical[0], fixed_ids)
            torch.testing.assert_close(weights[0], expected, rtol=3e-4, atol=0)
            assert logical[1].eq(-1).all().item()
            assert ((ids[1] >= 0) & (ids[1] < weight.size(0))).all().item()
            assert ids[1].unique().numel() == 8
            assert ((weights[1] > 0) & (weights[1] <= 1)).all().item()
    finally:
        deep_gemm.use_deterministic_algorithms(False)


@test_filter(lambda: get_arch_major() >= 8)
@torch.no_grad()
def test_mega_gate_softmax_routing_controls() -> None:
    inputs = make_inputs(2, 6144, 132, with_bias=False, with_physical_map=False)
    x, weight = inputs['x'], inputs['weight']
    x.zero_()
    x[:, 0] = 1
    weight.zero_()
    weight[:8, 0] = torch.arange(-4, 4, device='cuda')
    weight[8:, 0] = 120  # Much larger unselected logits (>89 gap); fixed softmax must not underflow to zero.
    fixed_ids = torch.tensor([7, 2, 4, 0, 5, 1, 6, 3], device='cuda')
    fixed = torch.tensor([True, False], device='cuda')
    expected = weight[fixed_ids, 0].float().softmax(dim=-1) * ROUTED_SCALING_FACTOR
    try:
        for deterministic in (True, False):  # One K split, then multiple splits on M890.
            deep_gemm.use_deterministic_algorithms(deterministic)
            outputs = make_outputs(inputs, with_unmapped_topk_idx=True, num_topk=8)
            logical = outputs['unmapped_topk_idx']
            logical.copy_(fixed_ids.expand_as(logical))
            ids, weights = run_mega_gate(inputs, outputs, num_topk=8, scoring_func='softmax',
                                         fix_routing_mask=fixed, force_random=~fixed)
            assert torch.equal(ids[0], fixed_ids) and torch.equal(logical[0], fixed_ids)
            torch.testing.assert_close(weights[0], expected, rtol=3e-4, atol=2e-5)
            assert logical[1].eq(-1).all().item()
            assert ((ids[1] >= 0) & (ids[1] < weight.size(0))).all().item()
            assert ids[1].unique().numel() == 8
            assert ((weights[1] > 0) & (weights[1] <= 1)).all().item()

            # Keep all logits negative so zero-filled padding must never win.
            for experts in (1020, 1024):
                gate = make_inputs(64, 8192, experts, with_bias=False, with_physical_map=False)
                x, w = gate['x'].zero_(), gate['weight'].zero_()
                x[:, :2] = 1
                w[:, 0] = -2
                w[-11:-1, 0] = -1
                # The first split lands halfway between BF16 values. Only rounding
                # after adding the last split promotes expert E-2 above the tie.
                w[-2, 1] = 2**-9
                w[-2, -1] = w[-3, -1] = 2**-10
                w[-1, -1] = 1.5
                out = make_outputs(gate, num_topk=10)
                opts = dict(num_topk=10, scoring_func='softmax', round_logits_to_bf16=True,
                            routed_scaling_factor=1.)
                run_mega_gate(gate, out, **opts)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    ids, weights = run_mega_gate(gate, out, **opts)
                for last in (1, 0):
                    x[:, -1] = last
                    graph.replay()
                    winners = list(range(experts - 11, experts - 1))
                    logits = torch.full((10,), -1., device='cuda')
                    if last:
                        winners = [experts - 1, experts - 2, *winners[:8]]
                        logits[0], logits[1] = -0.5, -1 + 2**-8
                    torch.testing.assert_close(ids, torch.tensor(winners, device='cuda').expand_as(ids))
                    torch.testing.assert_close(weights, logits.softmax(0).expand_as(weights))

        # Verify unbiased softmax routing on Qwen3.8-Flash decode (T=64) and prefill (T=4096) shapes.
        for num_tokens in (64, 4096):
            qwen_inputs = make_inputs(num_tokens, 2560, 512, with_bias=False, with_physical_map=False)
            qwen_outputs = make_outputs(qwen_inputs, num_topk=10)
            run_mega_gate(qwen_inputs, qwen_outputs, num_topk=10, scoring_func='softmax')
            logits = run_reference_gemm(qwen_inputs)
            check_topk_weights(qwen_inputs, qwen_outputs, logits, num_topk=10, scoring_func='softmax')

        # Non-128-aligned experts (E=132) with bias (covers warp_softmax tail lanes) and K>16 (kSumWidth=32).
        tail_inputs = make_inputs(32, 2560, 132, with_bias=True, with_physical_map=False)
        tail_outputs = make_outputs(tail_inputs, num_topk=20)
        run_mega_gate(tail_inputs, tail_outputs, num_topk=20, scoring_func='softmax')
        check_topk_weights(tail_inputs, tail_outputs, run_reference_gemm(tail_inputs),
                           num_topk=20, scoring_func='softmax')

        # Biased softmax where all selected experts underflow to 0 -> zero-safe denominator yields all-zero weights.
        zero_inputs = make_inputs(4, 2560, 132, with_bias=True, with_physical_map=False)
        zero_inputs['x'].zero_()
        zero_inputs['x'][:, 0] = 1
        zero_inputs['weight'].zero_()
        zero_inputs['weight'][0, 0] = 200  # Forces experts 1..131 softmax probabilities to underflow to 0.
        zero_inputs['bias'].zero_()
        zero_inputs['bias'][1:9] = 10  # Forces top-8 selection onto underflowed experts.
        zero_outputs = make_outputs(zero_inputs, num_topk=8)
        z_ids, z_weights = run_mega_gate(zero_inputs, zero_outputs, num_topk=8, scoring_func='softmax')
        assert torch.equal(z_ids, torch.arange(1, 9, device='cuda').expand(4, -1))
        assert (z_weights == 0).all().item()

        # Unbiased softmax with FP32-underflow gap (>89): must rank by raw FP32 logits rather than underflowed ties.
        uf_inputs = make_inputs(4, 2560, 132, with_bias=False, with_physical_map=False)
        uf_inputs['x'].zero_()
        uf_inputs['x'][:, 0] = 1
        uf_inputs['weight'].zero_()
        expected_uf_ids = torch.tensor([0, 50, 40, 30, 20, 15, 12, 10], device='cuda')
        uf_inputs['weight'][expected_uf_ids, 0] = torch.tensor(
            [200, 7, 6, 5, 4, 3, 2, 1], dtype=torch.bfloat16, device='cuda')
        uf_outputs = make_outputs(uf_inputs, num_topk=8)
        uf_ids, uf_weights = run_mega_gate(uf_inputs, uf_outputs, num_topk=8, scoring_func='softmax')
        assert torch.equal(uf_ids, expected_uf_ids.expand(4, -1))
        check_topk_weights(uf_inputs, uf_outputs, run_reference_gemm(uf_inputs),
                           num_topk=8, scoring_func='softmax')

        # image_bias + image_token_mask (with bias=None) + shared experts + physical map.
        img_inputs = make_inputs(32, 2560, 256, use_shared_as_routed=True, with_bias=False,
                                 with_image_bias=True, with_physical_map=True, num_shared_experts=1)
        img_outputs = make_outputs(img_inputs, use_shared_as_routed=True, num_topk=8,
                                   num_shared_experts=1, with_unmapped_topk_idx=True)
        run_mega_gate(img_inputs, img_outputs, num_topk=8, use_shared_as_routed=True,
                      num_shared_experts=1, scoring_func='softmax')
        check_topk_weights(img_inputs, img_outputs, run_reference_gemm(img_inputs),
                           num_topk=8, scoring_func='softmax')
    finally:
        deep_gemm.use_deterministic_algorithms(False)


@test_filter(lambda: get_arch_major() >= 8)
def test_mega_gate_sigmoid_partial_scores(tmp_path) -> None:
    # Observe the production validity flag directly: trapping the full kernel would
    # invalidate the device context used by the rest of the check-in suite.
    root = Path(__file__).resolve().parents[1]
    hgcc = (os.environ.get('DG_JIT_HGCC_COMPILER') or os.environ.get('DG_HGCC_COMPILER')
            or Path(deep_gemm.PPU_HOME) / 'bin/hgcc')
    binary = tmp_path / 'mega_gate_partial_scores'
    arch_version = get_arch_version()
    if arch_version not in (80, 89):
        raise RuntimeError(f'Unsupported PPU architecture: {arch_version}')
    arch = 'ppu_10' if arch_version == 80 else 'ppu_15'
    subprocess.run([hgcc, '-std=c++17', f'-arch={arch}',
                    '-I' + str(root / 'deep_gemm/include'),
                    '-I' + str(root / 'third-party/actlize_v1.0.0/include'),
                    str(root / 'tests/mega_gate_partial_scores.cu'), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


@test_filter(lambda: get_arch_major() >= 8)
@torch.no_grad()
def test_mega_gate_sigmoid_infinite_logits() -> None:
    # Both token rows and expert columns need physical padding; no caller mask.
    inputs = make_inputs(2, 6144, 132, with_physical_map=False)
    magnitude = float(2**64)
    x, weight, bias = inputs['x'], inputs['weight'], inputs['bias']
    x.zero_()
    weight.zero_()
    bias.zero_()
    bias[:8] = 2  # Select the same eight experts, including the zero-weight ones.

    try:
        for deterministic in (True, False):  # Single split and heuristic split-K.
            deep_gemm.use_deterministic_algorithms(deterministic)
            # Finite overflow, NaN in padded token rows, NaN in padded expert columns.
            for x0, w0 in ((magnitude, magnitude), (1.0, float('inf')), (float('inf'), 1.0)):
                x[0, 0], x[1, 0] = x0, -x0
                weight[:, 0] = -w0
                weight[:4, 0] = w0
                ids, weights = run_mega_gate(inputs, make_outputs(inputs, num_topk=8),
                                             num_topk=8, scoring_func='sigmoid')
                expected_ids = torch.arange(8, device='cuda').expand(2, -1)
                assert torch.equal(ids.sort(dim=1).values, expected_ids)
                positive = torch.stack((ids[0] < 4, ids[1] >= 4))
                torch.testing.assert_close(weights, positive.float() * (ROUTED_SCALING_FACTOR / 4), rtol=0, atol=0)
    finally:
        deep_gemm.use_deterministic_algorithms(False)


@test_filter(lambda: get_arch_major() >= 8)
@torch.no_grad()
def test_mega_gate_low_smem_generic_routing() -> None:
    torch.manual_seed(11)
    cases = []
    # VLM masked routing: image_token_mask + valid mask + bias + sqrt_softplus.
    for tokens in (32, 64, 72, 96, 128, 192, 256, 512):
        cases.append(dict(tokens=tokens, hidden=5120, experts=384, topk=6,
                          with_bias=True, with_image_bias=True, with_mask=True,
                          with_physical_map=tokens != 72, scoring_func='sqrtsoftplus'))
    # General plain-text MoE routing: no image_token_mask, no valid mask.
    plain_cases = [
        (384, 128, True, 'softmax'),
        (384, 96, False, 'softmax'),
        (384, 128, True, 'sigmoid'),
        (384, 72, False, 'sigmoid'),
        (384, 96, True, 'sqrtsoftplus'),
        (384, 72, False, 'sqrtsoftplus'),
        (256, 128, True, 'softmax'),
        (256, 128, True, 'sigmoid'),
        (256, 96, True, 'sqrtsoftplus'),
        (128, 128, True, 'softmax'),
        (128, 128, True, 'sigmoid'),
        (128, 72, True, 'sqrtsoftplus'),
    ]
    for experts, tokens, with_bias, scoring_func in plain_cases:
        cases.append(dict(tokens=tokens, hidden=5120, experts=experts, topk=6,
                          with_bias=with_bias, with_image_bias=False, with_mask=False,
                          with_physical_map=False, scoring_func=scoring_func))
    for tokens in (32, 64, 96, 128, 192, 256, 512):
        for experts in (128, 256, 384):
            if experts == 384 or tokens in (72, 96, 128):
                continue
            cases.append(dict(tokens=tokens, hidden=5120, experts=experts, topk=6,
                              with_bias=True, with_image_bias=False, with_mask=False,
                              with_physical_map=False, scoring_func='softmax'))

    for idx, case in enumerate(cases):
        tokens, hidden, experts = case['tokens'], case['hidden'], case['experts']
        topk = case['topk']
        scoring_func = case['scoring_func']
        inputs = make_inputs(
            tokens, hidden, experts,
            with_bias=case['with_bias'], with_image_bias=case['with_image_bias'],
            with_mask=case['with_mask'], with_physical_map=case['with_physical_map'])
        if not case['with_image_bias']:
            assert inputs['image_token_mask'] is None
        if not case['with_mask']:
            assert inputs['mask'] is None
        logits = run_reference_gemm(inputs)
        mode_outputs = {}
        for mode in ('0', '1'):
            with _env_vars(DG_MEGA_GATE_LOW_SMEM_TILE=mode):
                outputs = make_outputs(inputs, num_topk=topk, with_unmapped_topk_idx=True)
                run_mega_gate(inputs, outputs, num_topk=topk, scoring_func=scoring_func)
                torch.cuda.synchronize()
                repeat = make_outputs(inputs, num_topk=topk, with_unmapped_topk_idx=True)
                run_mega_gate(inputs, repeat, num_topk=topk, scoring_func=scoring_func)
                torch.cuda.synchronize()
            for name in ('topk_idx', 'topk_weights', 'unmapped_topk_idx'):
                assert_bitwise_equal(outputs[name], repeat[name], f'{name} env={mode}')
            check_topk_weights(inputs, outputs, logits, inputs['mask'], num_topk=topk,
                               scoring_func=scoring_func)
            assert torch.isfinite(outputs['topk_weights']).all()
            mode_outputs[mode] = outputs
        off, on = mode_outputs['0'], mode_outputs['1']
        assert torch.equal(on['topk_idx'], off['topk_idx']), f'Route mismatch {case}'
        torch.testing.assert_close(on['topk_weights'], off['topk_weights'], rtol=1e-4, atol=1e-5)
        if case['with_image_bias'] or case['with_mask'] or case['with_physical_map']:
            assert torch.equal(on['unmapped_topk_idx'], off['unmapped_topk_idx'])


_LOW_SMEM_TOKENS = (32, 64, 96, 128, 192, 256, 512)
_LOW_SMEM_EXPERTS = (128, 256, 384)
_MEGA_GATE_CONFIG_CASES = tuple(
    (f'plain_t{tokens}_e{experts}', tokens, 5120, experts, 6,
     True, False, False, 'softmax')
    for tokens in _LOW_SMEM_TOKENS for experts in _LOW_SMEM_EXPERTS
) + (
    ('plain_t4096_e384', 4096, 5120, 384, 6, True, False, False, 'softmax'),
    ('vlm_t128_e384', 128, 5120, 384, 8, True, True, True, 'sqrtsoftplus'),
    ('plain_t65_e384', 65, 5120, 384, 6, True, False, False, 'softmax'),
    ('plain_t97_e384', 97, 5120, 384, 6, True, False, False, 'softmax'),
)


def _expected_low_smem_config(tokens: int, hidden: int, experts: int, num_sms: int,
                              max_smem_kb: int = 0):
    group = 128
    e = ((experts + group - 1) // group) * group
    bn, bk, wm, wn, stages = group // 2, 128, 16, 16, 3
    budget = 256 * 1024
    low_budget = min(budget, max_smem_kb * 1024) if max_smem_kb > 0 else budget // 2

    def ceil_div(a, b):
        return (a + b - 1) // b

    def align(a, b):
        return ceil_div(a, b) * b

    min_count = ceil_div(num_sms, 2)

    def try_candidate(sk, m_tiles):
        if hidden % (sk * bk) != 0:
            return None
        producers = sk * (e // bn)
        if producers <= 0 or producers > num_sms:
            return None
        count = m_tiles * producers
        if count < min_count or count > num_sms:
            return None
        bm = align(ceil_div(tokens, m_tiles), 16)
        if bm < 16 or bm > group or ceil_div(tokens, bm) != m_tiles:
            return None
        smem = max(bm * bn * 2, stages * (bm + bn) * bk * 2)
        if smem <= 0 or smem > low_budget:
            return None
        return dict(tile=(bm, bn, bk), warp=(wm, wn), stages=stages, split_k=sk,
                    threads=(bm // wm) * (bn // wn) * 32, smem=smem,
                    sms=min(num_sms, count))

    for sk in (2, 4):
        candidate = try_candidate(sk, 2)
        if candidate is not None:
            return candidate
    for sk in (2, 4):
        if hidden % (sk * bk) != 0:
            continue
        producers = sk * (e // bn)
        if producers <= 0 or producers > num_sms:
            continue
        lo = max(1, ceil_div(min_count, producers))
        hi = num_sms // producers
        for m_tiles in range(lo, hi + 1):
            if m_tiles == 2:
                continue
            candidate = try_candidate(sk, m_tiles)
            if candidate is not None:
                return candidate
    return None


def _run_mega_gate_config_probe() -> None:
    with torch.no_grad():
        for _, tokens, hidden, experts, topk, bias, image_bias, mask, scoring_func in _MEGA_GATE_CONFIG_CASES:
            inputs = make_inputs(tokens, hidden, experts, with_bias=bias,
                                 with_image_bias=image_bias, with_mask=mask,
                                 with_physical_map=image_bias)
            outputs = make_outputs(inputs, num_topk=topk, with_unmapped_topk_idx=True)
            run_mega_gate(inputs, outputs, num_topk=topk, scoring_func=scoring_func)
        torch.cuda.synchronize()


@test_filter(lambda: get_arch_major() >= 8)
@torch.no_grad()
def test_mega_gate_low_smem_config_budget() -> None:
    script = str(Path(__file__).resolve())
    base_env = {**os.environ, 'DG_PRINT_CONFIGS': '1'}
    for name in ('DG_MEGA_GATE_LOW_SMEM_TILE', 'DG_MEGA_GATE_MAX_SMEM_KB', 'HGGC_WARM_UP'):
        base_env.pop(name, None)
    pattern = re.compile(
        r'MegaGateConfig\(tokens=(\d+), hidden=(\d+), experts=(\d+), topk=(\d+), deterministic=(\d+)\): '
        r'MegaGateConfig\(tile=(\d+)x(\d+)x(\d+), warp=(\d+)x(\d+), stages=(\d+), split_k=(\d+), '
        r'warp_k=(\d+), threads=(\d+), smem=(\d+), sms=(\d+)\)'
    )

    def probe(extra: dict[str, str]):
        env = {**base_env, **extra}
        out = subprocess.run(
            [sys.executable, '-u', script, '--probe-config'],
            env=env, capture_output=True, text=True, check=True,
        ).stdout
        recs = {}
        for match in pattern.finditer(out):
            values = tuple(map(int, match.groups()))
            tokens, hidden, experts, topk = values[:4]
            recs[(tokens, hidden, experts, topk)] = dict(
                tile=values[5:8], warp=values[8:10], stages=values[10], split_k=values[11],
                threads=values[13], smem=values[14], sms=values[15],
            )
        return recs, out

    recs_unset, out_unset = probe({})
    recs_zero, _ = probe({'DG_MEGA_GATE_LOW_SMEM_TILE': '0'})
    assert recs_unset == recs_zero, f'Default low-SMEM tile is not disabled:\n{out_unset}'

    recs_auto, out_auto = probe({'DG_MEGA_GATE_LOW_SMEM_TILE': '1'})
    recs_kb0, _ = probe({'DG_MEGA_GATE_LOW_SMEM_TILE': '1', 'DG_MEGA_GATE_MAX_SMEM_KB': '0'})
    recs_kb128, _ = probe({'DG_MEGA_GATE_LOW_SMEM_TILE': '1', 'DG_MEGA_GATE_MAX_SMEM_KB': '128'})
    recs_kb32, out_kb32 = probe({'DG_MEGA_GATE_LOW_SMEM_TILE': '1', 'DG_MEGA_GATE_MAX_SMEM_KB': '32'})
    assert recs_auto == recs_kb0 == recs_kb128
    assert recs_kb32 == recs_unset, f'Small SMEM budget did not fall back:\n{out_kb32}'

    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    keys = {(tokens, hidden, experts, topk) for _, tokens, hidden, experts, topk, *_ in _MEGA_GATE_CONFIG_CASES}
    assert set(recs_auto) == keys, f'Missing config records:\n{out_auto}'
    for name, tokens, hidden, experts, topk, *_ in _MEGA_GATE_CONFIG_CASES:
        key = (tokens, hidden, experts, topk)
        auto, off = recs_auto[key], recs_unset[key]
        expected = _expected_low_smem_config(tokens, hidden, experts, num_sms)
        if expected is None:
            assert auto == off, f'{name} expected fallback, got {auto}'
        else:
            assert auto == expected, f'{name} expected {expected}, got {auto}'

    def cfg(tokens, experts, topk=6):
        return recs_auto[(tokens, 5120, experts, topk)]

    assert cfg(128, 384) == dict(tile=(64, 64, 128), warp=(16, 16), stages=3, split_k=2,
                                 threads=512, smem=98304, sms=24)
    assert cfg(128, 256) == dict(tile=(64, 64, 128), warp=(16, 16), stages=3, split_k=4,
                                 threads=512, smem=98304, sms=32)
    assert cfg(128, 384, topk=8) == cfg(128, 384)
    for tokens in (32, 64, 96, 128, 192, 256):
        assert cfg(tokens, 384) != recs_unset[(tokens, 5120, 384, 6)]
    assert cfg(512, 384) == recs_unset[(512, 5120, 384, 6)]
    assert cfg(512, 256) == recs_unset[(512, 5120, 256, 6)]
    assert cfg(4096, 384) == recs_unset[(4096, 5120, 384, 6)]
    assert cfg(65, 384) == dict(tile=(48, 64, 128), warp=(16, 16), stages=3, split_k=2,
                                threads=(48 // 16) * (64 // 16) * 32, smem=86016, sms=24)
    assert cfg(97, 384) == dict(tile=(64, 64, 128), warp=(16, 16), stages=3, split_k=2,
                                threads=(64 // 16) * (64 // 16) * 32, smem=98304, sms=24)


def _refresh_mega_gate_inputs(inputs: dict[str, Any], seed: int) -> None:
    gen = torch.Generator(device='cuda').manual_seed(seed)
    hidden = inputs['x'].shape[1]
    inputs['x'].copy_(torch.randn(inputs['x'].shape, device='cuda', dtype=torch.bfloat16, generator=gen))
    inputs['weight'].copy_(
        torch.randn(inputs['weight'].shape, device='cuda', dtype=torch.bfloat16, generator=gen).mul_(hidden ** -0.5))
    if inputs['bias'] is not None:
        inputs['bias'].copy_(torch.randn(inputs['bias'].shape, dtype=torch.float32, device='cuda', generator=gen))
    if inputs['image_bias'] is not None:
        inputs['image_bias'].copy_(torch.randn(inputs['image_bias'].shape, dtype=torch.float32, device='cuda', generator=gen))
    if inputs['mask'] is not None:
        mask = torch.rand(inputs['mask'].shape, device='cuda', generator=gen) >= 0.25
        mask[0] = True
        inputs['mask'].copy_(mask)
    if inputs['image_token_mask'] is not None:
        inputs['image_token_mask'].copy_(torch.rand(inputs['image_token_mask'].shape, device='cuda', generator=gen) < 0.5)


def _check_mega_gate_graph_replay(inputs: dict[str, Any], num_topk: int, scoring_func: str,
                                  low_smem: str, seed_base: int) -> None:
    with _env_vars(DG_MEGA_GATE_LOW_SMEM_TILE=low_smem):
        outputs = make_outputs(inputs, num_topk=num_topk, with_unmapped_topk_idx=True)
        launch = lambda: run_mega_gate(inputs, outputs, num_topk=num_topk, scoring_func=scoring_func)
        _refresh_mega_gate_inputs(inputs, seed_base)
        launch(); torch.cuda.synchronize()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            launch()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            launch()
        torch.cuda.synchronize()

        for seed in (seed_base + 1, seed_base + 2):
            _refresh_mega_gate_inputs(inputs, seed)
            outputs['topk_idx'].fill_(-2)
            outputs['topk_weights'].fill_(float('nan'))
            if outputs['unmapped_topk_idx'] is not None:
                outputs['unmapped_topk_idx'].fill_(-2)
            graph.replay(); torch.cuda.synchronize()
            check_topk_weights(inputs, outputs, run_reference_gemm(inputs), inputs['mask'],
                               num_topk=num_topk, scoring_func=scoring_func)
            eager = make_outputs(inputs, num_topk=num_topk, with_unmapped_topk_idx=True)
            run_mega_gate(inputs, eager, num_topk=num_topk, scoring_func=scoring_func)
            torch.cuda.synchronize()
            assert_bitwise_equal(outputs['topk_idx'], eager['topk_idx'], 'topk_idx')
            assert_bitwise_equal(outputs['topk_weights'], eager['topk_weights'], 'topk_weights')
            assert_bitwise_equal(outputs['unmapped_topk_idx'], eager['unmapped_topk_idx'], 'unmapped_topk_idx')


@test_filter(lambda: get_arch_major() >= 8)
@torch.no_grad()
def test_mega_gate_low_smem_cuda_graph_replay() -> None:
    torch.manual_seed(17)
    graph_cases = [
        ('vlm_low_smem', 128, 384, 6, True, True, True, 'sqrtsoftplus', '1', 1500),
        ('vlm_default', 128, 384, 6, True, True, True, 'sqrtsoftplus', '0', 1510),
        ('plain_softmax_low_smem', 128, 384, 6, True, False, False, 'softmax', '1', 1520),
        ('plain_sigmoid_e256_low_smem', 128, 256, 6, True, False, False, 'sigmoid', '1', 1530),
        ('plain_softmax_e128_low_smem', 128, 128, 6, True, False, False, 'softmax', '1', 1540),
        ('plain_tokens_32_low_smem', 32, 384, 6, True, False, False, 'softmax', '1', 1550),
        ('plain_tokens_64_low_smem', 64, 384, 6, True, False, False, 'softmax', '1', 1560),
        ('plain_tokens_96_low_smem', 96, 384, 6, True, False, False, 'softmax', '1', 1570),
        ('plain_tokens_192_low_smem', 192, 384, 6, True, False, False, 'softmax', '1', 1580),
        ('plain_tokens_256_low_smem', 256, 384, 6, True, False, False, 'softmax', '1', 1590),
        ('plain_tokens_512_low_smem', 512, 384, 6, True, False, False, 'softmax', '1', 1600),
    ]
    for _, tokens, experts, topk, bias, image_bias, mask, scoring_func, low_smem, seed in graph_cases:
        inputs = make_inputs(tokens, 5120, experts, with_bias=bias, with_image_bias=image_bias,
                             with_mask=mask, with_physical_map=image_bias)
        _check_mega_gate_graph_replay(inputs, topk, scoring_func, low_smem, seed)


@test_filter(lambda: get_arch_major() >= 8)
@torch.no_grad()
def test_mega_gate_low_smem_partial_rows() -> None:
    torch.manual_seed(19)
    for tokens in (64, 65, 96, 97, 128):
        inputs = make_inputs(tokens, 5120, 384, with_bias=True, with_physical_map=False)
        logits = run_reference_gemm(inputs)
        mode_outputs = {}
        for low_smem in ('0', '1'):
            with _env_vars(DG_MEGA_GATE_LOW_SMEM_TILE=low_smem):
                outputs = make_outputs(inputs, num_topk=6, with_unmapped_topk_idx=True)
                run_mega_gate(inputs, outputs, num_topk=6, scoring_func='softmax')
                torch.cuda.synchronize()
                repeat = make_outputs(inputs, num_topk=6, with_unmapped_topk_idx=True)
                run_mega_gate(inputs, repeat, num_topk=6, scoring_func='softmax')
                torch.cuda.synchronize()
            for name in ('topk_idx', 'topk_weights', 'unmapped_topk_idx'):
                assert_bitwise_equal(outputs[name], repeat[name], f'{name} tokens={tokens} low_smem={low_smem}')
            check_topk_weights(inputs, outputs, logits, None, num_topk=6, scoring_func='softmax')
            assert torch.isfinite(outputs['topk_weights']).all()
            mode_outputs[low_smem] = outputs
        off, on = mode_outputs['0'], mode_outputs['1']
        assert torch.equal(on['topk_idx'], off['topk_idx']), f'Route mismatch tokens={tokens}'
        torch.testing.assert_close(on['topk_weights'], off['topk_weights'], rtol=1e-4, atol=1e-5)
        assert torch.equal(on['unmapped_topk_idx'], off['unmapped_topk_idx'])


if __name__ == '__main__':
    if '--probe-config' in sys.argv:
        _run_mega_gate_config_probe()
        raise SystemExit(0)
    test_mega_gate_vlm_image_mask()
    test_mega_gate_sigmoid_bn288()
    test_mega_gate_sigmoid_routing_controls()
    test_mega_gate_softmax_routing_controls()
    test_mega_gate_sigmoid_infinite_logits()
    test_mega_gate_scoring_modes()
    test_mega_gate_api_contract()
    test_mega_gate_low_smem_generic_routing()
    test_mega_gate_low_smem_config_budget()
    test_mega_gate_low_smem_cuda_graph_replay()
    test_mega_gate_low_smem_partial_rows()
    test_mega_gate()
