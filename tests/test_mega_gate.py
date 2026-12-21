# Ported from DeepGEMM 5081f851 (MIT); backend and architecture gate adapted for PPU.
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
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
                      round_logits_to_bf16: bool = False) -> float:
    logits = run_reference_gemm(inputs)
    run_mega_gate(inputs, outputs, use_shared_as_routed, num_topk=num_topk,
                  num_shared_experts=num_shared_experts, scoring_func=scoring_func,
                  round_logits_to_bf16=round_logits_to_bf16)
    if round_logits_to_bf16:
        # Validate Top-K selection and per-row weights across ALL active rows under the BF16 rounding
        # envelope [logits - eps, logits + eps], and enforce strict <1e-11 weight accuracy on rows
        # whose selected logits are rounding-stable.
        active = (inputs['mask'] if inputs['mask'] is not None
                  else torch.ones((logits.shape[0],), dtype=torch.bool, device='cuda'))
        logical = outputs['unmapped_topk_idx']
        if logical is None:
            logical = outputs['topk_idx'][:, :num_topk]
            pmap = inputs['to_physical_map']
            if pmap is not None:
                logical = torch.where(logical < pmap.shape[0], logical, logical - pmap.shape[0])
        if (~active).any():
            assert torch.all(outputs['topk_idx'][~active] == -1).item()
            assert torch.all(outputs['topk_weights'][~active] == 0).item()
            if outputs['unmapped_topk_idx'] is not None:
                assert torch.all(outputs['unmapped_topk_idx'][~active] == -1).item()

        weight_diff = 0.0
        if active.any():
            act_idx = logical[active]
            assert torch.all((act_idx >= 0) & (act_idx < logits.shape[1])).item()
            sorted_idx = act_idx.sort(dim=1).values
            assert torch.all(sorted_idx[:, 1:] != sorted_idx[:, :-1]).item()

            eps = 2e-5 + 1e-5 * logits.abs()
            bf16_logits = logits.bfloat16().float()
            bf16_lo = (logits - eps).bfloat16().float()
            bf16_hi = (logits + eps).bfloat16().float()
            lo = bf16_lo[active].double()
            hi = bf16_hi[active].double()
            use_unbiased = scoring_func == 'softmax' and inputs['bias'] is None and inputs['image_token_mask'] is None

            if use_unbiased:
                rank_lo, rank_hi = lo, hi
                full_ref = bf16_logits[active].gather(1, act_idx).softmax(dim=-1) * ROUTED_SCALING_FACTOR
            else:
                bias = (inputs['bias'] if inputs['bias'] is not None
                        else torch.zeros((logits.shape[1],), dtype=torch.float32, device='cuda'))
                if inputs['image_token_mask'] is not None:
                    bias = torch.where(inputs['image_token_mask'][:, None], inputs['image_bias'], bias)[active]
                row_max = hi.amax(dim=-1, keepdim=True)
                exp_lo = (lo - row_max).exp()
                exp_hi = (hi - row_max).exp()
                sum_lo = exp_lo.sum(dim=-1, keepdim=True)
                sum_hi = exp_hi.sum(dim=-1, keepdim=True)
                # Componentwise sharp softmax bounds over [lo, hi]:
                # min_i at (lo_i, hi_{-i}), max_i at (hi_i, lo_{-i}).
                denom_hi = sum_hi - exp_hi + exp_lo
                denom_lo = sum_lo - exp_lo + exp_hi
                p_lo = torch.where(denom_hi > 0, exp_lo / torch.where(denom_hi > 0, denom_hi, torch.ones_like(denom_hi)),
                                   torch.zeros_like(exp_lo))
                p_hi = torch.where(denom_lo > 0, exp_hi / torch.where(denom_lo > 0, denom_lo, torch.ones_like(denom_lo)),
                                   torch.ones_like(exp_hi))
                rank_lo = p_lo + bias.double()
                rank_hi = p_hi + bias.double()
                full_ref = normalized_weights(bf16_logits[active].softmax(dim=-1).gather(1, act_idx),
                                              sigmoid=True, scale=ROUTED_SCALING_FACTOR)

            sel_hi_min = rank_hi.gather(1, act_idx).min(dim=1).values
            unsel_lo_max = rank_lo.scatter(1, act_idx, float('-inf')).max(dim=1).values
            rank_tol = 1e-5 + 1e-5 * torch.maximum(sel_hi_min.abs(), unsel_lo_max.abs())
            assert torch.all(unsel_lo_max <= sel_hi_min + rank_tol).item(), \
                f'BF16 top-k selection outside rounding envelope: {(unsel_lo_max - sel_hi_min).max().item()=}'

            # Per-row weight envelope from the selected experts' BF16 rounding intervals.
            sel_lo = lo.gather(1, act_idx)
            sel_hi = hi.gather(1, act_idx)
            sel_max = sel_hi.amax(dim=-1, keepdim=True)
            sel_e_lo = (sel_lo - sel_max).exp()
            sel_e_hi = (sel_hi - sel_max).exp()
            sel_sum_lo = sel_e_lo.sum(dim=-1, keepdim=True)
            sel_sum_hi = sel_e_hi.sum(dim=-1, keepdim=True)
            sel_denom_hi = sel_sum_hi - sel_e_hi + sel_e_lo
            sel_denom_lo = sel_sum_lo - sel_e_lo + sel_e_hi
            w_lo = torch.where(sel_denom_hi > 0,
                               sel_e_lo / torch.where(sel_denom_hi > 0, sel_denom_hi, torch.ones_like(sel_denom_hi)),
                               torch.zeros_like(sel_e_lo)) * ROUTED_SCALING_FACTOR
            w_hi = torch.where(sel_denom_lo > 0,
                               sel_e_hi / torch.where(sel_denom_lo > 0, sel_denom_lo, torch.ones_like(sel_denom_lo)),
                               torch.ones_like(sel_e_hi)) * ROUTED_SCALING_FACTOR
            may_underflow = torch.zeros((act_idx.shape[0], 1), dtype=torch.bool, device='cuda')
            if not use_unbiased:
                may_underflow = (sel_lo - row_max <= -75.0).any(dim=1, keepdim=True)
                if may_underflow.any():
                    s_lo = p_lo.gather(1, act_idx)
                    s_lo = torch.where(s_lo >= 1.2e-38, s_lo, torch.zeros_like(s_lo))
                    s_hi = p_hi.gather(1, act_idx)
                    s_sum_lo = s_lo.sum(dim=-1, keepdim=True)
                    s_sum_hi = s_hi.sum(dim=-1, keepdim=True)
                    s_denom_hi = torch.where(s_lo > 0, s_sum_hi - s_hi + s_lo, torch.ones_like(s_lo))
                    s_denom_lo = torch.where(s_hi > 0, s_sum_lo - s_lo + s_hi, torch.ones_like(s_hi))
                    uw_lo = torch.where(s_lo > 0, s_lo / s_denom_hi,
                                        torch.zeros_like(s_lo)) * ROUTED_SCALING_FACTOR
                    uw_hi = torch.where(s_hi > 0, s_hi / s_denom_lo,
                                        torch.zeros_like(s_hi)) * ROUTED_SCALING_FACTOR
                    w_lo = torch.where(may_underflow, uw_lo, w_lo)
                    w_hi = torch.where(may_underflow, uw_hi, w_hi)

            actual_w = outputs['topk_weights'][active, :num_topk].double()
            w_tol = 1e-5 * max(1.0, abs(ROUTED_SCALING_FACTOR))
            w_err = torch.maximum(w_lo - actual_w, actual_w - w_hi).clamp(min=0.0)
            assert torch.all(w_err <= w_tol).item(), \
                f'BF16 top-k weights outside per-row rounding envelope: {w_err.max().item()=}'
            no_uf = ~may_underflow.squeeze(1)
            if no_uf.any():
                sum_err = (actual_w[no_uf].sum(dim=1) - ROUTED_SCALING_FACTOR).abs()
                assert torch.all(sum_err <= w_tol).item(), \
                    f'BF16 top-k weight sum mismatch: {sum_err.max().item()=}'

            stable = (sel_lo == sel_hi).all(dim=1) & no_uf
            if stable.any():
                weight_diff = float(calc_diff(
                    outputs['topk_weights'][active, :num_topk][stable], full_ref[stable]))
                assert weight_diff < 1e-11, f'{weight_diff=}'
            else:
                weight_diff = float(w_err.max().item())
            if outputs['topk_weights'].shape[1] > num_topk:
                assert torch.all(outputs['topk_weights'][active, num_topk:] == 1.0).item()
    else:
        weight_diff = check_topk_weights(inputs, outputs, logits, inputs['mask'],
                                         num_topk=num_topk, scoring_func=scoring_func)

    # The split reduction is order-fixed, so every launch must be bitwise identical
    expected = {name: tensor.clone() for name, tensor in outputs.items() if tensor is not None}
    for _ in range(num_repeats):
        run_mega_gate(inputs, outputs, use_shared_as_routed, num_topk=num_topk,
                      num_shared_experts=num_shared_experts, scoring_func=scoring_func,
                      round_logits_to_bf16=round_logits_to_bf16)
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

        fused_t = sum(bench_kineto(
            lambda: run_mega_gate(inputs, outputs),
            ('ppu0010_bf16_mega_gate ', 'ppu0015_bf16_mega_gate_p1 ', 'ppu0015_bf16_mega_gate_p2 '),
            suppress_kineto_output=True))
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


def _assert_mega_gate_dispatch(fn, *, expect_twopass: bool, label: str) -> None:
    if int(os.environ.get('DG_USE_PPU_TOOLS', '0')):
        return
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    keys = [ev.key for ev in prof.key_averages()]
    has_p1 = any('ppu0015_bf16_mega_gate_p1' in k for k in keys)
    has_p2 = any('ppu0015_bf16_mega_gate_p2' in k for k in keys)
    has_1p = any('ppu0010_bf16_mega_gate' in k for k in keys)
    if expect_twopass:
        assert has_p1 and has_p2 and not has_1p, f'{label}: expected 2-pass kernels, saw {keys}'
    else:
        assert has_1p and not has_p1 and not has_p2, f'{label}: expected 1-pass kernel, saw {keys}'


@torch.no_grad()
def _run_mega_gate_twopass() -> None:
    physical_sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    torch.manual_seed(17)

    orig_sms = deep_gemm.get_num_sms()
    deep_gemm.set_num_sms(physical_sms)
    deep_gemm.use_deterministic_algorithms(False)
    try:
        # Exercise 2-pass across sqrtsoftplus (E=384), sigmoid (E=256/384), and softmax (E=768,
        # both unbiased and biased with/without BF16 logit rounding), including 1W4/1W8 boundaries,
        # odd-T tails, non-finite masked rows, unaligned bias slices, physical map, and strided unmapped outputs.
        for num_tokens, hidden, experts, topk, scoring, with_bias, round_bf16, with_pmap, with_unmapped in (
            (448,  5120, 384,  6, 'sqrtsoftplus', True,  False, False, False),
            (449,  5120, 384,  6, 'sqrtsoftplus', True,  False, False, False),
            (512,  5120, 384,  6, 'sqrtsoftplus', True,  False, False, False),
            (515,  5120, 384,  6, 'sqrtsoftplus', True,  False, True,  True),
            (576,  5120, 384,  6, 'sqrtsoftplus', True,  False, False, True),
            (768,  5120, 384,  6, 'sqrtsoftplus', True,  False, True,  False),
            (771,  5120, 384,  6, 'sqrtsoftplus', True,  False, False, False),
            (1024, 5120, 384,  6, 'sqrtsoftplus', True,  False, True,  True),
            (480,  7168, 256,  8, 'sigmoid',      True,  False, False, False),
            (511,  7168, 256,  8, 'sigmoid',      True,  False, True,  True),
            (512,  7168, 256,  8, 'sigmoid',      False, False, False, True),
            (800,  5120, 384,  8, 'sigmoid',      True,  False, False, False),
            (768,  7168, 384,  8, 'sigmoid',      False, False, True,  True),
            (1024, 7168, 384,  8, 'sigmoid',      True,  False, True,  True),
            (448,  8192, 768, 10, 'softmax',      False, True,  False, False),
            (512,  8192, 768, 10, 'softmax',      True,  True,  False, True),
            (515,  8192, 768, 10, 'softmax',      False, False, True,  True),
            (768,  8192, 768, 10, 'softmax',      True,  False, False, True),
            (1024, 8192, 768, 10, 'softmax',      False, True,  True,  True),
            (1024, 8192, 768, 10, 'softmax',      True,  True,  True,  True),
            (1024, 8192, 768, 10, 'softmax',      True,  False, False, False),
        ):
            inputs = make_inputs(num_tokens, hidden, experts, with_mask=True, with_bias=with_bias,
                                 with_physical_map=with_pmap)
            masked_idx = (~inputs['mask']).nonzero().flatten()
            if masked_idx.numel() > 0:
                inputs['x'][masked_idx[0::2]] = float('nan')
                inputs['x'][masked_idx[1::2]] = float('inf')
            if with_bias:
                bias_buf = torch.empty((experts + 1,), dtype=torch.float32, device='cuda')
                bias_buf[1:].copy_(inputs['bias'])
                inputs['bias'] = bias_buf[1:]
            outputs = make_outputs(inputs, num_topk=topk, with_unmapped_topk_idx=with_unmapped)
            if with_unmapped:
                unmapped_buf = torch.empty((num_tokens, topk + 3), dtype=torch.int64, device='cuda')
                outputs['unmapped_topk_idx'] = unmapped_buf[:, :topk]
            check_correctness(inputs, outputs, num_topk=topk, num_shared_experts=0,
                              scoring_func=scoring, round_logits_to_bf16=round_bf16)
            _assert_mega_gate_dispatch(
                lambda: run_mega_gate(inputs, outputs, num_topk=topk, num_shared_experts=0,
                                      scoring_func=scoring, round_logits_to_bf16=round_bf16),
                expect_twopass=True,
                label=f'eager_{scoring}_T{num_tokens}_E{experts}_bias{int(with_bias)}_bf16{int(round_bf16)}')

        # Extreme bias values trigger exact fallback (prefix > 32 or |bias| >= 1e30) on both 1W4 and 1W8.
        for num_tokens in (512, 1024):
            for bval in (1e8, -1e8, -1e35):
                inputs = make_inputs(num_tokens, 5120, 384, with_physical_map=False)
                inputs['bias'].fill_(bval)
                check_correctness(inputs, make_outputs(inputs, num_topk=6), num_topk=6, num_shared_experts=0)

        # Mixed fast-path and fallback warps within the same CTA must use isolated per-warp SMEM.
        fast_experts = torch.tensor([0, 4, 8, 12, 16, 20], device='cuda')
        for num_tokens in (512, 1024):
            for invert in (False, True):
                mix_in = make_inputs(num_tokens, 5120, 384, with_physical_map=False)
                mix_in['x'].zero_()
                mix_in['weight'].zero_()
                mix_in['bias'].zero_()
                mix_in['weight'][fast_experts, 0] = 16.0
                fast_rows = (torch.arange(num_tokens, device='cuda') % 2) == (0 if invert else 1)
                mix_in['x'][fast_rows, 0] = 1.0
                mix_out = make_outputs(mix_in, num_topk=6)
                ids, weights = run_mega_gate(mix_in, mix_out, num_topk=6, num_shared_experts=0)
                if not invert:
                    _assert_mega_gate_dispatch(
                        lambda: run_mega_gate(mix_in, mix_out, num_topk=6, num_shared_experts=0),
                        expect_twopass=True, label=f'mixed_fast_fallback_T{num_tokens}')
                assert torch.equal(ids[~fast_rows], torch.arange(6, device='cuda').expand((~fast_rows).sum(), -1))
                assert torch.equal(ids[fast_rows], fast_experts.expand(fast_rows.sum(), -1))
                torch.testing.assert_close(weights, torch.full_like(weights, ROUTED_SCALING_FACTOR / 6),
                                           rtol=1e-6, atol=1e-6)

        # Sigmoid 2-pass preserves +/-inf logit semantics (sigmoid(+inf)=1, sigmoid(-inf)=0).
        inf_inp = make_inputs(512, 7168, 256, with_physical_map=False)
        magnitude = float(2**64)
        inf_inp['x'].zero_()
        inf_inp['weight'].zero_()
        inf_inp['bias'].zero_()
        inf_inp['bias'][:8] = 2.0
        inf_inp['x'][0, 0], inf_inp['x'][1, 0] = magnitude, -magnitude
        inf_inp['weight'][:, 0] = -magnitude
        inf_inp['weight'][:4, 0] = magnitude
        inf_ids, inf_w = run_mega_gate(inf_inp, make_outputs(inf_inp, num_topk=8),
                                       num_topk=8, num_shared_experts=0, scoring_func='sigmoid')
        assert torch.equal(inf_ids[:2].sort(dim=1).values, torch.arange(8, device='cuda').expand(2, -1))
        pos = torch.stack((inf_ids[0] < 4, inf_ids[1] >= 4))
        torch.testing.assert_close(inf_w[:2], pos.float() * (ROUTED_SCALING_FACTOR / 4), rtol=0, atol=0)

        # Exact BF16 midpoint rounding after Split-K reduction + negative-logit tie-breaking on 2-pass softmax E=768.
        for num_tokens in (512, 1024):
            gate = make_inputs(num_tokens, 8192, 768, with_bias=False, with_physical_map=False)
            x, w = gate['x'].zero_(), gate['weight'].zero_()
            x[:, :2] = 1
            w[:, 0] = -2
            w[-11:-1, 0] = -1
            w[-2, 1] = 2**-9
            w[-2, -1] = w[-3, -1] = 2**-10
            w[-1, -1] = 1.5
            out = make_outputs(gate, num_topk=10)
            opts = dict(num_topk=10, num_shared_experts=0, scoring_func='softmax',
                        round_logits_to_bf16=True, routed_scaling_factor=1.0)
            for last in (1, 0):
                x[:, -1] = last
                ids, weights = run_mega_gate(gate, out, **opts)
                winners = list(range(768 - 11, 768 - 1))
                ref_l = torch.full((10,), -1.0, device='cuda')
                if last:
                    winners = [767, 766, *winners[:8]]
                    ref_l[0], ref_l[1] = -0.5, -1.0 + 2**-8
                torch.testing.assert_close(ids, torch.tensor(winners, device='cuda').expand_as(ids))
                torch.testing.assert_close(weights, ref_l.softmax(0).expand_as(weights))

        # CUDA Graph capture + replay with updated inputs across sqrtsoftplus, sigmoid, and softmax 2-pass paths.
        for num_tokens, hidden, experts, topk, scoring, with_bias, round_bf16 in (
            (512, 5120, 384, 6, 'sqrtsoftplus', True, False),
            (1024, 5120, 384, 6, 'sqrtsoftplus', True, False),
            (512, 7168, 256, 8, 'sigmoid', True, False),
            (1024, 8192, 768, 10, 'softmax', False, True),
            (1024, 8192, 768, 10, 'softmax', True, True),
        ):
            g_inputs = make_inputs(num_tokens, hidden, experts, with_mask=True, with_bias=with_bias,
                                   with_physical_map=False)
            g_out_graph = make_outputs(g_inputs, num_topk=topk)
            g_stream = torch.cuda.Stream()
            g_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(g_stream):
                run_mega_gate(g_inputs, g_out_graph, num_topk=topk, num_shared_experts=0,
                              scoring_func=scoring, round_logits_to_bf16=round_bf16)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=g_stream):
                    run_mega_gate(g_inputs, g_out_graph, num_topk=topk, num_shared_experts=0,
                                  scoring_func=scoring, round_logits_to_bf16=round_bf16)
            torch.cuda.current_stream().wait_stream(g_stream)

            def _replay_once() -> None:
                g_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(g_stream):
                    graph.replay()
                torch.cuda.current_stream().wait_stream(g_stream)

            _assert_mega_gate_dispatch(
                _replay_once, expect_twopass=True,
                label=f'graph_{scoring}_T{num_tokens}_bias{int(with_bias)}_bf16{int(round_bf16)}')

            for replay_seed in (101, 202):
                torch.manual_seed(replay_seed)
                g_inputs['x'].normal_()
                if g_inputs['bias'] is not None:
                    g_inputs['bias'].normal_()
                g_inputs['mask'].copy_(torch.rand((num_tokens,), device='cuda') >= 0.25)
                g_inputs['mask'][0] = True
                g_out_graph['topk_idx'].fill_(-99)
                g_out_graph['topk_weights'].fill_(float('nan'))
                _replay_once()
                g_out_eager = make_outputs(g_inputs, num_topk=topk)
                check_correctness(g_inputs, g_out_eager, num_topk=topk, num_shared_experts=0,
                                  num_repeats=0, scoring_func=scoring, round_logits_to_bf16=round_bf16)
                assert_bitwise_equal(g_out_graph['topk_idx'], g_out_eager['topk_idx'],
                                     f'graph_topk_idx_{scoring}_{num_tokens}_{replay_seed}')
                assert_bitwise_equal(g_out_graph['topk_weights'], g_out_eager['topk_weights'],
                                     f'graph_topk_weights_{scoring}_{num_tokens}_{replay_seed}')

        # Per-token force_random across all eligible two-pass scoring windows (sqrtsoftplus, sigmoid, softmax),
        # reusing one CUDA Graph across dynamic mask/padding and routing-mode updates.
        for rows, hidden, experts, topk, scoring, with_bias, round_bf16, with_pmap, with_unmapped in (
            (512,  5120, 384,  6, 'sqrtsoftplus', True,  False, True,  True),
            (1024, 5120, 384,  6, 'sqrtsoftplus', True,  False, True,  True),
            (512,  7168, 256,  8, 'sigmoid',      True,  False, True,  True),
            (1024, 7168, 384,  8, 'sigmoid',      False, False, False, False),
            (512,  8192, 768, 10, 'softmax',      False, True,  True,  True),
            (1024, 8192, 768, 10, 'softmax',      True,  True,  False, True),
        ):
            r_inputs = make_inputs(rows, hidden, experts, with_mask=True, with_bias=with_bias,
                                   with_physical_map=with_pmap)
            mixed, learned, random_ref = (
                make_outputs(r_inputs, with_unmapped_topk_idx=with_unmapped, num_topk=topk)
                for _ in range(3))
            if with_unmapped:
                for out_dict in (mixed, learned, random_ref):
                    buf = torch.empty((rows, topk + 3), dtype=torch.int64, device='cuda')
                    out_dict['unmapped_topk_idx'] = buf[:, :topk]
            flags = torch.ones_like(r_inputs['mask'])
            r_kwargs = dict(num_topk=topk, num_shared_experts=0, ep_rank=3,
                            scoring_func=scoring, round_logits_to_bf16=round_bf16)
            r_stream = torch.cuda.Stream()
            r_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(r_stream):
                run_mega_gate(r_inputs, mixed, force_random=flags, **r_kwargs)
                r_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(r_graph, stream=r_stream):
                    run_mega_gate(r_inputs, mixed, force_random=flags, **r_kwargs)
            torch.cuda.current_stream().wait_stream(r_stream)

            def _replay_random() -> None:
                r_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(r_stream):
                    r_graph.replay()
                torch.cuda.current_stream().wait_stream(r_stream)

            _assert_mega_gate_dispatch(
                _replay_random, expect_twopass=True,
                label=f'force_random_{scoring}_T{rows}_E{experts}_pmap{int(with_pmap)}')

            index = torch.arange(rows, device='cuda')
            for mode in ('mixed_0', 'mixed_1', 'all_random', 'all_learned'):
                if mode == 'mixed_0':
                    r_inputs['mask'].copy_(index % 7 != 0)
                    flags.copy_(index % 3 != 0)
                elif mode == 'mixed_1':
                    r_inputs['mask'].copy_((index + 1) % 7 != 0)
                    flags.copy_((index + 1) % 3 != 0)
                elif mode == 'all_random':
                    r_inputs['mask'].copy_(index % 5 != 0)
                    flags.fill_(True)
                else:
                    r_inputs['mask'].copy_(index % 5 != 0)
                    flags.fill_(False)
                run_mega_gate(r_inputs, learned, **r_kwargs)
                deep_gemm.set_num_sms(physical_sms - 1)
                run_mega_gate(r_inputs, random_ref, force_random=torch.ones_like(flags), **r_kwargs)
                deep_gemm.set_num_sms(physical_sms)
                mixed['topk_idx'].fill_(-99)
                mixed['topk_weights'].fill_(float('nan'))
                if with_unmapped:
                    mixed['unmapped_topk_idx'].fill_(-99)
                _replay_random()
                keys = ('topk_idx', 'topk_weights', 'unmapped_topk_idx') if with_unmapped else ('topk_idx', 'topk_weights')
                for key in keys:
                    expected = torch.where(flags[:, None], random_ref[key], learned[key])
                    assert_bitwise_equal(mixed[key], expected,
                                         f'force_random_{scoring}_T{rows}_{mode}_{key}')
                # Padding takes precedence over force_random even when both mask=False and force_random=True.
                padded = ~r_inputs['mask']
                if padded.any():
                    assert torch.all(mixed['topk_idx'][padded] == -1).item()
                    assert torch.all(mixed['topk_weights'][padded] == 0.0).item()
                    if with_unmapped:
                        assert torch.all(mixed['unmapped_topk_idx'][padded] == -1).item()

        # Eager force_random without caller mask/physical_map/unmapped, plus non-finite x on active random rows
        # (Pass-2 skips scratch reduction and finite-logit checks for force_random=True rows).
        nf_inputs = make_inputs(512, 5120, 384, with_mask=False, with_physical_map=False)
        nf_flags = (torch.arange(512, device='cuda') % 2) == 0
        nf_clean, nf_learned, nf_random = (make_outputs(nf_inputs, num_topk=6) for _ in range(3))
        run_mega_gate(nf_inputs, nf_clean, num_topk=6, num_shared_experts=0, force_random=nf_flags)
        _assert_mega_gate_dispatch(
            lambda: run_mega_gate(nf_inputs, nf_clean, num_topk=6, num_shared_experts=0, force_random=nf_flags),
            expect_twopass=True, label='force_random_nomask_T512')
        run_mega_gate(nf_inputs, nf_learned, num_topk=6, num_shared_experts=0)
        deep_gemm.set_num_sms(physical_sms - 1)
        run_mega_gate(nf_inputs, nf_random, num_topk=6, num_shared_experts=0,
                      force_random=torch.ones_like(nf_flags))
        deep_gemm.set_num_sms(physical_sms)
        for key in ('topk_idx', 'topk_weights'):
            expected = torch.where(nf_flags[:, None], nf_random[key], nf_learned[key])
            assert_bitwise_equal(nf_clean[key], expected, f'force_random_nomask_{key}')
        nf_inputs['x'][nf_flags] = float('nan')
        nf_inputs['x'][0] = float('inf')
        nf_dirty = make_outputs(nf_inputs, num_topk=6)
        run_mega_gate(nf_inputs, nf_dirty, num_topk=6, num_shared_experts=0, force_random=nf_flags)
        assert_bitwise_equal(nf_dirty['topk_idx'], nf_clean['topk_idx'], 'force_random_nonfinite_idx')
        assert_bitwise_equal(nf_dirty['topk_weights'], nf_clean['topk_weights'], 'force_random_nonfinite_weights')

        # Combining force_random with fix_routing_mask falls back cleanly to 1-Pass.
        fix_inputs = make_inputs(512, 5120, 384, with_mask=True, with_physical_map=False)
        fix_outputs = make_outputs(fix_inputs, num_topk=6, with_unmapped_topk_idx=True)
        fix_outputs['unmapped_topk_idx'].copy_(torch.arange(6, device='cuda').expand(512, 6))
        fix_mask = (torch.arange(512, device='cuda') % 2) == 0
        rand_mask = (torch.arange(512, device='cuda') % 3) == 0
        _assert_mega_gate_dispatch(
            lambda: run_mega_gate(fix_inputs, fix_outputs, num_topk=6, num_shared_experts=0,
                                  fix_routing_mask=fix_mask, force_random=rand_mask),
            expect_twopass=False, label='force_random_with_fix_routing_T512')

        # Any restricted SM budget (< physical_num_sms) falls back cleanly to 1-Pass.
        for restricted in (max(1, physical_sms - 1), min(32, physical_sms)):
            deep_gemm.set_num_sms(restricted)
            for num_tokens in (512, 1024):
                inputs = make_inputs(num_tokens, 5120, 384, with_physical_map=False)
                outputs = make_outputs(inputs, num_topk=6)
                check_correctness(inputs, outputs, num_topk=6, num_shared_experts=0)
                _assert_mega_gate_dispatch(
                    lambda: run_mega_gate(inputs, outputs, num_topk=6, num_shared_experts=0),
                    expect_twopass=False, label=f'restricted_sms{restricted}_T{num_tokens}')
                _assert_mega_gate_dispatch(
                    lambda: run_mega_gate(inputs, outputs, num_topk=6, num_shared_experts=0,
                                          force_random=torch.ones((num_tokens,), dtype=torch.bool, device='cuda')),
                    expect_twopass=False, label=f'restricted_sms{restricted}_force_random_T{num_tokens}')

        # Deterministic mode also falls back cleanly to 1-Pass even with the full SM budget.
        deep_gemm.set_num_sms(physical_sms)
        deep_gemm.use_deterministic_algorithms(True)
        det_inputs = make_inputs(512, 5120, 384, with_physical_map=False)
        det_outputs = make_outputs(det_inputs, num_topk=6)
        check_correctness(det_inputs, det_outputs, num_topk=6, num_shared_experts=0)
        _assert_mega_gate_dispatch(
            lambda: run_mega_gate(det_inputs, det_outputs, num_topk=6, num_shared_experts=0),
            expect_twopass=False, label='deterministic_T512')
        _assert_mega_gate_dispatch(
            lambda: run_mega_gate(det_inputs, det_outputs, num_topk=6, num_shared_experts=0,
                                  force_random=torch.ones((512,), dtype=torch.bool, device='cuda')),
            expect_twopass=False, label='deterministic_force_random_T512')
    finally:
        deep_gemm.set_num_sms(orig_sms)
        deep_gemm.use_deterministic_algorithms(False)


@torch.no_grad()
def test_mega_gate_twopass() -> None:
    if not torch.cuda.is_available():
        pytest.skip('two-pass MegaGate requires M890 with >= 36 physical CUs')
    dev = torch.cuda.current_device()
    physical_sms = torch.cuda.get_device_properties(dev).multi_processor_count
    if get_arch_version() != 89 or physical_sms < 36:
        pytest.skip('two-pass MegaGate requires M890 with >= 36 physical CUs')
    if os.environ.get('_DG_TWOPASS_IN_SUBPROCESS') == '1':
        _run_mega_gate_twopass()
        return
    # Isolate process-global determinism and CU budget mutations from the caller process.
    child_env = os.environ.copy()
    tests_dir = str(Path(__file__).resolve().parent)
    existing_pp = child_env.get('PYTHONPATH', '')
    child_env['PYTHONPATH'] = f'{existing_pp}{os.pathsep}{tests_dir}' if existing_pp else tests_dir
    child_env['_DG_TWOPASS_IN_SUBPROCESS'] = '1'
    subprocess.run(
        [sys.executable, '-c',
         f'import torch, test_mega_gate as m; torch.cuda.set_device({dev}); m._run_mega_gate_twopass()'],
        env=child_env,
        check=True,
    )


if __name__ == '__main__':
    test_mega_gate_sigmoid_bn288()
    test_mega_gate_sigmoid_routing_controls()
    test_mega_gate_softmax_routing_controls()
    test_mega_gate_sigmoid_infinite_logits()
    test_mega_gate_scoring_modes()
    test_mega_gate_api_contract()
    try:
        test_mega_gate_twopass()
    except pytest.skip.Exception as exc:
        print(f'test_mega_gate_twopass skipped: {exc}')
    test_mega_gate()
