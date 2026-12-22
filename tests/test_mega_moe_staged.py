r"""EP8 correctness and contract tests for the explicit staged FP4 MegaMoE API.

Standalone (8 devices, SM89/M890):

    torchrun --standalone --nproc-per-node=8 tests/test_mega_moe_staged.py \
        --suite all

Pytest discovery (run under torchrun so every rank participates):

    torchrun --standalone --nproc-per-node=8 -m pytest -q -s \
        tests/test_mega_moe_staged.py

The test compares fp4_fp4_mega_moe_staged against the unchanged public
fp4_fp4_mega_moe implementation bit-for-bit on the same weights and routes, and
covers uneven/zero-token ranks, skewed and masked routes, generalized shapes,
non-16B-aligned contiguous BF16 views, overlap/alias rejection, alternating
calls on one workspace, and CUDA Graph capture/replay.
"""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys

import pytest
import torch
import torch.distributed as dist

if __name__ == "__main__":
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.append(repo_root)

import deep_gemm


@dataclass(frozen=True)
class StagedCase:
    name: str
    hidden: int
    intermediate: int
    experts: int
    topk: int
    capacity: int
    clamp: float = 10.0
    tokens: tuple[int, ...] = (1, 129)


CASES = (
    StagedCase("dsv41_5120", 5120, 2304, 416, 6, 2048, clamp=10.0, tokens=(1, 129, 1024, 2048)),
    StagedCase("hidden4096", 4096, 2048, 256, 6, 1024, clamp=10.0, tokens=(7, 257)),
    StagedCase("hidden1536", 1536, 1024, 64, 8, 256, clamp=10.0, tokens=(1, 129)),
    StagedCase("hidden2048", 2048, 1536, 64, 4, 512, clamp=10.0, tokens=(1, 129)),
    StagedCase("hidden7168", 7168, 1024, 64, 4, 512, clamp=10.0, tokens=(1, 33, 257)),
    StagedCase("hidden4608", 4608, 1024, 64, 4, 256, clamp=10.0, tokens=(1, 129)),
)


def _quantize_mxfp4(src: torch.Tensor):
    src = src.float()
    *batch, n, k = src.shape
    grouped = src.reshape(*batch, n, k // 32, 32)
    amax = grouped.abs().amax(-1).clamp_min(1e-10)
    bits = ((amax / 6.0).contiguous().view(torch.int32) + 0x007FFFFF) & 0x7F800000
    scale = bits.view(torch.float32)
    normalized = (grouped / scale.unsqueeze(-1)).nan_to_num().reshape_as(src)
    v = normalized.abs()
    thresholds = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=src.device)
    code = (v.unsqueeze(-1) > thresholds).sum(-1)
    code += ((v == 0.75) | (v == 1.75) | (v == 3.5)).long()
    code = (code | ((normalized < 0).long() << 3)).to(torch.uint8)
    code = code.reshape(*batch, n, k // 2, 2)
    return (
        (code[..., 0] | (code[..., 1] << 4)).contiguous(),
        (bits >> 23).to(torch.uint8).contiguous(),
    )


def _make_weights(local_experts: int, n: int, k: int, amplitude: float, rng, device):
    packed, scales = [], []
    for _ in range(local_experts):
        w = torch.randn(n, k, device=device, dtype=torch.bfloat16, generator=rng) * amplitude
        q, s = _quantize_mxfp4(w)
        packed.append(q)
        scales.append(s)
    return torch.stack(packed), torch.stack(scales)


def _make_case_weights(case: StagedCase, rank: int, seed: int, device):
    world = dist.get_world_size()
    assert case.experts % world == 0
    local_experts = case.experts // world
    rng = torch.Generator(device=device).manual_seed(seed + rank * 101)
    w1_raw = _make_weights(local_experts, 2 * case.intermediate, case.hidden, 0.5, rng, device)
    w2_raw = _make_weights(local_experts, case.hidden, case.intermediate, 0.125, rng, device)
    l1, l2 = deep_gemm.transform_weights_for_mega_moe(w1_raw, w2_raw, activation="swiglu")
    del w1_raw, w2_raw
    torch.cuda.empty_cache()
    return l1, l2


def _make_routes(case: StagedCase, tokens: int, rank: int, seed: int, device, *,
                 routing: str = "balanced",
                 mask: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    world = dist.get_world_size()
    if tokens == 0:
        return (torch.empty(0, case.topk, dtype=torch.int64, device=device),
                torch.empty(0, case.topk, dtype=torch.float32, device=device))
    rng = torch.Generator(device=device).manual_seed(seed + 1009 * rank + tokens)
    if routing == "balanced":
        token = torch.arange(tokens, device=device, dtype=torch.int64).unsqueeze(1)
        slot = torch.arange(case.topk, device=device, dtype=torch.int64).unsqueeze(0)
        ids = (token * case.topk + slot + rank * 17) % case.experts
    elif routing in ("random", "skewed"):
        ids = torch.rand(tokens, case.experts, device=device, generator=rng).topk(
            case.topk, dim=1).indices.to(torch.int64)
        if routing == "skewed":
            local_experts = case.experts // world
            hot = min(case.experts, max(case.topk, min(local_experts, 2 * case.topk)))
            slot = torch.arange(case.topk, device=device, dtype=torch.int64).unsqueeze(0)
            token = torch.arange(tokens, device=device, dtype=torch.int64).unsqueeze(1)
            ids = (slot + token) % hot
    else:
        raise ValueError(f"unknown routing: {routing}")
    if mask and routing != "random":
        # Masked routes: all-invalid tokens, partially masked tokens and tails.
        all_invalid = torch.arange(tokens, device=device) % 7 == 0
        ids[all_invalid] = -1
        partial = torch.arange(tokens, device=device) % 5 == 0
        ids[partial, 0] = -1
        if case.topk > 1:
            ids[torch.arange(tokens, device=device) % 11 == 0, -1] = -1
    weights = torch.rand(tokens, case.topk, device=device, dtype=torch.float32, generator=rng) + 0.25
    weights = (weights / weights.sum(dim=1, keepdim=True) * 1.5).contiguous()
    return ids.contiguous(), weights


def _pre_dispatch(buf, x, ids, weights, tokens):
    deep_gemm.mega_moe_pre_dispatch(
        x, ids, weights, buf.x, buf.x_sf, buf.topk_idx, buf.topk_weights, tokens)


def _run_original(case: StagedCase, buf, l1, l2, x, ids, weights, *, y=None,
                  stats=None):
    tokens = x.shape[0]
    _pre_dispatch(buf, x, ids, weights, tokens)
    if y is None:
        y = torch.empty(tokens, case.hidden, device=x.device, dtype=torch.bfloat16)
    if stats is None:
        stats = torch.zeros(case.experts // dist.get_world_size(), device=x.device,
                            dtype=torch.int32)
    deep_gemm.fp4_fp4_mega_moe(
        y, l1, l2, buf, stats, recipe=(1, 1, 32), activation="swiglu",
        activation_clamp=case.clamp, fast_math=True)
    return y, stats


def _run_staged(case: StagedCase, buf, l1, l2, x, ids, weights, *, y=None,
                stats=None, shared_out=None):
    tokens = x.shape[0]
    _pre_dispatch(buf, x, ids, weights, tokens)
    if y is None:
        y = torch.empty(tokens, case.hidden, device=x.device, dtype=torch.bfloat16)
    if stats is None:
        stats = torch.zeros(case.experts // dist.get_world_size(), device=x.device,
                            dtype=torch.int32)
    deep_gemm.fp4_fp4_mega_moe_staged(
        y, l1, l2, buf, stats, recipe=(1, 1, 32), activation="swiglu",
        activation_clamp=case.clamp, fast_math=True, shared_out=shared_out)
    return y, stats


def _make_inputs(case: StagedCase, tokens: int, rank: int, seed: int, device, *,
                 routing: str = "balanced",
                 mask_routes: bool = True):
    if tokens:
        x = (torch.randn(tokens, case.hidden, device=device, dtype=torch.bfloat16,
                         generator=torch.Generator(device=device).manual_seed(
                             seed + rank * 31 + tokens)) * 0.5).contiguous()
        shared = (torch.randn(tokens, case.hidden, device=device, dtype=torch.bfloat16,
                              generator=torch.Generator(device=device).manual_seed(
                                  seed + 777 + rank * 13 + tokens)) * 0.125).contiguous()
    else:
        x = torch.empty(0, case.hidden, device=device, dtype=torch.bfloat16)
        shared = torch.empty(0, case.hidden, device=device, dtype=torch.bfloat16)
    ids, weights = _make_routes(case, tokens, rank, seed, device, routing=routing,
                                mask=mask_routes)
    return x, shared, ids, weights


def _check_parity(label: str, rank: int, y_routed_orig, y_routed_cand,
                  y_final_orig, y_fused_cand, shared, shared_before,
                  stats_orig, stats_cand, stats_fused, tokens: int):
    routed_equal = torch.equal(y_routed_cand, y_routed_orig)
    fused_equal = torch.equal(y_fused_cand, y_final_orig)
    stats_equal = torch.equal(stats_cand, stats_orig) and torch.equal(stats_fused, stats_orig)
    shared_unchanged = torch.equal(shared, shared_before)
    if not (routed_equal and fused_equal and stats_equal and shared_unchanged):
        diff = (y_fused_cand.float() - y_final_orig.float()).abs().max().item() if tokens else 0.0
        raise AssertionError(
            f"rank={rank} case={label} tokens={tokens} routed_equal={routed_equal} "
            f"fused_equal={fused_equal} stats_equal={stats_equal} "
            f"shared_unchanged={shared_unchanged} max_abs={diff}")
    return {
        "rank": rank,
        "case": label,
        "tokens": tokens,
        "routed_bit_equal": routed_equal,
        "fused_bit_equal": fused_equal,
        "stats_equal": stats_equal,
        "shared_unchanged": shared_unchanged,
        "output_sum": float(y_fused_cand.float().sum().item()) if tokens else 0.0,
    }


def _parity_run(case: StagedCase, buf_orig, buf_staged, l1, l2, x, shared, ids, weights,
                rank: int, label: str):
    tokens = x.shape[0]
    shared_before = shared.clone()
    y_routed_orig, stats_orig = _run_original(case, buf_orig, l1, l2, x, ids, weights)
    y_final_orig = y_routed_orig.clone()
    y_final_orig.add_(shared)

    y_routed_cand, stats_cand = _run_staged(case, buf_staged, l1, l2, x, ids, weights)
    y_fused_cand, stats_fused = _run_staged(
        case, buf_staged, l1, l2, x, ids, weights, shared_out=shared)
    return _check_parity(label, rank, y_routed_orig, y_routed_cand, y_final_orig,
                         y_fused_cand, shared, shared_before, stats_orig, stats_cand,
                         stats_fused, tokens)


def _create_buffers(case: StagedCase, group, *, staged: bool):
    kwargs = dict(num_experts=case.experts, num_max_tokens_per_rank=case.capacity,
                  num_topk=case.topk, hidden=case.hidden,
                  intermediate_hidden=case.intermediate, num_shared_experts=0,
                  mma_type="fp4xfp4", activation="swiglu")
    return deep_gemm.SymmBuffer(group, enable_staged=staged, **kwargs)


def _unaligned_view(rows: int, cols: int, offset: int, device):
    flat = torch.empty(rows * cols + offset + 8, device=device, dtype=torch.bfloat16)
    view = flat[offset:offset + rows * cols].view(rows, cols)
    assert view.is_contiguous()
    assert view.data_ptr() % 16 != 0, "expected a non-16B-aligned BF16 view"
    return flat, view


def _run_alignment_case(case: StagedCase, buf_orig, buf_staged, l1, l2, rank, device, seed):
    tokens = 129
    x, shared, ids, weights = _make_inputs(case, tokens, rank, seed, device)
    y_orig, _ = _run_original(case, buf_orig, l1, l2, x, ids, weights)
    expected_fused = y_orig.clone()
    expected_fused.add_(shared)

    results = []
    for label, y_offset, shared_offset, fused in (
        ("y_unaligned", 1, None, False),
        ("y_unaligned_fused", 1, None, True),
        ("shared_unaligned_fused", None, 3, True),
        ("both_unaligned_fused", 1, 3, True),
    ):
        if y_offset is None:
            y = torch.empty(tokens, case.hidden, device=device, dtype=torch.bfloat16)
            y_flat = None
        else:
            y_flat, y = _unaligned_view(tokens, case.hidden, y_offset, device)
        if shared_offset is None:
            if fused:
                shared_arg = shared
                shared_before = shared.clone()
            else:
                shared_arg = None
                shared_before = None
        else:
            _, shared_arg = _unaligned_view(tokens, case.hidden, shared_offset, device)
            shared_arg.copy_(shared)
            shared_before = shared_arg.clone()
        _run_staged(case, buf_staged, l1, l2, x, ids, weights, y=y,
                    shared_out=shared_arg)
        if not fused:
            ok = torch.equal(y, y_orig)
            expected = "routed"
        else:
            ok = torch.equal(y, expected_fused)
            expected = "fused"
            ok = ok and torch.equal(shared_arg, shared_before)
        if not ok:
            raise AssertionError(f"rank={rank} alignment case={label} expected={expected} mismatch")
        results.append({"rank": rank, "case": f"{case.name}_{label}", "tokens": tokens,
                        "routed_bit_equal": not fused, "fused_bit_equal": fused,
                        "stats_equal": True, "shared_unchanged": True})
    return results


def _run_alternating_case(case: StagedCase, buf, l1, l2, rank, device, seed):
    tokens = min(case.capacity, 512)
    results = []
    for step in range(3):
        x, shared, ids, weights = _make_inputs(
            case, tokens, rank, seed + step * 97, device,
            routing="random" if step == 1 else "balanced")
        shared_before = shared.clone()
        y_orig, stats_orig = _run_original(case, buf, l1, l2, x, ids, weights)
        expected_fused = y_orig.clone()
        expected_fused.add_(shared)
        y_staged, stats_staged = _run_staged(case, buf, l1, l2, x, ids, weights)
        y_fused, stats_fused = _run_staged(
            case, buf, l1, l2, x, ids, weights, shared_out=shared)
        if not (torch.equal(y_staged, y_orig) and torch.equal(y_fused, expected_fused)
                and torch.equal(stats_staged, stats_orig)
                and torch.equal(stats_fused, stats_orig)
                and torch.equal(shared, shared_before)):
            raise AssertionError(f"rank={rank} alternating step={step} mismatch")
        results.append({"rank": rank, "case": f"{case.name}_alternating_{step}",
                        "tokens": tokens, "routed_bit_equal": True,
                        "fused_bit_equal": True, "stats_equal": True,
                        "shared_unchanged": True})
    return results


def _run_contract_case(case: StagedCase, buf_orig, buf_staged, l1, l2, rank, device, seed):
    tokens = 1
    x, shared, ids, weights = _make_inputs(case, tokens, rank, seed, device)
    y = torch.empty(tokens, case.hidden, device=device, dtype=torch.bfloat16)
    stats = torch.zeros(case.experts // dist.get_world_size(), device=device, dtype=torch.int32)

    def expect_value_error(fn, match: str):
        try:
            fn()
        except ValueError as exc:
            if match not in str(exc):
                raise AssertionError(
                    f"rank={rank} expected ValueError containing {match!r}, got {exc!r}")
            return
        raise AssertionError(f"rank={rank} expected ValueError containing {match!r}")

    _pre_dispatch(buf_staged, x, ids, weights, tokens)
    expect_value_error(
        lambda: deep_gemm.fp4_fp4_mega_moe_staged(
            y, l1, l2, buf_staged, stats, recipe=(1, 1, 32), activation="swiglu",
            activation_clamp=case.clamp, shared_out=y),
        "must not alias")
    # Partial storage overlap with the same shape.
    flat = torch.empty(2 * tokens * case.hidden + 4, device=device, dtype=torch.bfloat16)
    y_overlap = flat[:tokens * case.hidden].view(tokens, case.hidden)
    shared_overlap = flat[1:tokens * case.hidden + 1].view(tokens, case.hidden)
    assert y_overlap.is_contiguous() and shared_overlap.is_contiguous()
    expect_value_error(
        lambda: deep_gemm.fp4_fp4_mega_moe_staged(
            y_overlap, l1, l2, buf_staged, stats, recipe=(1, 1, 32), activation="swiglu",
            activation_clamp=case.clamp, shared_out=shared_overlap),
        "must not overlap")

    # Invalid shared_out dtype/shape/contiguity.
    expect_value_error(
        lambda: deep_gemm.fp4_fp4_mega_moe_staged(
            y, l1, l2, buf_staged, stats, recipe=(1, 1, 32), activation="swiglu",
            activation_clamp=case.clamp, shared_out=shared.float()),
        "shared_out")
    expect_value_error(
        lambda: deep_gemm.fp4_fp4_mega_moe_staged(
            y, l1, l2, buf_staged, stats, recipe=(1, 1, 32), activation="swiglu",
            activation_clamp=case.clamp, shared_out=torch.empty(
                tokens, case.hidden * 2, device=device, dtype=torch.bfloat16)[:, ::2]),
        "shared_out")
    # Unsupported activation / clamp / recipe / replica contract.
    expect_value_error(
        lambda: deep_gemm.fp4_fp4_mega_moe_staged(
            y, l1, l2, buf_staged, stats, recipe=(1, 1, 32), activation="situ",
            activation_clamp=case.clamp),
        "swiglu")
    expect_value_error(
        lambda: deep_gemm.fp4_fp4_mega_moe_staged(
            y, l1, l2, buf_staged, stats, recipe=(1, 1, 32), activation="swiglu",
            activation_clamp=-1.0),
        "activation_clamp")
    expect_value_error(
        lambda: deep_gemm.fp4_fp4_mega_moe_staged(
            y, l1, l2, buf_staged, stats, recipe=(1, 1, 16), activation="swiglu",
            activation_clamp=case.clamp),
        "recipe")
    expect_value_error(
        lambda: deep_gemm.fp4_fp4_mega_moe_staged(
            y, l1, l2, buf_orig, stats, recipe=(1, 1, 32), activation="swiglu",
            activation_clamp=case.clamp),
        "enable_staged")

    ok, reason = deep_gemm.supports_fp4_fp4_mega_moe_staged(
        buf_staged, "swiglu", activation_clamp=case.clamp, shared_out=True)
    assert ok and reason == "", (ok, reason)
    ok, reason = deep_gemm.supports_fp4_fp4_mega_moe_staged(buf_staged, "situ")
    assert not ok and "swiglu" in reason
    ok, reason = deep_gemm.supports_fp4_fp4_mega_moe_staged(buf_staged, "swiglu",
                                                           activation_clamp=-1.0)
    assert not ok and "activation_clamp" in reason
    ok, reason = deep_gemm.supports_fp4_fp4_mega_moe_staged(
        buf_staged, "swiglu", l1_weights_replicas=l1, l2_weights_replicas=l2)
    assert not ok and "replica" in reason
    ok, reason = deep_gemm.supports_fp4_fp4_mega_moe_staged(buf_orig, "swiglu")
    assert not ok and "enable_staged" in reason

    # Alias geometry: exact geometry inherits staged layout; incompatible
    # geometry is rejected for enable_staged and disabled otherwise.
    alias_same = deep_gemm.SymmBuffer(
        dist.group.WORLD, case.experts, case.capacity, case.topk, case.hidden,
        case.intermediate, mma_type="fp4xfp4", activation="swiglu",
        base=buf_staged, enable_staged=True)
    assert alias_same.staged_enabled
    assert alias_same.staged_geometry == buf_staged.staged_geometry
    assert alias_same.staged_scratch is buf_staged.staged_scratch
    assert alias_same.staged_peer_bases is buf_staged.staged_peer_bases
    x, shared, ids, weights = _make_inputs(case, tokens, rank, seed + 5, device)
    y_alias, _ = _run_staged(case, alias_same, l1, l2, x, ids, weights,
                             shared_out=shared)
    y_ref_orig, _ = _run_original(case, buf_orig, l1, l2, x, ids, weights)
    y_ref = y_ref_orig.clone()
    y_ref.add_(shared)
    assert torch.equal(y_alias, y_ref), "exact-geometry alias staged output mismatch"
    alias_same.destroy()

    smaller_capacity = max(16, (case.capacity // 2 // 16) * 16)
    expect_value_error(
        lambda: deep_gemm.SymmBuffer(
            dist.group.WORLD, case.experts, smaller_capacity, case.topk, case.hidden,
            case.intermediate, mma_type="fp4xfp4", activation="swiglu",
            base=buf_staged, enable_staged=True),
        "same geometry")
    alias_incompatible = deep_gemm.SymmBuffer(
        dist.group.WORLD, case.experts, smaller_capacity, case.topk, case.hidden,
        case.intermediate, mma_type="fp4xfp4", activation="swiglu",
        base=buf_staged)
    assert not alias_incompatible.staged_enabled
    ok, reason = deep_gemm.supports_fp4_fp4_mega_moe_staged(alias_incompatible, "swiglu")
    assert not ok and "enable_staged" in reason
    alias_incompatible.destroy()

    # enable_staged requires swiglu and a supported geometry.
    expect_value_error(
        lambda: deep_gemm.SymmBuffer(
            dist.group.WORLD, case.experts, case.capacity, case.topk, case.hidden,
            case.intermediate, mma_type="fp4xfp4", activation="situ",
            enable_staged=True),
        "cannot enable staged")
    return {"rank": rank, "case": f"{case.name}_contract", "tokens": tokens,
            "routed_bit_equal": True, "fused_bit_equal": True,
            "stats_equal": True, "shared_unchanged": True}


def _run_graph_case(case: StagedCase, buf_orig, buf_staged, l1, l2, rank, device, seed):
    tokens = min(case.capacity, 129)
    x_static, shared_static, ids_static, weights_static = _make_inputs(
        case, tokens, rank, seed, device)
    y_static = torch.empty(tokens, case.hidden, device=device, dtype=torch.bfloat16)
    stats_staged = torch.zeros(case.experts // dist.get_world_size(), device=device,
                               dtype=torch.int32)
    stats_orig = torch.zeros_like(stats_staged)
    # Warm up all three kernels (L1, L2 and fused reducer) before capture.
    warm_stats = torch.zeros_like(stats_staged)
    _run_staged(case, buf_staged, l1, l2, x_static, ids_static, weights_static,
                y=y_static, stats=warm_stats, shared_out=shared_static)
    _run_staged(case, buf_staged, l1, l2, x_static, ids_static, weights_static,
                y=y_static, stats=warm_stats)
    torch.cuda.synchronize()
    stats_staged.zero_()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _pre_dispatch(buf_staged, x_static, ids_static, weights_static, tokens)
        deep_gemm.fp4_fp4_mega_moe_staged(
            y_static, l1, l2, buf_staged, stats_staged, recipe=(1, 1, 32),
            activation="swiglu", activation_clamp=case.clamp, fast_math=True,
            shared_out=shared_static)

    results = []
    for step in range(3):
        x_new, shared_new, ids_new, weights_new = _make_inputs(
            case, tokens, rank, seed + 211 * (step + 1), device,
            routing="random" if step % 2 else "balanced")
        x_static.copy_(x_new)
        ids_static.copy_(ids_new)
        weights_static.copy_(weights_new)
        shared_static.copy_(shared_new)
        shared_before = shared_static.clone()
        y_static.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()

        y_orig, _ = _run_original(case, buf_orig, l1, l2, x_new, ids_new, weights_new,
                                  stats=stats_orig)
        y_orig.add_(shared_new)
        if not (torch.equal(y_static, y_orig)
                and torch.equal(shared_static, shared_before)
                and torch.equal(stats_staged, stats_orig)):
            diff = (y_static - y_orig).float().abs().max().item()
            raise AssertionError(
                f"rank={rank} graph replay step={step} mismatch max_abs={diff} "
                f"shared_unchanged={torch.equal(shared_static, shared_before)} "
                f"stats_equal={torch.equal(stats_staged, stats_orig)}")
        results.append({"rank": rank, "case": f"{case.name}_graph_replay_{step}",
                        "tokens": tokens, "routed_bit_equal": True,
                        "fused_bit_equal": True, "stats_equal": True,
                        "shared_unchanged": True})
    return results


def _run_case_suite(case: StagedCase, rank: int, seed: int, device, suite: str,
                    results: list):
    group = dist.group.WORLD
    buf_orig = _create_buffers(case, group, staged=False)
    buf_staged = _create_buffers(case, group, staged=True)
    try:
        assert buf_staged.staged_enabled
        ok, reason = deep_gemm.supports_fp4_fp4_mega_moe_staged(buf_staged, "swiglu",
                                                               collective=True)
        assert ok and reason == "", (ok, reason)
        l1, l2 = _make_case_weights(case, rank, seed, device)
        world = dist.get_world_size()

        if suite in ("all", "core", "shapes"):
            for tokens in case.tokens:
                x, shared, ids, weights = _make_inputs(case, tokens, rank, seed, device)
                results.append(_parity_run(case, buf_orig, buf_staged, l1, l2, x, shared,
                                           ids, weights, rank, f"{case.name}_balanced_{tokens}"))
            x, shared, ids, weights = _make_inputs(case, min(case.capacity, 1024), rank,
                                                   seed, device, routing="random")
            results.append(_parity_run(case, buf_orig, buf_staged, l1, l2, x, shared, ids,
                                       weights, rank, f"{case.name}_random"))

        if suite in ("all", "core", "edges"):
            uneven = [case.capacity, 0, min(129, case.capacity), 0,
                      min(7, case.capacity), min(257, case.capacity),
                      min(case.capacity // 2, case.capacity), 1]
            counts = [uneven[r % len(uneven)] for r in range(world)]
            tokens = counts[rank]
            x, shared, ids, weights = _make_inputs(case, tokens, rank, seed + 17, device)
            results.append(_parity_run(case, buf_orig, buf_staged, l1, l2, x, shared, ids,
                                       weights, rank, f"{case.name}_uneven_empty"))
            x, shared, ids, weights = _make_inputs(case, 0, rank, seed + 23, device)
            results.append(_parity_run(case, buf_orig, buf_staged, l1, l2, x, shared, ids,
                                       weights, rank, f"{case.name}_all_zero"))
            skew_tokens = min(case.capacity, 1024)
            x, shared, ids, weights = _make_inputs(
                case, skew_tokens, rank, seed + 29, device, routing="skewed")
            results.append(_parity_run(case, buf_orig, buf_staged, l1, l2, x, shared, ids,
                                       weights, rank, f"{case.name}_skewed_masked"))
            # Tail-sized non-block token counts (1, 7, 33, 129, 257).
            for tail_tokens in (1, 7, 33, 129, 257):
                if tail_tokens > case.capacity:
                    continue
                x, shared, ids, weights = _make_inputs(
                    case, tail_tokens, rank, seed + 31 + tail_tokens, device,
                    routing="random" if tail_tokens == 33 else "balanced")
                results.append(_parity_run(
                    case, buf_orig, buf_staged, l1, l2, x, shared, ids, weights, rank,
                    f"{case.name}_tail_{tail_tokens}"))

        if suite in ("all", "edges", "alignment"):
            results.extend(_run_alignment_case(case, buf_orig, buf_staged, l1, l2, rank,
                                               device, seed + 41))

        if suite in ("all", "edges", "contract"):
            results.append(_run_contract_case(case, buf_orig, buf_staged, l1, l2, rank,
                                              device, seed + 47))

        if suite in ("all", "core", "alternating"):
            results.extend(_run_alternating_case(case, buf_staged, l1, l2, rank, device,
                                                 seed + 53))

        if suite in ("all", "core", "graph"):
            results.extend(_run_graph_case(case, buf_orig, buf_staged, l1, l2, rank,
                                           device, seed + 59))
    finally:
        buf_staged.destroy()
        buf_orig.destroy()
        del buf_staged, buf_orig
        torch.cuda.empty_cache()


def run_suite(suite: str, seed: int, cases: tuple[StagedCase, ...] = CASES):
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world in (1, 2, 4, 8), f"staged EP8 suite requires EP in {{1,2,4,8}}, got {world}"
    device = torch.device("cuda", rank)
    torch.cuda.set_device(rank)
    results = []
    for case in cases:
        assert case.experts % world == 0
        _run_case_suite(case, rank, seed, device, suite, results)
        dist.barrier()
    for result in results:
        print(json.dumps(result), flush=True)
    dist.barrier()
    return results


def init_dist(port: int):
    if dist.is_initialized():
        return
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(port))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="all",
                        choices=("all", "core", "shapes", "edges", "alignment",
                                 "contract", "alternating", "graph"))
    parser.add_argument("--case", default="")
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--port", type=int, default=29571)
    args = parser.parse_args()
    init_dist(args.port)
    cases = tuple(c for c in CASES if not args.case or args.case in c.name)
    assert cases, f"no test case matches {args.case!r}"
    try:
        run_suite(args.suite, args.seed, cases)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.fixture(scope="module")
def staged_group():
    if not torch.cuda.is_available():
        pytest.skip("requires a PPU runtime")
    if not dist.is_initialized():
        if "RANK" not in os.environ:
            pytest.skip("run under torchrun --nproc-per-node=8 -m pytest")
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        dist.init_process_group("nccl")
    yield dist.group.WORLD
    if dist.is_initialized():
        dist.destroy_process_group()


def test_mega_moe_staged_ep8(staged_group):
    """Pytest entry point: discoverable under torchrun with the full EP8 suite."""
    assert dist.get_world_size() == 8, "staged MegaMoE test requires EP8"
    device = torch.device("cuda", dist.get_rank())
    torch.cuda.set_device(dist.get_rank())
    results = []
    for case in CASES:
        _run_case_suite(case, dist.get_rank(), 20261218, device, "all", results)
        dist.barrier()
    assert results
    for result in results:
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
