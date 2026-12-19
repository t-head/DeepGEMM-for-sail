r"""EP8 correctness test for the staged FP4 MegaMoE path.

Run from the repository root on an 8-device SM89 (M890) host:

    torchrun --standalone --nproc-per-node=8 tests/test_mega_moe_staged.py \
        --cap 16384 --tokens 512 4096

The staged path is opt-in through DG_MEGAMOE_STAGED=1.  This test compares its routed output, fused
BF16 shared-expert output, and cumulative expert counts bit-for-bit against
the original DeepGEMM MegaMoE path on the same inputs, routes, weights, and
shared output.  Unsupported shapes/capacities are expected to stay on the
original path with a recorded fallback reason.
"""

import argparse
import json
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import deep_gemm

HIDDEN = 5120
INTERMEDIATE = 2304
TOP_K = 6
NUM_EXPERTS = 416
EP_SIZE = 8
LOCAL_EXPERTS = NUM_EXPERTS // EP_SIZE
CLAMP = 10.0


def quantize_mxfp4(src: torch.Tensor):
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


def make_weights(experts: int, n: int, k: int, amplitude: float, rng, device):
    packed, scales = [], []
    for _ in range(experts):
        w = torch.randn(n, k, device=device, dtype=torch.bfloat16, generator=rng) * amplitude
        q, s = quantize_mxfp4(w)
        packed.append(q)
        scales.append(s)
    return torch.stack(packed), torch.stack(scales)


def init_dist(port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")


def set_staged_env(enabled: bool) -> None:
    os.environ["DG_MEGAMOE_STAGED"] = "1" if enabled else "0"


def make_routes(tokens: int, rank: int, seed: int, device):
    if tokens == 0:
        return (torch.empty(0, TOP_K, dtype=torch.int64, device=device),
                torch.empty(0, TOP_K, dtype=torch.float32, device=device))
    rng = torch.Generator(device=device).manual_seed(seed + 1009 * rank + tokens)
    t = torch.arange(tokens, device=device, dtype=torch.int64).unsqueeze(1)
    k = torch.arange(TOP_K, device=device, dtype=torch.int64).unsqueeze(0)
    ids = (t * 7 + k * 13 + rank * 17) % NUM_EXPERTS
    weights = torch.rand(tokens, TOP_K, device=device, dtype=torch.float32, generator=rng) + 0.25
    weights = weights / weights.sum(dim=1, keepdim=True) * 1.5
    return ids, weights.contiguous()


def run_case(rank: int, l1, l2, buf_orig, buf_staged, tokens: int, cap: int, seed: int):
    assert tokens <= cap
    device = torch.device("cuda", rank)
    x_raw = (torch.randn(tokens, HIDDEN, device=device, dtype=torch.bfloat16,
                         generator=torch.Generator(device=device).manual_seed(seed + rank * 31 + tokens)) * 0.5).contiguous()
    shared = (torch.randn(tokens, HIDDEN, device=device, dtype=torch.bfloat16,
                          generator=torch.Generator(device=device).manual_seed(seed + 777 + rank * 13 + tokens)) * 0.125).contiguous()
    shared_before = shared.clone()
    ids, weights = make_routes(tokens, rank, seed, device)

    # Original DeepGEMM path (env off).
    set_staged_env(False)
    deep_gemm.mega_moe_pre_dispatch(x_raw, ids, weights, buf_orig.x, buf_orig.x_sf,
                                    buf_orig.topk_idx, buf_orig.topk_weights, tokens)
    y_routed_orig = torch.empty(tokens, HIDDEN, device=device, dtype=torch.bfloat16)
    stats_orig = torch.zeros(LOCAL_EXPERTS, device=device, dtype=torch.int32)
    deep_gemm.fp4_fp4_mega_moe(
        y_routed_orig, l1, l2, buf_orig, stats_orig,
        recipe=(1, 1, 32), activation="swiglu", activation_clamp=CLAMP, fast_math=True)
    y_final_orig = y_routed_orig.clone()
    y_final_orig.add_(shared)

    # Staged port (env on; same inputs/routes/weights/shared).
    set_staged_env(True)
    if buf_staged.staged_fallback_reason:
        raise AssertionError(f"staged workspace unexpectedly fell back: {buf_staged.staged_fallback_reason}")
    deep_gemm.mega_moe_pre_dispatch(x_raw, ids, weights, buf_staged.x, buf_staged.x_sf,
                                    buf_staged.topk_idx, buf_staged.topk_weights, tokens)
    y_routed_cand = torch.empty(tokens, HIDDEN, device=device, dtype=torch.bfloat16)
    stats_cand = torch.zeros(LOCAL_EXPERTS, device=device, dtype=torch.int32)
    deep_gemm.fp4_fp4_mega_moe(
        y_routed_cand, l1, l2, buf_staged, stats_cand,
        recipe=(1, 1, 32), activation="swiglu", activation_clamp=CLAMP, fast_math=True)
    y_fused_cand = torch.empty(tokens, HIDDEN, device=device, dtype=torch.bfloat16)
    stats_fused = torch.zeros(LOCAL_EXPERTS, device=device, dtype=torch.int32)
    deep_gemm.fp4_fp4_mega_moe(
        y_fused_cand, l1, l2, buf_staged, stats_fused,
        recipe=(1, 1, 32), activation="swiglu", activation_clamp=CLAMP, fast_math=True,
        shared_out=shared)
    set_staged_env(False)

    routed_equal = torch.equal(y_routed_cand, y_routed_orig)
    fused_equal = torch.equal(y_fused_cand, y_final_orig)
    stats_equal = torch.equal(stats_cand, stats_orig) and torch.equal(stats_fused, stats_orig)
    shared_unchanged = torch.equal(shared, shared_before)
    if not (routed_equal and fused_equal and stats_equal and shared_unchanged):
        diff = (y_fused_cand.float() - y_final_orig.float()).abs().max().item() if tokens else 0.0
        raise AssertionError(
            f"rank={rank} tokens={tokens} routed_equal={routed_equal} fused_equal={fused_equal} "
            f"stats_equal={stats_equal} shared_unchanged={shared_unchanged} max_abs={diff}")
    return {
        "rank": rank,
        "tokens": tokens,
        "cap": cap,
        "routed_bit_equal": routed_equal,
        "fused_bit_equal": fused_equal,
        "stats_equal": stats_equal,
        "shared_unchanged": shared_unchanged,
        "output_sum": float(y_fused_cand.float().sum().item()) if tokens else 0.0,
    }


def run_case_per_rank(rank: int, tokens: int, l1, l2, buf_orig, buf_staged, cap: int,
                      seed: int, *, label: str, mixed_shared_none_zero: bool = True):
    """Per-rank uneven/zero-token parity case; staged dispatch must be collective."""
    assert 0 <= tokens <= cap
    device = torch.device("cuda", rank)
    if tokens:
        x_raw = (torch.randn(tokens, HIDDEN, device=device, dtype=torch.bfloat16,
                             generator=torch.Generator(device=device).manual_seed(seed + rank * 31 + tokens)) * 0.5).contiguous()
        shared = (torch.randn(tokens, HIDDEN, device=device, dtype=torch.bfloat16,
                              generator=torch.Generator(device=device).manual_seed(seed + 777 + rank * 13 + tokens)) * 0.125).contiguous()
    else:
        x_raw = torch.empty(0, HIDDEN, device=device, dtype=torch.bfloat16)
        shared = torch.empty(0, HIDDEN, device=device, dtype=torch.bfloat16)
    shared_before = shared.clone()
    ids, weights = make_routes(tokens, rank, seed, device)

    set_staged_env(False)
    deep_gemm.mega_moe_pre_dispatch(x_raw, ids, weights, buf_orig.x, buf_orig.x_sf,
                                    buf_orig.topk_idx, buf_orig.topk_weights, tokens)
    y_routed_orig = torch.empty(tokens, HIDDEN, device=device, dtype=torch.bfloat16)
    stats_orig = torch.zeros(LOCAL_EXPERTS, device=device, dtype=torch.int32)
    deep_gemm.fp4_fp4_mega_moe(
        y_routed_orig, l1, l2, buf_orig, stats_orig,
        recipe=(1, 1, 32), activation="swiglu", activation_clamp=CLAMP, fast_math=True)
    y_final_orig = y_routed_orig.clone()
    y_final_orig.add_(shared)

    set_staged_env(True)
    if buf_staged.staged_fallback_reason:
        raise AssertionError(f"staged workspace unexpectedly fell back: {buf_staged.staged_fallback_reason}")
    deep_gemm.mega_moe_pre_dispatch(x_raw, ids, weights, buf_staged.x, buf_staged.x_sf,
                                    buf_staged.topk_idx, buf_staged.topk_weights, tokens)
    y_routed_cand = torch.empty(tokens, HIDDEN, device=device, dtype=torch.bfloat16)
    stats_cand = torch.zeros(LOCAL_EXPERTS, device=device, dtype=torch.int32)
    deep_gemm.fp4_fp4_mega_moe(
        y_routed_cand, l1, l2, buf_staged, stats_cand,
        recipe=(1, 1, 32), activation="swiglu", activation_clamp=CLAMP, fast_math=True)
    y_fused_cand = torch.empty(tokens, HIDDEN, device=device, dtype=torch.bfloat16)
    stats_fused = torch.zeros(LOCAL_EXPERTS, device=device, dtype=torch.int32)
    if mixed_shared_none_zero and tokens == 0:
        deep_gemm.fp4_fp4_mega_moe(
            y_fused_cand, l1, l2, buf_staged, stats_fused,
            recipe=(1, 1, 32), activation="swiglu", activation_clamp=CLAMP, fast_math=True)
    else:
        deep_gemm.fp4_fp4_mega_moe(
            y_fused_cand, l1, l2, buf_staged, stats_fused,
            recipe=(1, 1, 32), activation="swiglu", activation_clamp=CLAMP, fast_math=True,
            shared_out=shared)
    set_staged_env(False)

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
        "cap": cap,
        "routed_bit_equal": routed_equal,
        "fused_bit_equal": fused_equal,
        "stats_equal": stats_equal,
        "shared_unchanged": shared_unchanged,
        "output_sum": float(y_fused_cand.float().sum().item()) if tokens else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cap", type=int, default=16384)
    parser.add_argument("--tokens", type=int, nargs="+", default=[512, 4096])
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--port", type=int, default=29571)
    args = parser.parse_args()

    init_dist(args.port)
    rank = dist.get_rank()
    assert dist.get_world_size() == EP_SIZE, "staged MegaMoE test requires EP8"
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)

    # Build independent workspaces so each path owns its protocol generation state.
    set_staged_env(False)
    buf_orig = deep_gemm.SymmBuffer(
        dist.group.WORLD, num_experts=NUM_EXPERTS, num_max_tokens_per_rank=args.cap,
        num_topk=TOP_K, hidden=HIDDEN, intermediate_hidden=INTERMEDIATE,
        num_shared_experts=0, mma_type="fp4xfp4", activation="swiglu")
    set_staged_env(True)
    buf_staged = deep_gemm.SymmBuffer(
        dist.group.WORLD, num_experts=NUM_EXPERTS, num_max_tokens_per_rank=args.cap,
        num_topk=TOP_K, hidden=HIDDEN, intermediate_hidden=INTERMEDIATE,
        num_shared_experts=0, mma_type="fp4xfp4", activation="swiglu")
    assert buf_staged.staged_fallback_reason is None, buf_staged.staged_fallback_reason

    wrng = torch.Generator(device=device).manual_seed(args.seed + rank * 101)
    w1_raw = make_weights(LOCAL_EXPERTS, 2 * INTERMEDIATE, HIDDEN, 0.5, wrng, device)
    w2_raw = make_weights(LOCAL_EXPERTS, HIDDEN, INTERMEDIATE, 0.125, wrng, device)
    l1, l2 = deep_gemm.transform_weights_for_mega_moe(w1_raw, w2_raw, activation="swiglu")
    del w1_raw, w2_raw
    torch.cuda.empty_cache()

    results = []
    for tokens in args.tokens:
        results.append(run_case(rank, l1, l2, buf_orig, buf_staged, tokens, args.cap, args.seed))
    uneven_cases = [
        ("uneven_mixed_shared_none_zero", [16384, 0, 128, 4096, 0, 512, 16384, 1]),
        ("all_zero", [0] * EP_SIZE),
    ]
    for label, counts in uneven_cases:
        tokens = counts[rank]
        results.append(run_case_per_rank(
            rank, tokens, l1, l2, buf_orig, buf_staged, args.cap, args.seed,
            label=label, mixed_shared_none_zero=True))
    for result in results:
        print(json.dumps(result), flush=True)
    dist.barrier()
    set_staged_env(False)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
