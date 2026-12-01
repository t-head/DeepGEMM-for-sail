r"""Compare complete MiniMax M3 FP8 channelwise MegaMoE and DeepEP forwards on EP8.

Decode uses low-latency dispatch, masked GEMMs and graph replay. Prefill uses
normal dispatch, NoPad GEMMs and eager timing. Full covers BF16 input through
BF16 output, including per-forward routing, quantization and combine.

    DG_USE_MOE_DYNAMIC_TILE=0 torchrun --standalone --nproc-per-node=8 \
        tests/bench_fp8_channelwise_megamoe.py --output full.json

Requires the DeepEP PPU backend and SGLang FP8 quantization kernels.
See tests/tools/report_fp8_megamoe_stages.py for stage timing.
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.distributed as dist
import triton
import triton.language as tl
import deep_gemm as dg
import bench_mega_moe as bench
from test_mega_moe import _process_group, _all_gather, _make_routes
from test_mega_moe_precisions import CASES, make_pipeline, reference
from sglang.kernels.ops.quantization.per_token_quant_fp8 import per_token_quant_fp8
from sglang.kernels.ops.elementwise.silu_mul_quant import (
    silu_and_mul_post_per_token_quant_fp8,
    silu_and_mul_masked_post_per_token_quant_fp8,
)


DECODE_TOKENS = (32, 64, 128, 256, 512)
PREFILL_TOKENS = (1024, 2048, 4096)


@triton.jit
def permute_fp8(
    values,
    scales,
    ids,
    cursors,
    grouped,
    grouped_scales,
    group_ids,
    row_map,
    H: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    SLOTS: tl.constexpr,
    B: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.arange(0, SLOTS)
    expert = tl.load(ids + token * K + slot, slot < K, -1)
    valid = (slot < K) & (expert >= 0) & (expert < E)
    dest = tl.atomic_add(cursors + expert, 1, mask=valid).to(tl.int64)
    tl.store(row_map + token * K + slot, dest, valid)
    tl.store(group_ids + dest, expert, valid)
    scale = tl.load(scales + token)
    tl.store(grouped_scales + dest, scale, valid)
    for begin in range(tl.cdiv(H, B)):
        col = begin * B + tl.arange(0, B)
        x = tl.load(values + token * H + col, col < H, 0)
        tl.store(grouped + dest[:, None] * H + col[None, :], x[None, :], valid[:, None] & (col[None, :] < H))


class FP8Normal:
    def __init__(self, Buffer, case, group, pipeline):
        self.c = case
        self.e = case.experts // group.size()
        self.w1 = pipeline.raw1
        self.w2 = pipeline.raw2
        self.warming_up = False
        self.dc = Buffer.get_intranode_dispatch_config(group.size(), case.hidden, "quant")
        self.cc = Buffer.get_intranode_combine_config(group.size(), case.hidden)
        self.buffer = Buffer(
            group,
            num_nvl_bytes=max(
                c.get_nvl_buffer_size_hint(case.hidden * 2, group.size()) for c in (self.dc, self.cc)
            ),
            num_rdma_bytes=max(
                c.get_rdma_buffer_size_hint(case.hidden * 2, group.size()) for c in (self.dc, self.cc)
            ),
            allow_mnnvl=True,
            explicitly_destroy=True,
        )

    def sync_warmup(self):
        if self.warming_up:
            torch.cuda.synchronize()
            dist.barrier()

    def __call__(self, x, ids, weights):
        c = self.c
        q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        s = torch.empty((x.shape[0], 1), device=x.device, dtype=torch.float32)
        per_token_quant_fp8(x, q, s)
        per_rank, per_rdma, per_expert, in_rank, _ = self.buffer.get_dispatch_layout(ids, c.experts)
        self.sync_warmup()
        (recv, recv_s), recv_ids, recv_weights, counts, handle, _ = self.buffer.dispatch(
            (q, s),
            topk_idx=ids,
            topk_weights=weights,
            num_tokens_per_rank=per_rank,
            num_tokens_per_rdma_rank=per_rdma,
            num_tokens_per_expert=per_expert,
            is_token_in_rank=in_rank,
            expert_alignment=1,
            config=self.dc,
        )
        rows = sum(counts)
        counts = torch.tensor(counts, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cursors = counts.cumsum(0, dtype=torch.int32) - counts
        grouped = torch.empty((rows, c.hidden), device=x.device, dtype=torch.float8_e4m3fn)
        grouped_s = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
        group_ids = torch.empty(rows, device=x.device, dtype=torch.int32)
        row_map = torch.empty_like(recv_ids)
        permute_fp8[(recv.shape[0],)](
            recv.view(torch.uint8),
            recv_s,
            recv_ids,
            cursors,
            grouped.view(torch.uint8),
            grouped_s,
            group_ids,
            row_map,
            c.hidden,
            c.topk,
            self.e,
            triton.next_power_of_2(c.topk),
            128,
        )
        raw = torch.empty((rows, 2 * c.intermediate), device=x.device, dtype=torch.bfloat16)
        dg.m_grouped_fp8_gemm_nt_nopad((grouped, grouped_s), self.w1, raw, group_ids, counts)
        act_q, act_s = silu_and_mul_post_per_token_quant_fp8(
            raw,
            gemm1_alpha=1.702 if c.activation_alpha is None else c.activation_alpha,
            gemm1_clamp_limit=c.clamp,
        )
        down = torch.empty((rows, c.hidden), device=x.device, dtype=torch.bfloat16)
        dg.m_grouped_fp8_gemm_nt_nopad((act_q, act_s), self.w2, down, group_ids, counts)
        gathered = torch.empty((recv.shape[0], c.hidden), device=x.device, dtype=torch.bfloat16)
        bench._weighted_gather[(recv.shape[0], triton.cdiv(c.hidden, 512))](
            down, recv_ids, recv_weights, row_map, gathered, c.hidden, c.topk, 512
        )
        self.sync_warmup()
        return self.buffer.combine(gathered, handle, config=self.cc)[0]


class FP8LowLatency:
    def __init__(self, Buffer, case, group, pipeline, capacity):
        self.c = case
        self.e = case.experts // group.size()
        self.w1 = pipeline.raw1
        self.w2 = pipeline.raw2
        self.warming_up = False
        self.capacity = capacity
        self.buffer = Buffer(
            group,
            num_rdma_bytes=Buffer.get_low_latency_rdma_size_hint(
                capacity, case.hidden, group.size(), case.experts
            ),
            low_latency_mode=True,
            num_qps_per_rank=self.e,
            allow_mnnvl=True,
            allow_nvlink_for_low_latency_mode=True,
            explicitly_destroy=True,
        )
        self.raw = torch.empty(
            (self.e, group.size() * capacity, 2 * case.intermediate), device="cuda", dtype=torch.bfloat16
        )
        self.down = torch.empty(
            (self.e, group.size() * capacity, case.hidden), device="cuda", dtype=torch.bfloat16
        )

    def sync_warmup(self):
        if self.warming_up:
            torch.cuda.synchronize()
            dist.barrier()

    def __call__(self, x, ids, weights):
        c = self.c
        self.sync_warmup()
        lhs, counts, handle, _, _ = self.buffer.low_latency_dispatch(
            x,
            ids,
            self.capacity,
            c.experts,
            use_fp8=True,
            quant_size=c.hidden,
            round_scale=False,
            use_ue8m0=False,
        )
        expected_m = max(1, math.ceil(x.shape[0] * c.topk / self.e))
        dg.m_grouped_fp8_gemm_nt_masked(lhs, self.w1, self.raw, counts, expected_m)
        act = silu_and_mul_masked_post_per_token_quant_fp8(
            self.raw,
            counts,
            expected_m=expected_m,
            gemm1_alpha=1.702 if c.activation_alpha is None else c.activation_alpha,
            gemm1_clamp_limit=c.clamp,
            scale_ue8m0=False,
        )
        dg.m_grouped_fp8_gemm_nt_masked(act, self.w2, self.down, counts, expected_m)
        self.sync_warmup()
        return self.buffer.low_latency_combine(self.down, ids, weights, handle)[0]


@torch.inference_mode()
def run(group, args):
    rank = group.rank()
    if group.size() != 8:
        raise ValueError("Launch this MiniMax benchmark with 8 ranks")
    Buffer, reason = bench._import_baseline()
    if Buffer is None:
        raise RuntimeError(reason)
    c = next(c for c in CASES if c.name == "minimax_m3")
    rng = torch.Generator(device="cuda").manual_seed(20261016 + rank)
    pipeline = make_pipeline(c, group, rng)
    low_tokens = [t for t in args.tokens if t <= 512]
    high_tokens = [t for t in args.tokens if t >= 1024]
    baselines = {}
    try:
        if low_tokens:
            baselines["low_latency"] = FP8LowLatency(Buffer, c, group, pipeline, max(low_tokens))
        if high_tokens:
            baselines["normal"] = FP8Normal(Buffer, c, group, pipeline)
        source = torch.randn(c.capacity, c.hidden, device="cuda", dtype=torch.bfloat16, generator=rng) * 0.1
        route_state = rng.get_state()
        results = []
        for batch in (DECODE_TOKENS, PREFILL_TOKENS):
            rng.set_state(route_state)
            for tokens in batch:
                ids = _make_routes(c, c.capacity, rng)
                weights = torch.rand(c.capacity, c.topk, device="cuda", generator=rng).softmax(-1)
                ids[tokens:], weights[tokens:] = -1, 0
                if tokens not in args.tokens:
                    continue
                kind = "low_latency" if tokens <= 512 else "normal"
                mode = "graph" if kind == "low_latency" else "eager"
                baseline = baselines[kind]
                x, idx, w = source[:tokens], ids[:tokens], weights[:tokens]
                y = torch.empty_like(x)

                def mega():
                    return pipeline.forward(x, idx, w, y)

                def unfused():
                    return baseline(x, idx, w)

                mega()
                expected = reference(
                    c,
                    _all_gather(x),
                    _all_gather(idx),
                    _all_gather(w),
                    pipeline.ref1,
                    pipeline.ref2,
                    rank,
                    tokens,
                )
                check_mega = bench._check_pipeline_output(y, expected, max_diff=0.001, label="MegaMoE")
                baseline.warming_up = True
                actual = unfused()
                baseline.warming_up = False
                check_base = bench._check_pipeline_output(
                    actual, expected, max_diff=0.001, label=f"DeepEP FP8 {kind}"
                )
                check_ab = bench._check_pipeline_output(actual, y, max_diff=0.001, label="DeepEP vs MegaMoE")
                if rank == 0:
                    print("CORRECTNESS", tokens, check_mega, check_base, check_ab, flush=True)
                timing = {}
                for label, fn in [("megamoe", mega), ("deepep", unfused)]:
                    replay_expected = (
                        (y if label == "megamoe" else actual).clone() if mode == "graph" else None
                    )
                    if args.profile:
                        torch.cuda.profiler.start()
                    timing[label] = bench._benchmark_pipeline(
                        fn,
                        warmup=args.warmup,
                        iterations=args.iterations,
                        repeats=args.repeats,
                        mode=mode,
                        expected=replay_expected,
                    )
                    if args.profile:
                        torch.cuda.profiler.stop()
                result = dict(
                    tokens=tokens,
                    case=c.name,
                    precision=c.precision,
                    routing="random",
                    rank=rank,
                    scope="bf16_to_bf16_complete_call",
                    baseline=kind,
                    activation_impl="SGLang native fused SwiGLU-OAI + FP8 per-row quant",
                    baseline_capacity=baseline.capacity if kind == "low_latency" else None,
                    correctness=dict(megamoe=check_mega, deepep=check_base, ab=check_ab),
                    **timing,
                )
                result["speedup"] = (
                    timing["deepep"]["max_rank_us"]["median"] / timing["megamoe"]["max_rank_us"]["median"]
                )
                results.append(result)
                if rank == 0:
                    print(json.dumps(result), flush=True)
                    args.output.write_text(json.dumps(results, indent=2) + "\n")
    finally:
        for baseline in baselines.values():
            baseline.buffer.destroy()
        pipeline.buffer.destroy()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokens", type=int, nargs="+", default=DECODE_TOKENS + PREFILL_TOKENS)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--output", type=Path, default=Path("fp8_megamoe_full.json"))
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    if len(set(args.tokens)) != len(args.tokens) or not set(args.tokens).issubset(
        DECODE_TOKENS + PREFILL_TOKENS
    ):
        p.error("select distinct MiniMax token points from 32,64,128,256,512,1024,2048,4096")
    if args.warmup < 0 or args.iterations < 1 or args.repeats < 1:
        p.error("warmup must be nonnegative and iterations/repeats must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with _process_group() as group:
        run(group, args)
