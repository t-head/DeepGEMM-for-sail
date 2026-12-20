r"""PPU MegaMoE complete-call benchmark and optional W4A4 DeepEP baselines.

Prefill, including a DeepEP normal comparison (eager timing):
    torchrun --standalone --nproc-per-node=8 tests/bench_mega_moe.py \
        --case deepseek_v4_pro --num-tokens 1024 2048 4096 --routing random \
        --reference-tokens 8 --baseline normal

Decode, including a DeepEP low-latency comparison (graph timing):
    torchrun --standalone --nproc-per-node=8 tests/bench_mega_moe.py \
        --case deepseek_v4_pro --num-tokens 32 64 128 --routing random \
        --reference-tokens 8 --baseline low_latency

Shared FP8 against serial shared GEMMs and routed-only MegaMoE:
    torchrun --standalone --nproc-per-node=8 tests/bench_mega_moe.py \
        --case deepseek_v41_flash --num-tokens 512 4096 --routing random \
        --num-shared-experts 1 --reference-tokens 8 --baseline serial --stage-timing

Both pipelines start at BF16 input and include input preparation, quantization,
communication, expert computation, combine and required state recycling. Setup,
weight transforms, JIT and numerical references are outside timing. DeepEP and
Triton are imported only for a requested baseline; missing dependencies skip
that comparison on every rank. Installed but broken backends fail explicitly.
"""

import argparse
from dataclasses import replace
import inspect
import json
import math
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import deep_gemm
from deep_gemm.testing import calc_diff
from test_mega_moe import (
    CASES, FP4_DECODE_CASES, INT8_CASES, MAX_DIFF, _check_mega_moe,
    _make_routes, _make_weights, _mega_moe_entry, _pre_dispatch, _process_group, _reference_mega_moe,
    _relative_l2, _transform_weights,
)


def _import_baseline():
    # The JIT functions below use module globals so Triton can resolve their
    # annotations and dependencies, while remaining optional for MegaMoE-only runs.
    global triton, tl, _quantize_input, _permute, _weighted_gather
    error = None
    buffer_type = None
    try:
        import triton
        import triton.language as tl
        from deep_ep import Buffer
        buffer_type = Buffer
    except ModuleNotFoundError as exc:
        missing = exc.name in ("triton", "triton.language", "deep_ep")
        error = ("missing" if missing else "error", str(exc))
    except Exception as exc:
        error = ("error", f"{type(exc).__name__}: {exc}")

    # A dependency missing on one rank must not leave its peers entering DeepEP.
    statuses = [None] * dist.get_world_size()
    dist.all_gather_object(statuses, error)
    failures = [f"rank {rank}: {item[1]}" for rank, item in enumerate(statuses)
                if item is not None and item[0] == "error"]
    if failures:
        raise RuntimeError("DeepEP baseline import failed: " + "; ".join(failures))
    missing = [f"rank {rank}: {item[1]}" for rank, item in enumerate(statuses)
               if item is not None]
    if missing:
        return None, "; ".join(missing)

    @triton.jit
    def _quantize_input(x, values, scales, H: tl.constexpr, B: tl.constexpr):
        row, tile = tl.program_id(0), tl.program_id(1)
        columns = tile * B + tl.arange(0, B)
        data = tl.load(x + row * H + columns, columns < H, 0).to(tl.float32)
        data = data.reshape(B // 32, 32)
        amax = tl.maximum(tl.max(tl.abs(data), 1), 1e-10)
        bits = ((amax / 6.0).to(tl.int32, bitcast=True) + 0x7fffff) & 0x7f800000
        normalized = data / bits.to(tl.float32, bitcast=True)[:, None]
        magnitude = tl.abs(normalized)
        code = ((magnitude > .25).to(tl.int32) + (magnitude >= .75).to(tl.int32)
                + (magnitude > 1.25).to(tl.int32) + (magnitude >= 1.75).to(tl.int32)
                + (magnitude > 2.5).to(tl.int32) + (magnitude >= 3.5).to(tl.int32)
                + (magnitude > 5.0).to(tl.int32))
        code |= (normalized < 0).to(tl.int32) << 3
        packed = tl.sum(code.reshape(B // 2, 2) << (4 * tl.arange(0, 2)[None, :]), 1)
        q_columns = tile * (B // 2) + tl.arange(0, B // 2)
        s_columns = tile * (B // 32) + tl.arange(0, B // 32)
        tl.store(values + row * (H // 2) + q_columns, packed, q_columns < H // 2)
        tl.store(scales + row * (H // 32) + s_columns, bits >> 23, s_columns < H // 32)
    @triton.jit
    def _permute(values, scales, ids, cursors, grouped, grouped_scales, group_ids, row_map,
                 H: tl.constexpr, K: tl.constexpr, E: tl.constexpr, SLOTS: tl.constexpr,
                 B: tl.constexpr):
        token = tl.program_id(0)
        slot = tl.arange(0, SLOTS)
        expert = tl.load(ids + token * K + slot, slot < K, -1)
        valid = (slot < K) & (expert >= 0) & (expert < E)
        # Widen before row-stride multiplication; grouped FP4 can exceed 2 GiB.
        destination = tl.atomic_add(cursors + expert, 1, mask=valid).to(tl.int64)
        tl.store(row_map + token * K + slot, destination, valid)
        tl.store(group_ids + destination, expert, valid)
        for begin in range(tl.cdiv(H // 2, B)):
            column = begin * B + tl.arange(0, B)
            packed = tl.load(values + token * (H // 2) + column, column < H // 2, 0)
            tl.store(grouped + destination[:, None] * (H // 2) + column[None, :],
                     packed[None, :], valid[:, None] & (column[None, :] < H // 2))
        for begin in range(tl.cdiv(H // 32, B)):
            column = begin * B + tl.arange(0, B)
            scale = tl.load(scales + token * (H // 32) + column, column < H // 32, 0)
            tl.store(grouped_scales + destination[:, None] * (H // 32) + column[None, :],
                     scale[None, :], valid[:, None] & (column[None, :] < H // 32))
    @triton.jit
    def _weighted_gather(expert_output, ids, weights, row_map, output,
                         H: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
        token = tl.program_id(0)
        column = tl.program_id(1) * B + tl.arange(0, B)
        result = tl.full((B,), 0, tl.float32)
        for slot in range(K):
            expert = tl.load(ids + token * K + slot)
            weight = tl.load(weights + token * K + slot)
            active = (expert >= 0) & (weight != 0)
            row = tl.load(row_map + token * K + slot, active, 0)
            value = tl.load(expert_output + row * H + column, active & (column < H), 0).to(tl.float32)
            result += weight * value
        tl.store(output + token * H + column, result, column < H)

    return buffer_type, None


class _DeepEPBaseline:
    def __init__(self, buffer_type, case, group, l1_weights, l2_weights, kind):
        if kind not in ("normal", "low_latency"):
            raise ValueError(f"unsupported DeepEP baseline: {kind}")
        if case.activation not in ("swiglu", "swiglu_step", "situ"):
            raise ValueError(f"unsupported DeepEP activation: {case.activation}")
        self.case, self.kind = case, kind
        self.world, self.local_experts = group.size(), case.experts // group.size()
        self.warming_up = False
        self.fused_activation = case.activation in ("swiglu", "swiglu_step")
        mode = deep_gemm.PreprocessMode.MXFP4
        self.l1_weights = deep_gemm.preprocess_weights_and_scales(
            mode, self.fused_activation, weight=l1_weights[0], weight_scale=l1_weights[1])
        self.l2_weights = deep_gemm.preprocess_weights_and_scales(
            mode, False, weight=l2_weights[0], weight_scale=l2_weights[1])
        if kind == "normal":
            self.dispatch_config = buffer_type.get_intranode_dispatch_config(
                self.world, case.hidden // 2, "quant")
            self.combine_config = buffer_type.get_intranode_combine_config(self.world, case.hidden)
            configs = self.dispatch_config, self.combine_config
            self.buffer = buffer_type(
                group,
                num_nvl_bytes=max(c.get_nvl_buffer_size_hint(case.hidden * 2, self.world) for c in configs),
                num_rdma_bytes=max(c.get_rdma_buffer_size_hint(case.hidden * 2, self.world) for c in configs),
                allow_mnnvl=True, explicitly_destroy=True)
        else:
            self.capacity = max(1, max(case.tokens))
            self.buffer = buffer_type(
                group, num_rdma_bytes=buffer_type.get_low_latency_rdma_size_hint(
                    self.capacity, case.hidden, self.world, case.experts),
                low_latency_mode=True, num_qps_per_rank=self.local_experts,
                allow_mnnvl=True, allow_nvlink_for_low_latency_mode=True, explicitly_destroy=True)
            rows = self.world * self.capacity
            shape = self.local_experts, rows
            self.down = torch.empty(*shape, case.hidden, device="cuda", dtype=torch.bfloat16)
            if self.fused_activation:
                self.activated = torch.empty(*shape, case.intermediate // 2, device="cuda", dtype=torch.uint8)
                self.scales = torch.empty(self.local_experts, case.intermediate // 64, rows,
                                          device="cuda", dtype=torch.uint16).transpose(1, 2)
            else:
                self.raw = torch.empty(*shape, 2 * case.intermediate, device="cuda", dtype=torch.bfloat16)

    def _warmup_barrier(self):
        # Finish first-use local JIT before entering a peer-dependent operation.
        # These barriers run only during setup, outside correctness replay/timing.
        if self.warming_up:
            torch.cuda.synchronize()
            dist.barrier()

    def warmup(self, x, ids, weights):
        self.warming_up = True
        try:
            return self(x, ids, weights)
        finally:
            self.warming_up = False

    def __call__(self, x, ids, weights):
        if self.kind == "normal":
            return self._normal(x, ids, weights)
        return self._low_latency(x, ids, weights)

    def _gemm1(self, lhs, counts, group_ids, raw, activated, scales, expected_m):
        gemm = (deep_gemm.m_grouped_fp4_gemm_nt_masked if self.kind == "low_latency"
                else deep_gemm.m_grouped_fp4_gemm_nt_nopad)
        args = (counts, expected_m) if self.kind == "low_latency" else (group_ids, counts)
        if self.fused_activation:
            gemm(lhs, self.l1_weights, None, activated, *args, out_scale=scales,
                 swiglu_limit=self.case.clamp or None,
                 activation_type="silu_and_mul_step" if self.case.activation == "swiglu_step" else "silu_and_mul")
            return activated, scales
        # Ordinary grouped FP4 GEMM has no fused SiTU epilogue. Include the
        # standalone SiTU + MXFP4 quantization kernel in the complete baseline.
        gemm(lhs, self.l1_weights, None, raw, *args)
        if self.kind == "low_latency":
            return deep_gemm.activation_and_mul_masked(
                deep_gemm.ActivationMode.SITU, deep_gemm.QuantMode.MXFP4,
                raw, counts, expected_m=expected_m, beta=self.case.situ_beta, linear_beta=self.case.situ_linear_beta)
        return deep_gemm.activation_and_mul(
            deep_gemm.ActivationMode.SITU, deep_gemm.QuantMode.MXFP4,
            raw, beta=self.case.situ_beta, linear_beta=self.case.situ_linear_beta)

    def _normal(self, x, ids, weights, *, combine_bias=None):
        c = self.case
        quantized = torch.empty(x.shape[0], c.hidden // 2, device=x.device, dtype=torch.uint8)
        scales = torch.empty(x.shape[0], c.hidden // 32, device=x.device, dtype=torch.uint8)
        if x.shape[0]:
            _quantize_input[(x.shape[0], triton.cdiv(c.hidden, 512))](x, quantized, scales, c.hidden, 512)
        per_rank, per_rdma, per_expert, in_rank, _ = self.buffer.get_dispatch_layout(ids, c.experts)
        self._warmup_barrier()
        (recv, recv_scales), recv_ids, recv_weights, counts, handle, _ = self.buffer.dispatch(
            (quantized, scales), topk_idx=ids, topk_weights=weights,
            num_tokens_per_rank=per_rank, num_tokens_per_rdma_rank=per_rdma,
            num_tokens_per_expert=per_expert, is_token_in_rank=in_rank,
            expert_alignment=1, config=self.dispatch_config)
        rows = sum(counts)
        counts = torch.tensor(counts, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cursors = counts.cumsum(0, dtype=torch.int32) - counts
        grouped = torch.empty(rows, c.hidden // 2, device=x.device, dtype=torch.uint8)
        grouped_scales = torch.empty(rows, c.hidden // 32, device=x.device, dtype=torch.uint8)
        group_ids = torch.empty(rows, device=x.device, dtype=torch.int32)
        row_map = torch.empty_like(recv_ids)
        if recv.shape[0]:
            _permute[(recv.shape[0],)](
                recv, recv_scales, recv_ids, cursors, grouped, grouped_scales, group_ids, row_map,
                c.hidden, c.topk, self.local_experts, triton.next_power_of_2(c.topk), 128)
        down = torch.empty(rows, c.hidden, device=x.device, dtype=torch.bfloat16)
        if rows:
            _, grouped_scales = deep_gemm.preprocess_weights_and_scales(
                deep_gemm.PreprocessMode.MXFP4, False, weight_scale=grouped_scales)
            lhs = grouped, grouped_scales
            raw = None if self.fused_activation else torch.empty(
                rows, 2 * c.intermediate, device=x.device, dtype=torch.bfloat16)
            activated = torch.empty(rows, c.intermediate // 2, device=x.device, dtype=torch.uint8)
            act_scales = torch.empty(rows, c.intermediate // 64, device=x.device, dtype=torch.uint16)
            act = self._gemm1(lhs, counts, group_ids, raw, activated, act_scales, None)
            deep_gemm.m_grouped_fp4_gemm_nt_nopad(act, self.l2_weights, None, down, group_ids, counts)
        gathered = torch.empty(recv.shape[0], c.hidden, device=x.device, dtype=torch.bfloat16)
        if recv.shape[0]:
            _weighted_gather[(recv.shape[0], triton.cdiv(c.hidden, 512))](
                down, recv_ids, recv_weights, row_map, gathered, c.hidden, c.topk, 512)
        self._warmup_barrier()
        combine_options = {} if combine_bias is None else dict(bias=combine_bias)
        return self.buffer.combine(gathered, handle, config=self.combine_config, **combine_options)[0]

    def _low_latency(self, x, ids, weights):
        c = self.case
        self._warmup_barrier()
        lhs, counts, handle, _, _ = self.buffer.low_latency_dispatch(
            x, ids, self.capacity, c.experts, use_mxfp4=True, quant_size=32,
            mxfp4_scale_row_major=False)
        expected_m = max(1, math.ceil(x.shape[0] * c.topk / self.local_experts))
        act = self._gemm1(lhs, counts, None, getattr(self, "raw", None),
                          getattr(self, "activated", None), getattr(self, "scales", None), expected_m)
        deep_gemm.m_grouped_fp4_gemm_nt_masked(act, self.l2_weights, None, self.down, counts, expected_m)
        self._warmup_barrier()
        return self.buffer.low_latency_combine(self.down, ids, weights, handle)[0]

    def destroy(self):
        self.buffer.destroy()


def _benchmark_pipeline(pipeline, *, warmup=10, iterations=100, repeats=5,
                       mode="graph", expected=None):
    """Time the entire pipeline, using identical call counts on every rank.

    Each sample is the slowest rank's mean latency over `iterations` forwards.
    JIT, reference checks and host barriers are outside the timed region. Graph
    mode captures the whole batch, avoiding gaps between Python replay calls.
    """
    if warmup < 0 or iterations < 1 or repeats < 1 or mode not in ("graph", "eager"):
        raise ValueError("invalid benchmark mode or iteration counts")
    for _ in range(warmup):
        pipeline()
    torch.cuda.synchronize()
    dist.barrier()
    graph = None
    if mode == "graph":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(iterations):
                result = pipeline()
        graph.replay()
        torch.cuda.synchronize()
        dist.barrier()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(repeats):
        dist.barrier()
        start.record()
        if graph is not None:
            graph.replay()
        else:
            for _ in range(iterations):
                result = pipeline()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / iterations)
        if expected is not None:
            torch.testing.assert_close(result, expected, rtol=0, atol=0)

    times = torch.tensor(samples, dtype=torch.float64, device="cuda")
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    samples = times.tolist()
    return dict(mode=mode, warmup=warmup, iterations=iterations, repeats=repeats,
                max_rank_us=dict(median=statistics.median(samples),
                                 minimum=min(samples), maximum=max(samples)),
                samples_max_rank_us=samples)


def _profile_shared_stages(pipeline, *, serial=False):
    """Average GPU kernel time by logical stage, retaining each rank's result."""
    warmup, samples = 4, 20
    dist.barrier()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profiler:
        dist.barrier()
        for _ in range(warmup + samples):
            pipeline()
        torch.cuda.synchronize()
    with TemporaryDirectory() as tmp:
        trace = Path(tmp) / "trace.json"
        profiler.export_chrome_trace(str(trace))
        kernels = sorted((event for event in json.loads(trace.read_text())["traceEvents"]
                          if event.get("cat", "").lower() == "kernel"), key=lambda e: e["ts"])

    split = any("mega_moe_dispatch_sync" in event["name"] for event in kernels)
    stage1_kernels = ("mega_moe_pre_dispatch",)
    if split:
        stage1_kernels += ("mega_moe_dispatch_sync",)
    decode = any("fp4_mega_moe_decode" in event["name"] for event in kernels)
    if decode:
        routed = stage1_kernels + ("fp4_mega_moe_decode",)
    else:
        stage1_kernels += ("fp4_fp4_mega_moe_l1",)
        routed = stage1_kernels + ("fp4_fp4_mega_moe_l2",)
        if split:
            routed += ("mega_moe_scatter_sync", "fp4_fp4_mega_moe_reduce")
    if serial:
        expected = ("per_token_quant_fp8", "fp8_dense_gemm", "_and_mul_quant_fp8",
                    "fp8_dense_gemm", *routed, "vectorized_elementwise_kernel")
        stage1 = (0, 1, 2, *range(4, 4 + len(stage1_kernels)))
    else:
        expected, stage1 = routed, range(len(stage1_kernels))
    forwards = []
    for i, kernel in enumerate(kernels):
        if expected[0] not in kernel["name"]:
            continue
        call = kernels[i:i + len(expected)]
        if len(call) == len(expected) and all(name in event["name"] for name, event in zip(expected, call)):
            durations = [event["dur"] for event in call]
            forwards.append(durations)
    if len(forwards) != warmup + samples:
        raise RuntimeError(f"rank {dist.get_rank()}: expected {warmup + samples} forwards in GPU trace, "
                           f"found {len(forwards)} with pattern {expected}")
    means = torch.tensor([statistics.mean(values) for values in zip(*forwards[warmup:])],
                         dtype=torch.float64, device="cuda")
    ranks = [torch.empty_like(means) for _ in range(dist.get_world_size())]
    dist.all_gather(ranks, means)
    all_times = torch.stack(ranks)
    # A single-kernel decode trace has no independent L1/L2 timestamps.
    result = dict(samples=samples, kernels=expected, kernel_us_by_rank=all_times.tolist(),
                  full_us_by_rank=all_times.sum(1).tolist())
    if not decode:
        first = all_times[:, list(stage1)].sum(1)
        result["stage1_stage2_us_by_rank"] = torch.stack((first, all_times.sum(1) - first), 1).tolist()
    return result


def _check_pipeline_output(actual, expected, *, max_diff=MAX_DIFF, label="DeepEP baseline"):
    sample = actual[:expected.shape[0]]
    metrics = torch.tensor([float(calc_diff(sample, expected)) if sample.numel() else 0.0,
                            _relative_l2(sample, expected) if sample.numel() else 0.0],
                           device=actual.device)
    finite = torch.tensor(int(actual.isfinite().all()), device=actual.device)
    dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    assert finite.item(), f"nonfinite {label} output"
    assert metrics[0].item() < max_diff, (f"{label} diff", metrics.tolist())
    return dict(status="passed", max_pipeline_diff=metrics[0].item(),
                max_relative_l2=metrics[1].item())


@torch.inference_mode()
def _benchmark_case(case, group, args, buffer_type, skip_reason):
    rank, world = dist.get_rank(), dist.get_world_size()
    rng = torch.Generator(device="cuda").manual_seed(args.seed + rank)
    # Match the correctness runner's generation order, including workspace capacity.
    source = torch.randn(case.capacity, case.hidden, device="cuda", dtype=torch.bfloat16,
                         generator=rng) * .5
    w1_raw = _make_weights(case.experts // world, 2 * case.intermediate, case.hidden, .5, rng, case.precision)
    w2_raw = _make_weights(case.experts // world, case.hidden, case.intermediate, .125, rng, case.precision)
    w1, w2, replica_options = _transform_weights(w1_raw, w2_raw, case.activation, args.replicas)
    shared_options = {}
    if args.num_shared_experts:
        from test_megamoe_shared_fp8 import quantize, shared_reference

        # Keep routed weights, inputs and routes identical to the routed-only run.
        shared_rng = torch.Generator(device="cuda").manual_seed(args.seed + rank + 20261022)
        width = case.intermediate * args.num_shared_experts
        shared_w1 = quantize(torch.randn(2 * width, case.hidden, device="cuda", generator=shared_rng) * .5)
        shared_w2 = quantize(torch.randn(case.hidden, width, device="cuda", generator=shared_rng) * .125)
        s1, s2 = deep_gemm.transform_weights_for_mega_moe(shared_w1, shared_w2)
        shared_options = dict(shared_l1_weights=s1, shared_l2_weights=s2)

    serial = args.baseline == "serial"
    baseline = routed_workspace = None
    shared_baseline = bool(shared_options and (serial or buffer_type is not None))
    if shared_baseline:
        from sgl_kernel import sgl_per_token_quant_fp8

    workspace = deep_gemm.SymmBuffer(
        group, case.experts, case.capacity, case.topk, case.hidden, case.intermediate,
        activation=case.activation, mma_type=case.mma_type,
        num_shared_experts=args.num_shared_experts)
    try:
        if serial:
            routed_workspace = deep_gemm.SymmBuffer(
                group, case.experts, case.capacity, case.topk, case.hidden, case.intermediate,
                activation=case.activation, mma_type=case.mma_type)
        if buffer_type is not None:
            baseline = _DeepEPBaseline(buffer_type, case, group, w1_raw, w2_raw, args.baseline)
        for requested in case.tokens:
            empty_rank = args.edge_cases and world > 1 and requested == 1 and rank == world - 1
            tokens = 0 if empty_rank else requested
            ids = _make_routes(case, case.capacity, rng)
            weights = torch.rand(case.capacity, case.topk, device="cuda", generator=rng).softmax(-1)
            ids[tokens:], weights[tokens:] = -1, 0
            if args.edge_cases and tokens > 1:
                ids[0, 0] = -1
                weights[1, 0] = 0
            x, routed_ids, routed_weights = source[:tokens], ids[:tokens], weights[:tokens]
            y = torch.empty_like(x)

            def run_routed(output, buffer, shared_options):
                _pre_dispatch(x, routed_ids, routed_weights, buffer,
                              shared_x_sf=buffer.shared_l1_acts_sf if shared_options else None)
                _mega_moe_entry(case)(
                    output, w1, w2, buffer, activation=case.activation,
                    activation_clamp=case.clamp, fast_math=bool(args.fast_math),
                    situ_beta=case.situ_beta, situ_linear_beta=case.situ_linear_beta,
                    activation_alpha=case.activation_alpha, **replica_options, **shared_options)
                return output

            def run_mega():
                return run_routed(y, workspace, shared_options)

            def reference(checked, *, projection_dtype=torch.float32):
                routed = _reference_mega_moe(
                    case, source, ids, weights, w1_raw, w2_raw, tokens, checked,
                    projection_dtype=projection_dtype, round_combined_output=not shared_options)
                if not shared_options:
                    return routed
                return (routed + shared_reference(case, x[:checked], shared_w1, shared_w2).float()).bfloat16()

            if baseline is not None or serial:
                normal_bias = (args.baseline == "normal" and
                               "bias" in inspect.signature(baseline.buffer.combine).parameters)
                shared_activation = {
                    "swiglu": deep_gemm.ActivationMode.SILU,
                    "swiglu_step": deep_gemm.ActivationMode.SILU_STEP,
                    "situ": deep_gemm.ActivationMode.SITU,
                    "swiglu_oai": deep_gemm.ActivationMode.SILU_OAI,
                }[case.activation] if shared_options else None
                shared_activation_options = (
                    dict(beta=case.situ_beta, linear_beta=case.situ_linear_beta)
                    if case.activation == "situ" else dict(swiglu_limit=case.clamp)
                )

                if shared_options and case.activation == "swiglu_oai":
                    shared_activation_options["activation_alpha"] = case.activation_alpha

                def run_baseline():
                    if not shared_options:
                        return baseline(x, routed_ids, routed_weights)
                    shared = torch.empty_like(y)
                    if tokens:
                        fp8_input = torch.empty_like(x, dtype=torch.float8_e4m3fn)
                        input_scale = x.new_empty((tokens, 1), dtype=torch.float32)
                        projected = x.new_empty((tokens, 2 * width))
                        sgl_per_token_quant_fp8(x, fp8_input, input_scale)
                        deep_gemm.fp8_gemm_nt((fp8_input, input_scale), shared_w1, projected)
                        acts = deep_gemm.activation_and_mul(
                            shared_activation, deep_gemm.QuantMode.FP8_CHANNEL, projected,
                            **shared_activation_options)
                        deep_gemm.fp8_gemm_nt(acts, shared_w2, shared)
                    if serial:
                        routed = run_routed(torch.empty_like(y), routed_workspace, {})
                        return torch.add(routed, shared)
                    if normal_bias:
                        return baseline._normal(x, routed_ids, routed_weights, combine_bias=shared)
                    routed = baseline(x, routed_ids, routed_weights)
                    return torch.add(routed, shared)

            report = _check_mega_moe(
                case, x, requested, run_mega, reference,
                workspace=workspace,
                check=not args.no_check, reference_tokens=args.reference_tokens,
                replicas=args.replicas, edge_cases=args.edge_cases, verbose=False,
                routing_weights=routed_weights, routing_ids=routed_ids,
                max_relative_l2=0.015 if case.precision == "int8_channelwise" else None,
                inactive_routes_zero=not shared_options,
                high_precision_reference=None if shared_options or case.precision == "int8_channelwise" else lambda checked: _reference_mega_moe(
                    case, source, ids, weights, w1_raw, w2_raw, tokens, checked,
                    quantization_aware=False))
            mega_expected = run_mega().clone() if not args.no_check else None
            baseline_expected = None
            baseline_report = dict(kind=args.baseline, status="not_requested")
            if skip_reason is not None:
                baseline_report.update(status="skipped", reason=skip_reason)
            if baseline is not None or serial:
                if serial:
                    baseline_expected = run_baseline()
                else:
                    baseline.warming_up = True
                    try:
                        baseline_expected = run_baseline().clone()
                    finally:
                        baseline.warming_up = False
                baseline_report.update(
                    status="completed", activation=case.activation,
                    activation_impl="gemm1_epilogue" if serial or baseline.fused_activation else "separate_situ_and_mul",
                    correctness=dict(status="not_checked"))
                if args.baseline == "low_latency":
                    baseline_report["num_max_tokens_per_rank"] = baseline.capacity
                if not args.no_check:
                    checked = min(requested, args.reference_tokens) if args.reference_tokens else requested
                    projection_dtype = torch.float32 if serial or baseline.fused_activation else torch.bfloat16
                    baseline_report["correctness"] = _check_pipeline_output(
                        baseline_expected, reference(checked, projection_dtype=projection_dtype))

            timing_options = dict(warmup=args.warmup, iterations=args.iterations,
                                  repeats=args.repeats, mode=args.mode)
            timing = _benchmark_pipeline(run_mega, expected=mega_expected, **timing_options)
            timing["scope"] = "bf16_input_to_bf16_output"
            timing["tokens_per_second"] = sum(report["tokens_per_rank"]) * 1e6 / timing["max_rank_us"]["median"]
            report.update(benchmark=timing, seed=args.seed, fast_math=bool(args.fast_math))
            if baseline is not None or serial:
                if shared_options:
                    baseline_report["shared_input_quant"] = "sgl_per_token_quant_fp8"
                    baseline_report["shared_combine"] = "deepep_bias" if normal_bias else "separate_add"
                baseline_timing = _benchmark_pipeline(
                    run_baseline, expected=baseline_expected if not args.no_check else None,
                    **timing_options)
                baseline_timing["scope"] = timing["scope"]
                baseline_report["benchmark"] = baseline_timing
                baseline_report["speedup"] = (baseline_timing["max_rank_us"]["median"]
                                                / timing["max_rank_us"]["median"])
            if args.stage_timing:
                report["routed_only_stage_timing"] = _profile_shared_stages(
                    lambda: run_routed(y, routed_workspace, {}))
                report["stage_timing"] = _profile_shared_stages(run_mega)
                baseline_report["stage_timing"] = _profile_shared_stages(run_baseline, serial=True)
            report["baseline"] = baseline_report
            report["num_shared_experts"] = args.num_shared_experts
            if rank == 0:
                print(json.dumps(report), flush=True)
    finally:
        if baseline is not None:
            baseline.destroy()
        if routed_workspace is not None:
            routed_workspace.destroy()
        workspace.destroy()


@torch.inference_mode()
def _benchmark_precision_case(case, group, args):
    from test_mega_moe_precisions import make_pipeline, reference
    from test_mega_moe import _all_gather

    rank, world = group.rank(), group.size()
    rng = torch.Generator(device="cuda").manual_seed(args.seed + rank)
    pipeline = make_pipeline(case, group, rng, replicas=args.replicas, fast_math=bool(args.fast_math))
    source = torch.randn(case.capacity, case.hidden, device="cuda", dtype=torch.bfloat16, generator=rng) * .1
    try:
        for requested in case.tokens:
            tokens = 0 if args.edge_cases and world > 1 and requested == 1 and rank == world - 1 else requested
            ids = _make_routes(case, case.capacity, rng)
            weights = torch.rand(case.capacity, case.topk, device="cuda", generator=rng).softmax(-1)
            ids[tokens:], weights[tokens:] = -1, 0
            if args.edge_cases and tokens > 1:
                ids[0, 0] = -1
                weights[1, 0] = 0
            y = torch.empty_like(source[:tokens])

            def forward():
                return pipeline.forward(source[:tokens], ids[:tokens], weights[:tokens], y)

            actual = forward()
            correctness = dict(status="not_checked")
            if not args.no_check:
                # Use the same gather shape on all ranks, including empty ranks.
                checked = min(requested, args.reference_tokens) if args.reference_tokens else requested
                if checked:
                    expected = reference(case, _all_gather(source[:checked]), _all_gather(ids[:checked]),
                                         _all_gather(weights[:checked]), pipeline.ref1, pipeline.ref2,
                                         rank, min(tokens, checked))
                else:
                    expected = torch.empty_like(y)
                correctness = _check_pipeline_output(actual, expected, max_diff=0.0015 if case.precision == "w4a8" else 0.001, label="MegaMoE")
            replay_expected = actual.clone() if not args.no_check else None
            timing = _benchmark_pipeline(forward, warmup=args.warmup, iterations=args.iterations,
                                         repeats=args.repeats, mode=args.mode, expected=replay_expected)
            timing["scope"] = "bf16_input_to_bf16_output"
            token_counts = [None] * world
            dist.all_gather_object(token_counts, tokens)
            timing["tokens_per_second"] = sum(token_counts) * 1e6 / timing["max_rank_us"]["median"]
            if rank == 0:
                print(json.dumps(dict(case=case.name, precision=case.precision, world_size=world,
                                      tokens_per_rank=token_counts, capacity=case.capacity, routing=case.routing,
                                      seed=args.seed, fast_math=bool(args.fast_math), correctness=correctness,
                                      benchmark=timing, baseline=dict(kind="none", status="not_requested"))), flush=True)
    finally:
        pipeline.buffer.destroy()


def main(argv=None, *, cases=None):
    precision_parser = argparse.ArgumentParser(add_help=False)
    precision_parser.add_argument("--precision", choices=("w4a4", "int8_channelwise", "fp8_channelwise", "fp8_blockwise", "w4a16", "w4a8"))
    selection, _ = precision_parser.parse_known_args(argv)
    if cases is None:
        if selection.precision and selection.precision not in ("w4a4", "int8_channelwise"):
            from test_mega_moe_precisions import CASES as precision_cases
            cases = precision_cases
        else:
            cases = (*CASES, *INT8_CASES)
            if selection.precision != "int8_channelwise":
                cases += tuple(c for c in FP4_DECODE_CASES if c not in cases)
    if selection.precision in ("w4a4", "int8_channelwise"):
        cases = tuple(replace(c, precision=selection.precision)
                      for c in cases if c.precision in ("w4a4", "int8_channelwise"))
    elif selection.precision:
        cases = tuple(c for c in cases if c.precision == selection.precision)

    if not cases:
        precision_parser.error("no cases are available for the selected precision")
    parser = argparse.ArgumentParser(description=__doc__,
                                    formatter_class=argparse.RawDescriptionHelpFormatter, parents=[precision_parser])
    parser.add_argument("--case", choices=[c.name for c in cases], default=cases[0].name)
    parser.add_argument("--hidden", type=int)
    parser.add_argument("--intermediate-hidden", type=int)
    parser.add_argument("--num-experts", type=int)
    parser.add_argument("--num-topk", type=int)
    parser.add_argument("--ep", type=int, help="expected process-group size")
    parser.add_argument("--num-tokens", "--tokens", dest="tokens", type=int, nargs="+")
    parser.add_argument("--num-max-tokens-per-rank", "--capacity", dest="capacity", type=int)
    parser.add_argument("--routing", choices=("round_robin", "random", "skewed"), default="round_robin")
    parser.add_argument("--fast-math", type=int, choices=(0, 1), default=1)
    parser.add_argument("--reference-tokens", type=int, default=0,
                        help="check first N tokens/rank; 0 checks all")
    parser.add_argument("--no-check", action="store_true", help="skip numerical reference checks")
    parser.add_argument("--num-shared-experts", type=int, default=0,
                        help="add local FP8 shared experts to the same W4A4 workload")
    parser.add_argument("--baseline", choices=("none", "normal", "low_latency", "serial"), default="none")
    parser.add_argument("--stage-timing", action="store_true",
                        help="profile Stage1 and Stage2 kernel totals per rank with --baseline serial")
    parser.add_argument("--mode", choices=("graph", "eager"),
                        help="default: eager for normal and serial baselines, graph otherwise")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261016)
    parser.add_argument("--replicas", action="store_true", help="test duplicated physical expert slots")
    parser.add_argument("--edge-cases", action="store_true",
                        help="also check empty ranks and masked routes before timing")
    args = parser.parse_args(argv)
    case = next(c for c in cases if c.name == args.case)
    case = replace(case, tokens=tuple(args.tokens) if args.tokens is not None else case.tokens,
                   capacity=args.capacity if args.capacity is not None else case.capacity, routing=args.routing,
                   hidden=args.hidden if args.hidden is not None else case.hidden,
                   intermediate=args.intermediate_hidden if args.intermediate_hidden is not None else case.intermediate,
                   experts=args.num_experts if args.num_experts is not None else case.experts,
                   topk=args.num_topk if args.num_topk is not None else case.topk)
    if not 1 <= case.topk <= case.experts:
        parser.error("num-topk must be between 1 and num-experts")
    if case.capacity < 1 or any(n < 0 or n > case.capacity for n in case.tokens):
        parser.error("tokens must be nonnegative and no larger than a positive capacity")
    if args.reference_tokens < 0 or args.warmup < 0 or args.iterations < 1 or args.repeats < 1:
        parser.error("reference-tokens/warmup must be nonnegative; iterations/repeats must be positive")
    if args.num_shared_experts < 0 or (args.num_shared_experts and case.precision != "w4a4"):
        parser.error("--num-shared-experts requires a nonnegative count and W4A4")
    if args.baseline != "none" and case.precision != "w4a4":
        parser.error("the DeepEP baseline adapter supports W4A4 only; use --baseline none for this precision")
    if args.baseline == "serial" and not args.num_shared_experts:
        parser.error("--baseline serial requires --num-shared-experts")
    if args.stage_timing and (args.baseline != "serial" or args.edge_cases or min(case.tokens) == 0):
        parser.error("--stage-timing requires the serial baseline and nonempty inputs without --edge-cases")
    args.mode = args.mode or ("eager" if args.baseline in ("normal", "serial") else "graph")
    if args.stage_timing and args.mode != "eager":
        parser.error("--stage-timing requires eager timing")
    if args.baseline == "normal" and args.mode != "eager":
        parser.error("DeepEP normal requires eager timing because dispatch returns CPU expert counts; "
                     "both paths must use the same timing mode")
    with _process_group() as group:
        arch = (8, 0) if case.precision == "int8_channelwise" else (8, 9)
        if torch.cuda.get_device_capability() != arch:
            raise ValueError(f"{case.precision} MegaMoE requires SM{arch[0]}{arch[1]}")
        world = dist.get_world_size()
        if args.ep is not None and world != args.ep:
            raise ValueError(f"--ep={args.ep} requires {args.ep} launched ranks; got {world}")
        if case.experts % world:
            raise ValueError(f"E={case.experts} must be divisible by EP{world}")
        if args.replicas and case.experts // world < 2:
            raise ValueError("--replicas requires at least two local experts")
        buffer_type, skip_reason = _import_baseline() if args.baseline in ("normal", "low_latency") else (None, None)
        if args.num_shared_experts and args.baseline != "none" and skip_reason is None:
            # Validate on all ranks before any rank enters the benchmark.
            try:
                from sgl_kernel import sgl_per_token_quant_fp8
            except ImportError as exc:
                quant_error = str(exc)
            else:
                quant_error = None
            errors = [None] * world
            dist.all_gather_object(errors, quant_error)
            if any(errors):
                if args.baseline == "serial":
                    raise RuntimeError(f"serial shared baseline requires sgl_kernel on all ranks: {errors}")
                buffer_type, skip_reason = None, next(error for error in errors if error)
        if skip_reason is not None and dist.get_rank() == 0:
            print("DeepEP baseline skipped: " + skip_reason, file=sys.stderr, flush=True)
        if case.precision in ("w4a4", "int8_channelwise"):
            _benchmark_case(case, group, args, buffer_type, skip_reason)
        else:
            _benchmark_precision_case(case, group, args)


if __name__ == "__main__":
    main()
