r"""EP8 generalized performance A/B benchmark for fp4_fp4_mega_moe_staged.

Measures fp4_fp4_mega_moe_staged against the unchanged fp4_fp4_mega_moe with
interleaved CUDA Graph replay. Each replay includes mega_moe_pre_dispatch and the
selected complete MoE call. Results are emitted as JSON lines (rank 0 aggregate).

Examples:

    torchrun --standalone --nproc-per-node=8 tests/bench_mega_moe_staged.py \
        --shapes dsv41,flash --tokens 512 1024 2048 4096 8192 16384 32768 \
        --routing balanced skewed --repeat 20

    torchrun --standalone --nproc-per-node=8 tests/bench_mega_moe_staged.py \
        --shapes dsv41,pro --shared with --tokens 512 4096 --repeat 10
"""

import argparse
import json
from pathlib import Path
import statistics
import sys

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import deep_gemm
from test_mega_moe_staged import (
    StagedCase, _create_buffers, _make_case_weights, _make_inputs, _pre_dispatch,
)

SHAPES = {
    "dsv41": dict(hidden=5120, intermediate=2304, experts=416, topk=6, clamp=10.0),
    "flash": dict(hidden=4096, intermediate=2048, experts=256, topk=6, clamp=10.0),
    "pro": dict(hidden=7168, intermediate=3072, experts=384, topk=6, clamp=10.0),
}


def _time_two_graphs(graph_a, graph_b, warmup: int, repeats: int):
    for _ in range(warmup):
        graph_a.replay()
        graph_b.replay()
    torch.cuda.synchronize()
    starts_a = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    ends_a = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    starts_b = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    ends_b = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    for i in range(repeats):
        if i % 2 == 0:
            starts_a[i].record()
            graph_a.replay()
            ends_a[i].record()
            starts_b[i].record()
            graph_b.replay()
            ends_b[i].record()
        else:
            starts_b[i].record()
            graph_b.replay()
            ends_b[i].record()
            starts_a[i].record()
            graph_a.replay()
            ends_a[i].record()
    torch.cuda.synchronize()
    times_a = [s.elapsed_time(e) for s, e in zip(starts_a, ends_a)]
    times_b = [s.elapsed_time(e) for s, e in zip(starts_b, ends_b)]
    return times_a, times_b


def _capture_graph(fn):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph


def _bench_config(case: StagedCase, rank: int, world: int, device, l1, l2,
                  buf_orig, buf_staged, tokens: int, routing: str, shared_mode: bool,
                  seed: int, warmup: int, repeats: int, check: bool):
    x, shared, ids, weights = _make_inputs(
        case, tokens, rank, seed, device, routing=routing, mask_routes=False)
    y_orig = torch.empty(tokens, case.hidden, device=device, dtype=torch.bfloat16)
    y_staged = torch.empty(tokens, case.hidden, device=device, dtype=torch.bfloat16)
    shared_arg = shared if shared_mode else None

    def original_call():
        _pre_dispatch(buf_orig, x, ids, weights, tokens)
        deep_gemm.fp4_fp4_mega_moe(
            y_orig, l1, l2, buf_orig, None, recipe=(1, 1, 32), activation="swiglu",
            activation_clamp=case.clamp, fast_math=True)
        if shared_mode:
            y_orig.add_(shared)

    def staged_call():
        _pre_dispatch(buf_staged, x, ids, weights, tokens)
        deep_gemm.fp4_fp4_mega_moe_staged(
            y_staged, l1, l2, buf_staged, None, recipe=(1, 1, 32), activation="swiglu",
            activation_clamp=case.clamp, fast_math=True, shared_out=shared_arg)

    original_call()
    staged_call()
    torch.cuda.synchronize()

    graph_orig = _capture_graph(original_call)
    graph_staged = _capture_graph(staged_call)
    graph_orig.replay()
    graph_staged.replay()
    torch.cuda.synchronize()
    if check:
        expected = y_orig
        if not torch.equal(y_staged, expected):
            diff = (y_staged.float() - expected.float()).abs().max().item()
            raise AssertionError(
                f"rank={rank} shape={case.name} tokens={tokens} routing={routing} "
                f"shared={shared_mode} parity mismatch max_abs={diff}")

    orig_ms, staged_ms = _time_two_graphs(graph_orig, graph_staged, warmup, repeats)
    local = {
        "orig_ms": statistics.median(orig_ms),
        "staged_ms": statistics.median(staged_ms),
    }
    local["speedup"] = local["orig_ms"] / max(local["staged_ms"], 1e-9)
    gathered = [None] * world
    dist.all_gather_object(gathered, local)
    del graph_orig, graph_staged
    torch.cuda.synchronize()
    if rank == 0:
        orig_mean = statistics.fmean(item["orig_ms"] for item in gathered)
        staged_mean = statistics.fmean(item["staged_ms"] for item in gathered)
        speedup_mean = statistics.fmean(item["speedup"] for item in gathered)
        return {
            "shape": case.name,
            "hidden": case.hidden,
            "intermediate": case.intermediate,
            "experts": case.experts,
            "topk": case.topk,
            "capacity": case.capacity,
            "tokens_per_rank": tokens,
            "routing": routing,
            "shared_out": shared_mode,
            "ep": world,
            "orig_ms": orig_mean,
            "staged_ms": staged_mean,
            "speedup": speedup_mean,
            "speedup_ratio_of_means": orig_mean / max(staged_mean, 1e-9),
            "repeat": repeats,
        }
    return None


def init_dist(port: int):
    if dist.is_initialized():
        return
    import os
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(port))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shapes", nargs="+", default=["dsv41", "flash", "pro"],
                        choices=tuple(SHAPES))
    parser.add_argument("--tokens", type=int, nargs="+",
                        default=[512, 1024, 2048, 4096, 8192, 16384, 32768])
    parser.add_argument("--cap", type=int, default=None,
                        help="workspace token capacity; defaults to max(tokens)")
    parser.add_argument("--routing", nargs="+", default=["balanced", "skewed"],
                        choices=("balanced", "skewed", "random"))
    parser.add_argument("--shared", choices=("both", "with", "without"), default="both")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--port", type=int, default=29572)
    parser.add_argument("--check", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    init_dist(args.port)
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    assert world == 8, f"staged benchmark targets EP8, got EP{world}"
    cap = args.cap if args.cap is not None else max(args.tokens)
    cap = ((cap + 15) // 16) * 16
    tokens_list = [tokens for tokens in args.tokens if tokens <= cap]
    assert tokens_list, f"no requested token size fits capacity {cap}"
    shared_modes = (False, True) if args.shared == "both" else (args.shared == "with",)

    results = []
    for shape_name in args.shapes:
        spec = SHAPES[shape_name]
        case = StagedCase(shape_name, spec["hidden"], spec["intermediate"],
                          spec["experts"], spec["topk"], cap, clamp=spec["clamp"])
        assert case.experts % world == 0
        print(json.dumps({"setup": "shape", "shape": shape_name, "cap": cap,
                          "stage": "allocating buffers/weights"}), flush=True) if rank == 0 else None
        buf_orig = _create_buffers(case, dist.group.WORLD, staged=False)
        buf_staged = _create_buffers(case, dist.group.WORLD, staged=True)
        try:
            l1, l2 = _make_case_weights(case, rank, args.seed, device)
            for routing in args.routing:
                for shared_mode in shared_modes:
                    for tokens in tokens_list:
                        result = _bench_config(
                            case, rank, world, device, l1, l2, buf_orig, buf_staged,
                            tokens, routing, shared_mode, args.seed, args.warmup,
                            args.repeat, args.check)
                        if rank == 0:
                            results.append(result)
                            print(json.dumps(result), flush=True)
        finally:
            buf_staged.destroy()
            buf_orig.destroy()
            torch.cuda.empty_cache()
    if rank == 0 and args.output_json:
        Path(args.output_json).write_text(
            "\n".join(json.dumps(item) for item in results) + "\n")
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
