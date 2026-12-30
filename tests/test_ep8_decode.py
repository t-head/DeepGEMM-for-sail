"""EP8 GLM-5.3 MXFP4 parity and paired graph benchmark.

torchrun --standalone --nproc-per-node=8 tests/test_ep8_decode.py --rounds 5
"""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

import torch
import torch.distributed as dist

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import deep_gemm as dg
from deep_gemm.mega.ep8_decode import EP8Decode
from deep_gemm.testing import calc_diff
from test_mega_moe import (MAX_DIFF, MegaMoECase, _capture_pipeline, _make_weights,
                           _pre_dispatch, _process_group, _reference_mega_moe,
                           mega_moe_group)

CASE = MegaMoECase("glm53", 6144, 2048, 256, 8, 128, worlds=(8,))
ROUTES = ("shared", "half", "random", "skew")
GUARDS = ("different_x", "different_ids", "different_weights", "last_scale", "one_owner", "padding", "empty")


def inputs(n, mode):
    # Stateless seeds keep shared rows identical even after different cases.
    rank = dist.get_rank()
    rng = torch.Generator(device="cuda").manual_seed(5100 + n)

    def draw():
        x = torch.randn(n, 6144, device="cuda", dtype=torch.bfloat16, generator=rng)
        ids = torch.rand(n, 256, device="cuda", generator=rng).topk(8).indices
        weights = torch.randn(n, 8, device="cuda", generator=rng).softmax(-1)
        return x, ids, weights

    x, ids, weights = draw()
    rng.manual_seed(89000 + rank * 256 + n)
    other_x, other_ids, other_weights = draw()
    if mode in ("random", "skew", "half"):
        start = n // 2 if mode == "half" else 0
        x[start:], ids[start:], weights[start:] = other_x[start:], other_ids[start:], other_weights[start:]
        if mode == "skew":
            ids.copy_(torch.rand(n, 12, device="cuda", generator=rng).topk(8).indices)
    elif mode == "different_x":
        x = other_x
    elif mode == "different_ids":
        ids = other_ids
    elif mode == "different_weights":
        weights = other_weights
    elif mode == "last_scale":
        # Identical packed values. Only the last group scale changes on one rank.
        x[:, -32:] = 1.0 if rank != 7 else 2.0
    elif mode == "one_owner":
        # One destination has a different local ID. The other seven can fan out.
        ids[:] = torch.arange(8, device=x.device) * 32
        if rank == 7:
            ids[:, -1] += 1
    elif mode == "padding":
        ids[::2] = -1
        ids[1::2, 2:] = -1
    elif mode == "empty":
        ids.fill_(-1)
    else:
        assert mode == "shared"
    return x, ids, weights


def errors(actual, expected):
    diff = actual.float() - expected.float()
    values = torch.tensor([float(calc_diff(actual, expected)),
                           (diff.norm() / expected.float().norm().clamp_min(1e-12)).item(),
                           diff.abs().max().item(), (diff != 0).float().mean().item()], device="cuda")
    dist.all_reduce(values, op=dist.ReduceOp.MAX)
    return dict(zip(("diff", "rel_l2", "max_abs", "unequal_fraction"), values.tolist()))


def time_graph(graph, iters):
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(10):
        graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    begin.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    end.synchronize()
    us = torch.tensor(begin.elapsed_time(end) * 1000 / iters, device="cuda")
    dist.all_reduce(us, op=dist.ReduceOp.MAX)
    return us.item()


def compare(graphs, rounds, iters):
    samples = {name: [] for name in graphs}
    for i in range(rounds):
        for name in (reversed(graphs) if i % 2 else graphs):
            samples[name].append(time_graph(graphs[name], iters))
    return dict(samples_us=samples, median_us={k: median(v) for k, v in samples.items()})


def report(**fields):
    if dist.get_rank() == 0:
        print("RESULT", json.dumps(fields), flush=True)


def run_rows(n, raw, prepared, workspace, rounds, iters, checked):
    plan = EP8Decode(dist.group.WORLD, n)
    x, ids, weights = inputs(n, "shared")
    ref_out, out = torch.empty_like(x), torch.empty_like(x)

    def baseline():
        _pre_dispatch(x, ids, weights, workspace)
        dg.fp4_fp4_mega_moe(ref_out, *prepared, workspace)
        return ref_out

    def candidate():
        return plan(x, ids, weights, *prepared, out)

    # Invalid input dtypes and layouts must be rejected before any rank sends.
    non_contiguous = torch.empty((n, 16), dtype=torch.int64, device=x.device)[:, ::2]
    for bad_ids in (ids.int(), ids[:, :7], non_contiguous):
        try:
            plan(x, bad_ids, weights, *prepared, out)
        except RuntimeError as exc:
            assert "invalid EP8 decode tensor" in str(exc)
        else:
            raise AssertionError("invalid ID layout was accepted")
    graphs = {name: _capture_pipeline(fn)[0] for name, fn in
              (("upstream", baseline), ("plan15", candidate))}
    for mode in ROUTES + GUARDS:
        for dst, src in zip((x, ids, weights), inputs(n, mode)):
            dst.copy_(src)
        baseline()
        candidate()
        eager = errors(out, ref_out)
        saved = out.clone()
        for _ in range(10):  # Includes a wrap of the dispatch counter ring.
            graphs["upstream"].replay()
            graphs["plan15"].replay()
        replay = errors(out, ref_out)
        stability = errors(out, saved)
        count = plan._buffers[3].sum()
        dist.all_reduce(count)
        rows = int(count.item())
        metrics = dict(n=n, mode=mode, expert_rows=rows, eager=eager, graph=replay,
                       replay_max_abs=stability["max_abs"])
        if checked and mode in ROUTES:
            k = min(n, checked)
            expected = _reference_mega_moe(CASE, x, ids, weights, *raw, n, k)
            metrics["upstream_math"] = errors(ref_out[:k], expected)
            metrics["plan15_math"] = errors(out[:k], expected)
        report(**metrics)
        expected_rows = {
            "shared": n * 8, "different_weights": n * 8, "different_x": n * 64,
            "random": n * 64, "skew": n * 64, "half": (n // 2) * 8 + (n - n // 2) * 64,
            "last_scale": n * 64, "one_owner": n * 15, "empty": 0, "padding": (n // 2) * 2,
        }
        assert rows == expected_rows.get(mode, rows), metrics
        assert stability["max_abs"] == 0, metrics
        assert eager["max_abs"] == replay["max_abs"] == 0, metrics
        if mode == "empty":
            assert torch.count_nonzero(out).item() == 0, metrics
        if "plan15_math" in metrics:
            assert all(metrics[key]["diff"] < MAX_DIFF for key in ("upstream_math", "plan15_math")), metrics
        if rounds and mode in ROUTES:
            report(n=n, mode=mode, iters=iters, **compare(graphs, rounds, iters))
    torch.cuda.synchronize()
    dist.barrier()


def run(rows, rounds=0, iters=100, checked=2):
    rng = torch.Generator(device="cuda").manual_seed(20261229 + dist.get_rank())
    raw = (_make_weights(32, 4096, 6144, .02, rng), _make_weights(32, 6144, 2048, .02, rng))
    prepared = dg.transform_weights_for_mega_moe(*raw)
    workspace = dg.SymmBuffer(dist.group.WORLD, 256, 128, 8, 6144, 2048)
    for n in rows:
        run_rows(n, raw, prepared, workspace, rounds, iters, checked)
    report(status="passed", rows=rows, rounds=rounds, checked=checked)


def test_ep8_decode(mega_moe_group):
    CASE.require_world()
    run([64, 128])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32, 64, 96, 128])
    parser.add_argument("--rounds", type=int, default=0)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--checked", type=int, default=2)
    args = parser.parse_args()
    with _process_group():
        run(args.rows, args.rounds, args.iters, args.checked)
