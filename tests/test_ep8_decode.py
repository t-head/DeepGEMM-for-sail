"""EP8 GLM-5.3, DeepSeek-V4-Flash and Qwen3.8 MXFP4 parity and paired graph benchmark.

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
CASES = (CASE, MegaMoECase("v4flash", 4096, 2048, 256, 6, 128, clamp=10., worlds=(8,)),
         MegaMoECase("qwen38", 2560, 640, 512, 10, 128, worlds=(8,)))
ROUTES = ("shared", "half", "random", "skew")
GUARDS = ("different_x", "different_ids", "different_weights", "last_scale", "one_owner", "padding", "empty")


def inputs(n, mode, case=CASE):
    # Stateless seeds keep shared rows identical even after different cases.
    rank = dist.get_rank()
    rng = torch.Generator(device="cuda").manual_seed(5100 + n)

    def draw():
        x = torch.randn(n, case.hidden, device="cuda", dtype=torch.bfloat16, generator=rng)
        ids = torch.rand(n, case.experts, device="cuda", generator=rng).topk(case.topk).indices
        weights = torch.randn(n, case.topk, device="cuda", generator=rng).softmax(-1)
        return x, ids, weights

    x, ids, weights = draw()
    rng.manual_seed(89000 + rank * 256 + n)
    other_x, other_ids, other_weights = draw()
    if mode in ("random", "skew", "half"):
        start = n // 2 if mode == "half" else 0
        x[start:], ids[start:], weights[start:] = other_x[start:], other_ids[start:], other_weights[start:]
        if mode == "skew":
            ids.copy_(torch.rand(n, 12, device="cuda", generator=rng).topk(case.topk).indices)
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
        ids[:] = (torch.arange(case.topk, device=x.device) % 8) * (case.experts // 8)
        if case.topk == 10:
            ids[:, -2:] += 2
        if rank == 7:
            ids[:, 5] += 1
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


def run_rows(n, raw, prepared, workspace, rounds, iters, checked, capacity=None, case=CASE):
    plan = EP8Decode(dist.group.WORLD, capacity or n, topk=case.topk)
    x, ids, weights = inputs(n, "shared", case)
    ref_out, out = torch.empty_like(x), torch.empty_like(x)

    def baseline():
        _pre_dispatch(x, ids, weights, workspace)
        dg.fp4_fp4_mega_moe(ref_out, *prepared, workspace, activation_clamp=case.clamp)
        return ref_out

    raw_ids = ids.int() if case.topk != 8 else ids

    def candidate():
        return plan(x, raw_ids, weights, *prepared, out)

    # Invalid input dtypes and layouts must be rejected before any rank sends.
    non_contiguous = torch.empty((n, 2 * case.topk), dtype=torch.int64, device=x.device)[:, ::2]
    for bad_ids in (ids.short() if case.topk != 8 else ids.int(), ids[:, :-1], non_contiguous):
        try:
            plan(x, bad_ids, weights, *prepared, out)
        except RuntimeError as exc:
            assert "invalid EP8 decode tensor" in str(exc)
        else:
            raise AssertionError("invalid ID layout was accepted")
    misaligned = torch.empty(n * case.hidden + 1, device=x.device, dtype=x.dtype)[1:].view_as(x)
    assert misaligned.is_contiguous() and misaligned.data_ptr() % 16
    try:
        plan(misaligned, ids, weights, *prepared, out)
    except RuntimeError as exc:
        assert "invalid EP8 decode tensor" in str(exc)
    else:
        raise AssertionError("misaligned BF16 storage was accepted")

    graphs = {name: _capture_pipeline(fn)[0] for name, fn in
              (("upstream", baseline), ("plan15", candidate))}
    def select_graph():
        return EP8Decode.select_graph(dist.group.WORLD, x, ids,
                                      standard=graphs["upstream"], replicated=graphs["plan15"])

    # Change graph inputs on every step across the eight-epoch ring. Poison
    # both destinations so stale eager writes cannot hide an incomplete replay.
    for mode in ("shared", "random", "different_weights", "padding", "empty",
                 "half", "one_owner", "last_scale", "different_x", "shared"):
        for dst, src in zip((x, ids, weights), inputs(n, mode, case)):
            dst.copy_(src)
        if case.topk != 8:
            raw_ids.copy_(ids)
        baseline()
        expected = ref_out.clone()
        ref_out.fill_(float("nan"))
        out.fill_(float("nan"))
        graphs["upstream"].replay()
        graphs["plan15"].replay()
        torch.testing.assert_close(ref_out, expected, rtol=0, atol=0)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    for mode in ROUTES + GUARDS:
        for dst, src in zip((x, ids, weights), inputs(n, mode, case)):
            dst.copy_(src)
        if case.topk != 8:
            raw_ids.copy_(ids)
        selected = select_graph()
        reuse = selected is graphs["plan15"]
        if mode in ("shared", "different_weights", "empty"):
            assert reuse, mode
        if mode in ("different_x", "different_ids", "random", "half", "skew", "last_scale", "one_owner"):
            assert not reuse, mode
        baseline()
        candidate()
        eager = errors(out, ref_out)
        if case.topk != 8:
            plan(x, ids, weights * 0.5, *prepared, out, routing_scale=2.0)
            torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
        saved = out.clone()
        destination = out if reuse else ref_out
        destination.fill_(float("nan"))
        selected.replay()
        torch.testing.assert_close(destination, saved, rtol=0, atol=0)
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
            expected = _reference_mega_moe(case, x, ids, weights, *raw, n, k)
            metrics["upstream_math"] = errors(ref_out[:k], expected)
            metrics["plan15_math"] = errors(out[:k], expected)
        report(**metrics)
        k = case.topk
        expected_rows = {
            "shared": n * k, "different_weights": n * k, "different_x": n * k * 8,
            "random": n * k * 8, "skew": n * k * 8, "half": (n // 2) * k + (n - n // 2) * k * 8,
            "last_scale": n * k * 8, "one_owner": n * (k + 7), "empty": 0, "padding": (n // 2) * 2,
        }
        assert rows == expected_rows.get(mode, rows), metrics
        assert stability["max_abs"] == 0, metrics
        assert eager["max_abs"] == replay["max_abs"] == 0, metrics
        if mode == "empty":
            assert torch.count_nonzero(out).item() == 0, metrics
        if "plan15_math" in metrics:
            assert all(metrics[key]["diff"] < MAX_DIFF for key in ("upstream_math", "plan15_math")), metrics
        if rounds and mode in ROUTES:
            report(n=n, mode=mode, iters=iters, selected="plan15" if reuse else "upstream",
                   **compare(graphs, rounds, iters))
    torch.cuda.synchronize()
    dist.barrier()


def run(rows, rounds=0, iters=100, checked=2, capacity=None, case=CASE):
    # A local shape or capacity error must not strand peers in allocation.
    group = dist.group.WORLD
    if group.size() != 8:
        raise ValueError("EP8 decode requires eight ranks")
    if not EP8Decode.supports_device():
        raise RuntimeError("missing EP8 extension or PPU0015 support")
    for bad_capacity in (0, 65):
        try:
            EP8Decode(group, bad_capacity if group.rank() == 7 else 64)
        except ValueError as exc:
            assert "must match" in str(exc)
        else:
            raise AssertionError("inconsistent capacity accepted")
    try:
        EP8Decode(group, 64, topk=6 if group.rank() == 7 else 10)
    except ValueError as exc:
        assert "must match" in str(exc)
    else:
        raise AssertionError("inconsistent layout accepted")
    x, ids, _ = inputs(2, "shared")
    assert EP8Decode.select_graph(group, x[:1] if group.rank() == 7 else x, ids,
                                  standard=False, replicated=True) is False
    rng = torch.Generator(device="cuda").manual_seed(20261229 + dist.get_rank())
    e, h, i = case.experts // 8, case.hidden, case.intermediate
    raw = (_make_weights(e, 2 * i, h, .02, rng), _make_weights(e, h, i, .02, rng))
    prepared = dg.transform_weights_for_mega_moe(*raw)
    workspace = dg.SymmBuffer(dist.group.WORLD, case.experts, 128, case.topk, h, i)
    for n in rows:
        run_rows(n, raw, prepared, workspace, rounds, iters, checked, capacity, case)
    report(status="passed", model=case.name, rows=rows, rounds=rounds, checked=checked)


def replay_case(args, benchmark=False):
    """Replay a shape with seeded data. Payload values are never dumped."""
    n = args["tokens"]
    if (args["data_type"] != torch.bfloat16 or not isinstance(n, int)
            or args["bucket"] not in (32, 64, 96, 128) or not 1 <= n <= args["bucket"]):
        raise ValueError("expected BF16 EP8 tokens 1..128 and matching capture bucket")
    case = next((c for c in CASES if c.topk == args.get("topk", 8)), None)
    if case is None:
        raise ValueError("unknown EP8 layout")
    with _process_group() as group:
        if group.size() != 8:
            raise ValueError("launch EP8Decode replay with eight ranks")
        run([n], rounds=5 if benchmark else 0, capacity=args["bucket"], case=case)


def test_ep8_decode(mega_moe_group):
    for case in CASES:
        case.require_world()
        run([64, 128], case=case)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32, 64, 96, 128])
    parser.add_argument("--rounds", type=int, default=0)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--checked", type=int, default=2)
    parser.add_argument("--model", choices=[c.name for c in CASES], default=CASE.name)
    args = parser.parse_args()
    with _process_group():
        run(args.rows, args.rounds, args.iters, args.checked, case=next(c for c in CASES if c.name == args.model))
