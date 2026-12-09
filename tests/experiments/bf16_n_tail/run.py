"""Paired real-GEMM NoTSM experiment, contiguous row-major output only."""

import argparse
import csv
import json
import math
from pathlib import Path
import random
from statistics import median

import torch
from build_probe import load_probe

from cases import ARMS, SHAPES, TILE

FIELDS = [
    "device",
    "m",
    "n",
    "k",
    "dtype",
    "width",
    "native_us",
    "checked16_us",
    "gcd_us",
    "gcd_over_checked",
    "native_samples",
    "checked16_samples",
    "gcd_samples",
]


def measure(probe, a, b, storage, expected, replays, rounds, rng):
    m, n = a.size(0), b.size(0)
    end = 16 + m * n
    d = storage[16:end].view(m, n)
    graphs = []
    for arm in range(len(ARMS)):
        region = storage[: end + 16]
        region.fill_(float("nan"))
        probe.gemm(a, b, d, arm, *TILE)
        torch.testing.assert_close(d, expected, rtol=0, atol=0)
        if not (
            torch.isnan(storage[:16]).all().item()
            and torch.isnan(storage[end : end + 16]).all().item()
        ):
            raise AssertionError(f"guard overwritten by {ARMS[arm]}")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(replays):
                probe.gemm(a, b, d, arm, *TILE)
        graph.replay()
        graphs.append(graph)
    events = [[] for _ in graphs]
    order = list(range(len(graphs)))
    for _ in range(rounds):
        rng.shuffle(order)
        for arm in order:
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            graphs[arm].replay()
            stop.record()
            events[arm].append((start, stop))
    torch.cuda.synchronize()
    samples = [[s.elapsed_time(e) * 1000 / replays for s, e in seq] for seq in events]
    if not all(math.isfinite(v) and v > 0 for seq in samples for v in seq):
        raise ValueError(samples)
    return samples


def sweep(args):
    probe = load_probe()
    chip = torch.cuda.get_device_name()
    torch.backends.cuda.matmul.allow_tf32 = False
    g = torch.Generator(device="cuda").manual_seed(args.seed)
    rng = random.Random(args.seed)
    print(chip, torch.cuda.get_device_capability(), "tile", TILE, flush=True)
    seen = set()
    if args.output.exists() and args.output.stat().st_size:
        with args.output.open() as src:
            for row in csv.DictReader(src):
                if row["device"] != chip:
                    raise ValueError("Refusing to mix devices")
                seen.add((int(row["m"]), int(row["n"]), int(row["k"]), row["dtype"]))
    with args.output.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if file.tell() == 0:
            writer.writeheader()
        for index, (m, k, limit) in enumerate(SHAPES):
            if args.family is not None and index not in args.family:
                continue
            limit = args.n_max or limit

            # Integer motifs are exact in FP32. Repeating across K lets us
            # compute an independent full-matrix reference with a 16-term dot.
            def motif(rows):
                return torch.randint(
                    -3, 4, (rows, 16), generator=g, device="cuda"
                ).float()

            ma, mb = motif(m), motif(limit)
            a = ma.to(torch.bfloat16).repeat(1, k // 16)
            bank = mb.to(torch.bfloat16).repeat(1, k // 16)
            ref = (ma @ mb.T) * (k // 16)
            ns = list(range(1, limit + 1))
            rng.shuffle(ns)
            for dtype, label in [(torch.bfloat16, "BF16"), (torch.float, "FP32")]:
                storage = torch.empty(m * limit + 32, device="cuda", dtype=dtype)
                reference = ref.to(dtype)
                align = 16 // storage.element_size()
                for n in ns:
                    if (m, n, k, label) in seen:
                        continue
                    samples = measure(
                        probe,
                        a,
                        bank[:n],
                        storage,
                        reference[:, :n],
                        args.replays,
                        args.rounds,
                        rng,
                    )
                    times = list(map(median, samples))
                    row = [
                        chip,
                        m,
                        n,
                        k,
                        label,
                        math.gcd(n, align),
                        *times,
                        times[2] / times[1],
                        *(json.dumps(s, separators=(",", ":")) for s in samples),
                    ]
                    writer.writerow(dict(zip(FIELDS, row)))
                    file.flush()
                print(f"{chip}: M={m} K={k} {label} N=1..{limit}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--n-max", type=int)
    p.add_argument("--family", nargs="+", type=int, choices=range(len(SHAPES)))
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--replays", type=int, default=4)
    p.add_argument("--seed", type=int, default=810890)
    args = p.parse_args()
    if min(args.rounds, args.replays, args.n_max or 1) < 1:
        p.error("counts must be positive")
    sweep(args)
