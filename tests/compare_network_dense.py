"""Pair measurements by frozen case ID and report per-format roofline gates."""
import argparse
import collections
import json
import math
import statistics
from pathlib import Path

from network_dense_cases import FORMATS, cases, case_id


def read_results(paths):
    rows = {}
    for path in paths:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = row["id"]
            if key in rows:
                raise ValueError(f"duplicate measurement {key} in {path}")
            rows[key] = row
    return rows


def compare(key, sail, b200, peaks, bandwidth, lower=None):
    _, m, n, k = key.split("/")
    f = 2 * int(m) * int(n) * int(k)
    q = sail["logical_bytes"]
    if q != b200["logical_bytes"] or q <= 0:
        raise ValueError(f"unequal or empty logical IO for {key}")
    ps, pb = peaks
    ws, wb = bandwidth
    ts, tb = sail["us"], b200["us"]
    if not all(math.isfinite(t) and t > 0 for t in (ts, tb, pb, ws, wb)):
        raise ValueError(f"invalid timing or hardware parameter for {key}")
    if any(x is not None and (not math.isfinite(x) or x <= 0) for x in (ps, lower)):
        raise ValueError("peak and its lower bound must be positive")
    # Times are in microseconds, compute in TFLOP/s, bandwidth in decimal GB/s.
    sm, bm = q / (ws * 1e3), q / (wb * 1e3)
    bc = f / (pb * 1e6)
    sc = f / (ps * 1e6) if ps is not None else None
    critical_peak = (f / q) * ws / 1000
    if ps is not None:
        sb = "C" if sc >= sm else "M"
    else:
        # A measured lower bound can prove memory-bound; it cannot prove compute-bound.
        sb = "M" if lower is not None and lower > critical_peak else "?"
    bb = "C" if bc >= bm else "M"
    folded = tb * wb / ws if sb == "M" else (tb * pb / ps if sb == "C" else None)
    sail_roof = sm if sb == "M" else sc
    return dict(id=key, pair=sb+bb, ppu_us=ts, b200_us=tb, folded_b200_us=folded,
                time_ratio=folded / ts if folded is not None else None,
                dual_roof_ratio=(tb / ts * sail_roof / max(bc, bm)) if sail_roof is not None else None,
                logical_bytes=q, flop=f, ppu_tflops=f/(ts*1e6), b200_tflops=f/(tb*1e6),
                ppu_peak_crossover_tflops=critical_peak,
                ppu_tfu=sc/ts if sc is not None else None, b200_tfu=bc/tb,
                tfu_ratio=(sc/ts)/(bc/tb) if sc is not None else None,
                ppu_mbu=sm/ts, b200_mbu=bm/tb, mbu_ratio=(sm/ts)/(bm/tb))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ppu", nargs="+", type=Path, required=True)
    p.add_argument("--b200", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ppu-bf16", type=float, required=True)
    p.add_argument("--ppu-fp8", type=float, required=True)
    p.add_argument("--ppu-fp4", type=float, help="omit to leave FP4 TFU uncertified")
    p.add_argument("--ppu-fp4-lower", type=float, help="verified native dense FP4 throughput; classifies definite bandwidth cases only")
    p.add_argument("--ppu-bw", type=float, required=True)
    p.add_argument("--suite", choices=("base", "extra", "all"), default="all")
    args = p.parse_args()
    s, b = read_results(args.ppu), read_results(args.b200)
    groups = collections.defaultdict(list)
    expected = collections.Counter()
    missing = collections.Counter()
    unknown = collections.Counter()
    ids = set()
    with args.out.open("w") as out:
        for op, m, n, k, _ in cases(args.suite):
            key = case_id(op, m, n, k)
            ids.add(key)
            expected[op] += 1
            if any(key not in r or r[key]["status"] != "pass" for r in (s, b)):
                missing[op] += 1
                continue
            is_low = op in FORMATS[1:] or op == "segmented"
            ps = args.ppu_fp4 if op == "fp4xfp4" else (args.ppu_fp8 if is_low else args.ppu_bf16)
            pb = 9000 if op == "fp4xfp4" else (4500 if is_low else 2250)
            row = compare(key, s[key], b[key], (ps, pb), (args.ppu_bw, 8000),
                          args.ppu_fp4_lower if op == "fp4xfp4" else None)
            if row["pair"][0] == "?":
                unknown[op] += 1
            print(json.dumps(row), file=out)
            groups[op].append(row)
    if (set(s) | set(b)) - ids:
        raise ValueError("input contains cases outside the frozen manifest")
    for op in expected:
        print(op, "expected", expected[op], "unpaired/failed", missing[op], "unknown peak", unknown[op])
        for name, category in (("time_ratio", None), ("tfu_ratio", "C"), ("mbu_ratio", "M")):
            subset = [r for r in groups[op] if r[name] is not None and (category is None or r["pair"][0] == category)]
            if not subset:
                print(" ", name, "no classified measurements")
                continue
            worst = min(subset, key=lambda r: r[name])
            mean = statistics.mean(r[name] for r in subset)
            low = sum(r[name] < .3 for r in subset)
            flag = "FAIL" if low or mean <= 1 else ("INCOMPLETE" if missing[op] or unknown[op] else "PASS")
            print(f"  {name} {flag} n={len(subset)} mean={mean:.4f} worst={worst[name]:.4f} "
                  f"at {worst['id']} below_floor={low}")


if __name__ == "__main__":
    main()
