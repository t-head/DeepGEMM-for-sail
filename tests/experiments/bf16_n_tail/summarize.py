"""Validate the complete paired sweep, compact raw results and emit Markdown/HTML."""

import argparse
import collections
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import median

from cases import SHAPES


def load(paths):
    rows = []
    keys = set()
    for path in paths:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as f:
            for row in csv.DictReader(f):
                m, n, k, width = (int(row[x]) for x in ["m", "n", "k", "width"])
                key = (row["device"], m, n, k, row["dtype"])
                if key in keys:
                    raise ValueError(f"Duplicate {key}")
                keys.add(key)
                item = dict(zip(("device", "m", "n", "k", "dtype"), key), width=width)
                assert row["dtype"] in ("BF16", "FP32")
                alignment = 8 if row["dtype"] == "BF16" else 4
                assert math.gcd(n, alignment) == width
                for arm in ["native", "checked16", "gcd"]:
                    samples = json.loads(row[arm + "_samples"])
                    assert len(samples) == 7 and all(
                        math.isfinite(x) and x > 0 for x in samples
                    )
                    assert math.isclose(
                        median(samples), float(row[arm + "_us"]), rel_tol=1e-12
                    )
                    item[arm] = median(samples)
                assert math.isclose(
                    float(row["gcd_over_checked"]),
                    item["gcd"] / item["checked16"],
                    rel_tol=1e-12,
                )
                item["tail"] = n % alignment != 0
                item["long"] = min(item["gcd"], item["checked16"]) >= 100
                rows.append(item)
    chips = sorted({r["device"] for r in rows})
    expected = {
        (chip, m, n, k, dtype)
        for chip in chips
        for m, k, maximum in SHAPES
        for n in range(1, maximum + 1)
        for dtype in ("BF16", "FP32")
    }
    if keys != expected:
        raise ValueError(
            f"Missing {len(expected - keys)}, unexpected {len(keys - expected)}"
        )
    return sorted(rows, key=lambda r: (r["device"], r["m"], r["k"], r["dtype"], r["n"]))


def stats(group):
    ratios = [r["gcd"] / r["checked16"] for r in group]
    return [
        len(group),
        (median(ratios) - 1) * 100,
        sum(x <= 0.97 for x in ratios),
        sum(0.97 < x < 1.03 for x in ratios),
        sum(x >= 1.03 for x in ratios),
        (median(r["gcd"] / r["native"] for r in group) - 1) * 100,
        (median(r["checked16"] / r["native"] for r in group) - 1) * 100,
    ]


def table(rows, grouping, predicate):
    groups = collections.defaultdict(list)
    for r in rows:
        if predicate(r):
            groups[tuple(str(r[key]) for key in grouping)].append(r)
    text = [
        "| "
        + " | ".join(
            [
                *grouping,
                "pairs",
                "GCD vs checked",
                "≥3% faster",
                "within ±3%",
                "≥3% slower",
                "GCD vs native",
                "checked vs native",
            ]
        )
        + " |",
        "| " + " | ".join(["---"] * (len(grouping) + 7)) + " |",
    ]
    for key, group in sorted(groups.items()):
        count, change, fast, within, slow, native, checked = stats(group)
        text.append(
            "| "
            + " | ".join(
                [
                    *key,
                    str(count),
                    f"{change:+.2f}%",
                    str(fast),
                    str(within),
                    str(slow),
                    f"{native:+.2f}%",
                    f"{checked:+.2f}%",
                ]
            )
            + " |"
        )
    return "\n".join(text)


def write_markdown(rows, path):
    sections = [
        ("All N tails", ["device", "dtype"], lambda r: r["tail"]),
        (
            "N tails with both experimental arms ≥100 µs",
            ["device", "dtype"],
            lambda r: r["tail"] and r["long"],
        ),
        (
            "By GCD width, N tails ≥100 µs",
            ["device", "dtype", "width"],
            lambda r: r["tail"] and r["long"],
        ),
        ("Aligned N controls", ["device", "dtype"], lambda r: not r["tail"]),
        (
            "By M/K family, all N tails",
            ["device", "dtype", "m", "k"],
            lambda r: r["tail"],
        ),
        (
            "By M/K family, N tails ≥100 µs",
            ["device", "dtype", "m", "k"],
            lambda r: r["tail"] and r["long"],
        ),
    ]
    text = [
        "# Contiguous BF16 dense GEMM on two PPUs",
        f"{len(rows):,} shape/dtype/device combinations. Each registers three real GEMM measurements. Width is measured in output elements. Negative changes mean less device time. Percentages are medians of case-by-case ratios. Each integer N has equal weight within its group; families with a longer sweep contribute more points. The ±3% band describes the data and is not a statistical confidence interval. See [experiment design](../README.md).",
    ]
    for title, keys, pred in sections:
        text.extend(["## " + title, table(rows, keys, pred)])
    example = [
        "| Device | Output | M × N × K | GCD elements | Native µs | Checked 16 B µs | GCD µs | GCD vs checked |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        if (r["m"], r["n"], r["k"]) not in ((2048, 4098, 7168), (8192, 8198, 128)):
            continue
        change = (r["gcd"] / r["checked16"] - 1) * 100
        example.append(
            f"| {r['device']} | {r['dtype']} | {r['m']} × {r['n']} × {r['k']} | {r['width']} | "
            f"{r['native']:.2f} | {r['checked16']:.2f} | {r['gcd']:.2f} | {change:+.2f}% |"
        )
    text.extend(
        [
            "## Two historical N-tail shapes at their original dimensions",
            "\n".join(example),
        ]
    )
    path.write_text("\n\n".join(text) + "\n")


def write_html(rows, path):
    data = [
        [
            r["device"],
            r["dtype"],
            r["m"],
            r["k"],
            r["n"],
            r["width"],
            *(r[arm] for arm in ["native", "checked16", "gcd"]),
        ]
        for r in rows
    ]
    template = Path(__file__).with_name("curves.html.in").read_text()
    path.write_text(
        template.replace("DATA_GOES_HERE", json.dumps(data, separators=(",", ":")))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--html", type=Path)
    opts = parser.parse_args()
    rows = load(opts.csv)
    if opts.markdown:
        write_markdown(rows, opts.markdown)
    if opts.html:
        write_html(rows, opts.html)
    print("Verified", len(rows), "unique rows")
