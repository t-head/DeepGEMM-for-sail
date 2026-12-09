"""Frozen network-derived cases. M, N and K are logical GEMM sizes before epilogues."""
import json
from collections import Counter
from pathlib import Path

FORMATS = ("bf16_bias", "fp8xfp8", "fp8xfp4", "fp4xfp4")
VISION = {"add_norm": (1024, 2816), "bias_add_norm": (1024, 1024), "swiglu": (5632, 1024)}
ENGRAM = [(5120, 3072), (7680, 3072), (11520, 3072), (11520, 6144), (14080, 6144), (25600, 6144)]


def token_counts():
    # Include decode concurrency, block tails, prefill chunk lengths and long prefill.
    edges = (64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 8192)
    return sorted(set(range(1, 65)) | set(range(80, 1025, 16)) |
                  {v + d for v in edges for d in (-2, -1, 0, 1, 2)})


def projection_sizes():
    # Official Qwen2.5 configs: hidden width, number of query heads, KV heads.
    sizes = {}
    for name, h, q, kv in (("0.5B", 896, 14, 2), ("3B", 2048, 16, 2),
                            ("7B", 3584, 28, 4), ("14B", 5120, 40, 8)):
        kv_width = kv * (h // q)
        for proj, width in (("q", h), ("kv-single", kv_width), ("qkv-packed", h + 2 * kv_width)):
            for tp in (1, 2, 4):
                n = width // tp
                if n % 64 == 0:
                    sizes.setdefault((n, h), []).append(f"Qwen2.5-{name}/{proj}/TP{tp}")
    return sizes


def vision_rows():
    # Legacy tile and 3x3 merge-cell sweep. A valid single-image witness is
    # established separately from the exact preprocessing constraints.
    rows = {9*i: "merge-cell-count-generalization" for i in range(1, 2049)}
    for h in range(1, 1025):
        for w in range(1, 1024 // h + 1):
            if (42*h)*(42*w) >= 295936:
                rows[9*h*w] = "aligned-grid-candidate"
    for m in range(1, 129):
        rows.setdefault(m, "row-tail-stress")
    for tile in (32, 64, 128, 256):
        for m in range(tile, 8193, tile):
            for v in (m-1, m, m+1):
                rows.setdefault(v, "tile-tail-stress")
    return rows


def base_cases():
    dense_m = token_counts()
    for op in FORMATS:
        for (n, k), usage in sorted(projection_sizes().items()):
            for m in dense_m:
                yield (op, m, n, k, ",".join(usage))
    segment_m = sorted(set(dense_m) | set(range(1, 257)) | set(range(264, 2049, 8)))
    for n, k in ENGRAM:
        for m in segment_m:
            yield ("segmented", m, n, k, "upstream-Engram-width")
    for op, (n, k) in VISION.items():
        for m, usage in sorted(vision_rows().items()):
            yield (op, m, n, k, usage)


def image_witnesses():
    # For patch-aligned images above the minimum area, these two inequalities
    # guarantee the released processor returns the input dimensions unchanged.
    rows = {}
    for h in range(16, 141):
        for w in range(16, 141):
            tokens = ((h + 2) // 3) * ((w + 2) // 3 + 1) + 2
            if 196 * h * w >= 295936 and tokens <= 1024:
                rows.setdefault(h * w, f"V4.1/ViT/grid-{h}x{w}/pixels-{14*h}x{14*w}")
    # DeepInfer examples/sweep: 800x800 rounds to 58x58 input patches.
    for batch in (1, 2, 4, 8, 16, 32):
        rows[58 * 58 * batch] = f"DeepInfer/encoder-800x800/batch-{batch}"
    return rows


def cases(suite="all"):
    # An existing case may acquire stronger network provenance without
    # changing its ID, logical tensor contract or weight in the mean.
    witnesses = image_witnesses()
    original = set()
    for op, m, n, k, origin in base_cases():
        original.add((op, m, n, k))
        if op in VISION and m in witnesses:
            origin = witnesses[m]
        if op == "segmented" and (n, k) == (25600, 6144):
            origin = "V4.1-Flash-1017/Engram.wkv/model-width"
        if suite != "extra":
            yield op, m, n, k, origin
    if suite == "base":
        return
    for op, (n, k) in VISION.items():
        for m, origin in sorted(witnesses.items()):
            if (op, m, n, k) not in original:
                yield op, m, n, k, origin
    for m in (16384, 32768, 65536):
        yield "segmented", m, 25600, 6144, "V4.1-Flash-1017/Engram.wkv/DeepInfer-prefill-sweep"


def case_id(op, m, n, k):
    return f"{op}/{m}/{n}/{k}"


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("--suite", choices=("all", "extra", "base"), default="all")
    args = p.parse_args()
    items = list(cases(args.suite))
    assert len({v[:4] for v in items}) == len(items)
    with args.manifest.open("w") as f:
        for op, m, n, k, usage in items:
            print(json.dumps(dict(id=case_id(op, m, n, k), op=op, m=m, n=n, k=k, origin=usage)), file=f)
    print(Counter(row[0] for row in items))
