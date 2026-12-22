"""Build MiniMax M3 W4A4 EP8 benchmark inputs from window/layer expert counts.

CSV columns: window_id, layer_id, routes, expert_0 through expert_383.

python tests/make_m3_routes.py expert_counts.csv > routes.json
torchrun --standalone --nproc-per-node=8 tests/bench_mega_moe.py \
    --case minimax_m3_w4a4 --ep 8 --route-file routes.json --reference-tokens 0
"""
import csv
import json
import math
import random
import sys
from collections import Counter

EP, EXPERTS, TOPK = 8, 384, 4
TOKENS = (32, 64, 128, 256, 384)


def rank_counts(counts):
    return [sum(counts[i:i + 48]) for i in range(0, EXPERTS, 48)]


def rebuild(counts, tokens, rng):
    # Round cumulative quotas so each expert and contiguous rank is within one route.
    total = sum(counts)
    if min(counts) < 0 or not total or max(counts) * TOPK > total:
        raise ValueError("counts incompatible with distinct TopK")
    slots = []
    cumulative = 0
    for expert, count in enumerate(counts):
        cumulative += count
        end = (cumulative * tokens * TOPK + total // 2) // total
        slots.extend([expert] * (end - len(slots)))
    # Each expert spans at most one full turn. Swap slots to decorrelate peers.
    rows = [slots[i::tokens] for i in range(tokens)]
    for _ in range(4 * len(slots)):
        a, b = rng.choices(rows, k=2)
        i, j = rng.randrange(TOPK), rng.randrange(TOPK)
        if a[i] not in b and b[j] not in a:
            a[i], b[j] = b[j], a[i]
    return rows


def generate(path):
    with open(path, encoding="utf-8-sig") as f:
        samples = []
        for row in csv.DictReader(f):
            counts = [int(row[f"expert_{i}"]) for i in range(EXPERTS)]
            if sum(counts) != int(row["routes"]) or not sum(counts) or min(counts) < 0:
                raise ValueError("invalid expert counts")
            ratio = max(rank_counts(counts)) * EP / sum(counts)
            samples.append((ratio, int(row["window_id"]), int(row["layer_id"]), counts))
    if not samples:
        raise ValueError("empty expert count file")
    samples.sort()
    for name, q in (("random", 0), ("p50", .5), ("p95", .95), ("max", 1)):
        for t in TOKENS:
            rng = random.Random(20261016 + t)
            n = EP * t
            if q:
                ratio, window, layer, counts = samples[math.ceil(len(samples) * q) - 1]
                rows = rebuild(counts, n, rng)
            else:
                rows = [rng.sample(range(EXPERTS), TOPK) for _ in range(n)]
            assert all(len(set(r)) == len(r) == TOPK for r in rows)
            hist = Counter(e for r in rows for e in r)
            realized = [hist[i] for i in range(EXPERTS)]
            if q:
                for source, target in ((counts, realized), (rank_counts(counts), rank_counts(realized))):
                    assert all(abs(x * n * TOPK / sum(counts) - y) < 1 for x, y in zip(source, target))
            item = dict(routing=name, tokens=t, rank_counts=rank_counts(realized), ids=rows)
            if q:
                item.update(window=window, layer=layer, target_rank_ratio=ratio)
            yield item


if __name__ == "__main__":
    json.dump(list(generate(sys.argv[1])), sys.stdout)
