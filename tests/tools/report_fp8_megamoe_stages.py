r"""Report MiniMax EP8 stage timings from per-rank asys kernel traces.

Run tests/bench_fp8_channelwise_megamoe.py once without the profiler (--output
full.json), then capture the same token points and timing options on each rank:

    mkdir -p traces
    DG_USE_MOE_DYNAMIC_TILE=0 torchrun --standalone --nproc-per-node=8 --no-python bash -c '
      exec asys profile --trace=hggc --sample=none --python-sampling=false \
        --hggc-trace-set=kernel-activity --hggc-graph-trace=node \
        --capture-range=hggcProfilerApi --capture-range-end=merge:16 \
        --kill=none --output="traces/rank${RANK}" python tests/bench_fp8_channelwise_megamoe.py \
        --profile --output traces/profiled.json'
    for rank in {0..7}; do asys export -o traces/rank$rank.sqlite traces/rank$rank.asysrep; done
    python tests/tools/report_fp8_megamoe_stages.py traces --full full.json

Use two capture ranges per selected token point (16 for all eight). Stage1 ends
at GEMM2 start; Stage2 ends at combine completion. Both include kernel gaps.
Stage timings come from the rank with the slowest median full trace for each
path. Full comes from the independent unprofiled run's max-rank Event samples.
"""

import argparse
import json
import sqlite3
from pathlib import Path
from statistics import median

MEGA = (
    "sm89_fp8_channelwise_mega_moe_pre_dispatch",
    "sm89_fp8_channelwise_mega_moe_l1",
    "sm89_fp8_mega_moe_quantize_local_pool",
    "sm89_fp8_fp8_mega_moe_l2",
)
LL = (
    "dispatch",
    "fp8_grouped_deep_gemm_masked",
    "silu_and_mul_masked_post_per_token_quant_fp8_kernel",
    "fp8_grouped_deep_gemm_masked",
    "combine",
)
NORMAL = (
    "get_dispatch_layout",
    "notify_dispatch",
    "dispatch",
    "DeviceScanInitKernel",
    "DeviceScanKernel",
    "vectorized_elementwise_kernel",
    "permute_fp8",
    "fp8_grouped_deep_gemm_nopad",
    "silu_and_mul_post_per_token_quant_fp8_kernel",
    "fp8_grouped_deep_gemm_nopad",
    "_weighted_gather",
    "cached_notify_combine",
    "combine",
)
QUANT = {"per_token_quant_fp8_small_batch_kernel", "per_token_quant_fp8_persistent_kernel"}


def read_chains(database):
    paths = {"megamoe": [], "deepep": []}
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        names = dict(db.execute("SELECT id, value FROM StringIds"))
        # The original channelwise kernel launched reduce separately.
        separate_reduce = db.execute(
            "SELECT 1 FROM HGPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON shortName = StringIds.id "
            "WHERE value = 'sm89_mega_moe_barrier_reduce' LIMIT 1"
        ).fetchone()
        mega_sequence = MEGA + ("sm89_mega_moe_barrier_reduce",) if separate_reduce else MEGA
        rows = db.execute("SELECT start, end, shortName FROM HGPTI_ACTIVITY_KIND_KERNEL ORDER BY start")
        active = []
        for start, end, name_id in rows:
            name = names[name_id]
            if not active:
                if name == MEGA[0]:
                    path, sequence, gemm1, gemm2 = "megamoe", mega_sequence, 1, 3
                elif name == LL[0]:
                    path, sequence, gemm1, gemm2 = "deepep", LL, 1, 3
                elif name in QUANT:
                    path, sequence, gemm1, gemm2 = "deepep", (name,) + NORMAL, 8, 10
                else:
                    continue
            if name != sequence[len(active)]:
                raise ValueError(f"{database}: expected {sequence[len(active)]}, got {name}")
            active.append((start, end))
            if len(active) == len(sequence):
                paths[path].append(
                    dict(
                        stage1=(active[gemm2][0] - active[0][0]) / 1000,
                        stage2=(end - active[gemm2][0]) / 1000,
                        chain=(end - active[0][0]) / 1000,
                        gemm1=(active[gemm1][1] - active[gemm1][0]) / 1000,
                        gemm2=(active[gemm2][1] - active[gemm2][0]) / 1000,
                    )
                )
                active = []
    if active:
        raise ValueError(f"{database}: incomplete forward")
    return paths


def summarize(samples, timing):
    n, repeats = timing["iterations"], timing["repeats"]
    measured = samples[-n * repeats :]
    # Match the original report: discard the first 10% of each timed round.
    rounds = [measured[i + n // 10 : i + n] for i in range(0, len(measured), n)]
    return {key: median(median(row[key] for row in window) for window in rounds) for key in measured[0]}


def report(directory, full):
    profiled = json.loads((directory / "profiled.json").read_text())
    if [c["tokens"] for c in profiled] != [c["tokens"] for c in full]:
        raise ValueError("Full and profile token lists differ")
    ranks = [read_chains(directory / f"rank{rank}.sqlite") for rank in range(8)]
    offsets = {"megamoe": 0, "deepep": 0}
    for case, prof in zip(full, profiled):
        result = {"tokens": case["tokens"]}
        for path in offsets:
            timing = prof[path]
            if any(timing[k] != case[path][k] for k in ("mode", "warmup", "iterations", "repeats")):
                raise ValueError("Full and profile timing options differ")
            count = timing["warmup"] + timing["iterations"] * (
                timing["repeats"] + int(timing["mode"] == "graph")
            )
            start = offsets[path]
            medians = []
            for rank in ranks:
                samples = rank[path][start : start + count]
                if len(samples) != count:
                    raise ValueError(f"{path}: missing traced forwards")
                medians.append(summarize(samples, timing))
            slow = max(range(8), key=lambda i: medians[i]["chain"])
            result[path] = dict(rank=slow, **medians[slow], full=case[path]["max_rank_us"]["median"])
            offsets[path] += count
        result["speedup"] = {
            k: result["deepep"][k] / result["megamoe"][k] for k in ("stage1", "stage2", "full")
        }
        yield result
    if any(len(rank[path]) != count for rank in ranks for path, count in offsets.items()):
        raise ValueError("Unexpected extra traced forwards")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument("--full", required=True, type=Path, help="JSON from the unprofiled benchmark")
    args = parser.parse_args()
    print(json.dumps(list(report(args.directory, json.loads(args.full.read_text()))), indent=2))
