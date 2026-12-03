# BF16 dense GEMM output stores on PPU 1.0 and 1.5

This experiment measures three register-to-global-memory epilogues on the same BF16 GEMM mainloop. The output D is a contiguous M × N tensor with a 16-byte aligned base and row stride N. It can contain either BF16 or FP32 elements.

| Store policy | How a thread writes D |
| --- | --- |
| Native | Use the existing 810E Direct or PPU 1.5 CuteFree epilogue. This is the same-tile mainline reference. |
| Checked 16 B | Assemble 16 bytes in registers. A complete, aligned group uses one 16-byte store. A partial or misaligned group writes its valid elements individually. |
| GCD | At dispatch, select a specialization that writes `gcd(N, 16 / sizeof(D))` elements per group. Every row and group starts on that width. Only tile bounds need checking. |

For example, when BF16 D has N=70, row 1 starts 140 bytes after row 0. A complete eight-element group at the start of row 1 still requires the checked policy's scalar fallback. GCD selects two elements (4 B) for every row in this case. [The two policies](../../../deep_gemm/include/deep_gemm/epilogue/experimental_n_tail.cuh) regroup the real MMA accumulator registers using lane shuffles where needed.

More generally, let A be the number of output elements in 16 B. With this layout, every `A / gcd(N, A)`-th row starts on a 16-byte boundary. For BF16 and odd N, this is one row in eight. Both experimental policies keep groups anchored at the same columns in every row; the checked policy does not shift the first group to align the interior of a misaligned row.

## Kernel and measurement

The base revision is `b6f7505b31ec258811600e11f50ad61d4b88b9c2`. [The experiment binding](probe.cpp) explicitly launches Direct on ZW810E (PPU 1.0) and CuteFree on ZW-M890L (PPU 1.5). Both write D from registers. There is no output staging in TSM. Production keeps its existing store by default. The experiment fixes the block tile at 64 × 128 × 64, warp tile at 32 × 32, pipeline stages at 2 and Split-K at 1. Fixing the route also keeps small N on GEMM when the public API might choose GEMV. Reported times cover the complete fixed-tile GEMM, including fragment shuffles, conversions and writes.

[The sweep](cases.py) specifies 14 M/K pairs and the upper endpoint for each N scan. Each device measures every integer from 1 through that endpoint, with BF16 and FP32 outputs. Aligned N values serve as controls. The measurements use SDK 2.2.1 and PyTorch 2.13.0. Each timed device-graph replay contains four identical GEMMs. Each of seven rounds times one replay per policy, with randomized order. Each row in the raw data records all seven per-GEMM times and their median in microseconds. N order is also shuffled (seed 810890). Each policy gets a warm-up replay before timing.

Before collecting times, the runner checks all output elements against an independent FP32 reference and verifies sentinel elements on both sides of D. Inputs contain random integer motifs repeated along K so the reference dot products can be computed exactly. Each output type is compared at zero tolerance. Device disassembly also checks the widths of the emitted global stores for every experimental specialization.

## Measured outcome

Both boards completed 34,832 shape/output-type pairs across all three policies. The additional non-periodic, fractional-input test passed 78 exact CPU-reference and guard checks per board. The static ISA audit covered 9 experiment binaries on 810E and 30 on M890L.

For unaligned N with both experimental GEMMs taking at least 100 µs, 810E's GCD policy reduced the median case-by-case time by 42.57% for BF16 output and 6.92% for FP32 versus checked 16 B. Against native, the reductions were 8.90% and 6.25%. M890L's GCD policy reduced BF16 time by 32.18% versus checked and took 1.57% longer than native. For M890L FP32, GCD took 5.85% longer than checked at width one and 8.20% less time at width two.

The long short-K sweep contributes many points to these medians. At the original BF16 shape 8192 × 8198 × 128, GCD reduced time versus checked by 49.79% on 810E and 45.34% on M890L. At 2048 × 4098 × 7168 those reductions were 3.50% and 0.29%. The [per-family tables](results/summary.md) show how much the store choice matters for each workload.

## Reproduce

From the repository root, initialize the pinned submodules and source the PPU SDK environment. Run each device in a separate directory or use distinct output and cache paths. Use a clean experiment-specific JIT cache so the ISA audit covers the current build.

```sh
git submodule update --init third-party/actlize_v1.0.0 third-party/fmt
export DG_JIT_CACHE_DIR="$(mktemp -d)"
exp=tests/experiments/bf16_n_tail
python "$exp/verify.py"
python "$exp/run.py" --family 0 1 2 3 4 5 6 7 8 9 10 11 --output regular.csv
python "$exp/run.py" --family 12 13 --output large.csv
python "$exp/audit_isa.py" "$DG_JIT_CACHE_DIR" isa.json
```

To regenerate the tables and interactive N curves from the archived measurements, run the following from the repository root. The report also breaks out tails for which both experimental policies take at least 100 µs. Each N gets one vote within a group.

```sh
exp=tests/experiments/bf16_n_tail
python "$exp/summarize.py" "$exp"/results/*.csv.gz --markdown summary.md --html curves.html
```

[Measured results](results/summary.md) · [PPU 1.0 disassembly audit](results/isa-810e.json) · [PPU 1.5 disassembly audit](results/isa-890p.json)
