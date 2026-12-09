# Conditional resource selection for Segmented K256 FP8

Segmented K256 exposes one scale per K32 and stores each 256 useful A bytes at a 384-byte pitch. On PPU 1.5, native FP8 MMA does not consume these block scales. The implementation either promotes K32 partial products in software or prepares K128 FP8 operands before the existing GEMM. This change reduces repeated B-panel traffic in specific native geometries, reopens a constrained part of the prepared family, and improves short-K scheduling without a measured-latency lookup table.

The new resource rules target the validated 39-CU M890P2 configuration: 256 KiB TSM, 2048 threads and 131072 registers per CU, and a 32 MiB LLC. Other resource configurations retain their existing tile choices. Explicit configurations remain explicit, and the existing deterministic-family guard is retained.

## Tile and family rules

`csrc/apis/segmented_native_admission.hpp` contains pure integer/double arithmetic. Each candidate records its compiled geometry and observed residency, not a latency indexed by matrix shape.

For tile `(BM, BN)` with residency `R`, the model uses:

```text
blocks   = ceil(M/BM) * ceil(N/BN)
area     = BM * BN
padded   = blocks * area
critical = ceil(blocks/39) * area
waves    = ceil(blocks/(39*R)) * R * area
B_panels = ceil(M/BM)
```

The 64×128 tile can use two stages when this strictly reduces rounded resident-wave work. Larger M tiles must not increase total padded work, must reduce repeated B panels, and must retain sufficient grid parallelism. Their estimated saved traffic discounts one LLC-sized portion per avoided B pass:

```text
B_working = 9 * N * K / 8
saved     = avoided_B_panels * (B_working - 32 MiB)
extra     = max(0, candidate.waves - baseline.waves) * 39 * 2K
admit     = saved / 3276e3 > extra / 207.6672e6
```

The 9/8 factor includes FP8 values and expanded FP32 K32 scales. The LLC discount is a conservative model assumption, not a cache-miss lower bound. The 207.6672 rate is the pre-existing promotion work proxy; it is neither a fitted shape timing nor an independently established nominal FP32 peak.

The joint-family rule additionally requires strictly less padded work, no larger critical per-CU work, fewer B passes, at least a full resident wave, and a native proxy below the existing prepared proxy. The prepared proxy still describes the older BF16 preparation path, whereas the current prepared backend reblocks to K128 FP8. This provisional boundary is deliberately documented rather than presented as an end-to-end optimality proof.

BM96 is tried before BM80. The previously validated BM96 domain is preserved; BM80 extends its fallback domain using the same formula. The rule does not claim to select the fastest tile at every shape. The relevant compiled resources are:

| Tile | Warp tile | Stages | Registers/thread | Stack bytes/thread | CTA/CU |
| --- | --- | ---: | ---: | ---: | ---: |
| 96×64 | 32×32 | 2 | 128 | 0 | 5 |
| 80×64 | 16×64 | 2 | 128 | 28 | 6 |

`DG_SEGMENTED_B_PANEL=0` is an explicit ablation control for this additional BM96/BM80 rule. Default automatic selection reads only geometry and resources.

## CE locality and JIT identity

`csrc/jit_kernels/impls/segmented_ce_cache.hpp` compares M grouping 2 and 4 only when padded A and four B panels fit a 512 KiB CE capacity proxy, the whole B operand exceeds that capacity, and there are more than four N tiles. It counts distinct B requests in consecutive four-work-item windows without enumerating the full M×N grid. Grouping 4 is admitted only if it reduces this count.

Logical adjacency is a scheduling proxy; it does not guarantee physical CE placement. CE capacity and LLC capacity are separate assumptions. The selected grouping enters both the JIT key and generated scheduler template, so changing M while retaining N/K cannot reuse a kernel with the wrong grouping. Non-Segmented GEMMs retain grouping 2. `DG_SEGMENTED_CE_CACHE=0` restores grouping 2 for experiments.

## Register lifetime and current-scale semantics

For at least 32 output-fragment elements per thread without warp interleaving, the native mainloop keeps one K loop and tests the CTA-consistent scale predicate at promotion. Smaller fragments retain the outer branch selecting two statically specialized loops. This targets the register/code-lifetime cost observed with duplicated long loops; it is not enabled unconditionally for every fragment layout.

Scale predicates are recomputed from the current tensors on every call and Graph replay. Unequal B scales within an N32 group or unsafe exponents retain the existing arithmetic fallback. Random numerical acceptance remains the repository Sail FP8 policy, `calc_diff < 0.001` against the prequantization BF16 framework reference. Exact assertions only verify identical dispatch or exactly representable state transitions; they are not a stricter random precision threshold.

## Independent validation

Rules and shape manifests were frozen before each independent timing set. Ratios are baseline time divided by candidate time; per-shape ratios are averaged with equal weights. The BM80 baseline already includes the BM96 rule.

| Independent set | Shapes | Admitted | Admitted mean/min | Fallback mean/min | Fallback slowdowns >3% |
| --- | ---: | ---: | --- | --- | ---: |
| BM96 | 336 | 80 | 1.307748 / 1.147144 | 0.999818 / 0.981800 | 0 |
| BM80 | 144 | 32 | 1.306072 / 1.246271 | 0.999948 / 0.992506 | 0 |
| CE grouping, three complete rounds | 77 | 37 | 1.033024 / 1.002291 | 1.000120 / 0.993097 | 0 |

Forcing BM96 across all 336 cases produces mean 0.985413 with 183 slowdowns over 3%. Forcing BM80 across all 144 cases produces mean 0.956394 with 96 such slowdowns. These negative controls support conditional admission rather than a universal default.

At M67/N14080/K6144, the BM80 ACU capture reduces main-kernel time from 117.553 to 86.665 microseconds and DRAM reads from 195.125 to 97.858 MB. M81 needs two BM80 rows, nearly doubles its dynamic instruction count, and regresses. BM80 still has 28 stack bytes per thread; it does not eliminate spilling.

The current-main-compatible source passed 168 semantic tests with one existing optional diagnostic skipped. The two fixed integration snapshots passed 155/157 tests respectively before timing, also with one optional diagnostic skipped. The combined C++/Python policy comparison covers 2816 shapes. Removing an unreachable host-only geometry branch additionally produced zero differences across 98287 comparisons over 5173 shapes. The self-contained regression module is `tests/test_segmented_conditional_resources.py` (37 parameterized tests).

## Complete integration result, 2026-12-08

The fixed v182 policy completed all 3129 shapes on three PPU paths: Segmented, matched-scale Dense K32, and normal FP8 K128 (9387 correct records). Each measurement uses nine device-event samples, each timing a Graph of 64 calls; preparation, GEMM and repair are included. Input quantization is outside the timed public call. No per-shape winner stitching is used.

Against the preceding complete v155 candidate, the 96 BM96 admissions average 1.292320 and the 16 BM80 admissions average 1.312506; all 112 improve by over 3%. The other 3017 shapes average 1.000889 and contain nine cross-run slowdowns over 3%. The overall ratio is 1.011424. Unchanged Dense controls also vary across runs, so the entire cross-run average change is not attributed to this patch.

| PPU Segmented comparison | Mean | Worst |
| --- | ---: | ---: |
| Raw speed relative to PPU normal FP8 | 69.9510% | 38.6814% |
| B200 Segmented, normalized latency | 60.0168% | 21.5058% |
| B200 Segmented, compute-bound TFU ratio | 67.4609% | 39.6459% |
| B200 Segmented, memory-bound MBU ratio | 39.9609% | 21.5058% |
| H200 normal FP8, normalized latency | 67.4419% | 20.8146% |
| H200 normal FP8, compute-bound TFU ratio | 78.9411% | 30.2149% |
| H200 normal FP8, memory-bound MBU ratio | 37.5495% | 21.4026% |

The B200 count below 30% falls from 302 to 220. The requested average and worst-case B200 acceptance thresholds are **not met**. The worst remaining B200 point is M87/N14080/K6144: PPU 136.948 microseconds versus B200 12.0605 microseconds, or PPU 56.0801 microseconds after bandwidth normalization.

The machine owner confirms the Hopper machine is H200. H200 uses the 700W SXM nominal dense FP8 peak of 1979 TFLOP/s and 4800 GB/s; [NVIDIA lists 3958 TFLOP/s with sparsity](https://www.nvidia.com/en-in/data-center/h200/), hence the dense peak is half. PPU denominators are 830.6688 TFLOP/s and 3276 GB/s; B200 uses 4500 TFLOP/s and 8000 GB/s.

For Segmented, useful work is `F=2MNK` and logical traffic is `Q=(M+N)K+(M+N)K/32+2MN`. Classification compares `F/P_PPU` with `Q/B_PPU`, giving 2282 compute and 847 memory cases. Normalization multiplies PPU time by `P_PPU/P_reference` for compute cases or `B_PPU/B_reference` for memory cases. Utilization uses each path's own scale-traffic bytes, so K32-versus-K128 MBU and normalized-time ratios differ. The same case classification is retained when placing both PPU paths beside H200 normal.

Raw clock sampling during v182 observes 1112–1300 MHz CU clocks and 1600 MHz HBM. Record wall intervals include setup and correctness; coarse nearby samples do not identify the frequency of every timed replay. Nominal peaks and all original times are retained without frequency or control-based retiming. The card monitor reports no contention and normal release.

Remaining work includes reducing current-scale preparation traffic, improving the prepared/reblock family, and testing resource-feature interactions on newly admitted tiles. Failed accumulator, grid, or metadata-batching experiments do not establish a hardware-limit proof.
