# M890 BF16 buffered writeback

The exact M/N/K allowlist has been removed. The dense BF16 NT overwrite
kernel supports arbitrary positive M, N divisible by 8, and K divisible
by 64 with K >= 192. A/B/D must be contiguous and 16-byte aligned. Other
geometries retain the existing implementation. Hardware eligibility remains
a full 39-CU ZW-M890P; other devices and reduced CU budgets are unchanged.

## Dispatch and implementation

`DG_BF16_BUFFERED_OUTPUT` selects the policy:

| Value | Behavior |
|---:|---|
| 0 | Original implementation |
| 1 (default) | Buffered path when structurally valid and M>=1024, N>=256, K<=M |
| 2 | Buffered path for every structurally valid shape, independent of the size policy |

All modes honor explicit configs, external LUT entries, output dtype,
alignment and hardware constraints. `DG_BF16_ADAPTIVE=0` disables the
buffered path. FP32 output and C accumulation retain their existing paths.
The automatic size policy avoids measured small-M/high-K regressions; it
contains no list of application shapes. Mode 2 is useful for qualification
and does not guarantee a speedup for small or poorly occupied problems.

Stage count is derived from K: three when its 64-element tile count is
divisible by three, otherwise four when divisible by four, otherwise three.
Complete K rings retain early AIU transfers, next-tile prefix prefetch and
register-fragment carry. Incomplete rings drain before writeback and restart
the pipeline at the next output tile. Warp-local padded 8x72 BF16 scratch
coalesces fragmented accumulators into uint4 stores, reusing spare shared
stages. Multiplication remains BF16 with FP32 accumulation and BF16 rounding.

The regular scheduler handles arbitrary M tails and both swizzle-group
parities. Tails up to 192 rows use 48-row warp tiles; larger tails use
64-row warp tiles with checked stores. Changes in warp geometry reload the
initial fragments. Partial N tiles use column checks, omitted for full N
tiles. All 512 threads participate in pipeline and scratch-release barriers.

A compile-time tile-geometry choice retains the original full-then-tail
loop when the tail is a standalone scheduler group and K fills a ring;
other geometries use the general per-tile loop. The JIT specializes M>=1024
and includes M in its key. Smaller M remains dynamic and shares N/K
binaries. No fixed application dimensions are embedded in the kernel.

The separate buffered JIT runtime preserves the original include graph and
cache keys of legacy kernels. The original generic BF16 runtime and
`bf16_gemm_impl` remain untouched. Only three production files change.

## Validation and progress

Validation is complete: CPU policy assertions, **325 targeted GPU tests**,
all **274 compilation checks and 274 accuracy cases**, and all three scripted
checks pass (551 check-in phase results, zero failures). Shape coverage includes all 256 M remainders,
both scheduler parities, repeated full/partial-tile transitions, partial N,
complete/incomplete K rings, M values sharing one dynamic JIT binary,
FP32 references, bitwise BF16 agreement, poisoned output, canaries, streams,
changed-input graph replay, LUT/config priority, CU limits, disable flags,
and JIT cache call order.

Measured against upstream `b6f7505b31ec258811600e11f50ad61d4b88b9c2` on
M890, SDK 2.2.0-663c22, driver 2.2.2-r691b0, Torch 2.11.0. API event medians
pool 402 unfiltered single-launch samples per case: two 201-sample processes
per version, baseline/port/port/baseline order, pinned CPU, ten warmups.

| M,N,K | Upstream TFLOPS | Generalized buffered TFLOPS | Throughput gain |
|---|---:|---:|---:|
| 27280,14336,3072 | 356.01 | 389.38 | +9.37% |
| 27280,3072,14336 | 389.89 | 398.45 | +2.20% |
| 27280,14336,1024 | 310.76 | 342.96 | +10.36% |
| 27280,3072,1024 | 305.77 | 336.99 | +10.21% |
| 4096,7168,1024 | 290.38 | 314.77 | +8.40% |

The previous exact-shape port measured 389.55 / 398.76 TFLOPS on the first
two shapes; the generalized version stays within 0.08% of those results.
The 25-case/33-row sweep also covers nearby M/N/K, small GEMVs, scalar and
unaligned output, FP32 output, and alternating inputs with a 1 GiB read
eviction outside timing. The final four workers completed 328 full-output
checks; maximum relative L2 error was 0.000466653 (tolerance 0.004).

Every newly selected large shape in this sweep improves over upstream.
Large fallback cases stay within 0.6% latency; tiny fallback API increases
are at most 0.19 microseconds (2.29%). These are measured limits, not a
universal no-regression guarantee. The kernel accepts a broader range
than the automatic performance policy selects.

## Problems addressed

- Removing only the host check was unsafe: generated code overwrote M and
  assumed one tail layout. These assumptions are now removed.
- A single general loop reduced the original target speed. Tile-geometry
  specialization and omission of redundant column checks restore it.
- Unrestricted automatic selection slowed some small-M and high-K cases.
  The generic size policy keeps their existing selector, while mode 2
  continues to test functional support across those shapes.
- Very short PPU kernels occasionally have no profiler device event.
  Route tests capture the existing native launch diagnostic after a real
  launch; full numerical and output-boundary checks remain mandatory.

Run `python -P -m pytest -q tests/test_bf16_buffered_output.py` with the
built package on PYTHONPATH. The full suite is
`python -P tests/checkin/run_checkin.py --suite ZW-M890P --phase all`.
The CPU assertions need no PPU:
`c++ -std=c++17 tests/bf16_buffered_policy_test.cpp -o /tmp/bf16-policy-test`.

Raw samples and validation receipts are retained in the private benchmark
workspace under `bf16_buffered_general_20261203/final/`.
Host compatibility changes used by the validation environment are excluded
from the optimization branch.
