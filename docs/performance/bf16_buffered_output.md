# General buffered BF16 writeback: validation in progress

The exact M/N/K allowlist has been removed. M is now a runtime parameter,
and the scheduler visits every tile, including partial M/N tiles and both
swizzle-group parities. Tails of up to 192 rows use 48-row warp tiles;
larger tails use 64-row warp tiles with checked stores. Vector stores check
N bounds as well as M bounds.

The current hardware gate remains full 39-CU ZW-M890P. BF16 contiguous,
16-byte aligned A/B/D, positive M, N divisible by 8, and K divisible by 64
with K >= 192 are required. These are implementation validity constraints,
not a list of application shapes. Explicit configs, LUT entries, FP32 output,
C accumulation, CU limits and disable controls retain existing behavior.

Stage count is derived from K: three when the K-tile count is divisible by
three, otherwise four when divisible by four, otherwise three. Complete
rings retain cross-tile prefetch and fragment carry. Incomplete rings drain
the asynchronous copies before writeback and restart at the next output tile.
A change between 48- and 64-row warp geometry reloads fragments from the
prefetched shared tile. Runtime M is no longer overwritten in generated code.

Tests now cover all 256 M remainders, both scheduler group parities,
partial N vectors/tiles, K=192 through K=14336, incomplete rings, multiple
persistent waves, and different M values sharing one N/K JIT binary.

Generalization issues found and addressed: the unrestricted automatic path
passed 322 GPU tests but slowed small-M cases (up to 53% in the initial
performance pass) and a high-K/small-M case (about 3%). Automatic selection
now keeps M<1024, N<256, or K>M on the original selector. This is a broad
performance rule, with no exact-shape allowlist. Set
`DG_BF16_BUFFERED_OUTPUT=2` to test any valid shape independent of this rule;
mode 2 still respects hardware/alignment/LUT/config constraints. Shape tests
use mode 2; automatic performance boundaries have their own tests.

The initial generic schedule also reduced the original target throughput.
The JIT now specializes M>=1024, including M in its compile key. Smaller M
remains dynamic, sharing N/K binaries for the exhaustive tail sweep.
No fixed application dimensions are embedded in the implementation.

Current progress: CPU policy assertions and the initial 322 GPU tests pass.
M specialization alone did not restore the original target speed. A
compile-time tile-geometry choice now retains the original full-then-tail
loop whenever the tail is a standalone scheduler group and the K ring is
complete. Other geometries use the general per-tile loop. Full N tiles omit
unnecessary column predicates. These choices use divisibility/tile geometry,
not application dimensions. Revalidation is pending.

A subsequent run confirmed intermittent missing profiler events even for
buffered short kernels (324/325 tests passed; the failed assertion had no
device events). Route assertions now capture the existing native launcher
diagnostic after a real launch, rather than relying on lossy profiler events.
Full poisoned-output, reference, canary and route checks remain mandatory.

The final kernel schedule restored the target throughput (389.55 and
398.49 TFLOPS in pooled measurements). All K=1024 cases improved. Tiny
fallback API calls showed up to 3.01% latency overhead, so shape eligibility
and automatic selection are now screened before entering the out-of-line
launcher, preserving the cheap legacy path for invalid/unused geometries.
This host-only refinement is awaiting its final validation.
The new general-shape route test fails on the preceding exact-shape build,
as expected. Five additional persistent mixed-tail cases and three boundary
fallback cases have been added. All 309 buffered shape cases and original
contract tests passed. Two fallback tests exposed a profiler limitation:
very short legacy kernels sometimes have only host launch events. These
boundary tests now compare enabled/disabled outputs and FP32 references;
the CPU policy assertions independently verify rejection. Full check-in
and performance validation pending.
The old performance results below describe the preceding exact-shape port;
they are not measurements of this generalization.

---

# M890 BF16 buffered writeback

The automatic BF16 NT overwrite path retains a buffered-writeback strategy for
two application-derived M,N,K shapes on a full 39-CU ZW-M890P:

| M | N | K | Stages / prefetched stages |
|---:|---:|---:|---:|
| 27280 | 14336 | 3072 | 3 / 2 |
| 27280 | 3072 | 14336 | 4 / 3 |

A/B/D must be contiguous and 16-byte aligned, with BF16 output. Explicit
configurations and external LUT entries take precedence. FP32 output, C
accumulation, reduced CU budgets, other shapes and other devices retain their
existing paths. `DG_BF16_BUFFERED_OUTPUT=0` disables the strategy; disabling
BF16 adaptive selection also retains the existing path.

The strategy advances G2S into a spare ring slot, prefetches the next tile
in the final K iterations, and carries its initial register fragments across
the epilogue. Warp-local padded 8x72 BF16 scratch coalesces fragmented output
into uint4 stores. The three-stage plan alternates spare A/B scratch; the
four-stage plan uses one scratch buffer. The 144-row M tail uses 48-row warp
tiles, retaining all 512 threads in pipeline and release barriers. Only the
input producer waits for scratch release. FP32 accumulation and BF16 rounding
are preserved.

The implementation reuses the original copy/MMA atoms, fragment-load helpers,
scheduler, kernel parameter layout and shared-memory allocation. Its device
schedule and host launcher are isolated. The original dense dispatcher,
legacy runtime, shortcut-key type and all existing device headers are
unchanged. There is no new public GEMM interface or shared compiler change.

A separate JIT runtime is required: `LaunchRuntime` caches one include hash
per derived runtime, so its include graph must remain invariant. The
call-order regression test verifies separate hashes for the legacy and
buffered includes, with identical cache keys in normal-first and
buffered-first processes. The host/device Params size is checked at JIT
compile time. Rejected experimental switches are omitted.

## Validation

Measured against upstream `b6f7505b31ec258811600e11f50ad61d4b88b9c2` on M890,
SDK 2.2.0-663c22, Torch 2.11.0. Warm API event medians pool 402 unfiltered
single-launch samples from two 201-sample processes per version, in reversed
process order, with a fixed CPU affinity and ten warmups:

| M,N,K | Baseline TFLOPS | Buffered TFLOPS | Throughput gain |
|---|---:|---:|---:|
| 27280,14336,3072 | 357.23 | 389.55 | 9.05% |
| 27280,3072,14336 | 389.81 | 398.76 | 2.29% |

Alternating inputs with a synchronized 1 GiB read-eviction pass gives
389.31 / 398.49 TFLOPS. Eviction is outside the event interval and is not
hardware L2 invalidation. Metrics cover the BF16 GEMM API call.

All 274 M890 functional check-in cases and all three script checks pass.
Ten targeted tests cover full-output overwrite/canaries, bitwise BF16
agreement, changed-input graph replay, streams, FP32/scalar-output bypass,
explicit/LUT configurations, CU limits, disable controls and JIT call order.
The 25-case performance sweep includes nearby shapes and three K=1024 cases,
with 328 poisoned full-output/reference checks. Maximum relative L2 error
is 0.000466653 against row-chunked FP32 references with TF32 disabled.

K=1024 latency differences are within 0.14%. The largest measured off-target
latency increase is 0.83%; unchanged kernels and cache entries are retained.
These bounds describe this sweep, rather than a guarantee of identical
wall-clock timing on every system. Host compatibility adjustments used by
the validation environment are separate from this optimization.

Run `python -P -m pytest -q tests/test_bf16_buffered_output.py` with the built
package selected, or use `tests/checkin/run_checkin.py --suite ZW-M890P`.
The CPU policy test can be compiled independently:
`c++ -std=c++17 tests/bf16_buffered_policy_test.cpp -o /tmp/bf16-policy-test`.
