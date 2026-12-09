# Dense projections on M890

Reference revision: [deepseek-ai/DeepGEMM 09e7d8e](https://github.com/deepseek-ai/DeepGEMM/commit/09e7d8e).
Inputs, outputs and temporary allocations use the caller's current PPU and stream.
GEMM functions write preallocated outputs and return `None`. The explicit
weight preparation API returns a caller-owned pair of tensors.

| API | Inputs and outputs |
| --- | --- |
| `bf16_gemm_nt(a,b,d,c=bias)` | BF16 A[M,K], B[N,K]. Independent contiguous bias[1,N] and D[M,N] share BF16 or FP32 dtype. Exact C=D retains accumulation, including M=1. Independent row bias accepts K-major and dense MN-major operands on PPU 1.5. |
| `fp8_fp4_gemm_nt(a,b,d,c=bias,recipe=(1,1,32))` | Raw K-major or dense MN-major E4M3FN or byte-packed E2M1 data and scales in (values,SF) pairs. FP4 uses signed int8 storage with two adjacent values on the contiguous axis per byte, low nibble first. C may be absent, a row bias or a full addend. D may be BF16 or FP32. |
| `experimental.bf16_gemm_nt_with_add_norm_n1024_k2816(a,b,gamma,residual,d)` | Contiguous BF16 A[M,2816], B[1024,2816], gamma[1024], residual and D[M,1024]. |
| `experimental.bf16_gemm_nt_with_bias_add_norm_n1024_k1024(a,b,bias,gamma,residual,d)` | The same with K=1024 and a BF16 column-wise bias of length 1024. |
| `experimental.bf16_gemm_nt_with_swiglu_n5632_k1024(a,b,d)` | BF16 A[M,1024], B[5632,1024], D[M,2816]. Gate weights occupy the first half of B. |
| `experimental.fp8_gemm_nt_segmented_k256(a,b,d)` | E4M3FN A[M,S,256] with strides (384S,384,1), E4M3FN B[N,256S] and BF16 D[M,N]. Both SF inputs are MN-major packed int32 per 32 elements of K. |
| `experimental.fp8_gemm_nt_segmented_k256_fused(a,b,d,configs=None)` | Explicit candidate using the same segmented data and scale semantics. Without configs, a documented architecture cost model chooses native K32 or the ordinary prepared/direct family. Explicit configs force native K32. Requires N%128=0, contiguous B/D, and 16-byte aligned operands/output. Optional configuration uses the standard FP8 GEMM tuple and requires block K=128. |
| `experimental.prepare_scaled_weight_nt(b)` | Explicitly converts a static raw E4M3FN or E2M1 K-major B and packed per-row K32 UE8M0 scales into `(BF16_B[N,K], unsafe_rows[N])`. The caller owns both outputs. Requires N%64=0, K%128=0 and aligned input rows. |
| `experimental.fp8_fp4_gemm_nt_prepacked(a,b,prepacked_b,d,c=None,segmented=False)` | Uses the explicit converted B and exceptional-row flags, while retaining original B and scales for exact exceptional-tile repair. A and B use packed per-row K32 UE8M0 scales; D is BF16 or FP32 and optional C is a disjoint contiguous row bias. `segmented=True` uses the segmented A layout and BF16 output without C. M<4 follows the original direct path. |

The three-argument positional call selects the raw path for E4M3 or packed
int8 weights and the existing W4FA8 path for prepared uint8 weights. The
legacy configs and inv_scale keywords remain available. The raw path accepts K
multiples of 32. A joint recipe specifies row, column and K scale granularities.
On PPU 1.5 the existing `fp8_gemm_nt` spelling also accepts a row bias with
E4M3 inputs. It recognizes the legacy FP32 per-token scales as well as block
scales. The row-bias kernel selects its own tile.
Alternatively pass both `recipe_a=(rows_a,k_a)` and `recipe_b=(rows_b,k_b)`.
The supported K granularities are 32 and 128. Raw FP32 scales are
multiplicative. The packed layout contains four UE8M0 exponents per int32;
row stride is one (except the singleton case), column stride is at least the
row count and a multiple of four. The segmented interface requires S>0.
Independent output storage is required except exact C=D dense accumulation.
Explicit alpha, custom epilogues and FP8 output are outside the raw API.

The explicit prepacked API is a separate M890 integration contract; upstream
DeepGEMM 09e7d8e has no matching weight-lifetime parameter on these entries.
Prepare once after model loading or each weight/scale update. The caller must
keep the original B pair and both returned tensors alive until all calls and
graph replays that use them finish. Repreparation is required after mutating
either raw B tensor. The prepacked BF16 copy occupies `2*N*K` bytes and the
exceptional-row flags `N` bytes in addition to the original B. A is prepared
afresh on each call. The API never caches raw-data-dependent results
implicitly; CUDA graph replay uses the supplied B, scales, converted B and
flags at their captured addresses. If input contents change without a new
preparation, results are outside this API's contract.

The ordinary raw API supports arbitrary K32 row scales, more output layouts,
full-sized addends and in-place C=D. Those remain on the ordinary API.
The prepacked entry intentionally requires packed per-row UE8M0 K32 scales,
K-major input, N%64=0, K%128=0, aligned contiguous output, and a disjoint
aligned row bias if C is present. It rejects unsupported combinations rather
than silently dropping C or ignoring the scale format. For M=1–3, validation
still runs but computation uses the original direct low-bit kernel because a
BF16 GEMM launch costs more than it saves at that row count in measured
wide-N cases. The preparation cost is separate from subsequent call timing.

On PPU 1.5, dense BF16 NT with an independent row bias adds the bias to
the FP32 accumulator in the tensor GEMM epilogue for M>2 and N>1, and in
the SIMT GEMV store for covered full-budget M=1 shapes. Explicit configs,
full-size C, exact C=D and other uncovered cases retain the existing
FP32-product/addend path.

For the fixed N=1024 norm projections, aligned residual, gamma and output
enable two steps. First, the projection adds the optional column bias and
old residual to the FP32 accumulator and writes the result to residual with
one BF16 rounding. Second, one CTA per row loads that rounded value,
reduces its squared norm and applies gamma with epsilon 1e-6. This removes
the FP32 projection buffer for covered full-budget M=1 GEMVs and larger
aligned batches. For M>=16 with aligned vectors (including any bias),
a separate FP32 projection has a shorter GEMM epilogue. A 256-thread row
CTA consumes its float4 output, updates residual and normalizes the saved
BF16 values. The other uncovered shapes and alignments keep the general
FP32 projection path.
For aligned SwiGLU with M>=16, the dual-B mainloop loads an A tile once,
accumulates the two halves of B in separate FP32 fragments, and writes
SiLU(gate) times up to BF16 in the same launch. Smaller shapes use a
separate projection and activation.

Raw and segmented inputs share the same independent K32 scale semantics.
For one output row, four warps cooperate on 16 columns and split the K128
chunks. E4M3 uses a K32 MMA. Aligned E2M1 pairs can go directly into the MX
instruction. Padded segmented inputs address the 256 payload bytes at each
384-byte pitch.

For M>=64, N divisible by 64, K divisible by 32 and aligned input rows,
one preparation launch handles both operands. The packed per-row K32 case
has specialized scale loads. Other scale layouts use their declared row
and K granularity, including block scales and raw FP32 factors. MN-major
E4M3 and E2M1 use a 64x64 shared-memory transpose on word-aligned
input whose dimensions permit whole words. Each aligned load contains
four E4M3 or eight E2M1 rows. Each store packs four or eight consecutive K
positions. Byte and nibble paths cover other layouts before preparation. With a contiguous,
16-byte-aligned output and a distinct aligned row bias (or no addend),
E4M3, mixed and E2M1 pairs expand into stream-local BF16 matrices. Finite E4M3
and E2M1 values multiplied by a power of two remain exact within the
guarded exponent interval. The BF16 tensor GEMM accumulates in FP32 and
adds the row bias before the output conversion. Two byte permutations expand four E2M1 nibbles into exact E4M3
values before the pairwise conversion. No operand cache is retained across calls.

In the single-row E2M1 path, two masked native K64 instructions start
from zero and their independent K32 results are added explicitly in FP32.
A long native accumulator can drift even with normal FP32 products.
At K=3072, a single term of 2^31 followed by 3040 negative unit terms
must round to 2^31 in BF16. Carrying the tensor accumulator across K32
returned 2130706432 in a batched kernel. Using the prepared BF16 input
path for batches also handles this case without a separate scale scan.

Preparation checks each operand using its format and the actual K.
Let h = floor((127 - ceil(log2(K))) / 2). An unbiased scale exponent is
safe in [-54, h-9] for E4M3 and [-62, h-3] for E2M1. For K=3072 those
intervals are [-54,48] and [-62,54]. The smallest nonzero scaled input
is at least 2^-63. The largest is below 2^h because the format maxima
are 448 and 6. Products stay normal and the sum of absolute values stays
below 2^127. Finite scaled inputs are exact in BF16. An out-of-range
scale marks its row for checking, as does any raw FP32 factor outside the certified positive powers of two.
A second device check handles 64 columns and up to 512 rows per CTA. Tiles
that touch marked rows are recomputed from the original inputs with the
full K32 scale semantics, including UE8M0 zero and NaN encodings.
There is no host-side scalar read or synchronization. Exact C=D, strided
outputs, non-vector-aligned storage and uncovered
dimensions retain their general kernels.

Run `python -m pytest -q tests/test_dense_fused.py` for numerical checks.
`python tests/test_dense_fused.py --m 1 128 512` additionally reports eager,
warm-cache event times and useful logical byte/FLOP rates. Residual is reset
outside the timed interval. Count both residual reads and writes. Internal
workspace traffic, padding and scale prepacking are excluded from useful
bytes. For utilization divide the measured rates by the relevant device
peaks and report the board, denominators and measurement method together.

For hardware counters, profile a single entry of the benchmark's `SHAPES`
list (indices 0 through 7). The capture encloses all kernels in one call.

```sh
acu --profile-from-start off --cache-control none --clock-control none \
  --metrics ppu__time_duration.sum,cu__we_pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,ppu__dram_throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,dram__bytes_write.sum \
  -o add_norm_m512 python tests/test_dense_fused.py --profile-case 1 --m 512
acu --import add_norm_m512.acurep --csv --page raw
```

Weight per-kernel percentages by kernel duration to summarize a multi-kernel
call. Report Tensor-pipeline activity separately from useful GEMM FLOP/s
divided by a declared arithmetic peak.

With deterministic algorithms enabled, the three fixed-size BF16 projections
use a common K accumulation order and row epilogue for the full batch, every
prefix, and shifted storage. A fixed 128x128x64 CTA, 64x32 warp tile and
two pipeline stages preserve the accumulation order. Norm uses identical
arithmetic for aligned vector and unaligned scalar accesses. SwiGLU writes
the dual-B activation directly. The ordinary performance path may use a
different tile or epilogue.

To replay the scoped upstream SM100 cases on PPU 1.5, use a separate checkout
of the reference revision above. The runner uses its actual normal generators
and experimental test bodies. Device events time the full public API, including
any layout conversion. The output contains a JSON record per case.

```sh
PYTHONPATH=. python3 tests/bench_upstream_dense.py --upstream /path/to/DeepGEMM \
    --time-prefixes --contracts --strict
```

The [same-device event results](../performance/dense_fused_upstream_m890p2.csv)
contain all three round medians of the full API (three warmups and nine
samples per round) for each of 210 standard cases and 41 deterministic
calls. The baseline is `ae6e610`. Empty baseline fields identify inputs
that the old public API rejected. Nine of its prefix comparison assertions
failed, so the old deterministic times include incorrect results.
On this 39-CU M890P2, path TFU uses 415.3 TFLOP/s for BF16 and 830.6 TFLOP/s
for single-row quantized E4M3-equivalent work. Logical MBU uses 3276.8 GB/s,
recovered from ACU DRAM byte counts, duration and throughput percentages.

### Native segmented K32 candidate

When the native family is selected, `fp8_gemm_nt_segmented_k256_fused` expands only the packed scale metadata.
A scales are MN-major with a four-row aligned pitch; B scales are K-major.
The FP8 operands remain in their original storage. The GEMM addresses A's
K128 payload tiles as physical tiles `0,1,3,4,...`, skipping every 128-byte
hole. Each K32 partial result is scaled as `(partial * scaleA) * scaleB`
before accumulation, including UE8M0 code 0 (`2**-127`) and code 255 (NaN).
There is no tensor-address cache, and graph replay observes changed inputs
and scales.

The mainloop keeps the scale read stage fixed until the final K32 group of
the current K128 tile has been consumed. A/B may already have advanced their
next-stage reader at that point. The tracked Actlize override supplies this
fix without changing the pinned submodule; its file contents are included
in the JIT signature so editing it invalidates compiled kernels.

The entry point remains explicit because the measured full-specification
candidate does not yet meet the B200 comparison gates and regresses some
compute-bound cases relative to the existing path. It does not alter the
selection made by `fp8_gemm_nt_segmented_k256`. Tests in
`tests/test_segmented_k32_fused.py` cover scale-stage transitions, all UE8M0
pairs, all FP8 encodings, multiple warp/stage geometries, and graph replay.
With explicit `configs`, the requested native K32 geometry is used. Without
`configs`, the validated 39-CU M890P2 configuration compares two transparent
cost estimates. Other CU budgets and M<=16 retain the ordinary implementation.
Let F=2MNK FLOP, W=(M+N)K input bytes, and O=2MN output bytes. In consistent
units, the model is:

```
Tnative = 5W/(32 BW) + max(F/Ppromotion, (1.125W+O)/BW)
Tprepared = 3W/BW + max(F/Pbf16, (2W+O)/BW)
BW = 3276 GB/s
Ppromotion = 207.6672 TFLOP/s
Pbf16 = 415.3344 TFLOP/s
```

These are architectural rates at nominal 1300 MHz, not timings fitted to
individual shapes. Metadata expansion reads one exponent byte and writes one
FP32 value per 32 input elements. BF16 preparation reads FP8 and writes BF16.
The estimates omit launch, cache and padding effects and do not guarantee a
per-case latency. When native has the lower estimate, M<128 uses
(BM,BN,BK)=(32,64,128), (WM,WN)=(16,32); larger M uses (64,128,128), (32,32).
Both use three stages. Neither model nor geometry consults a timing LUT.

The ordinary segmented entry keeps its existing bitwise comparison with the
ordinary dense implementation. The explicit fused entry permits the native
FP8 accumulation order and is checked against independent FP32/FP64 references
with the existing error tolerance; bitwise equality with the BF16 prepared
implementation is not promised. A proposed automatic change to the ordinary
entry failed its bitwise regression assertion and was rejected. The assertion
was not relaxed. The default fused-family selection and graph replay are also
covered in `tests/test_segmented_k32_dispatch.py`.

The full-manifest replay script supplies its stated native geometries explicitly.

The native K32 candidate prepares a 32-row by 64-scale metadata tile per
CTA. For B, each warp first reads eight adjacent packed row words across
four K groups. One warp shuffle transposes those words, then each lane
decodes four UE8M0 bytes and writes a contiguous 16-byte vector. A keeps
its MN-major layout with coalesced row stores. No shared-memory transpose
or CTA barrier is needed in this metadata kernel. Tail words remain guarded,
and codes 0 / 255 still decode to 2^-127 / NaN. The GEMM's per-K32 scale
order and original segmented FP8 storage are unchanged.

The explicit default-selector replay is `tests/bench_segmented_explicit_auto.py`.
[Recorded validation](../performance/segmented_k32_explicit_auto.json) covers
66 strict tests, all 181 dense regressions and the unchanged 3,129-case manifest.
Full-manifest checks sample three output rows and up to ten columns; strict
small cases check complete outputs. On the same 39-CU card, the mean per-case
ordinary/explicit latency ratio is 1.1479, with a maximum 2.33% latency
regression and no regressions above 5%. The corresponding B200 ratios remain
0.6011 for folded latency, 0.6222 for compute-bound TFU and 0.5444 for
memory-bound MBU; 147 memory-bound cases are below 0.30. This is incremental
progress, not satisfaction of the B200 acceptance criteria.

`tests/test_segmented_k32_cancellation.py` adds twelve full-output checks with
a large positive K32 dot, a small positive dot, and a cancelling negative dot.
The reference adds the three dots in FP32, including the case where FP32
itself rounds away the smallest term. Carrying C through a long native FP8
MMA sequence fails eleven of these inputs; an exact input rebase alone does
not fix this accumulator behavior. The published per-K32 implementation
passes all twelve. Long native-accumulator rebasing prototypes remain rejected.
