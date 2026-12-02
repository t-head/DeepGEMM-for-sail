# Dense projections on M890

Reference revision: [deepseek-ai/DeepGEMM 09e7d8e](https://github.com/deepseek-ai/DeepGEMM/commit/09e7d8e).
Inputs, outputs and temporary allocations use the caller's current PPU and stream.
All functions write preallocated outputs and return `None`.

| API | Inputs and outputs |
| --- | --- |
| `bf16_gemm_nt(a,b,d,c=bias)` | BF16 A[M,K], B[N,K]. Independent contiguous bias[1,N] and D[M,N] share BF16 or FP32 dtype. Exact C=D retains accumulation, including M=1. The existing PPU NT layout restrictions apply. |
| `fp8_fp4_gemm_nt(a,b,d,c=bias,recipe=(1,1,32))` | Raw K-major E4M3FN or byte-packed E2M1 data and scales in (values,SF) pairs. FP4 uses signed int8 storage with two K-adjacent values per byte, low nibble first. C may be absent, a row bias or a full addend. D may be BF16 or FP32. |
| `experimental.bf16_gemm_nt_with_add_norm_n1024_k2816(a,b,gamma,residual,d)` | Contiguous BF16 A[M,2816], B[1024,2816], gamma[1024], residual and D[M,1024]. |
| `experimental.bf16_gemm_nt_with_bias_add_norm_n1024_k1024(a,b,bias,gamma,residual,d)` | The same with K=1024 and a BF16 column-wise bias of length 1024. |
| `experimental.bf16_gemm_nt_with_swiglu_n5632_k1024(a,b,d)` | BF16 A[M,1024], B[5632,1024], D[M,2816]. Gate weights occupy the first half of B. |
| `experimental.fp8_gemm_nt_segmented_k256(a,b,d)` | E4M3FN A[M,S,256] with strides (384S,384,1), E4M3FN B[N,256S] and BF16 D[M,N]. Both SF inputs are MN-major packed int32 per 32 elements of K. |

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

The two RMSNorm projections use the existing PPU BF16 GEMM with an FP32
intermediate and a second kernel. That kernel first adds the optional bias
and old residual, rounds once to BF16, and writes residual in place. It
computes the RMS from the rounded row with epsilon 1e-6 and scales by gamma.
SwiGLU uses the same FP32 projection path and applies SiLU(gate) times up
before conversion to BF16. These PPU implementations allocate an FP32
projection buffer. The raw and segmented paths instead use 16x16x32 E4M3
MMA with per-block scaling. Packed E2M1 values are exactly recoded to E4M3.
The segmented operand is addressed directly using the physical pitch.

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
