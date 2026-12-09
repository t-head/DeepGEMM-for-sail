# Dense projections on Zhenwu M890P

Reference: [DeepGEMM 09e7d8e](https://github.com/deepseek-ai/DeepGEMM/commit/09e7d8e). Operations write preallocated output on the caller’s current device and stream and return `None`. Inputs and writable buffers must respect the documented aliasing rules.

## `bf16_gemm_nt` and transpose variants

Accept independent contiguous row bias `[1,N]` with the output dtype on Zhenwu M890P. Exact `C=D` retains accumulation. Row bias is added in FP32 before output conversion. The PPU entry retains its existing explicit tile configuration argument.

## `experimental.bf16_gemm_nt_with_add_norm_n1024_k2816`

Consumes contiguous BF16 `A[M,2816]`, `B[1024,2816]` and `gamma[1024]`. Updates BF16 `residual[M,1024]` in place, then normalizes the rounded residual with epsilon `1e-6` into disjoint `D[M,1024]`.

## `experimental.bf16_gemm_nt_with_bias_add_norm_n1024_k1024`

Uses K=1024 and contiguous BF16 `bias[1024]`. Adds bias and residual before the single BF16 rounding. The rounded residual is the RMSNorm input.

## `experimental.bf16_gemm_nt_with_swiglu_n5632_k1024`

Consumes BF16 `A[M,1024]` and `B[5632,1024]`. Writes BF16 `D[M,2816]` in gate/up order using `SiLU(gate) * up`. Gate weights occupy the first half of B.

## Dense FP8 GEMM with row bias

On Zhenwu M890P, `fp8_gemm_nt` accepts a contiguous row bias `[1,N]` for E4M3FN inputs. For raw E4M3FN pairs, `fp8_fp4_gemm_nt` and its transpose variants also support this bias and BF16 or FP32 output. The bias has the output dtype. C may be absent or a full addend on the raw entry. Packed UE8M0 factors cover four consecutive K groups per word. Raw FP32 factors are multiplicative. K scale granularities are 32 and 128. The raw entry rejects explicit alpha, custom epilogues and FP8 output.

## Dense FP4 GEMM with row bias

The raw `fp8_fp4_gemm_nt` entry and its transpose variants also accept signed-int8 packed E2M1 operands. An E2M1 operand may be paired with E4M3FN or packed E2M1. Bias shape, output dtype and scale layout follow the raw FP8 contract above. Unsigned-byte prepared weights retain the existing W4FA8 entry.

## `experimental.fp8_gemm_nt_segmented_k256`

Consumes E4M3FN `A[M,S,256]` with strides `(384S,384,1)`, `B[N,256S]` and packed MN-major per-row K32 UE8M0 scales on both sides. Requires `S>0`, writes BF16 `D[M,N]`, and preserves the K32 input contract during internal reblocking and repair.
