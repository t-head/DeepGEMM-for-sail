# Dense projections on Zhenwu M890P

Reference: [DeepGEMM 09e7d8e](https://github.com/deepseek-ai/DeepGEMM/commit/09e7d8e). Operations write preallocated output on the caller’s current device and stream and return `None`. Inputs and writable buffers must respect the documented aliasing rules.

## `bf16_gemm_nt` with row bias

`bf16_gemm_nt(a, b, d, c=bias)` computes `d[m, n] = dot(a[m, :], b[n, :]) + bias[0, n]`. Supply contiguous BF16 matrices `a[M, K]` and `b[N, K]`, and a contiguous output `d[M, N]` in BF16 or FP32.

The row bias must be contiguous, have shape `[1, N]` and the same dtype as `d`, and occupy storage disjoint from `d`. The kernel adds it in FP32 before converting the result to the output dtype. Passing `c=d` retains the existing full-matrix accumulation behavior.

## `experimental.bf16_gemm_nt_with_add_norm`

Consumes contiguous BF16 `A[M,2816]`, `B[1024,2816]` and `gamma[1024]`. Updates BF16 `residual[M,1024]` in place, then normalizes the rounded residual with epsilon `1e-6` into disjoint `D[M,1024]`.

## `experimental.bf16_gemm_nt_with_bias_add_norm`

Uses K=1024 and contiguous BF16 `bias[1024]`. Adds bias and residual before the single BF16 rounding. The rounded residual is the RMSNorm input.

## `experimental.bf16_gemm_nt_with_swiglu`

Consumes BF16 `A[M,1024]` and `B[5632,1024]`. Writes BF16 `D[M,2816]` in gate/up order using `SiLU(gate) * up`. Gate weights occupy the first half of B.

## Dense FP8 GEMM with row bias

On Zhenwu M890P, `fp8_gemm_nt` accepts a contiguous row bias `[1,N]` for E4M3FN inputs. For raw E4M3FN pairs, `fp8_fp4_gemm_nt` and its transpose variants also support this bias and BF16 or FP32 output. The bias has the output dtype. C may be absent or a full addend on the raw entry. Packed UE8M0 factors cover four consecutive K groups per word. Raw FP32 factors are multiplicative. K scale granularities are 32 and 128. The raw entry rejects explicit alpha, custom epilogues and FP8 output.

## Dense FP4 GEMM with row bias

The raw `fp8_fp4_gemm_nt` entry and its transpose variants also accept signed-int8 packed E2M1 operands. An E2M1 operand may be paired with E4M3FN or packed E2M1. Bias shape, output dtype and scale layout follow the raw FP8 contract above. Unsigned-byte prepared weights retain the existing W4FA8 entry.

## `experimental.fp8_gemm_nt_segmented_k256`

On Zhenwu M890P, pass `a=(A, scale_a)` and `b=(B, scale_b)` with E4M3FN
`A[M,S,256]` at strides `(384*S,384,1)`, contiguous `B[N,256*S]`, and FP32
scales. The operator writes the scaled NT product into contiguous BF16
`D[M,N]`. Quantization is selected by the two scale shapes.

| Quantization | `scale_a` | `scale_b` | Scale coverage |
| --- | --- | --- | --- |
| Block-wise | `[M,K/128]` | `[ceil(N/128),K/128]` | A uses 1 × 128 blocks. B uses 128 × 128 blocks. |
| Channel-wise | `[M,1]` | `[N,1]` | One scale per row over all of K. |

The operator can load A directly from its segmented layout when the base
address is aligned to 128 bytes and the GEMM's K tile fits evenly within a
segment. A single segment only requires the physical row stride. The direct
path reuses the FP8 GEMM's scale processing, MMA and output stage. Inputs
that miss the direct-load conditions are compacted before running
`fp8_gemm_nt`. Pass contiguous B scales and contiguous A scales for
channel-wise quantization.
