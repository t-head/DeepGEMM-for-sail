# Dense projections on Zhenwu M890P

Reference: [DeepGEMM 09e7d8e](https://github.com/deepseek-ai/DeepGEMM/commit/09e7d8e). Operations write preallocated output on the caller’s current device and stream and return `None`. Inputs and writable buffers must respect the documented aliasing rules.

## `bf16_gemm_nt` with row bias

`bf16_gemm_nt(a, b, d, c=bias)` computes `d[m, n] = dot(a[m, :], b[n, :]) + bias[0, n]`. Supply contiguous BF16 matrices `a[M, K]` and `b[N, K]`, and a contiguous output `d[M, N]` in BF16 or FP32.

The row bias must be contiguous, have shape `[1, N]` and the same dtype as `d`, and occupy storage disjoint from `d`. The kernel adds it in FP32 before converting the result to the output dtype. Passing `c=d` retains the existing full-matrix accumulation behavior.

## `experimental.bf16_gemm_nt_with_add_norm_n1024_k2816`

Consumes contiguous BF16 `A[M,2816]`, `B[1024,2816]` and `gamma[1024]`. Updates BF16 `residual[M,1024]` in place, then normalizes the rounded residual with epsilon `1e-6` into disjoint `D[M,1024]`.

## `experimental.bf16_gemm_nt_with_bias_add_norm_n1024_k1024`

Uses K=1024 and contiguous BF16 `bias[1024]`. Adds bias and residual before the single BF16 rounding. The rounded residual is the RMSNorm input.

## `experimental.bf16_gemm_nt_with_swiglu_n5632_k1024`

Consumes BF16 `A[M,1024]` and `B[5632,1024]`. Writes BF16 `D[M,2816]` in gate/up order using `SiLU(gate) * up`. Gate weights occupy the first half of B.
