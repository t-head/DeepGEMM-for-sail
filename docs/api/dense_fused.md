# BF16 GEMM row bias on Zhenwu M890P

`bf16_gemm_nt(a, b, d, c=bias)` computes `d[m, n] = dot(a[m, :], b[n, :]) + bias[0, n]`. Supply contiguous BF16 matrices `a[M, K]` and `b[N, K]`, and a contiguous output `d[M, N]` in BF16 or FP32.

The row bias must be contiguous, have shape `[1, N]` and the same dtype as `d`, and occupy storage disjoint from `d`. The kernel adds it in FP32 before converting the result to the output dtype. Passing `c=d` retains the existing full-matrix accumulation behavior.
