# Dense GEMM and projection epilogues on Zhenwu M890P

Place all tensors on the current device and preallocate the outputs. Keep all buffers available until the
current stream finishes. Each call writes its outputs in place and returns `None`.

## BF16 dense GEMM with row bias

`bf16_gemm_nt(a, b, d, c=bias)` computes `d = a @ b.T + bias`.
Pass BF16 `a[M, K]` and `b[N, K]`, and a contiguous BF16 or FP32 `d[M, N]`.
The read-only `bias[1, N]` must be contiguous, match the dtype of `d`, and
be disjoint from `d`, even when `M = 1`. The addition runs in FP32
before conversion to the output dtype.

Row bias is supported only by `bf16_gemm_nt` with contiguous inputs.
The optional `configs` argument can be used to override the automatically
selected tile configuration.

You can also omit `c`, pass a full `c[M, N]`, or set `c=d` to accumulate in place.
Partial overlap between `c` and `d` is invalid.
