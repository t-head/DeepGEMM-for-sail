# Dense GEMM and projection epilogues on Zhenwu M890P

Place all tensors on the current device and preallocate the outputs. Keep all buffers available until the
current stream finishes. Each call writes its outputs in place and returns `None`.

## BF16 dense GEMM with row bias

`bf16_gemm_nt(a, b, d, c=bias)` computes `d = a @ b.T + bias`.
Pass BF16 `a[M, K]` and `b[N, K]`, and a contiguous BF16 or FP32 `d[M, N]`.
The read-only `bias[1, N]` must be contiguous, match the dtype of `d`, and
be disjoint from `d`, even when `M = 1`. The addition runs in FP32
before conversion to the output dtype.

The NN, TN and TT entry points also accept the same bias row. Each uses
the [packed input layouts](../../README.md#normal-dense-gemms-non-grouped)
of its corresponding GEMM and broadcasts the bias across the M output rows.
The optional `configs` argument can be used to override the automatically
selected tile configuration.

You can also omit `c`, pass a full `c[M, N]`, or set `c=d` to accumulate in place.
Partial overlap between `c` and `d` is invalid.

## BF16 GEMM with residual add and RMSNorm

`experimental.bf16_gemm_nt_with_add_norm(a, b, gamma, residual, d)` takes
`a[M, 2816]`, `b[1024, 2816]`, and 1024 weights in `gamma`.
It updates `residual[M, 1024]` in place with `a @ b.T + residual`, then applies
RMSNorm to the rounded BF16 residual with `gamma` and `epsilon = 1e-6`.
It writes the result to `d[M, 1024]`.

All tensors must be contiguous BF16. Resolve lazy negative views before calling.
Keep `residual` and `d` disjoint from each other and all inputs.
Restore the initial residual before repeating the same calculation.
`M = 0` performs no work.

## BF16 GEMM with bias, residual add and RMSNorm

`experimental.bf16_gemm_nt_with_bias_add_norm(a, b, bias, gamma, residual, d)`
takes `a[M, 1024]`, `b[1024, 1024]`, and a read-only BF16 `bias` with 1024 elements.
The operator adds the bias and residual to the FP32 projection in that order,
then rounds once to BF16. For buffer requirements and normalization, see
[`bf16_gemm_nt_with_add_norm`](#bf16-gemm-with-residual-add-and-rmsnorm).

## BF16 GEMM with SwiGLU

`experimental.bf16_gemm_nt_with_swiglu(a, b, d)` takes `a[M, 1024]` and
`b[5632, 1024]`. The first 2816 rows of `b` form the gate projection and the
remaining rows form the up projection. Both projections and `SiLU(gate) * up`
run in FP32 before conversion to BF16 `d[M, 2816]`.

Use contiguous BF16 tensors and keep `d` disjoint from both inputs.
Resolve lazy negative views before calling. `M = 0` performs no work.

## Dense FP8 GEMM with row bias

`fp8_gemm_nt((a, sa), (b, sb), d, c=bias)` takes E4M3FN `a[M, K]` and
`b[N, K]`, with `K` a multiple of 32. The contiguous `bias[1, N]` must match
the BF16 or FP32 dtype of `d[M, N]` and be disjoint from it. Omit `configs` when using row bias.

Use FP32 scales for both operands.

| Scheme | A scales | B scales | Recipe |
| --- | --- | --- | --- |
| Blockwise | `[M, ceil(K/128)]` | `[ceil(N/128), ceil(K/128)]` | Omit or pass `recipe=(1, 128, 128)` |
| Channelwise | `[M, 1]` | `[N, 1]` | Omit all recipe arguments |

## Segmented FP8 GEMM

`experimental.fp8_gemm_nt_segmented_k((a, sa), (b, sb), d)` and its alias
`experimental.fp8_gemm_nt_segmented_k256` compute one NT product across
`S > 0` segments. Use E4M3FN `a[M, S, 256]` with strides `(S * 384, 384, 1)`
and E4M3FN `b[N, K]`. The 128-byte gaps in `a` are excluded from both
`K = 256 * S` and the scale indices.

Use BF16 `d[M, N]` disjoint from all inputs. Both `b` and `d` require unit
inner stride and allow row padding. The call does no work if `M = 0` or `N = 0`.

Use the same FP32 scale scheme for both operands.

| Scheme | A scales | B scales | Contiguous scales required |
| --- | --- | --- | --- |
| Blockwise | `[M, K/128]` | `[ceil(N/128), K/128]` | B |
| Channelwise | `[M, 1]` | `[N, 1]` | A and B |
