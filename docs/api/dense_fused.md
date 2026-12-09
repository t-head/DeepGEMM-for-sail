# Dense GEMM and projection epilogues on Zhenwu M890P

The upstream reference for these entries is [DeepGEMM 09e7d8e](https://github.com/deepseek-ai/DeepGEMM/commit/09e7d8e). Callers allocate the output and keep all input and output buffers available until the work on the current stream completes. The calls write their designated outputs and return `None`.

## BF16 dense GEMM with row bias

`bf16_gemm_nt(a, b, d, c=bias)` accepts contiguous BF16 `a[M,K]` and `b[N,K]` and contiguous BF16 or FP32 `d[M,N]`. A contiguous `bias[1,N]` uses the output dtype, is read-only, and is disjoint from `d`. The epilogue adds the broadcast bias in FP32 before the output conversion. The same contract applies at `M=1`. The existing `c=None`, full-size `c[M,N]`, and exact `c=d` contracts are preserved. Partial output overlap is rejected.

The existing PPU BF16 tile override remains available through `configs`. It is separate from the upstream interface and follows the underlying PPU kernel's tile and alignment constraints. The default row-bias path is accessible through the same NT call. NN, TN and TT are not row-bias entry points on this backend. `DenseFused` workload export records the NT output dtype and shape. Explicit tile overrides and expanded zero-stride full-size C views are marked non-replayable.

## BF16 GEMM with residual add and RMSNorm

`experimental.bf16_gemm_nt_with_add_norm(a, b, gamma, residual, d)` uses BF16 inputs `a[M,2816]`, `b[1024,2816]`, and a 1024-element BF16 `gamma`. It overwrites `residual[M,1024]` in BF16 with the projection plus the initial residual and writes `d[M,1024] = RMSNorm(residual) * gamma` using epsilon `1e-6`. The RMS uses the rounded BF16 residual. All tensors are contiguous, on the caller's current device, and both writable buffers must be disjoint from each other and from all inputs. Empty M performs no work. Each replay must supply the intended initial residual.

The upstream entry encodes `N1024_K2816` in its name. Callers migrating an upstream fixed-name or GPU-specific capability check must use the PPU experimental name above and select it on Zhenwu M890P. Workload dumps capture shape and variant. They recreate operands and do not preserve actual values, storage offsets, or a caller's CU budget.

## BF16 GEMM with bias, residual add and RMSNorm

`experimental.bf16_gemm_nt_with_bias_add_norm(a, b, bias, gamma, residual, d)` uses `a[M,1024]`, `b[1024,1024]`, and a read-only 1024-element BF16 bias. Bias is added to the FP32 projection before adding the initial residual and rounding once to BF16. The remainder of the output, aliasing, stream and replay contracts matches the no-bias entry. The upstream fixed-shape name includes `N1024_K1024`.

## BF16 GEMM with SwiGLU

`experimental.bf16_gemm_nt_with_swiglu(a, b, d)` consumes contiguous BF16 `a[M,1024]` and `b[5632,1024]`. The first 2816 weight rows are the gate and the second 2816 are the up projection. The output `d[M,2816]` is contiguous BF16, preallocated and disjoint from both inputs. Both accumulations and the SwiGLU operation are FP32 before writing BF16. The same call handles misaligned contiguous storage using the scalar-load kernel. Empty M performs no work. The upstream fixed-shape entry names the 5632 weight rows and K1024 explicitly.

## Dense FP8 GEMM with row bias

On Zhenwu M890P, `fp8_gemm_nt` accepts a contiguous independent `c[1,N]` for E4M3FN inputs. The raw `fp8_fp4_gemm_nt` entry in this layer accepts E4M3FN `(values, scales)` pairs and supports row bias, full C, or no C. The output and C share BF16 or FP32 dtype. The only supported raw alpha and epilogue are their defaults. The Python NN/TN/TT wrappers convert the logical layouts to NT before executing.

For FP8 × FP8 row bias, both scales must be FP32. Blockwise uses A scales
`[M, ceil(K/128)]` and B scales `[ceil(N/128), ceil(K/128)]` with the
default recipe or `recipe=(1, 128, 128)`. Channelwise uses `[M, 1]` and
`[N, 1]` with the recipe arguments omitted. These same restrictions apply
to FP8 pairs passed through the raw entry and its layout wrappers.

Raw calls with no C or a full C retain K32 and K128 groups with packed UE8M0
or FP32 scales. A shared recipe specifies (A rows, B rows, K elements), and
per-operand recipes specify (rows, K elements).

A `DenseFused` record includes the two scale encodings and group sizes, the logical shape, output dtype, and the presence of row bias. Replay generates synthetic operands for dense K-major inputs. Full C, exact aliasing, strided operands and outputs, and MN-major repacking require separate tests. FP32 scale tensors must describe the logical quantized values. Any upstream-compatible caller must select the PPU-supported recipe and dtype combination.

## Segmented FP8 GEMM

`experimental.fp8_gemm_nt_segmented_k256((a, sa), (b, sb), d)` and `experimental.fp8_gemm_nt_segmented_k` compute one NT product over all S segments, with S > 0 and K = 256 × S. E4M3FN A has shape `[M, S, 256]` and strides `(S * 384, 384, 1)`. Each segment contributes 256 values. The 128-byte gaps do not contribute to K or the scale indices.

E4M3FN B has shape `[N, K]`. The caller supplies a BF16 output D of shape `[M, N]` disjoint from all inputs. B and D have unit inner stride and may have row padding. Empty M or N performs no work.

Both operands use the same scale scheme.

| Scheme | A scale shape | B scale shape | Layout |
| --- | --- | --- | --- |
| Block-wise | `[M, K/128]` | `[ceil(N/128), K/128]` | FP32. B shares a scale across 128 rows and 128 K elements. B scales are contiguous. |
| Channel-wise | `[M, 1]` | `[N, 1]` | Contiguous FP32. Each row shares one scale across all K elements. |

Aligned inputs with compatible FP32 scales use the native strided-input FP8 pipeline. Other layouts use a single GEMM kernel that skips the gaps while loading A. The `DenseFused` variant records the scale scheme for replay. Replay regenerates the input values and scales.
