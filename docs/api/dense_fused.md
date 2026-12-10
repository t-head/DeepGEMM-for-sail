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

Raw scales are packed UE8M0 or FP32, with K32 or K128 groups. A shared recipe specifies (A rows, B rows, K elements), and per-operand recipes specify (rows, K elements). A `DenseFused` record includes the two scale encodings and group sizes, the logical shape, output dtype, and the presence of row bias. Replay generates synthetic operands for dense K-major inputs. Full C, exact aliasing, strided operands and outputs, and MN-major repacking require separate tests. FP32 scale tensors must describe the logical quantized values. Any upstream-compatible caller must select the PPU-supported recipe and dtype combination.

### Packed FP4 operands

The raw entry also accepts signed `int8` packed E2M1 operands. Each byte holds two consecutive K elements, so logical K is twice the last dimension of an FP4 operand. Either or both operands can be packed FP4. The NT entry requires unit byte stride along K for these packed operands. The existing unsigned-byte W4FA8 API keeps its separate preprocessed-weight contract. The profiling flags `a4` and `b4` select operand encoding during replay. Replay does not reproduce the original exponent values. The numerical suite separately covers exceptional scales that dispatch through the repair path.

## Segmented FP8 GEMM

`experimental.fp8_gemm_nt_segmented_k((a, sa), (b, sb), d)` uses E4M3FN A with shape `[M,1,256]` and strides `(384,384,1)`. B is contiguous E4M3FN `[N,256]` and D is contiguous BF16 `[M,N]`, disjoint from all inputs. A and B use the same FP32 scale scheme. Channel-wise scaling uses `sa[M,1]` and `sb[N,1]` over the complete K dimension. Block-wise scaling uses `sa[M,2]` and `sb[ceil(N/128),2]`, with K128 groups and 128 B rows per scale. Empty M or N performs no work.

The upstream `fp8_gemm_nt_segmented_k256` supports multiple segments and packed UE8M0. The M890P entry supports the fixed K256 FP32-scale contract above. Aligned operands with contiguous K-major or MN-major A scales use the native strided-input FP8 pipeline and read the scales in place. The fallback reads logical bytes directly in the GEMM kernel. Both paths write the caller's existing D. The `DenseFused` variant records which scale scheme to reconstruct. Workload replay does not preserve a particular storage offset or scale value.
