# Dense GEMM and projection epilogues on Zhenwu M890P

The upstream reference for these entries is [DeepGEMM 09e7d8e](https://github.com/deepseek-ai/DeepGEMM/commit/09e7d8e). Callers allocate the output and keep all input and output buffers available until the work on the current stream completes. The calls write their designated outputs and return `None`.

## BF16 dense GEMM with row bias

`bf16_gemm_nt(a, b, d, c=bias)` accepts contiguous BF16 `a[M,K]` and `b[N,K]` and contiguous BF16 or FP32 `d[M,N]`. A contiguous `bias[1,N]` uses the output dtype, is read-only, and is disjoint from `d`. The epilogue adds the broadcast bias in FP32 before the output conversion. The same contract applies at `M=1`. The existing `c=None`, full-size `c[M,N]`, and exact `c=d` contracts are preserved. Partial output overlap is rejected.

The existing PPU BF16 tile override remains available through `configs`. It is separate from the upstream interface and follows the underlying PPU kernel's tile and alignment constraints. The default row-bias path is accessible through the same NT call. NN, TN and TT are not row-bias entry points on this backend. `DenseFused` workload export records the NT output dtype and shape. Explicit tile overrides and expanded zero-stride full-size C views are marked non-replayable.
