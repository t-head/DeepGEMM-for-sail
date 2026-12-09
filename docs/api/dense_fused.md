# Dense projections on Zhenwu M890P

Reference: [DeepGEMM 09e7d8e](https://github.com/deepseek-ai/DeepGEMM/commit/09e7d8e). Operations write preallocated output on the caller’s current device and stream and return `None`. Inputs and writable buffers must respect the documented aliasing rules.

## `bf16_gemm_nt` and transpose variants

Accept independent contiguous row bias `[1,N]` with the output dtype on Zhenwu M890P. Exact `C=D` retains accumulation. Row bias is added in FP32 before output conversion. The PPU entry retains its existing explicit tile configuration argument.
