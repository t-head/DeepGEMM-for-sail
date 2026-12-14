#pragma once

#include <cstdint>
#include <cutlass/bfloat16.h>
#include <cutlass/float8.h>
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
#include <deep_gemm/cute_free/arch/ppu_tc01_copy.cuh>
#else
#include <deep_gemm/cute_free/arch/ppu_tc02_copy.cuh>
#endif
#include <deep_gemm/cute_free/copy/copy_traits.cuh>

namespace deep_gemm {
namespace copy {

// =============================================================================
// AiuG2SAtom: Global -> Shared copy atom backed by the AIU bulk-tensor engine.
//
// Templated on the element type and the tile (cube) shape so that the same
// mainloop code can be reused across data types / tile configs by instantiating
// a different atom. The actual assembly is provided by deep_gemm::arch.
//
//   Element : data type (currently cutlass::bfloat16_t)
//   CubeH   : physical tile height
//   CubeW   : contiguous width (BLOCK_K, or BLOCK_M/N for transposed loads)
// =============================================================================

template <typename Element, int CubeH, int CubeW, int Policy = 1>
struct AiuG2SAtom {
  static constexpr int kCubeH = CubeH;
  static constexpr int kCubeW = CubeW;
  using Traits = CopyElementTraits<Element>;

  // Swizzle-tile width (cutlass AiuContByteSize capped at 128B): a single AIU
  // instruction covers at most 128B along the contiguous dimension.
  static constexpr int kElemBytes = Traits::kSize;
  static constexpr int kSwzlBytes = (CubeW * kElemBytes > 128) ? 128 : CubeW * kElemBytes;
  static constexpr int kSwzlW     = kSwzlBytes / kElemBytes;
  static constexpr int kInstNum   = CubeW / kSwzlW;

  /// Issue an asynchronous G2S copy of one CubeH x CubeW tile.
  /// Must be issued by a single warp; completion is observed via cp_async_wait.
  /// Split into kInstNum [CubeH x kSwzlW] sub-tiles. Sub-tile j reads column
  /// col_offset + j*kSwzlW and writes smem at + j*CubeH*kSwzlW (matches the S2R
  /// sub-tile layout in TsmS2RAtom).
  static __device__ __forceinline__ void load(
      Element* smem_dst, Element const* gmem_base,
      int rows, int ld, int row_offset, int col_offset) {
    static_assert(cutlass::platform::is_same_v<Element, cutlass::bfloat16_t>,
                  "AiuG2SAtom: 6-arg load is for bf16; pass cols + ld for fp8");
    #pragma unroll
    for (int j = 0; j < kInstNum; ++j) {
      arch::aiu_bulk_tensor_load_bf16<CubeH, kSwzlW, Policy>(
          smem_dst + j * CubeH * kSwzlW, gmem_base, rows, ld,
          row_offset, col_offset + j * kSwzlW);
    }
  }

#if !defined(__HGGC_ARCH__) || __HGGC_ARCH__ != 100
  /// Strided FP8 G2S load supporting distinct logical width `cols` and row stride `ld`.
  static __device__ __forceinline__ void load(
      Element* smem_dst, Element const* gmem_base,
      int rows, int cols, int64_t ld, int row_offset, int col_offset) {
    static_assert(cutlass::platform::is_same_v<Element, cutlass::float_e4m3_t>,
                  "AiuG2SAtom: 7-arg strided load is for fp8_e4m3");
    #pragma unroll
    for (int j = 0; j < kInstNum; ++j) {
      arch::aiu_bulk_tensor_load_fp8<CubeH, kSwzlW, Policy>(
          smem_dst + j * CubeH * kSwzlW, gmem_base, rows, cols, ld,
          row_offset, col_offset + j * kSwzlW);
    }
  }
#endif
};

} // namespace copy
} // namespace deep_gemm
