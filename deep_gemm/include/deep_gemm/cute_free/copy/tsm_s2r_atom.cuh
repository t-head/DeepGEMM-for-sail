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
// TsmS2RAtom: Shared -> Register copy atom backed by tc02 ldmatrix.swzl.
//
// Load a 16x16 MMA operand fragment (4 registers per lane) with hardware
// de-swizzling. AIU splits the contiguous dimension into sub-tiles of at
// most 128 bytes (64 BF16 elements). CUBE_H is BLOCK_M for A or BLOCK_N for B.
//   Trans=false: [CUBE_H, BLOCK_K] splits along K into [CUBE_H, kSwzlW].
//   Trans=true:  [BLOCK_K, CUBE_H] splits along M/N into [BLOCK_K, kSwzlW].
// This matches DefaultGemm_AIU_Operand and PPU0015_TSM_LD_SWZL_DISPATCH.
// On TC02, SwapLboSbo selects B's register order via the hardware strides,
// avoiding a software swap of frag[1] and frag[2]. Trans also reverses
// those strides so both layouts present the same fragment order to MMA.
// =============================================================================

template <typename Element, int CUBE_H, int BLOCK_K, bool SwapLboSbo, bool Trans = false>
struct TsmS2RAtom {
  static constexpr bool kTrans = Trans;
  using Traits = CopyElementTraits<Element>;

  // Swizzle-tile width (cutlass AiuContByteSize capped at 128B).
  static constexpr int kElemBytes = Traits::kSize;
  static constexpr int kWidth = Trans ? CUBE_H : BLOCK_K;
  static constexpr int kSwzlBytes = (kWidth * kElemBytes > 128) ? 128 : kWidth * kElemBytes;
  static constexpr int kSwzlW     = kSwzlBytes / kElemBytes;
  static constexpr int kMmaK      = 32 / kElemBytes;
  // Element offset (16B units) to jump one sub-tile within a stage.
  static constexpr int kRowStride16B = kSwzlBytes / 16;
  static constexpr int kSubTileStride16B = (Trans ? BLOCK_K : CUBE_H) * kRowStride16B;

  // Transposed inputs store consecutive [BK, swizzle width] planes along M or N.
  static __device__ __forceinline__ int mn_offset(int mn) {
    if constexpr (Trans)
      return (mn / kSwzlW) * kSubTileStride16B + (mn % kSwzlW) * kElemBytes / 16;
    return mn * kRowStride16B;
  }

  static __device__ __forceinline__ int k_offset(int k) {
    if constexpr (Trans) return k * kRowStride16B;
    return (k / kSwzlW) * kSubTileStride16B + (k % kSwzlW) * kElemBytes / 16;
  }

  /// Load one fragment for the given K-step into `frag`.
  /// The base already includes the warp's K origin and the fragment's M/N offset.
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
  static __device__ __forceinline__ void load(
      arch::TsmBase base, int k_step, uint32_t (&frag)[4]) {
    constexpr int scale = kSwzlW * kElemBytes / 16;
    const int row_total = base.coord / scale;
    const int k_global = k_step * kMmaK;
    const int cube = base.k_cube + k_global / kSwzlW;
    const int row = row_total;
    const int bytes = (k_global % kSwzlW) * kElemBytes;
    const uintptr_t stage = base.ptr + cube * CUBE_H * kSwzlW * kElemBytes;
    asm volatile(
      "ppu.tc01.ldmatrix.sync.aligned.m8n8.x4.swzl.shared.b16 {%0, %1, %2, %3}, [%4], {%5, %6, %7, %8, %9, %10};"
      : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3])
      : "l"(stage), "r"(0), "r"(row), "r"(1), "r"(CUBE_H), "r"(1), "r"(bytes));
  }
#else
  static __device__ __forceinline__ void load(
      int tsm_add_base, int k_step, uint32_t (&frag)[4]) {
    static_assert(cutlass::platform::is_same_v<Element, cutlass::bfloat16_t> ||
                  cutlass::platform::is_same_v<Element, cutlass::float_e4m3_t>,
                  "TsmS2RAtom: only bf16 and fp8_e4m3 are supported by the arch layer");
    int tsm_add = tsm_add_base + k_offset(k_step * kMmaK);
    arch::tsm_ldmatrix_swzl<Element, kSwzlW, SwapLboSbo, Trans>(tsm_add, frag);
  }
#endif
};

} // namespace copy
} // namespace deep_gemm
