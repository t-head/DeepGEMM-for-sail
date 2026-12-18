#pragma once

#include <cstdint>
#include <cutlass/bfloat16.h>
#include <cutlass/float8.h>
#include <deep_gemm/cute_free/arch/ppu_common.cuh>

namespace deep_gemm {
namespace arch {

// =============================================================================
// PPU 1.5 (tc02) low-level copy primitives.
//
// These are thin wrappers over the raw device instructions. They are templated on
// the tile shape constants so that the swizzle mode / strides are resolved at
// compile time, but they remain bf16-specific at the instruction level. Higher
// level, element-generic abstractions live in deep_gemm/cute_free/copy/*.cuh.
// =============================================================================

/// AIU DMA bulk-tensor load: global -> shared (swizzled, zero-padded).
/// Copies a CUBE_H x CUBE_W tile. Only one warp should issue this.
///   - smem_dst   : shared memory destination (swizzled layout handled by HW)
///   - gmem_base  : global memory base pointer
///   - rows / ld  : tensor rows and leading dimension (elements)
///   - row_offset : starting row in the source tensor
///   - col_offset : starting column (K offset) in the source tensor
template <int CUBE_H, int CUBE_W, int Policy = 1, int Group = 1, int Panels = 1>
__device__ __forceinline__ void aiu_bulk_tensor_load_bf16(
    cutlass::bfloat16_t* smem_dst, cutlass::bfloat16_t const* gmem_base,
    int rows, int ld, int row_offset, int col_offset, int panel = 0) {
  static_assert(Policy == 1 || Policy == 3, "Unsupported BF16 AIU cache policy");
  uint32_t s = smem_ptr_to_uint(smem_dst);
  uint64_t tensor_stride_w = (uint64_t)ld * sizeof(cutlass::bfloat16_t);
  // Grouped transposed loads step across adjacent 64-column panels in one row.
  static_assert(Group == 1 || (CUBE_W == 64 && CUBE_H == 64 && Panels % Group == 0));
  const int width = Group == 1 ? ld : CUBE_W;
  const uint64_t tensor_stride_n = Group == 1 ? tensor_stride_w * rows : 128;
  static constexpr int swzl_mode = CUBE_W * (int)sizeof(cutlass::bfloat16_t) == 128 ? 0 : 1;
  if constexpr (Policy == 1) {
    asm volatile(
      "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b16 "
      "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
      :: "r"(s), "l"(gmem_base),
        "r"(width), "r"(rows), "r"(Panels),
        "r"(CUBE_W), "r"(CUBE_H), "r"(Group),
        "l"(tensor_stride_w), "l"(tensor_stride_n),
        "r"(col_offset), "r"(row_offset), "r"(panel),
        "r"(swzl_mode)
    );
  } else {
    asm volatile(
      "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.LLC::128B.padz.swzl.b16 "
      "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
      :: "r"(s), "l"(gmem_base),
        "r"(width), "r"(rows), "r"(Panels),
        "r"(CUBE_W), "r"(CUBE_H), "r"(Group),
        "l"(tensor_stride_w), "l"(tensor_stride_n),
        "r"(col_offset), "r"(row_offset), "r"(panel),
        "r"(swzl_mode)
    );
  }
}

/// TSM_LD: hardware fragment load from swizzled shared memory (ldmatrix.swzl).
/// Loads 4 registers (one 16x16 MMA operand fragment) using hardware de-swizzle.
/// Pure ldmatrix wrapper (mirrors cutlass3 PPU0015_TSM_LD_SWZL_IMPL): the caller
/// computes the final 16B-unit `tsm_add` (stage + sub-tile + row + within-K);
/// this primitive only derives lbo/sbo/swzl_mode from the swizzle-tile width.
///   - tsm_add    : final shared address in 16B units for this fragment
///   - frag       : output 4-register fragment
///   - SWZL_W     : swizzle-tile width in elements (<= 128B / sizeof(Element));
///                  sets row_stride and swzl_mode (128B mode 0 / 64B mode 1).
///   - SwapLboSbo : false for A, true for B to match the MMA register order.
///   - Trans      : true for physically [K,M] or [K,N] operands.
template <typename Element, int SWZL_W, bool SwapLboSbo, bool Trans = false>
__device__ __forceinline__ void tsm_ldmatrix_swzl(
    int tsm_add, uint32_t (&frag)[4]) {
  static constexpr int kElemBytes = (int)sizeof(Element);
  static constexpr int row_stride = 8 * SWZL_W * kElemBytes / 16;
  // .trans handles each 8x8 matrix. Reverse the two submatrix strides as well.
  static constexpr int lbo = (SwapLboSbo != Trans) ? row_stride : 1;
  static constexpr int sbo = (SwapLboSbo != Trans) ? 1 : row_stride;
  static constexpr int swzl_mode = SWZL_W * kElemBytes == 128 ? 0 : 1;
  if constexpr (Trans) {
    asm volatile(
      "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16.trans {%0, %1, %2, %3}, [%4], %5, %6, %7;"
      : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3])
      : "l"(tsm_add), "r"(lbo), "r"(sbo), "r"(swzl_mode)
    );
    return;
  }
  asm volatile(
    "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0, %1, %2, %3}, [%4], %5, %6, %7;"
    : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3])
    : "l"(tsm_add), "r"(lbo), "r"(sbo), "r"(swzl_mode)
  );
}

template <int SWZL_W, bool SwapLboSbo, bool Trans = false>
__device__ __forceinline__ void tsm_ldmatrix_swzl_bf16(
    int tsm_add, uint32_t (&frag)[4]) {
  tsm_ldmatrix_swzl<cutlass::bfloat16_t, SWZL_W, SwapLboSbo, Trans>(tsm_add, frag);
}

/// AIU DMA bulk-tensor load for 8-bit FP8 (E4M3): global -> shared (swizzled, zero-padded).
/// Supports distinct logical width `cols` and row stride `ld` (elements) so strided
/// batched layouts (e.g. einsum `bhr` with `ld = G * K`, `cols = K`) work natively.
template <int CUBE_H, int CUBE_W, int Policy = 1>
__device__ __forceinline__ void aiu_bulk_tensor_load_fp8(
    cutlass::float_e4m3_t* smem_dst, cutlass::float_e4m3_t const* gmem_base,
    int rows, int cols, int64_t ld, int row_offset, int col_offset) {
  static_assert(Policy == 1 || Policy == 3, "Unsupported FP8 AIU cache policy");
  static_assert(CUBE_W == 64 || CUBE_W == 128, "Unsupported FP8 AIU swizzle width");
  uint32_t s = smem_ptr_to_uint(smem_dst);
  uint64_t tensor_stride_w = static_cast<uint64_t>(ld);
  uint64_t tensor_stride_n = tensor_stride_w * static_cast<uint64_t>(rows);
  static constexpr int swzl_mode = (CUBE_W == 128) ? 0 : 1;
#define DG_AIU_FP8_LOAD_ASM(CACHE_MOD)                                                        \
  asm volatile(                                                                               \
      "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile" CACHE_MOD                          \
      ".LLC::128B.padz.swzl.b8 [%0], [%1], {%2, %3, %4}, {%5, %6, %7}, "                      \
      "{%8, %9}, {%10, %11, %12}, %13;\n"                                                     \
      :: "r"(s), "l"(gmem_base), "r"(cols), "r"(rows), "r"(1),                                \
         "r"(CUBE_W), "r"(CUBE_H), "r"(1), "l"(tensor_stride_w), "l"(tensor_stride_n),        \
         "r"(col_offset), "r"(row_offset), "r"(0), "r"(swzl_mode))
  if constexpr (Policy == 1) {
    DG_AIU_FP8_LOAD_ASM("");
  } else {
    DG_AIU_FP8_LOAD_ASM(".rt");
  }
#undef DG_AIU_FP8_LOAD_ASM
}

} // namespace arch
} // namespace deep_gemm
