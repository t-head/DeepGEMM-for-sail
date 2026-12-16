#pragma once

#include <cute/util/type_traits.hpp>

#include <cutlass/arch/memory.h>

#include <deep_gemm/cute_free/copy/aiu_g2s_atom.cuh>
#include <deep_gemm/cute_free/epilogue/epilogue_traits.cuh>

namespace deep_gemm::epilogue {

// Copy C in 128-byte swizzled strips into retired mainloop storage.
// AIU pads the last row/column tile. Only the epilogue's valid lanes write D.
template <typename Element, int Rows, int Cols>
struct SharedCTile {
  static constexpr int kStripElements = 128 / sizeof(Element);
  static constexpr int kVectorElements = 16 / sizeof(Element);
  static constexpr int kStorageCols = (Cols + kStripElements - 1) / kStripElements * kStripElements;
  static constexpr int kStorageBytes = Rows * kStorageCols * sizeof(Element);
  // Lay out consecutive 128-byte strips, then apply the AIU swizzle.
  // Mode0 XORs the 16-byte vector index with row bits 0..2.
  static __device__ __forceinline__ uint32_t shared_element_offset(uint32_t row, uint32_t col) {
    return ((col / kStripElements) * Rows + row) * kStripElements +
           ((col % kStripElements) ^ ((row % 8) * kVectorElements));
  }

  template <bool BoundColumnsToTile = false>
  static __device__ __forceinline__ void load_async(
      Element* tile, Element const* c, int m, int n, int m0, int n0, int column_limit = 0) {
    if constexpr (CUTE_STL_NAMESPACE::is_same_v<Element, cutlass::bfloat16_t> &&
                  Cols % kStripElements == 0 && !BoundColumnsToTile) {
      // Keep the existing full-strip BF16 copy unchanged.
      copy::AiuG2SAtom<Element, Rows, Cols>::load(tile, c, m, n, m0, n0);
    } else {
      static_assert(CUTE_STL_NAMESPACE::is_same_v<Element, float> || CUTE_STL_NAMESPACE::is_same_v<Element, cutlass::bfloat16_t>);
      const uint64_t stride = uint64_t(n) * sizeof(Element);
      // Clip the DMA extent, not the actual row stride. Padding must not read
      // a neighboring tile's C, which may already be overwritten when C=D.
      const int source_cols = [&] {
        if constexpr (BoundColumnsToTile)
          return n < column_limit ? n : column_limit;
        else if constexpr (Cols % kStripElements != 0)
          return n < n0 + Cols ? n : n0 + Cols;
        else
          return n;
      }();
      #pragma unroll
      for (int col = 0; col < Cols; col += kStripElements) {
        const auto dst = arch::smem_ptr_to_uint(tile + (col / kStripElements) * kStripElements * Rows);
        if constexpr (CUTE_STL_NAMESPACE::is_same_v<Element, cutlass::bfloat16_t>) {
          asm volatile(
              "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b16 "
              "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
              :: "r"(dst), "l"(c), "r"(source_cols), "r"(m), "r"(1), "r"(kStripElements), "r"(Rows),
                 "r"(1), "l"(stride), "l"(stride * m), "r"(n0 + col), "r"(m0), "r"(0), "r"(0));
        } else {
          asm volatile(
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b32 "
            "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
            :: "r"(dst), "l"(c), "r"(source_cols), "r"(m), "r"(1), "r"(kStripElements), "r"(Rows),
               "r"(1), "l"(stride), "l"(stride * m), "r"(n0 + col), "r"(m0), "r"(0), "r"(0));
        }
      }
    }
  }

  template <typename Layout, bool ReorderFP32PairLoads, bool IsAlignedN, int MmasPerWarpM, int MmasPerWarpN>
  static __device__ __forceinline__ void accumulate(
      Element const* tile, int warp_row, int warp_col, int lane,
      float (&acc)[MmasPerWarpM][MmasPerWarpN][Layout::kAccumPerThread]) {
    const int r0 = warp_row * MmasPerWarpM * Layout::kMmaM + lane / Layout::kThreadsCol;
    const int c0 = warp_col * MmasPerWarpN * Layout::kMmaN + lane % Layout::kThreadsCol * Layout::kColsPerThread;
    constexpr bool kReuseBF16Addresses = IsAlignedN && CUTE_STL_NAMESPACE::is_same_v<Element, cutlass::bfloat16_t> &&
        Layout::kMmaM % 8 == 0 && Layout::kHalfMmaM % 8 == 0;
    constexpr int kBaseMmaRows = MmasPerWarpM < 2 ? MmasPerWarpM : 2;
    uint32_t bf16_pair_base[kBaseMmaRows][MmasPerWarpN][4];
    if constexpr (kReuseBF16Addresses) {
      const uint32_t shared_base = arch::smem_ptr_to_uint(tile);
      // Keep bases for two adjacent M atoms and reuse them for later groups.
      #pragma unroll
      for (int mi = 0; mi < kBaseMmaRows; ++mi) {
        #pragma unroll
        for (int j = 0; j < MmasPerWarpN; ++j) {
          #pragma unroll
          for (int pair = 0; pair < 4; ++pair) {
            const int row = r0 + mi * Layout::kMmaM + (pair % 2) * Layout::kHalfMmaM;
            const int col = c0 + j * Layout::kMmaN + (pair / 2) * Layout::kHalfMmaN;
            bf16_pair_base[mi][j][pair] = shared_base + sizeof(Element) * shared_element_offset(row, col);
          }
        }
      }
    }
    uint32_t scalar_base[MmasPerWarpN][2][2];
    if constexpr (CUTE_STL_NAMESPACE::is_same_v<Element, float> && ReorderFP32PairLoads) {
      static_assert(Layout::kMmaM % 8 == 0 && Layout::kHalfMmaM % 8 == 0);
      const uint32_t shared_base = arch::smem_ptr_to_uint(tile);
      // Complete the column and parity address at r0 before adding row offsets.
      #pragma unroll
      for (int j = 0; j < MmasPerWarpN; ++j) {
        #pragma unroll
        for (int col_half = 0; col_half < 2; ++col_half) {
          const uint32_t col = c0 + j * Layout::kMmaN + col_half * Layout::kHalfMmaN;
          const uint32_t pair_base = shared_base + sizeof(float) * shared_element_offset(r0, col);
          #pragma unroll
          for (int component = 0; component < 2; ++component)
            scalar_base[j][col_half][component] = pair_base ^ (((r0 & 1) ^ component) * sizeof(float));
        }
      }
    }
    #pragma unroll
    for (int i = 0; i < MmasPerWarpM; ++i) {
      #pragma unroll
      for (int j = 0; j < MmasPerWarpN; ++j) {
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
          const int row = r0 + i * Layout::kMmaM + (pair % 2) * Layout::kHalfMmaM;
          const int col = c0 + j * Layout::kMmaN + (pair / 2) * Layout::kHalfMmaN;
          using Traits = EpilogueElementTraits<Element>;
          if constexpr (CUTE_STL_NAMESPACE::is_same_v<Element, float> && ReorderFP32PairLoads) {
            // The low row bit and column bit 2 select the same shared bank.
            // Alternate the scalar component by row to cover all 32 banks.
            const uint32_t row_bytes = (i * Layout::kMmaM + (pair % 2) * Layout::kHalfMmaM) * 128;
            const int swap = row & 1;
            uint32_t first_bits, second_bits;
            cutlass::arch::shared_load<4>(&first_bits, scalar_base[j][pair / 2][0] + row_bytes);
            cutlass::arch::shared_load<4>(&second_bits, scalar_base[j][pair / 2][1] + row_bytes);
            // Select whole 32-bit words to restore the pair without lane branching.
            const uint32_t selector = 0x3210u ^ (uint32_t(swap) * 0x4444u);
            const uint32_t low_bits = __byte_perm(first_bits, second_bits, selector);
            const uint32_t high_bits = __byte_perm(first_bits, second_bits, selector ^ 0x4444u);
            acc[i][j][2 * pair] += __uint_as_float(low_bits);
            acc[i][j][2 * pair + 1] += __uint_as_float(high_bits);
          } else if constexpr (kReuseBF16Addresses) {
            // Whole MMA-row groups preserve the swizzle; each shared row spans 128 bytes.
            const uint32_t row_bytes = (i / kBaseMmaRows) * kBaseMmaRows * Layout::kMmaM * 128;
            typename Traits::PackedType src;
            cutlass::arch::shared_load<4>(&src, bf16_pair_base[i % kBaseMmaRows][j][pair] + row_bytes);
            Traits::add_pair(src, acc[i][j][2 * pair], acc[i][j][2 * pair + 1]);
          } else {
            using Pair = typename Traits::PackedType;
            const Pair src = *reinterpret_cast<Pair const*>(tile + shared_element_offset(row, col));
            Traits::add_pair(src, acc[i][j][2 * pair], acc[i][j][2 * pair + 1]);
          }
        }
      }
    }
  }
};

} // namespace deep_gemm::epilogue
