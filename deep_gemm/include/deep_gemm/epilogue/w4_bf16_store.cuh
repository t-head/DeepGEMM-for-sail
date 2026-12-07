#pragma once

#include <cute/tensor.hpp>
#include <cute/algorithm/ppu_copy.hpp>
#include <deep_gemm/tix/cvt.cuh>

namespace deep_gemm::epilogue {

// The 810E MMA distributes each row across four lanes. Reassemble four adjacent columns.
CUTLASS_DEVICE uint2 pack_bf16_row4_sm80(float v0, float v1, float v2, float v3, int lane_col) {
    const bool odd_col = (lane_col & 1) != 0;
    const bool high_col = (lane_col & 2) != 0;
    const uint32_t even_cols = deep_gemm::tix::cvt_rte_bf16x2_f32(v2, v0);
    const uint32_t odd_cols = deep_gemm::tix::cvt_rte_bf16x2_f32(v3, v1);
    const uint32_t peer = __shfl_xor_sync(0xffffffffu, odd_col ? even_cols : odd_cols, 1);
    const uint32_t local = odd_col ? odd_cols : even_cols;
    const uint32_t lo = __byte_perm(local, peer, odd_col ? 0x1054 : 0x5410);
    const uint32_t hi = __byte_perm(local, peer, odd_col ? 0x3276 : 0x7632);
    const uint32_t other = __shfl_xor_sync(0xffffffffu, high_col ? lo : hi, 2);
    return make_uint2(high_col ? other : lo, high_col ? hi : other);
}

// On PPU1.5, adjacent lanes hold pairs from the same two rows.
CUTLASS_DEVICE uint2 pack_bf16_row4(float v0, float v1, float v2, float v3, bool odd_lane) {
    const uint32_t first_row = tix::cvt_rte_bf16x2_f32(v1, v0);
    const uint32_t second_row = tix::cvt_rte_bf16x2_f32(v3, v2);
    const uint32_t peer = __shfl_xor_sync(0xffffffffu, odd_lane ? first_row : second_row, 1);
    return make_uint2(odd_lane ? peer : first_row, odd_lane ? second_row : peer);
}

// Each K warp publishes FP32 partials for the fragments owned by its peers.
// The caller protects the shared buffer before entry and after the last read.
template <int WarpsOnK, int NumThreadsPerWarp, class Accum, class Reduce, class Store>
CUTLASS_DEVICE void reduce_split_k_to_rows(const Accum& accum, const Reduce& sReduce_tile,
                                         int lane_idx, int warpn_idx, int warpk_idx, const Store& store) {
    using namespace cute;
    using ElementAcc = typename Accum::value_type;
    static_assert(decltype(size<0>(accum))::value == 8);
    constexpr int NumM = decltype(size<1>(accum))::value;
    constexpr int NumN = decltype(size<2>(accum))::value;
    // Split the MMA fragment into two store groups when eight K warps share the output.
    constexpr int ChunkSize = WarpsOnK == 8 ? 4 : 8;
    constexpr int NumChunks = 8 / ChunkSize;
    const auto chunk_tile = make_tile(Int<ChunkSize>{});

    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < NumM; ++m) {
      // Publish the partials needed by other warps. Owners keep their own in registers.
      for_each(make_int_sequence<NumN * NumChunks>{}, [&](auto part) {
        constexpr int n = decltype(part)::value % NumN;
        constexpr int chunk = decltype(part)::value / NumN;
        constexpr int owner = decltype(part)::value % WarpsOnK;
        if (warpk_idx != owner) {
          const int slot = lane_idx + n * NumThreadsPerWarp;
          auto from = local_tile(accum(_, m, n), chunk_tile, make_coord(Int<chunk>{}));
          // With two K warps, each fragment has only one remote partial.
          const int shared_k = WarpsOnK == 2 ? 1 : warpk_idx;
          auto to = local_tile(sReduce_tile(_, slot, warpn_idx, shared_k), chunk_tile, make_coord(Int<chunk>{}));
          copy_aligned(from, to);
        }
      });
      __syncthreads();

      for_each(make_int_sequence<NumN * NumChunks>{}, [&](auto part) {
        constexpr int n = decltype(part)::value % NumN;
        constexpr int chunk = decltype(part)::value / NumN;
        constexpr int owner = decltype(part)::value % WarpsOnK;
        if (warpk_idx == owner) {
          const int slot = lane_idx + n * NumThreadsPerWarp;
          auto load_partial = [&](auto rank) {
            auto result = make_tensor<ElementAcc>(make_shape(Int<ChunkSize>{}));
            if constexpr (decltype(rank)::value == owner) {
              auto from = local_tile(accum(_, m, n), chunk_tile, make_coord(Int<chunk>{}));
              copy_aligned(from, result);
            } else {
              constexpr int shared_k = WarpsOnK == 2 ? 1 : decltype(rank)::value;
              auto from = local_tile(sReduce_tile(_, slot, warpn_idx, Int<shared_k>{}), chunk_tile,
                                     make_coord(Int<chunk>{}));
              copy_aligned(from, result);
            }
            return result;
          };
          // Reproduce the addition order of the existing tree.
          auto subtree = [&](auto&& self, auto rank) -> decltype(load_partial(rank)) {
            constexpr int first_child = 2 * decltype(rank)::value;
            auto result = load_partial(rank);
            if constexpr (first_child < WarpsOnK) {
              auto left = self(self, Int<first_child>{});
              auto right = self(self, Int<first_child + 1>{});
              CUTLASS_PRAGMA_UNROLL
              for (int j = 0; j < ChunkSize; ++j)
                result(j) += left(j) + right(j);
            }
            return result;
          };
          auto partial0 = load_partial(_0{});
          auto partial1 = subtree(subtree, _1{});
          CUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < ChunkSize; j += 4) {
            const int i = 8 * (n * NumM + m) + chunk * ChunkSize + j;
            store(i, partial0(j) + partial1(j), partial0(j + 1) + partial1(j + 1),
                  partial0(j + 2) + partial1(j + 2), partial0(j + 3) + partial1(j + 3));
          }
        }
      });
      if (m + 1 < NumM)
        __syncthreads();
    }
}

} // namespace deep_gemm::epilogue
