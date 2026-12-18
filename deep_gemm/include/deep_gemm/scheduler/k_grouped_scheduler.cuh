#pragma once

#include <deep_gemm/common/api_cooperative_groups.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/layout/k_grouped_layout.cuh>

namespace deep_gemm {

// Iterate over parent tiles in [first_block, end_block) with a grid-wide
// stride. A split tail uses the same tile numbering and expert boundaries.
template <GemmType kGemmType, uint32_t SHAPE_M, uint32_t SHAPE_N,
          uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t kNumGroups>
struct KGroupedScheduler {
    static_assert(is_k_grouped_contiguous(kGemmType), "K-grouped GEMM type required");
    static constexpr uint32_t kBlockM = BLOCK_M;
    static constexpr uint32_t kBlockN = BLOCK_N;
    static constexpr uint32_t kMBlocks = math::ceil_div(SHAPE_M, BLOCK_M);
    static constexpr uint32_t kNBlocks = math::ceil_div(SHAPE_N, BLOCK_N);
    static constexpr uint32_t kBlocksPerGroup = kMBlocks * kNBlocks;
    static constexpr uint32_t kTotalBlocks = kNumGroups * kBlocksPerGroup;

    const int32_t* grouped_layout;
    uint32_t next_block;
    const uint32_t end_block;
    uint32_t curr_group_idx = 0;
    uint32_t current_shape_k = 0;
    uint32_t current_k_start = 0;
    bool group_loaded = false;

    __device__ __forceinline__ KGroupedScheduler(const int32_t* layout, uint32_t first_block, uint32_t end)
        : grouped_layout(layout), next_block(first_block), end_block(end) {}

    __device__ __forceinline__ bool fetch_next_work(uint32_t& group_idx, uint32_t& m_block_idx, uint32_t& n_block_idx) {
        while (next_block < end_block) {
            const uint32_t block = next_block;
            next_block += gridDim.x;
            group_idx = block / kBlocksPerGroup;
            load_group_bounds(group_idx);
            // beta=1 leaves the output of empty groups unchanged.
            if (current_shape_k == 0)
                continue;

            const auto coord = k_grouped_swizzled_coord(block % kBlocksPerGroup, kMBlocks, kNBlocks);
            m_block_idx = coord.m_block;
            n_block_idx = coord.n_block;
            return true;
        }
        return false;
    }

private:
    static constexpr uint32_t kWarpSize = 32;
    static constexpr bool kUseWarpScan = kNumGroups >= kWarpSize;

    // Each lane holds one group's length and exclusive offset. Groups are
    // visited in order, so only the last warp of entries needs to be cached.
    uint32_t scanned_groups = 0;
    uint32_t scanned_k = 0;
    uint32_t lane_k = 0;
    uint32_t lane_begin = 0;

    __device__ __forceinline__ void load_warp_group_bounds(uint32_t group_idx) {
        namespace cg = sail::cooperative_groups;
        constexpr uint32_t mask = 0xffffffffu;
        const uint32_t lane = threadIdx.x % kWarpSize;
        while (scanned_groups <= group_idx) {
            const uint32_t idx = scanned_groups + lane;
            lane_k = idx < kNumGroups ? grouped_layout[idx] : 0;
            auto warp = cg::tiled_partition<kWarpSize>(cg::this_thread_block());
            const uint32_t inclusive = cg::inclusive_scan(warp, lane_k);
            lane_begin = scanned_k + inclusive - lane_k;
            scanned_k += __shfl_sync(mask, inclusive, kWarpSize - 1);
            scanned_groups += kWarpSize;
        }
        const uint32_t owner = group_idx % kWarpSize;
        current_k_start = __shfl_sync(mask, lane_begin, owner);
        current_shape_k = __shfl_sync(mask, lane_k, owner);
    }

    __device__ __forceinline__ void load_group_bounds(uint32_t group_idx) {
        if (group_loaded && curr_group_idx == group_idx)
            return;

        if constexpr (kGemmType == GemmType::KGroupedContiguousWithPsumLayout) {
            // The layout contains exclusive ends, including repeated ends for empty groups.
            current_k_start = group_idx == 0 ? 0 : grouped_layout[group_idx - 1];
            current_shape_k = grouped_layout[group_idx] - current_k_start;
        } else if constexpr (kUseWarpScan) {
            load_warp_group_bounds(group_idx);
        } else {
            // Walk the length array once, carrying the previous group's end.
            while (!group_loaded || curr_group_idx < group_idx) {
                if (group_loaded) {
                    current_k_start += current_shape_k;
                    ++curr_group_idx;
                }
                current_shape_k = grouped_layout[curr_group_idx];
                group_loaded = true;
            }
            return;
        }
        curr_group_idx = group_idx;
        group_loaded = true;
    }
};

}  // namespace deep_gemm
