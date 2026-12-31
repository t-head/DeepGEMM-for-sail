#pragma once

#include <deep_gemm/common/math.cuh>

namespace deep_gemm {

template <uint32_t SHAPE_N_,
          uint32_t BLOCK_M_, uint32_t BLOCK_N_,
          uint32_t kNumGroups_,
          uint32_t kNumNBlocks = math::ceil_div(SHAPE_N_, BLOCK_N_),
          uint32_t kNum1DBlocksPerGroup = 2,
          bool kSeparateC = false>
struct KGroupedNopadScheduler {
    static constexpr uint32_t SHAPE_N = SHAPE_N_;
    static constexpr uint32_t BLOCK_M = BLOCK_M_;
    static constexpr uint32_t BLOCK_N = BLOCK_N_;
    static constexpr uint32_t kNumGroups = kNumGroups_;
    static constexpr uint32_t NUM_N_BLOCKS = kNumNBlocks;

    const int32_t* grouped_layout;  // Exclusive K ends in device memory.
    uint32_t next_block_idx = blockIdx.x;
    uint32_t num_blocks;
    uint32_t num_m_blocks;
    const uint32_t num_n_blocks;
    uint32_t curr_group_idx = 0;
    uint32_t current_shape_k = 0;
    uint32_t current_k_start = 0;
    bool group_loaded = false;

    __device__ __forceinline__ explicit KGroupedNopadScheduler(const int32_t* grouped_layout_, uint32_t shape_m)
        : KGroupedNopadScheduler(grouped_layout_, shape_m, kNumGroups, NUM_N_BLOCKS) {}

    __device__ __forceinline__ KGroupedNopadScheduler(const int32_t* grouped_layout_, uint32_t shape_m,
                                                     uint32_t groups, uint32_t n_blocks)
        : grouped_layout(grouped_layout_), num_n_blocks(n_blocks) {
        num_m_blocks = math::ceil_div(shape_m, BLOCK_M);
        num_blocks = groups * num_m_blocks * num_n_blocks;
    }

    __device__ __forceinline__ void get_swizzled_block_idx(const uint32_t num_m_blocks, int block_idx,
                                                            uint32_t& m_block_idx, uint32_t& n_block_idx) {
        if constexpr (kNum1DBlocksPerGroup == 1) {
            m_block_idx = block_idx / num_n_blocks;
            n_block_idx = block_idx % num_n_blocks;
            return;
        }
        const uint32_t num_blocks_per_group = num_n_blocks * kNum1DBlocksPerGroup;
        const uint32_t group_idx = block_idx / num_blocks_per_group;
        const uint32_t first_block_idx = group_idx * kNum1DBlocksPerGroup;
        const uint32_t in_group_idx = block_idx % num_blocks_per_group;
        const uint32_t num_blocks_in_group = min(kNum1DBlocksPerGroup, num_m_blocks - first_block_idx);
        m_block_idx = first_block_idx + in_group_idx % num_blocks_in_group;
        n_block_idx = in_group_idx / num_blocks_in_group;
    }

    __device__ __forceinline__ void load_group_bounds(const uint32_t group_idx) {
        // Avoid carrying cached bounds across runtime wgrad tiles with short expert grids.
        if (kNumGroups != 0 && group_loaded && curr_group_idx == group_idx) {
            return;
        }
        current_k_start = group_idx == 0 ? 0 : static_cast<uint32_t>(grouped_layout[group_idx - 1]);
        current_shape_k = static_cast<uint32_t>(grouped_layout[group_idx]) - current_k_start;
        curr_group_idx = group_idx;
        group_loaded = true;
    }

    __device__ __forceinline__ bool fetch_next_work(uint32_t& group_idx, uint32_t& m_block_idx, uint32_t& n_block_idx) {
        const uint32_t blocks_per_group = num_m_blocks * num_n_blocks;
        while (true) {
            const auto block = next_block_idx;
            next_block_idx += gridDim.x;
            if (block >= num_blocks) {
                return false;
            }

            group_idx = block / blocks_per_group;
            load_group_bounds(group_idx);
            // Return empty groups when the epilogue must copy C or zero the output.
            if (!kSeparateC && current_shape_k == 0) {
                continue;
            }

            const uint32_t block_idx_in_group = block - group_idx * blocks_per_group;
            get_swizzled_block_idx(num_m_blocks, block_idx_in_group, m_block_idx, n_block_idx);
            return true;
        }
    }
};

}  // namespace deep_gemm
