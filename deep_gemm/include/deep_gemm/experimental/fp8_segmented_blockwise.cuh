/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
 * SPDX-License-Identifier: MIT
 **************************************************************************************************/

#pragma once

#include <deep_gemm/impls/ppu0015_fp8_gemm.cuh>
#define DG_SEGMENTED_LAYOUT_ONLY
#include <deep_gemm/experimental/fp8_gemm_nt_segmented_k.cuh>
#undef DG_SEGMENTED_LAYOUT_ONLY

namespace deep_gemm::dense_fused {

// Group columns when a wave reuses more A rows than B panels fit in L2.
template <class Base, int Columns>
struct SegmentedColumnScheduler : Base {
    using Base::Base;
    static_assert(Base::GEMM_TYPE == GemmType::Normal);

    CUTLASS_DEVICE void get_swizzled_block_idx(uint32_t rows, uint32_t index, uint32_t& m, uint32_t& n) {
        const uint32_t group_size = rows * Columns;
        const uint32_t first = index / group_size * Columns;
        const uint32_t count = min(uint32_t(Columns), this->num_n_blocks - first);
        const uint32_t offset = index % group_size;
        m = offset / count;
        n = first + offset % count;
    }

    CUTLASS_DEVICE bool fetch_next_work(uint32_t& m, uint32_t& n) {
        const auto index = this->current_iter++ * gridDim.x + blockIdx.x;
        if (index >= this->num_blocks) {
            m = this->num_aligned_m_blocks;
            n = this->num_n_blocks;
            return false;
        }
        get_swizzled_block_idx(this->num_aligned_m_blocks, index, m, n);
        return true;
    }
};

}  // namespace deep_gemm::dense_fused
