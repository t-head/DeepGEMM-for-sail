/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
 * SPDX-License-Identifier: MIT
 **************************************************************************************************/

#pragma once
#include <cutlass/bfloat16.h>
#include <cutlass/array.h>
#include <deep_gemm/cute_free/arch/ppu_common.cuh>
#include <deep_gemm/impls/dense_fused_args.hpp>

namespace deep_gemm::dense_fused {
using BF16 = cutlass::bfloat16_t;

// The tc02 BF16 MMA consumes pairs of adjacent K elements. A and B use
// opposite register orders for the upper row half and the upper K half.
template <bool IsB>
__device__ __forceinline__ void load_bf16_fragment(const BF16* data, int rows, int k,
    int row_start, int k_start, int lane, uint32_t (&fragment)[4]) {
    constexpr int kHalfTile = 8;
    constexpr int kLanesPerRow = 4;
    const int row_base = row_start + lane / kLanesPerRow;
    const int col_base = k_start + (lane % kLanesPerRow) * 2;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = row_base + (IsB ? i / 2 : i % 2) * kHalfTile;
        const int col = col_base + (IsB ? i % 2 : i / 2) * kHalfTile;
        fragment[i] = 0;
        if (row < rows) {
            const auto* pair = data + int64_t(row) * k + col;
            fragment[i] = uint32_t(pair[0].raw()) | (uint32_t(pair[1].raw()) << 16);
        }
    }
}

}  // namespace deep_gemm::dense_fused
