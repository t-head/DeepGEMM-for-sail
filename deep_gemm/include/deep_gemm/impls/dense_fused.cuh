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

// Read a channelwise or blockwise FP32 scale at logical coordinates.
__device__ __forceinline__ float scale_at(Scales s, int row, int k) {
    const int row_group = s.gran_rows == 1 ? row : row / s.gran_rows;
    const int group = s.k_stride == 0 ? 0 : k / s.gran_k;
    return s.data[int64_t(row_group) * s.row_stride + group * s.k_stride];
}

// Pack four consecutive E4M3 bytes into one MMA register, padding tail rows.
__device__ __forceinline__ uint32_t operand(const uint8_t* data, int64_t pitch, int row, int rows, int k) {
    if (row >= rows) return 0;
    const auto* ptr = data + row * pitch + k;
    return uint32_t(ptr[0]) | uint32_t(ptr[1]) << 8 | uint32_t(ptr[2]) << 16 | uint32_t(ptr[3]) << 24;
}

}  // namespace deep_gemm::dense_fused
