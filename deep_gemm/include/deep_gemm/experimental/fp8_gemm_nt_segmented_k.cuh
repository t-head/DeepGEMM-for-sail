/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
 * SPDX-License-Identifier: MIT
 **************************************************************************************************/

#pragma once

#include <cute/pointer_base.hpp>
#include <cute/tensor.hpp>
#include <deep_gemm/impls/dense_fused_args.hpp>

namespace deep_gemm::dense_fused {

// Pipeline coordinates continue to count logical K tiles. Only A's mapping
// from a tile coordinate to its physical byte address includes the pitch.
template <class Tensor, class K>
__device__ __forceinline__ auto segmented_a_tiles(const Tensor& a, K k) {
    using namespace cute;
    using namespace segmented_fp8_config;
    constexpr int tile_k = decltype(size<1>(a))::value;
    static_assert(tile_k <= kSegmentK && kSegmentK % tile_k == 0);
    const auto k_tiles = make_layout(make_shape(Int<kSegmentK / tile_k>{}, k / Int<kSegmentK>{}),
                                     make_stride(stride<2>(a), Int<kSegmentStrideBytes>{} * stride<1>(a)));
    return make_tensor(a.data(), make_layout(get<0>(a.layout()), get<1>(a.layout()), k_tiles));
}

template <class Mainloop, int StaticK = 0>
struct SegmentedFp8Mainloop : Mainloop {
    using Mainloop::Mainloop;

    template <class Shape, class Tile, class... Args>
    __device__ __forceinline__ auto load_init(const Shape& shape, const Tile& tile, const Args&... args) {
        using namespace cute;
        const auto logical_k = [&] {
            if constexpr (StaticK > 0) return Int<StaticK>{};
            else return get<2>(shape);
        }();
        const auto logical_shape = make_shape(get<0>(shape), get<1>(shape), logical_k, get<3>(shape));
        const auto inputs = Mainloop::load_init(logical_shape, tile, args...);
        auto& desc = this->gmem_tiled_copy_A.desc_;
        // A prefetch one tile past K lands at the descriptor's right edge.
        if constexpr (StaticK > 0) {
            constexpr int padded_bytes = (StaticK / segmented_fp8_config::kSegmentK) *
                                         segmented_fp8_config::kSegmentStrideBytes;
            desc.dim_w = padded_bytes;
            desc.stride_w = padded_bytes;
        } else {
            desc.dim_w = desc.stride_w;
        }
        return make_tuple(segmented_a_tiles(get<0>(inputs), logical_k),
                          get<1>(inputs), get<2>(inputs), get<3>(inputs));
    }

    // Flatten A's (tile within segment, segment) coordinate once. Both operands
    // and their scales advance by logical K tiles, including nonzero split starts.
    template <class ParamsOrAccum, class Inputs, class Accum, class KIterator, class... Args>
    __device__ __forceinline__ void operator()(ParamsOrAccum& params_or_accum, const Inputs& inputs,
                                              Accum& accum, const KIterator& k_tile_iter, int k_tile_count,
                                              Args... args) {
        const int first = cute::crd2idx(*k_tile_iter, cute::shape<2>(cute::get<0>(inputs)));
        Mainloop::operator()(params_or_accum, inputs, accum, cute::counting_iterator<int>{first},
                             k_tile_count, args...);
    }
};

}  // namespace deep_gemm::dense_fused

#ifndef DG_SEGMENTED_LAYOUT_ONLY
#include <deep_gemm/impls/dense_fused.cuh>
#include <cute/arch/copy_ppu0015_aiu.hpp>
#include <cute/arch/mma_ppu0015.hpp>
#include <cutlass/arch/memory.h>

namespace deep_gemm::dense_fused {

template <int Rows>
__device__ __forceinline__ void sparse_copy_fp8_panel(
    uint8_t* target, const uint8_t* source, int rows, int64_t pitch, int first_row) {
    using namespace segmented_fp8_config;
    const unsigned shared = static_cast<unsigned>(__cvta_generic_to_shared(target));
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b8"
        "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
        :: "r"(shared), "l"(source), "r"(kBlockScaleK), "r"(rows), "r"(1),
           "r"(kBlockScaleK), "r"(Rows), "r"(1), "l"(uint64_t(pitch)),
           "l"(uint64_t(kBlockScaleK)), "r"(0), "r"(first_row), "r"(0), "r"(0)
        : "memory");
}

template <bool IsB>
__device__ __forceinline__ void sparse_load_fp8_fragment(
    const uint8_t* panel, int k, uint32_t (&registers)[4]) {
    using namespace segmented_fp8_config;
    constexpr int kSwizzleUnit = 16;
    constexpr int kLaneRows = kMmaRows / 2;
    constexpr int kSwizzlePitch = kLaneRows * kBlockScaleK / kSwizzleUnit;
    const int coordinate = int(__cvta_generic_to_shared(panel + k)) / kSwizzleUnit;
    cute::PPU0015_TSM_LD_SWZL_IMPL<uint8_t, false>()(
        reinterpret_cast<int*>(registers), coordinate,
        IsB ? kSwizzlePitch : 1, IsB ? 1 : kSwizzlePitch, 0);
}

__device__ void segmented_fp8_sparse_split_k(SegmentedFp8Args p) {
    using namespace segmented_fp8_config;
    constexpr int kLanesPerRow = 4;
    constexpr int kOutputsPerLane = 8;
    constexpr int kRegisters = 4;
    constexpr int kPanelsPerSegment = kSegmentK / kBlockScaleK;
    constexpr int kSparseStageBytes = (kMmaRows + kMmaColumns) * kBlockScaleK;
    static_assert(kSparseSharedBytes >= (kWarpsPerBlock - 1) * kOutputsPerLane * kWarpThreads * sizeof(float));

    __shared__ __align__(128) uint8_t shared[kSparseSharedBytes];
    const int partition = threadIdx.x / kWarpThreads;
    const int lane = threadIdx.x % kWarpThreads;
    const int first_row = int(blockIdx.y) * kMmaRows;
    const int first_col = int(blockIdx.x) * kMmaColumns;
    const int groups = p.k / (kBlockScaleK * kWarpsPerBlock);
    const int first_group = partition * groups;
    const int row0 = first_row + lane / kLanesPerRow;
    const int row1 = row0 + kMmaRows / 2;
    uint8_t* warp_stage = shared + partition * kSparseStages * kSparseStageBytes;
    auto issue = [&](int stage, int group) {
        const int physical_k = group / kPanelsPerSegment * kSegmentStrideBytes
                             + group % kPanelsPerSegment * kBlockScaleK;
        uint8_t* a = warp_stage + stage * kSparseStageBytes;
        uint8_t* b = a + kMmaRows * kBlockScaleK;
        sparse_copy_fp8_panel<kMmaRows>(a, p.a + physical_k, p.m, p.pitch_a, first_row);
        sparse_copy_fp8_panel<kMmaColumns>(b, p.b + group * kBlockScaleK, p.n, p.pitch_b, first_col);
        cutlass::arch::cp_async_fence();
    };

    #pragma unroll
    for (int stage = 0; stage < kSparseStages; ++stage) issue(stage, first_group + stage);
    float partial[kOutputsPerLane] = {};
    for (int offset = 0; offset < groups; ++offset) {
        const int stage = offset % kSparseStages;
        const int group = first_group + offset;
        cutlass::arch::cp_async_wait<kSparseStages - 1>();
        // Input panels are private to the partition warp.
        __syncwarp();

        const uint8_t* a = warp_stage + stage * kSparseStageBytes;
        const uint8_t* b = a + kMmaRows * kBlockScaleK;
        float dot[kOutputsPerLane] = {};
        #pragma unroll
        for (int k = 0; k < kBlockScaleK; k += kMmaK) {
            uint32_t a_regs[kRegisters], b_regs[kRegisters];
            sparse_load_fp8_fragment<false>(a, k, a_regs);
            sparse_load_fp8_fragment<true>(b, k, b_regs);
            cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN::fma(
                dot[0], dot[1], dot[2], dot[3], dot[4], dot[5], dot[6], dot[7],
                a_regs[0], a_regs[1], a_regs[2], a_regs[3],
                b_regs[0], b_regs[1], b_regs[2], b_regs[3],
                dot[0], dot[1], dot[2], dot[3], dot[4], dot[5], dot[6], dot[7]);
        }

        __syncwarp();
        if (offset + kSparseStages < groups) issue(stage, group + kSparseStages);
        else cutlass::arch::cp_async_fence();

        const int logical_k = group * kBlockScaleK;
        const float b_scale = scale_at(p.sb, first_col, logical_k);
        const float a_scale0 = row0 < p.m ? scale_at(p.sa, row0, logical_k) * b_scale : 0.0f;
        const float a_scale1 = row1 < p.m ? scale_at(p.sa, row1, logical_k) * b_scale : 0.0f;
        #pragma unroll
        for (int i = 0; i < kOutputsPerLane; ++i)
            partial[i] = fmaf(dot[i], i / 2 % 2 ? a_scale1 : a_scale0, partial[i]);
    }
    cutlass::arch::cp_async_wait<0>();
    __syncthreads();

    // All input copies are drained. Reuse the panel storage for warp partials.
    auto* reduction = reinterpret_cast<float (*)[kOutputsPerLane][kWarpThreads]>(shared);
    if (partition > 0) {
        #pragma unroll
        for (int i = 0; i < kOutputsPerLane; ++i) reduction[partition - 1][i][lane] = partial[i];
    }
    __syncthreads();
    if (partition != 0) return;

    #pragma unroll
    for (int i = 0; i < kOutputsPerLane; ++i) {
        #pragma unroll
        for (int peer = 0; peer < kWarpsPerBlock - 1; ++peer) partial[i] += reduction[peer][i][lane];
        const int row = i / 2 % 2 ? row1 : row0;
        const int col = first_col + 2 * (lane % kLanesPerRow) + i % 2 + kMmaColumns / 2 * (i / 4);
        if (row < p.m) static_cast<BF16*>(p.out)[row * p.pitch_d + col] = BF16(partial[i]);
    }
}

// Read only logical FP8 bytes. This path handles storage offsets and scale
// layouts that the native AIU GEMM cannot consume directly.
template <bool ChannelWise>
__device__ void segmented_fp8_gemm(SegmentedFp8Args p) {
    using namespace segmented_fp8_config;
    constexpr int kLanesPerRow = 4;
    constexpr int kRegisters = 4;
    constexpr int kOutputsPerLane = 8;
    const int lane = threadIdx.x % kWarpThreads;
    const int col_base = int(blockIdx.x) * kTileColumns + (threadIdx.x / kWarpThreads) * kMmaColumns;
    if (col_base >= p.n) return;
    const int input_row = lane / kLanesPerRow;
    const int k_lane = (lane % kLanesPerRow) * kRegisters;
    const int output_col = col_base + (lane % kLanesPerRow) * 2;
    const int group_k = ChannelWise ? p.k : kBlockScaleK;

    for (int64_t first = int64_t(blockIdx.y) * kMmaRows; first < p.m;
         first += int64_t(gridDim.y) * kMmaRows) {
        const int row_base = int(first);
        float accum[kOutputsPerLane] = {};
        for (int group = 0; group < p.k; group += group_k) {
            float dot[kOutputsPerLane] = {};
            for (int k = group; k < group + group_k; k += kMmaK) {
                // A 32-element MMA stays inside a segment. Only A skips the padding.
                static_assert(kSegmentK % kMmaK == 0);
                const auto* segment = p.a + int64_t(k / kSegmentK) * kSegmentStrideBytes;
                const int within = k % kSegmentK;
                uint32_t a[kRegisters], b[kRegisters];
                #pragma unroll
                for (int r = 0; r < kRegisters; ++r) {
                    a[r] = operand(segment, p.pitch_a, row_base + input_row + kMmaRows / 2 * (r % 2),
                                          p.m, within + k_lane + kMmaK / 2 * (r / 2));
                    b[r] = operand(p.b, p.pitch_b, col_base + input_row + kMmaColumns / 2 * (r / 2),
                                          p.n, k + k_lane + kMmaK / 2 * (r % 2));
                }
                cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN::fma(
                    dot[0], dot[1], dot[2], dot[3], dot[4], dot[5], dot[6], dot[7],
                    a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3],
                    dot[0], dot[1], dot[2], dot[3], dot[4], dot[5], dot[6], dot[7]);
            }
            #pragma unroll
            for (int r = 0; r < kOutputsPerLane; ++r) {
                const int row = row_base + input_row + kMmaRows / 2 * (r / 2 % 2);
                const int col = output_col + (r % 2) + kMmaColumns / 2 * (r / 4);
                if (row < p.m && col < p.n) {
                    const float scale = scale_at(p.sa, row, group) * scale_at(p.sb, col, group);
                    if constexpr (ChannelWise) accum[r] = dot[r] * scale;
                    else accum[r] = fmaf(dot[r], scale, accum[r]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < kOutputsPerLane; ++r) {
            const int row = row_base + input_row + kMmaRows / 2 * (r / 2 % 2);
            const int col = output_col + (r % 2) + kMmaColumns / 2 * (r / 4);
            if (row < p.m && col < p.n)
                static_cast<BF16*>(p.out)[row * p.pitch_d + col] = BF16(accum[r]);
        }
    }
}

}  // namespace deep_gemm::dense_fused

#endif
