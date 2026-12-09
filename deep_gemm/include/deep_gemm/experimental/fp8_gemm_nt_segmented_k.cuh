#pragma once

#include <deep_gemm/impls/dense_fused.cuh>

namespace deep_gemm::dense_fused {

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
                uint32_t a[kRegisters], b[kRegisters];
                #pragma unroll
                for (int r = 0; r < kRegisters; ++r) {
                    a[r] = operand<false>(p.a, p.pitch_a, row_base + input_row + kMmaRows / 2 * (r % 2),
                                          p.m, k + k_lane + kMmaK / 2 * (r / 2));
                    b[r] = operand<false>(p.b, p.pitch_b, col_base + input_row + kMmaColumns / 2 * (r / 2),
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
