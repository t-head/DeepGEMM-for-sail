#pragma once

#include <cutlass/bfloat16.h>

namespace deep_gemm {

// Follow ATen's four FP32 accumulators and reduction order for BF16 sum.
#if !DG_BIAS_FINAL
extern "C" __global__ void bf16_deep_gemm_bias_partial(
        const cutlass::bfloat16_t* grad, float* scratch, int m, int n, int groups, int tail) {
    constexpr int width = DG_BIAS_WIDTH;
    struct alignas(2 * width) Vec { cutlass::bfloat16_t x[width]; };
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int part = tid / 8 % 4;
    const int first = (tid / 32 * 8 + tid % 8) * width;
    const int total = DG_BIAS_SPLIT ? groups + tail : groups;
    for (int idx = first; idx < n * total; idx += blockDim.x * gridDim.x * width / 4) {
        const bool second = DG_BIAS_SPLIT && idx >= groups * n;
        const int count = second ? tail : groups;
        const int rows = DG_BIAS_SPLIT ? (second ? m - m / 2 : m / 2) : m;
        const auto* input = second ? grad + (m / 2) * n : grad;
        const int group = idx / n - (second ? groups : 0);
        const int offset = (group * 4 + part) * n + idx % n;
        const int stride = 16 * count * n;
        float sums[width] = {};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float acc[width] = {};
            for (int j = offset + i * count * 4 * n; j < rows * n; j += stride) {
                auto v = *reinterpret_cast<const Vec*>(input + j);
                #pragma unroll
                for (int l = 0; l < width; ++l) acc[l] += float(v.x[l]);
            }
            #pragma unroll
            for (int l = 0; l < width; ++l) sums[l] += acc[l];
        }
        #pragma unroll
        for (int i = 0; i < width; ++i) {
            const float pair = sums[i] + __shfl_xor_sync(0xffffffffu, sums[i], 16);
            const float sum = pair + __shfl_xor_sync(0xffffffffu, pair, 8);
            if (!part) scratch[idx + i] = sum;
        }
    }
}
#else
extern "C" __global__ void bf16_deep_gemm_bias_final(
        const float* scratch, cutlass::bfloat16_t* db, int n, int groups, int tail) {
    constexpr int parts = DG_BIAS_SPLIT ? 2 : 1;
    const int col = blockIdx.x * 32 + threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int t = threadIdx.x;
    __shared__ float s[parts][128];
    #pragma unroll
    for (int i = 0; i < parts; ++i) {
        const int count = i ? tail : groups;
        const auto* input = scratch + i * groups * n;
        float sum = 0;
        #pragma unroll 4
        for (int c = warp; c < count; c += 4)
            sum += input[c * n + col];
        s[i][t] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        // Combine both FP32 reductions before the single BF16 rounding.
        float values[parts];
        #pragma unroll
        for (int i = 0; i < parts; ++i)
            values[i] = (s[i][t] + s[i][t + 64]) + (s[i][t + 32] + s[i][t + 96]);
        if constexpr (parts == 2)
            values[0] += values[1];
        db[col] = cutlass::bfloat16_t(values[0]);
    }
}
#endif

} // namespace deep_gemm
