#pragma once

#include <deep_gemm/impls/dense_fused.cuh>

namespace deep_gemm::dense_fused {

template <bool Bias>
__device__ void add_norm(RowArgs p) {
    const int lane = threadIdx.x;
    const int64_t row = int64_t(blockIdx.x) * 1024;
    auto residual = static_cast<BF16*>(p.residual) + row;
    auto out = static_cast<BF16*>(p.out) + row;
    BF16 saved[4];
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = lane + j * 256;
        float x = p.product[row + col];
        if constexpr (Bias) x += float(static_cast<const BF16*>(p.bias)[col]);
        saved[j] = BF16(x + float(residual[col]));
        residual[col] = saved[j];
        sum = fmaf(float(saved[j]), float(saved[j]), sum);
    }
    __shared__ float sums[8];
    for (int delta = 16; delta; delta /= 2) sum += __shfl_down_sync(0xffffffff, sum, delta);
    if (lane % 32 == 0) sums[lane / 32] = sum;
    __syncthreads();
    if (lane < 32) {
        sum = lane < 8 ? sums[lane] : 0;
        for (int delta = 4; delta; delta /= 2) sum += __shfl_down_sync(0xffffffff, sum, delta);
        if (lane == 0) sums[0] = rsqrtf(sum / 1024.f + 1e-6f);
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = lane + j * 256;
        out[col] = BF16((float(saved[j]) * float(static_cast<const BF16*>(p.gamma)[col])) * sums[0]);
    }
}

// Four adjacent channels per vector for the fixed-width epilogues.
using BF16x4 = cutlass::AlignedArray<BF16, 4, 8>;
using F32x4 = cutlass::AlignedArray<float, 4, 16>;

// One CTA owns all 1024 channels. Both paths reduce the same rounded residual.
template <bool Aligned>
__device__ __forceinline__ BF16x4 load_row_vec(const void* data, int64_t index) {
    if constexpr (Aligned) return static_cast<const BF16x4*>(data)[index];
    BF16x4 v;
    #pragma unroll
    for (int i=0; i<4; ++i) v[i] = static_cast<const BF16*>(data)[4*index+i];
    return v;
}

template <bool Aligned>
__device__ __forceinline__ void store_row_vec(void* data, int64_t index, const BF16x4& v) {
    if constexpr (Aligned) {
        static_cast<BF16x4*>(data)[index] = v;
    } else {
        #pragma unroll
        for (int i=0; i<4; ++i) static_cast<BF16*>(data)[4*index+i] = v[i];
    }
}

template <bool AddProjection, bool Bias, bool Aligned=true>
__device__ void normalize_row(RowArgs p) {
    constexpr int threads = AddProjection ? 256 : 128;
    constexpr int vectors = 256/threads;
    const int tid = threadIdx.x;
    const int64_t base = int64_t(blockIdx.x) * 256;
    BF16x4 x[vectors];
    float sum = 0;
    #pragma unroll
    for (int j=0; j<vectors; ++j) {
        const int col = tid+j*threads;
        x[j] = load_row_vec<Aligned>(p.residual, base+col);
        if constexpr (AddProjection) {
            auto z = reinterpret_cast<const F32x4*>(p.product)[base+col];
            if constexpr (Bias) {
                const auto b = load_row_vec<Aligned>(p.bias, col);
                #pragma unroll
                for (int v=0; v<4; ++v) z[v] += float(b[v]);
            }
            #pragma unroll
            for (int v=0; v<4; ++v) x[j][v] = BF16(z[v]+float(x[j][v]));
            store_row_vec<Aligned>(p.residual, base+col, x[j]);
        }
        #pragma unroll
        for (int v=0; v<4; ++v) sum = fmaf(float(x[j][v]), float(x[j][v]), sum);
    }
    __shared__ float warp_sum[threads/32];
    #pragma unroll
    for (int delta=16; delta; delta/=2) sum += __shfl_down_sync(0xffffffff, sum, delta);
    if (tid%32 == 0) warp_sum[tid/32] = sum;
    __syncthreads();
    float total = (warp_sum[0]+warp_sum[1])+(warp_sum[2]+warp_sum[3]);
    if constexpr (threads == 256) total += (warp_sum[4]+warp_sum[5])+(warp_sum[6]+warp_sum[7]);
    const float inv = rsqrtf(total/1024.f+1e-6f);
    #pragma unroll
    for (int j=0; j<vectors; ++j) {
        const auto g = load_row_vec<Aligned>(p.gamma, tid+j*threads);
        BF16x4 out;
        #pragma unroll
        for (int v=0; v<4; ++v) out[v] = BF16((float(x[j][v])*float(g[v]))*inv);
        store_row_vec<Aligned>(p.out, base+tid+j*threads, out);
    }
}

}  // namespace deep_gemm::dense_fused
