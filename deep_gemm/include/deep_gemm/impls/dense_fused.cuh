#pragma once
#include <cutlass/bfloat16.h>
#include <cute/arch/mma_ppu0015.hpp>
#include <deep_gemm/impls/dense_fused_args.hpp>

namespace deep_gemm::dense_fused {
using BF16 = cutlass::bfloat16_t;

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

__device__ void swiglu(RowArgs p) {
    const int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
    const auto row = idx / 2816;
    const auto gate = p.product[row * 5632 + idx % 2816];
    const auto up = p.product[row * 5632 + idx % 2816 + 2816];
    static_cast<BF16*>(p.out)[idx] = BF16((gate * __ppu_sgmdf(gate)) * up);
}

__device__ float scale_at(Scales s, int row, int k) {
    const int group = k / s.gran_k;
    const auto offset = int64_t(row / s.gran_rows) * s.row_stride;
    if (!s.packed) return static_cast<const float*>(s.data)[offset + group * s.k_stride];
    const auto word = static_cast<const uint32_t*>(s.data)[offset + (group / 4) * s.k_stride];
    const uint32_t e = (word >> ((group % 4) * 8)) & 255;
    if (e == 0) return __uint_as_float(0x00400000u);
    return e == 255 ? __uint_as_float(0x7fc00000u) : __uint_as_float(e << 23);
}

// One MMA operand register holds four consecutive E4M3 elements. Every E2M1
// value has an exact E4M3 encoding, so mixed and packed inputs share the MMA.
template <bool FP4>
__device__ uint32_t operand(const uint8_t* data, int64_t pitch, int row, int rows, int k) {
    if (row >= rows) return 0;
    const auto ptr = data + row * pitch + (FP4 ? k / 2 : k);
    if constexpr (!FP4) {
        return uint32_t(ptr[0]) | uint32_t(ptr[1]) << 8 | uint32_t(ptr[2]) << 16 | uint32_t(ptr[3]) << 24;
    } else {
        constexpr uint8_t e4[8] = {0, 0x30, 0x38, 0x3c, 0x40, 0x44, 0x48, 0x4c};
        uint32_t packed = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int nibble = (ptr[j / 2] >> (4 * (j % 2))) & 15;
            packed |= uint32_t(e4[nibble & 7] | ((nibble & 8) << 4)) << (j * 8);
        }
        return packed;
    }
}

// Lane/register mapping follows ACTLIZE's PPU0015_16x16x32 MMA_Traits.
// A segmented tile never crosses a 256-element boundary because K advances by 32.
template <bool Segmented, bool A4, bool B4, typename Out>
__device__ void block_gemm(BlockArgs p) {
    const int lane = threadIdx.x % 32;
    const int row0 = blockIdx.y * 16;
    const int col0 = (blockIdx.x * 4 + threadIdx.x / 32) * 16;
    if (col0 >= p.n) return;
    const int lo = lane / 4, kk = (lane % 4) * 4;
    float accum[8] = {};
    for (int k = 0; k < p.k; k += 32) {
        const int64_t segment = Segmented ? int64_t(k / 256) * 384 : 0;
        const int ak = Segmented ? k % 256 : k;
        uint32_t a[4], b[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            a[r] = operand<A4>(p.a + segment, p.pitch_a, row0 + lo + 8 * (r % 2), p.m, ak + kk + 16 * (r / 2));
            b[r] = operand<B4>(p.b, p.pitch_b, col0 + lo + 8 * (r / 2), p.n, k + kk + 16 * (r % 2));
        }
        float v[8];
        cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN::fma(v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],
            a[0],a[1],a[2],a[3],b[0],b[1],b[2],b[3],0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = row0 + lo + ((r / 2) % 2) * 8;
            const int col = col0 + (lane % 4) * 2 + (r % 2) + (r / 4) * 8;
            if (row < p.m && col < p.n)
                accum[r] += (v[r] * scale_at(p.sa, row, k)) * scale_at(p.sb, col, k);
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int row = row0 + lo + ((r / 2) % 2) * 8;
        const int col = col0 + (lane % 4) * 2 + (r % 2) + (r / 4) * 8;
        if (row < p.m && col < p.n) {
            const float c = p.addend ? float(static_cast<const Out*>(p.addend)[row * p.pitch_c + col]) : 0;
            static_cast<Out*>(p.out)[row * p.pitch_d + col] = Out(accum[r] + c);
        }
    }
}
}  // namespace deep_gemm::dense_fused
