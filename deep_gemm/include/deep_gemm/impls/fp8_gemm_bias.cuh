/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
 * SPDX-License-Identifier: MIT
 **************************************************************************************************/

#pragma once

#include <hggc_fp8.h>
#include <cute/arch/mma_ppu0015.hpp>
#include <deep_gemm/impls/dense_fused.cuh>

namespace deep_gemm::dense_fused {

// Transpose word-aligned E4M3 inputs in 64-by-64 tiles. Both dimensions
// are multiples of four, so a word contains four complete elements.
__device__ void transpose_mn_words(RepackArgs p) {
    constexpr int bits = 8, lanes = 4, groups = 64 / lanes;
    constexpr uint32_t mask = (1u << bits) - 1;
    __shared__ uint32_t words[64][groups + 1];
    const int k0 = int(blockIdx.x) * 64;
    for (int64_t r0 = int64_t(blockIdx.y) * 64; r0 < p.rows; r0 += int64_t(gridDim.y) * 64) {
        #pragma unroll
        for (int j = 0; j < 64 * groups / 256; ++j) {
            const int i = threadIdx.x + j * 256, k = i / groups, g = i % groups;
            words[k][g] = k0 + k < p.k && r0 + lanes * g < p.rows ?
                reinterpret_cast<const uint32_t*>(p.input)[int64_t(k0 + k) * (p.rows / lanes) + r0 / lanes + g] : 0;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 64 * groups / 256; ++j) {
            const int i = threadIdx.x + j * 256, r = i / groups, k = (i % groups) * lanes;
            if (r0 + r < p.rows && k0 + k < p.k) {
                uint32_t out = 0;
                #pragma unroll
                for (int v = 0; v < lanes; ++v)
                    out |= ((words[k + v][r / lanes] >> ((r % lanes) * bits)) & mask) << (v * bits);
                reinterpret_cast<uint32_t*>(p.output)[(r0 + r) * (p.k / lanes) + (k0 + k) / lanes] = out;
            }
        }
        __syncthreads();
    }
}

// The same 16-by-64 tile is used for unaligned shapes and for recomputation.
template <typename Out>
__device__ void block_gemm(BlockArgs p, int row0 = -1, int col_base = -1) {
    const int lane = threadIdx.x % 32;
    if (row0 < 0) row0 = blockIdx.y * 16;
    const int col0 = (col_base < 0 ? int(blockIdx.x) * 64 : col_base) + threadIdx.x / 32 * 16;
    if (col0 >= p.n) return;
    const int lo = lane / 4, kk = (lane % 4) * 4;
    float accum[8] = {};
    for (int k = 0; k < p.k; k += 32) {
        uint32_t a[4], b[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            a[r] = operand(p.a, p.pitch_a, row0 + lo + 8 * (r % 2), p.m, k + kk + 16 * (r / 2));
            b[r] = operand(p.b, p.pitch_b, col0 + lo + 8 * (r / 2), p.n, k + kk + 16 * (r % 2));
        }
        float v[8];
        cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN::fma(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7],
            a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);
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
            const float c = float(static_cast<const Out*>(p.bias)[col]);
            static_cast<Out*>(p.out)[row * p.pitch_d + col] = Out(accum[r] + c);
        }
    }
}

// E4M3 values lie between 2^-9 and 2^9 in magnitude, excluding zero.
// Bound the scaled inputs so a product stays normal and a K-term sum fits FP32.
struct SafeScaleRange {
    static constexpr int kExponentBias = 127;
    static constexpr int kMagnitudeBits = 9;
    static constexpr uint32_t kMinCode = kExponentBias - 63 + kMagnitudeBits;
    uint32_t span;

    __device__ explicit SafeScaleRange(int k) {
        const int ceil_log2_k = 32 - __clz(static_cast<uint32_t>(k - 1));
        const int max_exponent = (kExponentBias - ceil_log2_k) / 2 - kMagnitudeBits;
        span = kExponentBias + max_exponent - kMinCode;
    }

    __device__ __forceinline__ bool contains(uint32_t code) const {
        return code - kMinCode <= span;
    }
};

// Decodes and scales a block of rows from `p.data` into BF16 `p.output` using
// `p.sf`. The operand-relative CTA index `block` selects the rows;
// `p.unsafe_rows` records which rows require recomputation.
__device__ void expand_scaled_operand(OperandArgs p, int block) {
    const SafeScaleRange range(p.k);
    const int lane = threadIdx.x % 32;
    const int row = block * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= p.rows) return;
    using BVec = cutlass::AlignedArray<uint32_t, 4, 16>;
    auto dst = static_cast<BVec*>(p.output) + int64_t(row) * (p.k / 8);
    const auto src = p.data + row * p.pitch;
    bool unsafe = false;
    for (int k = lane * 8; k < p.k; k += 256) {
        const float factor = scale_at(p.sf, row, k);
        const uint32_t bits = __float_as_uint(factor);
        // Only powers of two preserve every input bit in this range.
        unsafe |= (bits & 0x807fffffu) != 0 || !range.contains(bits >> 23);
        const auto x = *reinterpret_cast<const uint2*>(src + k);
        const uint32_t words[] = {x.x, x.y};
        BVec result;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto pair = uint16_t(words[i / 2] >> (16 * (i % 2)));
            const __half2 h = static_cast<__half2>(__hg_cvt_fp8x2_to_halfraw2(pair, __HG_E4M3));
            const float2 f = __half22float2(h);
            result[i] = uint32_t(BF16(f.x * factor).raw()) | (uint32_t(BF16(f.y * factor).raw()) << 16);
        }
        dst[k / 8] = result;
    }
    const bool any = __any_sync(0xffffffff, unsafe);
    if (!lane) p.unsafe_rows[row] = any;
}

// A CTA owns rows of exactly one operand. Both input conversions share one launch.
// Prepares the quantized inputs in `p.a` and `p.b` into their respective BF16
// outputs and per-row flags. The first `p.blocks_a` CTAs process A, and the
// remaining CTAs process B.
__device__ void prepare_operands(PrepareArgs p) {
    const int block = int(blockIdx.x);
    if (block < p.blocks_a) expand_scaled_operand(p.a, block);
    else expand_scaled_operand(p.b, block - p.blocks_a);
}

__device__ __forceinline__ uint32_t aligned_fragment(const uint8_t* ptr, int k) {
    return *reinterpret_cast<const uint32_t*>(ptr + k);
}

// Four warps reduce disjoint K128 groups for the same 16 output columns.
template <typename Out>
__device__ void single_row_gemm(BlockArgs p) {
    constexpr int warps = 4;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int n0 = blockIdx.x * 16, row_b = n0 + lane / 4;
    const auto b0 = p.b + row_b * p.pitch_b;
    const auto b1 = b0 + 8 * p.pitch_b;
    const int col = n0 + (lane % 4) * 2;
    float accum[8] = {};
    for (int kb = warp; kb < p.k / 128; kb += warps) {
        const auto a = p.a + kb * 128;
        const auto x = b0 + kb * 128, y = b1 + kb * 128;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = j * 32 + (lane % 4) * 4;
            const auto aa = aligned_fragment(a, k), ab = aligned_fragment(a, k + 16);
            float v[8];
            cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN::fma(
                v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], aa, aa, ab, ab,
                aligned_fragment(x, k), aligned_fragment(x, k + 16),
                aligned_fragment(y, k), aligned_fragment(y, k + 16), 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int index = (i / 2) * 4 + i % 2;
                const float fa = scale_at(p.sa, 0, kb * 128 + j * 32);
                const float fb = scale_at(p.sb, col + i / 2 * 8 + i % 2, kb * 128 + j * 32);
                accum[index] += (v[index] * fa) * fb;
            }
        }
    }
    __shared__ float partial[warps][16];
    if (lane < 4) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) partial[warp][lane * 2 + i / 2 * 8 + i % 2] = accum[i / 2 * 4 + i % 2];
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        const int i = threadIdx.x;
        float sum = (partial[0][i] + partial[1][i]) + (partial[2][i] + partial[3][i]);
        sum += float(static_cast<const Out*>(p.bias)[n0 + i]);
        static_cast<Out*>(p.out)[n0 + i] = Out(sum);
    }
}

// Recompute only tiles containing a row that lost precision in preparation.
template <typename Out>
__device__ void repair_scaled_tiles(BlockArgs p) {
    const int m_tiles = (p.m + 63) / 64;
    const int strips = int(gridDim.y);
    const int rows_per_strip = ((m_tiles + strips - 1) / strips) * 64;
    const int first = blockIdx.y * rows_per_strip, n0 = blockIdx.x * 64;
    const int end = min(first + rows_per_strip, p.m), tid = threadIdx.x;
    const bool unsafe_b = tid < 64 && p.unsafe_b[n0 + tid];
    bool unsafe = unsafe_b;
    for (int m = first + tid; m < end; m += 128) unsafe |= p.unsafe_a[m] != 0;
    if (!__syncthreads_or(unsafe)) return;
    for (int m0 = first; m0 < end; m0 += 64) {
        if (__syncthreads_or(unsafe_b || (tid < 64 && m0 + tid < end && p.unsafe_a[m0 + tid]))) {
            for (int row = m0; row < min(m0 + 64, end); row += 16)
                block_gemm<Out>(p, row, n0);
        }
    }
}

}  // namespace deep_gemm::dense_fused
