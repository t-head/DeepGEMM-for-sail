#pragma once
#include <cutlass/bfloat16.h>
#include <cutlass/array.h>
#include <deep_gemm/cute_free/arch/ppu_common.cuh>
#include <deep_gemm/impls/dense_fused_args.hpp>

namespace deep_gemm::dense_fused {
using BF16 = cutlass::bfloat16_t;

// A 2x2 patch fits in two 32-bit reads. Exchange its BF16 halves in
// registers, then transpose whole words through two bank-padded planes.
// Four words per packet give a 16-byte load/store when both pitches allow it.
template <int Words>
__device__ void transpose_bf16_pairs(RepackArgs p) {
    static_assert(Words == 1 || Words == 4);
    using Packet = cutlass::AlignedArray<uint32_t, Words, 4 * Words>;
    constexpr int groups = 32 / Words;
    __shared__ uint32_t even[32][33], odd[32][33];
    const auto input = reinterpret_cast<const Packet*>(p.input);
    auto output = reinterpret_cast<Packet*>(p.output);
    const int k0 = int(blockIdx.x) * 64;
    for (int64_t r0 = int64_t(blockIdx.y) * 64; r0 < p.rows; r0 += int64_t(gridDim.y) * 64) {
        #pragma unroll
        for (int j = 0; j < 32 * groups / 256; ++j) {
            const int i = threadIdx.x + j * 256, kp = i / groups, rg = i % groups;
            Packet lo{}, hi{};
            if (k0 + 2 * kp < p.k && r0 + 2 * Words * rg < p.rows) {
                const int pitch = p.rows / (2 * Words);
                const int64_t index = int64_t(k0 + 2 * kp) * pitch + r0 / (2 * Words) + rg;
                lo = input[index];
                hi = input[index + pitch];
            }
            #pragma unroll
            for (int w = 0; w < Words; ++w) {
                even[kp][rg * Words + w] = (lo[w] & 0xffffu) | (hi[w] << 16);
                odd[kp][rg * Words + w] = (lo[w] >> 16) | (hi[w] & 0xffff0000u);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 32 * groups / 256; ++j) {
            const int i = threadIdx.x + j * 256, rp = i / groups, kg = i % groups;
            if (r0 + 2 * rp < p.rows && k0 + 2 * Words * kg < p.k) {
                Packet lo, hi;
                #pragma unroll
                for (int w = 0; w < Words; ++w) {
                    lo[w] = even[kg * Words + w][rp];
                    hi[w] = odd[kg * Words + w][rp];
                }
                const int pitch = p.k / (2 * Words);
                const int64_t index = (r0 + 2 * rp) * pitch + k0 / (2 * Words) + kg;
                output[index] = lo;
                output[index + pitch] = hi;
            }
        }
        __syncthreads();
    }
}

}  // namespace deep_gemm::dense_fused
