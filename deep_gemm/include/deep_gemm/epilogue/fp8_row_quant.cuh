#pragma once
#include <hggc_fp8.h>
#include <deep_gemm/tix/utils.cuh>
#include <deep_gemm/tix/ld_st.cuh>

namespace deep_gemm {
// Channelwise A8W8 contract: one FP32 dequantization scale per complete row.
// Threads == 32 processes one row per warp without CTA scratch or barriers.
template<int Threads>
__device__ __forceinline__ void quantize_fp8_row(
        const __ppu_bfloat16* input, uint8_t* output, float* scale, int width, float* warp_max) {
    const int tid = Threads == 32 ? threadIdx.x % 32 : threadIdx.x;
    float amax = 1e-10f;
    if constexpr (Threads == 32) {
        for (int i = tid; i < width / 2; i += Threads) {
            const float2 x = __bfloat1622float2(reinterpret_cast<const __ppu_bfloat162*>(input)[i]);
            amax = fmaxf(amax, fmaxf(fabsf(x.x), fabsf(x.y)));
        }
        if ((width & 1) && tid == 0)
            amax = fmaxf(amax, fabsf(__bfloat162float(input[width - 1])));
    } else {
        for (int i = tid; i < width; i += Threads)
            amax = fmaxf(amax, fabsf(__bfloat162float(input[i])));
    }
    if constexpr (Threads == 32) {
        #pragma unroll
        for (int offset = 16; offset; offset >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    } else {
        amax = tix::block_reduce_max<Threads>(amax, warp_max, 1e-10f);
    }
    const float sf = amax / 448.0f;
    const float inverse = 1.0f / sf;
    if (tid == 0) *scale = sf;
    for (int i = tid; i < width / 2; i += Threads) {
        const float2 x = __bfloat1622float2(reinterpret_cast<const __ppu_bfloat162*>(input)[i]);
        reinterpret_cast<uint16_t*>(output)[i] = __hg_cvt_float2_to_fp8x2(
            make_float2(x.x * inverse, x.y * inverse), __HG_SATFINITE, __HG_E4M3);
    }
    if constexpr (Threads > 32) __syncthreads();
}
}
