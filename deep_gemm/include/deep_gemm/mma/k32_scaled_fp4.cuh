#pragma once
#include <cute/arch/mma_ppu0015.hpp>

namespace deep_gemm::dense_fused {

// Each K32 dot gets its own scale and a zero tensor accumulator. Adding
// both partials in FP32 preserves the small half of a K64 and prevents
// repeated tensor-accumulator realignment during long reductions.
__device__ __forceinline__ void accumulate_k32_fp4(
    float (&accum)[8], uint32_t a_low, uint32_t a_high,
    uint32_t b0_low, uint32_t b0_high, uint32_t b1_low, uint32_t b1_high,
    uint32_t a_scale, uint32_t b_scales) {
    using Native = cute::PPU0015_16x16x64_F32F4F4F32_TN;
    const auto broadcast_half = [](uint32_t word) { return (word & 0x00ff00ffu)*0x101u; };
    const uint32_t a_scales = a_scale | (a_scale << 16);
    float lo[8], hi[8];
    Native::fma(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7],
                a_low, a_low, 0, 0, b0_low, 0, b1_low, 0, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
                broadcast_half(a_scales), broadcast_half(b_scales), 0u, 0u);
    Native::fma(hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7],
                0, 0, a_high, a_high, 0, b0_high, 0, b1_high, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
                broadcast_half(a_scales >> 8), broadcast_half(b_scales >> 8), 0u, 0u);
    #pragma unroll
    for (int i=0; i<8; ++i)
        accum[i] = __fadd_rn(__fadd_rn(accum[i], lo[i]), hi[i]);
}
}  // namespace deep_gemm::dense_fused
