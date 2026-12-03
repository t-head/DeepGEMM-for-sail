#pragma once
#include <cute/atom/mma_traits_ppu0015.hpp>

namespace cute {

// One native K64 instruction aligns the two K32 block sums before adding
// them to C. A large exponent difference can discard the smaller block
// (256 + 0.25 becomes 256). Isolate the halves and apply each exponent
// before FP32 accumulation to preserve the public K32 scaling contract.
struct K32ScaledFP4Mma : PPU0015_16x16x64_F32F4F4F32_TN {
    CUTE_DEVICE static void fma(
        float& d0,float& d1,float& d2,float& d3,float& d4,float& d5,float& d6,float& d7,
        uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,
        uint32_t b0,uint32_t b1,uint32_t b2,uint32_t b3,
        float c0,float c1,float c2,float c3,float c4,float c5,float c6,float c7,
        uint32_t sa,uint32_t sb,uint32_t select_a,uint32_t select_b) {
        using Native = PPU0015_16x16x64_F32F4F4F32_TN;
        const auto lower = [](uint32_t word) { return (word & 0x00ff00ffu)*0x101u; };
        float v[8];
        Native::fma(v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],
                    a0,a1,0,0,b0,0,b2,0,c0,c1,c2,c3,c4,c5,c6,c7,
                    lower(sa),lower(sb),select_a,select_b);
        Native::fma(d0,d1,d2,d3,d4,d5,d6,d7,0,0,a2,a3,0,b1,0,b3,
                    v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],
                    lower(sa>>8),lower(sb>>8),select_a,select_b);
    }
};

template <> struct MMA_Traits<K32ScaledFP4Mma> : MMA_Traits<PPU0015_16x16x64_F32F4F4F32_TN> {};
} // namespace cute
