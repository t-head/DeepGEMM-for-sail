#pragma once

namespace deep_gemm::paged_mqa_moba_logits::fp8 {

using U4 = unsigned __attribute__((ext_vector_type(4)));
using F8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ unsigned e4m3(unsigned x, uint2 lut) {
    // Map four E2M1 magnitudes to E4M3 and preserve the signs, including -0.
    return __byte_perm(lut.x, lut.y, x & 0x7777) | __byte_perm(0x8000, 0, (x >> 3) & 0x1111);
}

__device__ __forceinline__ uint2 scale_lut(unsigned e) {
    unsigned a = (e - 127u) * 8u;
    return make_uint2(0x3c383000u + a * 0x01010100u, 0x4c484440u + a * 0x01010101u);
}

// SAIL TC02 MXFP4. Reference layout in ppu0015_w4fa8_gemm.cuh.
__device__ __forceinline__ F8 mx_project(U4 a, U4 b, unsigned scale) {
    float d[8];
    asm("ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, "
        "{%16,%16,%16,%16,%16,%16,%16,%16}, {%17,%18}, %19, %19, 0;"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "f"(0.f),
          "r"(scale), "r"(0x7f7f7f7fu), "r"(0u));
    return F8{d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]};
}

// Each lane chooses two of the four words of its identity fragment.
template <int Slice> __device__ __forceinline__ U4 mx_identity(int lane) {
    unsigned h = lane / 4, t = lane % 4;
    // One lane per row group supplies both nibbles. The other half of
    // the identity follows by shifting four E2M1 values.
    unsigned a = t == h / 2 ? 2u << (4 * (h & 1u) + 16 * (Slice % 2)) : 0u;
    unsigned b = a << 8;
    return Slice < 2 ? U4{a, 0, b, 0} : U4{0, a, 0, b};
}

// CVT output ordering matches the B operands of the next TC02 dot.
__device__ __forceinline__ unsigned pack_fp8(float x, float y, float z, float w) {
    unsigned v;
    asm("{ .reg .b16 lo,hi; ppu.cvt.rtte.satfinite.e4m3x2.f32 lo,%2,%1; "
        "ppu.cvt.rtte.satfinite.e4m3x2.f32 hi,%4,%3; ppu.mov.b32 %0,{lo,hi}; }"
        : "=r"(v)
        : "f"(x), "f"(y), "f"(z), "f"(w));
    return v;
}

template <int G> __device__ __forceinline__ U4 mx_unfold(U4 a, int l, unsigned e) {
    F8 d0 = mx_project(a, mx_identity<2 * G>(l), e);
    F8 d1 = mx_project(a, mx_identity<2 * G + 1>(l), e);
    return U4{pack_fp8(d0[0], d0[1], d0[4], d0[5]), pack_fp8(d1[0], d1[1], d1[4], d1[5]),
              pack_fp8(d0[2], d0[3], d0[6], d0[7]), pack_fp8(d1[2], d1[3], d1[6], d1[7])};
}

} // namespace deep_gemm::paged_mqa_moba_logits::fp8
