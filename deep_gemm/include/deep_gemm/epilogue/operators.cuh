#pragma once

#include <deep_gemm/common/types.cuh>
#include <deep_gemm/epilogue/activation_quant_ops.cuh>
#include <hggc_bf16.h>
#include <hggc_fp8.h>

namespace deep_gemm::epilogue::operators {

// Values are rounded to BF16 by the store epilogue before clamp and quantization.
template <bool kClamp = false, bool kCount = false>
struct CastToFP8WithClamp {
    static constexpr uint32_t kSFGranN = 32;
    const EpilogueOperatorArgs& args;
    uint32_t num_clamped = 0;

    CUTLASS_DEVICE explicit CastToFP8WithClamp(const EpilogueOperatorArgs& args): args(args) {}

    CUTLASS_DEVICE uint32_t prepare_fp8(const __ppu_bfloat162& lo, const __ppu_bfloat162& hi,
                                       const bool valid) {
        if constexpr (kClamp and kCount) {
            const auto bound = __float2bfloat162_rn(args.clamp_value);
            const auto packed_count = (__hgtu2_mask(__habs2(lo), bound) & 0x00010001u) +
                                      (__hgtu2_mask(__habs2(hi), bound) & 0x00010001u);
            if (valid)
                num_clamped += (packed_count & 0xffffu) + (packed_count >> 16);
        }
        const auto maximum = __hmax2(__habs2(lo), __habs2(hi));
        uint32_t amax = max(uint32_t(__bfloat16_as_ushort(maximum.x)),
                            uint32_t(__bfloat16_as_ushort(maximum.y)));
        // Eight adjacent lanes each own four columns of the same SF group.
        CUTLASS_PRAGMA_UNROLL
        for (int shift = 1; shift < 8; shift *= 2)
            amax = max(amax, __shfl_xor_sync(0xffffffff, amax, shift));
        if constexpr (kClamp) {
            const auto clipped = __hmin2_nan(__bfloat162bfloat162(__ushort_as_bfloat16(amax)),
                                             __float2bfloat162_rn(args.clamp_value));
            amax = __bfloat16_as_ushort(clipped.x);
        }
        // Upstream get_ue8m0_sf_exp<e4m3>: ceil(amax / 448) to a
        // power of two, with the same 2^-22 floor (amax clamp 1e-4).
        return max((amax + 31u) >> 7, 113u) - 8u;
    }

    CUTLASS_DEVICE uint32_t cast_fp8(const __ppu_bfloat162& lo, const __ppu_bfloat162& hi,
                                    const uint32_t exponent) const {
        const auto inverse = __bfloat162bfloat162(__ushort_as_bfloat16((254u - exponent) << 7));
        const auto scaled_lo = __bfloat1622float2(__hmul2(clamp(lo), inverse));
        const auto scaled_hi = __bfloat1622float2(__hmul2(clamp(hi), inverse));
        return __hg_fp8x4_e4m3(make_float4(scaled_lo.x, scaled_lo.y, scaled_hi.x, scaled_hi.y)).__x;
    }

    CUTLASS_DEVICE __ppu_bfloat162 clamp(const __ppu_bfloat162& value) const {
        if constexpr (not kClamp)
            return value;
        auto clipped = __hmin2_nan(__habs2(value), __float2bfloat162_rn(args.clamp_value));
        // Match upstream's symmetric clamp: preserve signs (including -0) and NaNs.
        clipped.x = __ushort_as_bfloat16(__bfloat16_as_ushort(clipped.x) | (__bfloat16_as_ushort(value.x) & 0x8000u));
        clipped.y = __ushort_as_bfloat16(__bfloat16_as_ushort(clipped.y) | (__bfloat16_as_ushort(value.y) & 0x8000u));
        return clipped;
    }

    CUTLASS_DEVICE void finalize() const {
        if constexpr (kClamp and kCount) {
            auto count = num_clamped;
            CUTLASS_PRAGMA_UNROLL
            for (int offset = 16; offset > 0; offset /= 2)
                count += __shfl_down_sync(0xffffffffu, count, offset);
            if (threadIdx.x % 32 == 0)
                atomicAdd(args.clamped_count, count);
        }
    }

    CUTLASS_DEVICE void store_sf(const uint32_t row_idx, const uint32_t group_n_idx,
                                 const uint32_t batch_idx, const uint8_t sf) const {
        const auto sf_idx = (batch_idx * args.shape_n + group_n_idx) / kSFGranN;
        auto* sf_ptr = reinterpret_cast<uint8_t*>(args.sfd + (sf_idx / 4) * args.sfd_stride + row_idx);
        sf_ptr[sf_idx % 4] = sf;
    }
};

struct CastToFP8PerToken {
    using ElementD = cutlass::float_e4m3_t;

    CUTLASS_DEVICE static float get_scale(float amax) {
        return fmaxf(amax, 1e-10f) * (1.f / 448.f);
    }
    CUTLASS_DEVICE static float get_inverse(float, float scale) {
        return 1.f / scale;
    }
    CUTLASS_DEVICE static __hg_fp8_e4m3 cast(float value, float inverse) {
        return __hg_fp8_e4m3(value * inverse);
    }
    CUTLASS_DEVICE static uint16_t cast_pair(float2 values, float inverse) {
        return quant::fp8_pair(values.x * inverse, values.y * inverse);
    }
    CUTLASS_DEVICE static uint32_t cast_pack(float2 lo, float2 hi, float inverse) {
        return __hg_fp8x4_e4m3(make_float4(lo.x * inverse, lo.y * inverse, hi.x * inverse, hi.y * inverse)).__x;
    }
};

struct CastToINT8PerToken {
    using ElementD = int8_t;

    CUTLASS_DEVICE static float divide(float numerator, float denominator) {
        // Match the division emitted by SGLang's Triton kernel on PPU.
        float result;
        asm("ppu.div.full.f32 %0, %1, %2;" : "=f"(result) : "f"(numerator), "f"(denominator));
        return result;
    }
    CUTLASS_DEVICE static float get_scale(float amax) {
        return divide(fmaxf(amax, 1e-10f), 127.f);
    }
    CUTLASS_DEVICE static float get_inverse(float amax, float) {
        return divide(127.f, fmaxf(amax, 1e-10f));
    }
    CUTLASS_DEVICE static int8_t cast(float value, float inverse) {
        // SGLang's libdevice round uses ties away from zero.
        return static_cast<int8_t>(roundf(value * inverse));
    }
    CUTLASS_DEVICE static int round_to_int(float value, float inverse) {
        const float scaled = value * inverse;
        // Round the signed-half addition toward zero so adjacent FP32
        // values stay on their original side of the half-integer tie.
        return __float2int_rz(__fadd_rz(scaled, copysignf(0.5f, scaled)));
    }
    CUTLASS_DEVICE static uint16_t cast_pair(float2 values, float inverse) {
        const int x0 = round_to_int(values.x, inverse), x1 = round_to_int(values.y, inverse);
        uint32_t packed;
        asm("ppu.cvt.pack.sat.s8.s32.b32 %0, %2, %1, 0;"
            : "=r"(packed) : "r"(x0), "r"(x1));
        return static_cast<uint16_t>(packed);
    }
    CUTLASS_DEVICE static uint32_t cast_pack(float2 lo, float2 hi, float inverse) {
        const int x0 = round_to_int(lo.x, inverse), x1 = round_to_int(lo.y, inverse);
        const int x2 = round_to_int(hi.x, inverse), x3 = round_to_int(hi.y, inverse);
        uint32_t packed;
        asm("{ .reg .u32 upper;\n"
            "ppu.cvt.pack.sat.s8.s32.b32 upper, %4, %3, 0;\n"
            "ppu.cvt.pack.sat.s8.s32.b32 %0, %2, %1, upper;\n}"
            : "=r"(packed) : "r"(x0), "r"(x1), "r"(x2), "r"(x3));
        return packed;
    }
};

} // namespace deep_gemm::epilogue::operators
