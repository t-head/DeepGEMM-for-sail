#pragma once

#include <hggc_runtime.h>
#include <hggc_bf16.h>
#include <hggc_fp8.h>
#include <type_traits>

#include <deep_gemm/layout/v41f_qkv_lora.cuh>

namespace deep_gemm::experimental {

__device__ __forceinline__ uint32_t v41_pack_fp8(const float* v, float inverse) {
    return __hg_fp8x4_e4m3(make_float4(v[0] * inverse, v[1] * inverse,
                                      v[2] * inverse, v[3] * inverse)).__x;
}

struct V41fFloat8 {
    float2 pairs[4];
};

template <bool KeepFp32>
using V41fNormalizedPack = std::conditional_t<KeepFp32, V41fFloat8, uint4>;

template <bool KeepFp32>
__device__ __forceinline__ float2 v41_normalized_pair(const V41fNormalizedPack<KeepFp32>& pack, int j) {
    if constexpr (KeepFp32)
        return pack.pairs[j];
    else
        return __bfloat1622float2(reinterpret_cast<const __ppu_bfloat162*>(&pack)[j]);
}

template <int Width, bool KeepFp32>
__device__ __forceinline__ void v41_normalize(const __ppu_bfloat16* row, const __ppu_bfloat16* weight,
                                             V41fNormalizedPack<KeepFp32> (&normalized)[Width / 256], int lane, float eps,
                                             float multiplier) {
    constexpr int kVectors = Width / 256;
    uint4 input[kVectors];
    float sums[4] = {};
    #pragma unroll
    for (int i = 0; i < kVectors; ++i) {
        input[i] = reinterpret_cast<const uint4*>(row)[i * 32 + lane];
        const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&input[i]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 v = __bfloat1622float2(pairs[j]);
            sums[j] = fmaf(v.y, v.y, fmaf(v.x, v.x, sums[j]));
        }
    }
    float sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, delta);

    float inv = 0;
    if (lane == 0) {
        const float mean = fmaf(sum, 1.f / Width, eps);
        asm("ppu.rsqrt.approx.f32 %0, %1;" : "=f"(inv) : "f"(mean));
    }
    inv = __shfl_sync(0xffffffffu, inv, 0);

    #pragma unroll
    for (int i = 0; i < kVectors; ++i) {
        const auto w = reinterpret_cast<const uint4*>(weight)[i * 32 + lane];
        const auto* weights = reinterpret_cast<const __ppu_bfloat162*>(&w);
        const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&input[i]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 v = __bfloat1622float2(pairs[j]);
            const float2 gain = __bfloat1622float2(weights[j]);
            const float x = (v.x * inv) * (gain.x * multiplier);
            const float y = (v.y * inv) * (gain.y * multiplier);
            if constexpr (KeepFp32)
                normalized[i].pairs[j] = make_float2(x, y);
            else
                reinterpret_cast<__ppu_bfloat162*>(&normalized[i])[j] = __floats2bfloat162_rn(x, y);
        }
    }
}

template <bool KeepFp32, bool UniformFP8 = false>
__device__ __forceinline__ void v41_store_qa(const V41fQkvRowsArgs& args, int row_idx, int lane,
                                            const __ppu_bfloat16* row) {
    V41fNormalizedPack<KeepFp32> normalized[kV41QRank / 256];
    v41_normalize<kV41QRank, KeepFp32>(row, static_cast<const __ppu_bfloat16*>(args.q_norm_weight),
                            normalized, lane, args.eps, UniformFP8 ? 1.f : 2.f);

    float maximum = 0;
    if constexpr (KeepFp32) {
        #pragma unroll
        for (int i = 0; i < kV41QRank / 256; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 value = normalized[i].pairs[j];
                maximum = fmaxf(maximum, fmaxf(fabsf(value.x), fabsf(value.y)));
            }
        }
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, delta));
        maximum = fmaxf(maximum, 1e-4f);
    } else {
        // Magnitudes of finite BF16 values have the same order as their unsigned encodings.
        uint32_t packed_maximum = 0;
        #pragma unroll
        for (int i = 0; i < kV41QRank / 256; ++i) {
            const auto* words = reinterpret_cast<const uint32_t*>(&normalized[i]);
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                packed_maximum = __vmaxu2(packed_maximum, words[j] & 0x7fff7fffu);
        }
        uint32_t maximum_bits = max(packed_maximum & 0xffffu, packed_maximum >> 16);
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1)
            maximum_bits = max(maximum_bits, __shfl_xor_sync(0xffffffffu, maximum_bits, delta));

        // Match the per-token quantization convention of Mega mHC.
        maximum = fmaxf(__uint_as_float(maximum_bits << 16), 1e-4f);
    }
    if (lane == 0)
        args.q_a_scale[row_idx] = maximum * (1.f / 448.f);
    const float inverse = (1.f / maximum) * 448.f;
    auto* out = reinterpret_cast<uint2*>(args.q_a + int64_t(row_idx) * kV41QRank);
    #pragma unroll
    for (int i = 0; i < kV41QRank / 256; ++i) {
        float values[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 v = v41_normalized_pair<KeepFp32>(normalized[i], j);
            values[j * 2] = v.x;
            values[j * 2 + 1] = v.y;
        }
        out[i * 32 + lane] = make_uint2(v41_pack_fp8(values, inverse), v41_pack_fp8(values + 4, inverse));
    }
}

template <bool KeepFp32, bool UniformFP8 = false>
__device__ __forceinline__ void v41_store_kv(const V41fQkvRowsArgs& args, int row_idx, int lane,
                                            const __ppu_bfloat16* row) {
    const int32_t slot = args.slots[row_idx];
    if (slot < 0 || slot >= args.total_slots || (UniformFP8 && args.skip_slot_zero && slot == 0))
        return;
    uint32_t page = 0;
    uint32_t in_page = slot;
    // A page wider than the int32 slot range places all slots in page zero.
    if (args.slots_per_page <= slot) {
        const auto divisor = static_cast<uint32_t>(args.slots_per_page);
        if (divisor == 1) {
            page = slot;
            in_page = 0;
        } else {
            page = __umulhi(static_cast<uint32_t>(slot), args.page_divisor_reciprocal);
            // Rounding the reciprocal up overestimates the quotient by at most one.
            const uint32_t product = page * divisor;
            if (product > static_cast<uint32_t>(slot)) {
                --page;
                in_page = static_cast<uint32_t>(slot) + divisor - product;
            } else {
                in_page = static_cast<uint32_t>(slot) - product;
            }
        }
    }
    constexpr int kSlotBytes = UniformFP8 ? kV41KVRank : kV41SlotBytes;
    constexpr bool kFp32Norm = KeepFp32 || UniformFP8;
    auto* out = args.cache + page * args.page_stride + int64_t(in_page) * kSlotBytes;
    V41fNormalizedPack<kFp32Norm> normalized[kV41KVRank / 256];
    v41_normalize<kV41KVRank, kFp32Norm>(row, static_cast<const __ppu_bfloat16*>(args.kv_norm_weight),
                             normalized, lane, args.eps, 1.f);
    #pragma unroll
    for (int i = 0; i < kV41KVRank / 256; ++i) {
        const int col = i * 256 + lane * 8;
        float values[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 v = v41_normalized_pair<kFp32Norm>(normalized[i], j);
            values[2 * j] = v.x;
            values[2 * j + 1] = v.y;
        }
        if (col >= kV41KVRank - 64) {
            const float* rope = args.cos_sin + int64_t(args.positions[row_idx]) * 64;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = (col - (kV41KVRank - 64)) / 2 + j;
                const float x = values[2 * j], y = values[2 * j + 1];
                const float c = rope[d], s = rope[d + 32];
                float2 rotated = make_float2(fmaf(-y, s, x * c), fmaf(x, s, y * c));
                if constexpr (!KeepFp32)
                    rotated = __bfloat1622float2(__floats2bfloat162_rn(rotated.x, rotated.y));
                values[2 * j] = rotated.x;
                values[2 * j + 1] = rotated.y;
            }
        }

        if constexpr (UniformFP8) {
            // SGLang's uniform store rounds after FP32 norm and RoPE.
            #pragma unroll
            for (int j = 0; j < 8; j += 2) {
                const auto bf = __floats2bfloat162_rn(values[j], values[j + 1]);
                const float2 v = __bfloat1622float2(bf);
                values[j] = v.x;
                values[j + 1] = v.y;
            }
            auto* payload = reinterpret_cast<uint32_t*>(out + col);
            payload[0] = v41_pack_fp8(values, 1.f);
            payload[1] = v41_pack_fp8(values + 4, 1.f);
        } else {
            float maximum = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                maximum = fmaxf(maximum, fabsf(values[j]));
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 1, 4));
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 2, 4));

            // ceil(log2(max(amax / 448, 1e-4))) encoded as UE8M0, as in V41_NEW.
            const uint32_t bits = __float_as_uint(maximum);
            const int exponent = max(static_cast<int>(bits >> 23) - 8 +
                                     static_cast<int>((bits & 0x7fffffu) > 0x600000u), 114);
            const float inverse = __uint_as_float(static_cast<uint32_t>(254 - exponent) << 23);
            auto* payload = reinterpret_cast<uint32_t*>(out + col);
            payload[0] = v41_pack_fp8(values, inverse);
            payload[1] = v41_pack_fp8(values + 4, inverse);
            if (lane % 4 == 0)
                out[kV41KVRank + col / 32] = static_cast<uint8_t>(exponent);
        }
    }
}

__device__ __forceinline__ void v41_store_qa_factored(const V41fQkvRowsArgs& args, int row_idx, int lane,
                                                     const __ppu_bfloat16* row) {
    constexpr int kVectors = kV41QRank / 256;
    V41fFloat8 weighted[kVectors];
    float sum[4] = {}, maximum[4] = {};
    #pragma unroll
    for (int i = 0; i < kVectors; ++i) {
        const int offset = i * 32 + lane;
        const uint4 packed_input = reinterpret_cast<const uint4*>(row)[offset];
        const uint4 packed_weight = static_cast<const uint4*>(args.q_norm_weight)[offset];
        const auto* input = reinterpret_cast<const __ppu_bfloat162*>(&packed_input);
        const auto* weight = reinterpret_cast<const __ppu_bfloat162*>(&packed_weight);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 v = __bfloat1622float2(input[j]);
            const float2 w = __bfloat1622float2(weight[j]);
            sum[j] = fmaf(v.y, v.y, fmaf(v.x, v.x, sum[j]));
            const float2 vw = make_float2(v.x * w.x, v.y * w.y);
            maximum[j] = fmaxf(maximum[j], fmaxf(fabsf(vw.x), fabsf(vw.y)));
            weighted[i].pairs[j] = vw;
        }
    }
    float row_sum = (sum[0] + sum[1]) + (sum[2] + sum[3]);
    float row_max = fmaxf(fmaxf(maximum[0], maximum[1]), fmaxf(maximum[2], maximum[3]));
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        row_sum += __shfl_down_sync(0xffffffffu, row_sum, delta);
        row_max = fmaxf(row_max, __shfl_down_sync(0xffffffffu, row_max, delta));
    }

    float quant_multiplier = 0;
    if (lane == 0) {
        const float mean = fmaf(row_sum, 1.f / kV41QRank, args.eps);
        float inv_rms;
        asm("ppu.rsqrt.approx.f32 %0, %1;" : "=f"(inv_rms) : "f"(mean));
        const float gain = 2.f * inv_rms;
        // RMSNorm gain is common to the row, so fold it into FP8 quantization.
        const float normalized_max = fmaxf(row_max * gain, 1e-4f);
        if (isfinite(row_max) && isfinite(normalized_max)) {
            args.q_a_scale[row_idx] = normalized_max * (1.f / 448.f);
            quant_multiplier = gain * ((1.f / normalized_max) * 448.f);
        } else {
            quant_multiplier = -1.f;
        }
    }
    quant_multiplier = __shfl_sync(0xffffffffu, quant_multiplier, 0);
    if (quant_multiplier < 0.f) {
        // An unusually large input can overflow before the factored RMS gain is applied.
        v41_store_qa<true>(args, row_idx, lane, row);
        return;
    }
    auto* out = reinterpret_cast<uint2*>(args.q_a + int64_t(row_idx) * kV41QRank);
    #pragma unroll
    for (int i = 0; i < kVectors; ++i) {
        float values[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            values[2 * j] = weighted[i].pairs[j].x;
            values[2 * j + 1] = weighted[i].pairs[j].y;
        }
        out[i * 32 + lane] = make_uint2(v41_pack_fp8(values, quant_multiplier),
                                       v41_pack_fp8(values + 4, quant_multiplier));
    }
}

template <bool UseFp32, bool UniformFP8 = false>
__device__ __forceinline__ void v41f_qkv_row(const V41fQkvRowsArgs& args, int row_idx) {
    const auto* row = static_cast<const __ppu_bfloat16*>(args.projected) +
                      int64_t(row_idx) * (kV41QRank + kV41KVRank);
    const int lane = threadIdx.x % 32;
    if (threadIdx.x / 32 % 2 == 0) {
        if constexpr (UniformFP8)
            v41_store_qa<false, true>(args, row_idx, lane, row);
        else if constexpr (UseFp32)
            v41_store_qa_factored(args, row_idx, lane, row);
        else
            v41_store_qa<false>(args, row_idx, lane, row);
    } else {
        v41_store_kv<UseFp32 || UniformFP8, UniformFP8>(args, row_idx, lane, row + kV41QRank);
    }
}

template <bool UseFp32, bool UniformFP8 = false>
__device__ __forceinline__ void v41f_qkv_rows(const V41fQkvRowsArgs& args) {
    const int row_idx = blockIdx.x * (blockDim.x / 64) + threadIdx.x / 64;
    if (row_idx < args.m)
        v41f_qkv_row<UseFp32, UniformFP8>(args, row_idx);
}

} // namespace deep_gemm::experimental
