#pragma once

#include <cstdint>
#include <hggc_bf16.h>
#if DG_MEGAMOE_SHARED_INPUT
#include <hggc_fp8.h>
#include <deep_gemm/common/shared_fp8_params.cuh>
#endif
#include <cutlass/numeric_conversion.h>

#include <deep_gemm/common/api_builtin.cuh>
#include <deep_gemm/common/exception.cuh>
#include <deep_gemm/impls/ppu0010_mega_moe_io.cuh>
#include <deep_gemm/tix/ld_st.cuh>
#include <deep_gemm/tix/utils.cuh>

namespace deep_gemm {

// Pack two FP32 values into one FP4 byte.
__device__ __forceinline__ uint8_t cvt_f32x2_to_fp4x2(float hi, float lo) {
    uint8_t b;
    asm volatile("ppu.cvt.rtte.satfinite.e2m1x2.f32 %0, %1, %2;\n"
                 : "=c"(b)
                 : "f"(hi), "f"(lo));
    return b;
}

__device__ __forceinline__ __ppu_bfloat16 fast_pow2_bf16(int x) {
    uint16_t bits = static_cast<uint16_t>((x + 127) << 7);
    return *reinterpret_cast<__ppu_bfloat16*>(&bits);
}

// Return the BF16 quantization multiplier and UE8M0 dequantization scale.
__device__ __forceinline__ void calculate_mxfp4_scales_bf16(
    __ppu_bfloat16 amax, __ppu_bfloat16& scale, uint8_t& scale_inv) {
    constexpr float kAmaxInvMXFP4 = 0.16666667f;  // 1/6.0, max representable E2M1 value
    __ppu_bfloat16 scale_inv_bf16 = __hmul(amax, DG_FLOAT2BF16(kAmaxInvMXFP4));
    uint16_t scale_inv_bits = *reinterpret_cast<uint16_t*>(&scale_inv_bf16);
    // Round the magnitude up to a UE8M0 exponent.
    uint16_t biased_exp_scale_inv = static_cast<uint16_t>(
        ((scale_inv_bits & 0x7fffu) + 0x7fu) >> 7);
    int exp_scale_inv = biased_exp_scale_inv - 127;
    scale = fast_pow2_bf16(-exp_scale_inv);
    scale_inv = static_cast<uint8_t>(biased_exp_scale_inv);
}

// Per-token INT8 scales follow the existing A8W8 GEMM contract.
template <int Hidden, bool kInputAligned>
__device__ __forceinline__ void quantize_int8_token(
    const __ppu_bfloat16* input, uint8_t* data, float* scales) {
    // Legacy DeepEP QUANT_SIZE_CHANNEL: vector loads, amax >= 1e-6,
    // multiplier 127/amax, FP32 dequant scale amax*(1/127), round-to-nearest.
    static_assert(Hidden % 8 == 0);
    __shared__ float warp_max[8];
    constexpr float epsilon = 1.0e-6f;
    float amax = epsilon;
    for (int i = threadIdx.x; i < Hidden / 8; i += 256) {
        int4 raw = tix::load_bf16x8<kInputAligned>(input + i * 8);
        const auto* values = reinterpret_cast<const __ppu_bfloat16*>(&raw);
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            amax = fmaxf(amax, fabsf(DG_BF162FLOAT(values[j])));
    }
    amax = tix::block_reduce_max<256>(amax, warp_max, epsilon);
    const float multiplier = 127.0f / amax;
    if (threadIdx.x == 0)
        scales[0] = amax * (1.0f / 127.0f);
    for (int i = threadIdx.x; i < Hidden / 8; i += 256) {
        int4 raw = tix::load_bf16x8<kInputAligned>(input + i * 8);
        const auto* values = reinterpret_cast<const __ppu_bfloat16*>(&raw);
        int2 packed;
        auto* quantized = reinterpret_cast<int8_t*>(&packed);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float value = DG_BF162FLOAT(values[j]) * multiplier;
            quantized[j] = cutlass::NumericConverter<int8_t, float>{}(value);
        }
        reinterpret_cast<int2*>(data)[i] = packed;
    }
}

// Quantize one FP4 row and pack its UE8M0 scales.
template <int Hidden, uint32_t Threads, bool kInputAligned>
__device__ __forceinline__ void quantize_fp4_token(
    const __ppu_bfloat16* row, int2* fp4, uint32_t* scales
#if DG_MEGAMOE_SHARED_INPUT
    , float* shared_scale, uint4* shared_input
#endif
    ) {
#if DG_MEGAMOE_SHARED_INPUT
    float row_max = 1e-10f;
#endif
    const uint32_t tid = threadIdx.x, lane = tid % 32;
    constexpr int kChunks = Hidden / 16;
    constexpr int kBlockThreads = Threads;
    constexpr int kQuantThreads = kBlockThreads - 32;
    constexpr int kIterations = (kChunks + kQuantThreads - 1) / kQuantThreads;
    int4 raw[kIterations][2];
    #pragma unroll
    for (int it = 0; it < kIterations; ++it) {
        const int chunk = it * kQuantThreads + tid;
        if (tid < kQuantThreads && chunk < kChunks) {
            raw[it][0] = tix::load_bf16x8<kInputAligned>(row + chunk * 16);
            raw[it][1] = tix::load_bf16x8<kInputAligned>(row + chunk * 16 + 8);
        }
    }
    #pragma unroll
    for (int it = 0; it < kIterations; ++it) {
        const int chunk = it * kQuantThreads + tid;
        if (tid >= kQuantThreads || chunk >= kChunks) continue;
        __ppu_bfloat162 values[8];
        __ppu_bfloat162 max2 = DG_FLOAT2BF162_RN(0.0f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            values[j] = reinterpret_cast<const __ppu_bfloat162*>(&raw[it][j / 4])[j % 4];
            max2 = __hmax2(max2, __habs2(values[j]));
        }
        __ppu_bfloat16 amax = __hmax(max2.x, max2.y);
#if DG_MEGAMOE_SHARED_INPUT
        row_max = fmaxf(row_max, DG_BF162FLOAT(amax));
#endif
        amax = __hmax(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 2));
        __ppu_bfloat16 scale;
        uint8_t exponent;
        calculate_mxfp4_scales_bf16(amax, scale, exponent);
        // Four pairs of lanes produce the four scale bytes in one aligned word.
        uint32_t word = uint32_t(exponent) << (8 * ((lane / 2) % 4));
        word |= __shfl_xor_sync(0xffffffffu, word, 2);
        word |= __shfl_xor_sync(0xffffffffu, word, 4);
        if (lane % 8 == 0) __stbl(scales + chunk / 8, word);
        const auto multiplier = DG_HALVES2BF162(scale, scale);
        int2 packed;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 value = DG_BF1622FLOAT2(__hmul2(values[j], multiplier));
            reinterpret_cast<uint8_t*>(&packed)[j] = cvt_f32x2_to_fp4x2(value.y, value.x);
        }
        __stbl(fp4 + chunk, packed);
    }
#if DG_MEGAMOE_SHARED_INPUT
    // Include the route warp in the reduction, with a neutral contribution.
    __shared__ float warp_max[Threads / 32];
    const float sf = tix::block_reduce_max<Threads>(row_max, warp_max, 1e-10f) / 448.0f;
    if (tid == 0) *shared_scale = sf;
    const float inv = 1.0f / sf;
    #pragma unroll
    for (int it = 0; it < kIterations; ++it) {
        const int chunk = it * kQuantThreads + tid;
        if (tid >= kQuantThreads || chunk >= kChunks) continue;
        uint4 packed;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const auto pair = reinterpret_cast<const __ppu_bfloat162*>(&raw[it][j / 4])[j % 4];
            const float2 x = DG_BF1622FLOAT2(pair);
            reinterpret_cast<uint16_t*>(&packed)[j] = __hg_cvt_float2_to_fp8x2(
                make_float2(x.x * inv, x.y * inv), __HG_SATFINITE, __HG_E4M3);
        }
        shared_input[chunk] = packed;
    }
#endif
}

// Quantize locally and stage routes for publication during Stage 1.
template <bool Int8, int Hidden, int TopK, uint32_t NumExperts,
          typename TopkIdx, bool kInputAligned, uint32_t Threads = 256>
__global__ void ppu0010_mega_moe_pre_dispatch(
    const __ppu_bfloat16* __restrict__ input,    // [num_tokens, Hidden]
    const TopkIdx* __restrict__ topk_ids,       // [num_tokens, topk]
    const float* __restrict__ topk_weights,
    uint8_t* data, void* scales, int64_t* ids, float* weights,
    uint32_t num_tokens, uint32_t capacity
#if DG_MEGAMOE_SHARED_INPUT
    , float* shared_scales, SharedFP8Control* shared_control, uint8_t* shared_input
#endif
    ) {
#if DG_MEGAMOE_SHARED_INPUT
    static_assert(!Int8);
    if (blockIdx.x == 0 && threadIdx.x == 0) *shared_control = {num_tokens, 0, 0};
#endif

    static_assert(Hidden >= 1024 && Hidden % 512 == 0);
    static_assert(TopK >= 1 && TopK <= 32 && NumExperts > 0);
    static_assert(Threads >= 256 && Threads <= 512 && Threads % 32 == 0);
    const uint32_t token = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid / 32;
    const uint32_t lane = tid % 32;
    if (token >= num_tokens) {
        mega_moe::detail::invalidate_unused_routes<TopK>(ids, weights, num_tokens, capacity, num_tokens);
        return;
    }

    if ((Int8 ? tid < TopK : warp == (Threads - 32) / 32 && lane < TopK)) {
        const uint32_t slot = token * TopK + lane;
        const int64_t expert = static_cast<int64_t>(topk_ids[slot]);
        const bool valid = expert >= 0 && uint64_t(expert) < NumExperts;
        ids[slot] = valid ? expert : -1;
        weights[slot] = valid ? topk_weights[slot] : 0.0f;
    }
    const auto* row = input + static_cast<int64_t>(token) * Hidden;
    if constexpr (Int8) {
        static_assert(Threads == 256);
        quantize_int8_token<Hidden, kInputAligned>(
            row, data + uint64_t(token) * Hidden, static_cast<float*>(scales) + token);
    } else {
        quantize_fp4_token<Hidden, Threads, kInputAligned>(
            row, reinterpret_cast<int2*>(data) + uint64_t(token) * (Hidden / 16),
            static_cast<uint32_t*>(scales) + uint64_t(token) * (Hidden / 128)
#if DG_MEGAMOE_SHARED_INPUT
            , shared_scales + token, reinterpret_cast<uint4*>(shared_input) + uint64_t(token) * (Hidden / 16)
#endif
            );
    }
}

}  // namespace deep_gemm
