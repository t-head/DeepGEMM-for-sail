#pragma once

#include <hggc_runtime.h>
#include <hggc_fp16.h>
#include <cstdint>
#include <deep_gemm/tix/cvt.cuh>

namespace deep_gemm {

enum class FP4Input { BF16, FP16, FP32 };

template <FP4Input T>
__device__ __forceinline__ float fp4_input_to_float(uint32_t bits) {
    if constexpr (T == FP4Input::BF16)
        return __uint_as_float(bits << 16);
    if constexpr (T == FP4Input::FP16)
        return __half2float(__ushort_as_half(bits));
    return __uint_as_float(bits);
}

// Return 16 bytes in the same order for every input layout. The host
// guarantees that the number of live elements is a multiple of Vec.
template <typename Bits, int Vec>
__device__ __forceinline__ uint4 load_fp4_chunk(
        const void* input, int64_t start, int64_t stride_k, int live) {
    if (live <= 0) return {};
    const auto* ptr = static_cast<const Bits*>(input) + start;
    if constexpr (Vec * sizeof(Bits) == 16) {
        return *reinterpret_cast<const uint4*>(ptr);
    } else if constexpr (Vec * sizeof(Bits) == 8) {
        const auto* p = reinterpret_cast<const uint2*>(ptr);
        const uint2 lo = p[0], hi = live > Vec ? p[1] : uint2{};
        return {lo.x, lo.y, hi.x, hi.y};
    } else {
        uint32_t words[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if constexpr (Vec == 1 && sizeof(Bits) == 2) {
                // Even row widths guarantee that both halves exist together.
                words[i] = 2*i < live ? uint32_t(ptr[2*i * stride_k]) |
                                       (uint32_t(ptr[(2*i+1) * stride_k]) << 16) : 0u;
            } else if constexpr (Vec == 1) {
                words[i] = i < live ? ptr[i * stride_k] : 0u;
            } else {
                words[i] = i * Vec < live ? reinterpret_cast<const uint32_t*>(ptr)[i] : 0u;
            }
        }
        return {words[0], words[1], words[2], words[3]};
    }
}

template <FP4Input T, int Lanes>
__device__ __forceinline__ void fp4_scale_backward(
        const float (&values)[8], float peak, const float* grad_scale, void* grad_x,
        int64_t index, int64_t scale_index, int live, bool aligned) {
    // amax splits the gradient equally across all ties, including opposite signs.
    int count = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        count += fabsf(values[i]) == peak;
    #pragma unroll
    for (int offset = 1; offset < Lanes; offset *= 2)
        count += __shfl_xor_sync(0xffffffffu, count, offset);
    if (!live) return;

    // clamp_min passes equality. A NaN peak has no matches, so 0/0
    // propagates NaN throughout that group, as in the eager reduction.
    const float grad = peak >= 1e-4f ? grad_scale[scale_index] * (1.f / 6.f) : 0.f;
    const float share = grad / float(count);
    float dx[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = values[i];
        dx[i] = share * float(fabsf(v) == peak) * float((v > 0.f) - (v < 0.f));
    }
    if constexpr (T == FP4Input::FP32) {
        auto* out = static_cast<float*>(grad_x) + index;
        if (aligned) {
            reinterpret_cast<float4*>(out)[0] = float4{dx[0], dx[1], dx[2], dx[3]};
            reinterpret_cast<float4*>(out)[1] = float4{dx[4], dx[5], dx[6], dx[7]};
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                if (2*i < live) reinterpret_cast<float2*>(out)[i] = float2{dx[2*i], dx[2*i+1]};
        }
    } else {
        uint32_t words[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if constexpr (T == FP4Input::BF16)
                words[i] = tix::cvt_rte_bf16x2_f32(dx[2*i+1], dx[2*i]);
            else
                words[i] = __half_as_ushort(__float2half_rn(dx[2*i])) |
                           (uint32_t(__half_as_ushort(__float2half_rn(dx[2*i+1]))) << 16);
        }
        auto* out = static_cast<uint32_t*>(grad_x) + index / 2;
        if (aligned) {
            *reinterpret_cast<uint4*>(out) = uint4{words[0], words[1], words[2], words[3]};
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                if (2*i < live) out[i] = words[i];
        }
    }
}

template <FP4Input T, int Vec, int GranK, bool UE8M0, bool Packed, bool Backward>
__device__ __forceinline__ void cast_fp4_vector(
        const void* input, void* output, void* scales, int64_t start, int64_t stride_k,
        int64_t index, int64_t scale_index, int live, bool store_scale, bool aligned, bool negate) {
    constexpr int lanes = GranK / 8;
    // Unsigned magnitudes are ordered, with NaNs above infinity.
    int amax;
    float values[8];
    if constexpr (T == FP4Input::FP32) {
        const uint4 a = load_fp4_chunk<uint32_t, Vec>(input, start, stride_k, live);
        const uint4 b = live > 4 ? load_fp4_chunk<uint32_t, Vec>(input, start + 4 * stride_k, stride_k, live - 4)
                                 : uint4{};
        const uint32_t words[] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        amax = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            amax = max(amax, int(words[i] & 0x7fffffffu));
            values[i] = __uint_as_float(words[i]);
        }
    } else {
        const uint4 v = load_fp4_chunk<uint16_t, Vec>(input, start, stride_k, live);
        constexpr uint32_t mask = 0x7fff7fffu;
        const uint32_t pair = __vmaxu2(__vmaxu2(v.x & mask, v.y & mask), __vmaxu2(v.z & mask, v.w & mask));
        amax = max(pair & 0xffffu, pair >> 16);
        const uint32_t words[] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            values[2*i] = fp4_input_to_float<T>(words[i]);
            values[2*i+1] = fp4_input_to_float<T>(words[i] >> 16);
        }
    }
    #pragma unroll
    for (int offset = 1; offset < lanes; offset *= 2)
        amax = max(amax, __shfl_xor_sync(0xffffffffu, amax, offset));

    if (negate) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) values[i] = -values[i];
    }
    if constexpr (Backward) {
        fp4_scale_backward<T, lanes>(values, fp4_input_to_float<T>(amax), static_cast<const float*>(scales),
                                    output, index, scale_index, live, aligned);
        return;
    }

    float scale;
    if constexpr (UE8M0 && T == FP4Input::BF16) {
        // ceil(log2(amax / 6)) changes at significand 1.5.
        // Clamping amax to at least 1e-4 gives a minimum scale of 1e-4 / 6.
        // UE8M0 rounds this up to 2^-15, stored with exponent bias 127 as 127 - 15 = 112.
        const int exp = amax >= 0x7f80  // BF16 magnitude is Inf or NaN
            ? 254
            : max(112, (amax >> 7) - 2 + ((amax & 127) > 64));
        scale = __int_as_float(exp << 23);
    } else {
        const float peak = fp4_input_to_float<T>(amax);
        // Match PyTorch's FP32 tensor / scalar operation, including NaN.
        scale = (peak < 1e-4f ? 1e-4f : peak) * (1.f / 6.f);
        if constexpr (UE8M0) {
            const uint32_t bits = __float_as_uint(scale) & 0x7fffffffu;
            const uint32_t exp = min(254u, (bits + 0x7fffffu) >> 23);
            scale = __uint_as_float(exp << 23);
        }
    }
    if (threadIdx.x % lanes == 0 && store_scale) {
        if constexpr (Packed)
            static_cast<uint8_t*>(scales)[scale_index] = live ? __float_as_uint(scale) >> 23 : 127;
        else
            static_cast<float*>(scales)[scale_index] = scale;
    }

    if (live) {
        float scaled[8];
        if constexpr (UE8M0 && T != FP4Input::FP32) {
            const int exp = __float_as_int(scale) >> 23;
            const int inverse_bits = exp == 254 ? 0x00400000 : (254 - exp) << 23;
            // Use the next smaller FP32 reciprocal so FP4 ties round
            // toward zero like Python (0.75 -> 0.5).
            const float inverse = __int_as_float(inverse_bits - 1);
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                scaled[i] = values[i] * inverse;
            if (amax > (T == FP4Input::BF16 ? 0x7f80 : 0x7c00)) {
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (isnan(scaled[i])) scaled[i] = 0.0f;
            }
        } else {
            const float inverse = 1.f / scale;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = values[i] * inverse;
                // FP4 midpoints have even FP32 encodings. Subtract 1 to move them
                // toward zero, then OR with 1 to preserve odd encodings.
                const uint32_t bits = __float_as_uint(v);
                scaled[i] = fabsf(v) > 0.25f ? __uint_as_float((bits - 1u) | 1u) : 0.f;
            }
        }
        const uint32_t codes = tix::cvt_rte_fp4x8_f32_packed(
            scaled[0], scaled[1], scaled[2], scaled[3], scaled[4], scaled[5], scaled[6], scaled[7]);
        // Adding 7 sets the sign bit only for nonzero magnitudes. Each
        // nibble sums to at most 14, so no carry can reach the next one.
        const uint32_t magnitude = codes & 0x77777777u;
        const uint32_t packed = magnitude | (codes & (magnitude + 0x77777777u));
        auto* out = static_cast<uint8_t*>(output) + index / 2;
        if (aligned) {
            *reinterpret_cast<uint32_t*>(out) = packed;
        } else {
            // A short row can also misalign every subsequent row start.
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                if (2*i < live) out[i] = packed >> (8*i);
        }
    }
}

template <FP4Input T, int Vec, int GranK, bool UE8M0, bool Packed, bool Flat, bool Backward>
__device__ __forceinline__ void per_token_cast_to_fp4(
        const void* input, void* output, void* scales, int64_t m, int n,
        int64_t stride_m, int64_t stride_k, bool negate) {
    constexpr int lanes = GranK / 8;
    if constexpr (Flat) {
        // Advance by whole blocks first so lane indexing stays local.
        const uint64_t base = uint64_t(blockIdx.x) * blockDim.x;
        constexpr int input_vectors = T == FP4Input::FP32 ? 2 : 1;
        constexpr int output_words = Backward ? input_vectors * 4 : 1;
        const auto* in = static_cast<const uint4*>(input) + base * input_vectors;
        auto* out = static_cast<uint32_t*>(output) + base * output_words;
        const int64_t col = int64_t(threadIdx.x) * 8;
        cast_fp4_vector<T, Vec, GranK, UE8M0, Packed, Backward>(
            in, out, scales, col, 1, col,
            base / lanes + threadIdx.x / lanes, 8, true, true, false);
    } else {
        // Each block spans whole packed words. The last group may be partial.
        const int vec = blockIdx.x * blockDim.x + threadIdx.x;
        const int group = vec / lanes;
        const int groups = (n + GranK - 1) / GranK;
        const int stride = Packed ? (groups + 3) / 4 * 4 : groups;
        const int col = vec * 8;
        const int live = min(8, max(0, n - col));
        const int64_t step = Vec == 1 ? stride_k : 1;
        const int64_t offset = live ? col * step : 0;
        // Input strides are in elements. Both outputs and grad_x are dense.
        for (int64_t row = blockIdx.y; row < m; row += gridDim.y)
            cast_fp4_vector<T, Vec, GranK, UE8M0, Packed, Backward>(
                input, output, scales, row * stride_m + offset, step,
                row * n + col, row * stride + group, live, group < stride, n % 8 == 0, negate);
    }
}

} // namespace deep_gemm
