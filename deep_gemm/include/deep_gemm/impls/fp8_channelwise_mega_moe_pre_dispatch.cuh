#pragma once

#include <cutlass/cutlass.h>
#include <hggc_bf16.h>
#include <hggc_fp8.h>
#include <hggc_runtime.h>
#include <cstdint>
#include <math.h>
#include <deep_gemm/impls/mega_moe_io.cuh>
#include <deep_gemm/layout/routed_moe.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>

namespace deep_gemm::mega_moe::fp8_channelwise {

// BF16 -> E4M3 row quantization and local token-quad staging for the FP8
// MegaMoE path. Quantization uses per-token absmax / 448.f followed by
// the SDK's saturating round-to-nearest E4M3 conversion. The same CTA writes
// quantized tokens, scales and router metadata directly to the staging buffer.
template <uint32_t HIDDEN, uint32_t TOP_K, uint32_t BLOCK_THREADS = 256, typename Index = int64_t>
CUTLASS_DEVICE void fp8_mega_moe_pre_dispatch_kernel_device(
        const __ppu_bfloat16* __restrict__ hidden_states,
        const Index* __restrict__ topk_ids,
        const float* __restrict__ topk_weights,
        uint8_t* __restrict__ staged_tokens,
        float* __restrict__ staged_scales,
        int64_t* __restrict__ input_topk_idx,
        float* __restrict__ input_topk_weights,
        uint32_t num_tokens) {
    static_assert(HIDDEN % 8 == 0,
                  "FP8 pre-dispatch vectorizes eight BF16 values at a time");
    static_assert(BLOCK_THREADS % 32 == 0,
                  "FP8 pre-dispatch CTA must contain whole warps");

    constexpr uint32_t kVecElems = 8;
    constexpr uint32_t kNumVecs = HIDDEN / kVecElems;
    constexpr float kFp8E4m3Max = 448.0f;

    const uint32_t token = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (token >= num_tokens)
        return;

    const __ppu_bfloat16* row =
        hidden_states + static_cast<uint64_t>(token) * HIDDEN;

    float local_max = 0.0f;
    for (uint32_t vec = tid; vec < kNumVecs; vec += BLOCK_THREADS) {
        const uint4 bits = detail::load_bf16x8(row + vec * kVecElems);
        const __ppu_bfloat162* pairs =
            reinterpret_cast<const __ppu_bfloat162*>(&bits);
#pragma unroll
        for (uint32_t i = 0; i < kVecElems / 2; ++i) {
            const float2 values = __bfloat1622float2(pairs[i]);
            local_max = fmaxf(local_max, fabsf(values.x));
            local_max = fmaxf(local_max, fabsf(values.y));
        }
    }

    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ alignas(16) float warp_max[BLOCK_THREADS / 32];
    __shared__ alignas(16) float shared_scale;

    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 4));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 8));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 16));
    if (lane == 0)
        warp_max[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        float row_max = lane < (BLOCK_THREADS / 32) ? warp_max[lane] : 0.0f;
        row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, 1));
        row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, 2));
        row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, 4));
        if (lane == 0) {
            // Keep the reciprocal finite for zero and tiny BF16 rows.
            const float scale = fmaxf(row_max, 1e-10f) / kFp8E4m3Max;
            shared_scale = scale;
            staged_scales[token] = scale;
        }
    }
    __syncthreads();
    const float scale_inv = 1.0f / shared_scale;

    uint8_t* output_row =
        staged_tokens + static_cast<uint64_t>(token) * HIDDEN;
    uint16_t* output_packed = reinterpret_cast<uint16_t*>(output_row);
    for (uint32_t vec = tid; vec < kNumVecs; vec += BLOCK_THREADS) {
        const uint4 bits = detail::load_bf16x8(row + vec * kVecElems);
        const __ppu_bfloat162* pairs =
            reinterpret_cast<const __ppu_bfloat162*>(&bits);
#pragma unroll
        for (uint32_t i = 0; i < kVecElems / 2; ++i) {
            const float2 values = __bfloat1622float2(pairs[i]);
            const float q0 = values.x * scale_inv;
            const float q1 = values.y * scale_inv;
            const uint16_t packed = __hg_cvt_float2_to_fp8x2(
                make_float2(q0, q1), __HG_SATFINITE, __HG_E4M3);
            output_packed[vec * (kVecElems / 2) + i] = packed;
        }
    }

    if (tid < TOP_K) {
        const uint64_t off = static_cast<uint64_t>(token) * TOP_K + tid;
        input_topk_idx[off] = topk_ids[off];
        input_topk_weights[off] = topk_ids[off] >= 0 ? topk_weights[off] : 0.0f;
    }
}

template <uint32_t HIDDEN, uint32_t TOP_K, uint32_t BLOCK_THREADS = 256>
__global__ __launch_bounds__(BLOCK_THREADS) void
fp8_mega_moe_pre_dispatch_kernel(
        const __ppu_bfloat16* __restrict__ hidden_states,
        const int64_t* __restrict__ topk_ids,
        const float* __restrict__ topk_weights,
        uint8_t* __restrict__ staged_tokens,
        float* __restrict__ staged_scales,
        int64_t* __restrict__ input_topk_idx,
        float* __restrict__ input_topk_weights,
        uint32_t num_tokens) {
    fp8_mega_moe_pre_dispatch_kernel_device<HIDDEN, TOP_K, BLOCK_THREADS>(hidden_states, topk_ids, topk_weights, staged_tokens, staged_scales, input_topk_idx, input_topk_weights, num_tokens);
}

}  // namespace deep_gemm::mega_moe::fp8_channelwise

namespace deep_gemm::mega_moe::fp8_channelwise {

template <int Hidden, int TopK, typename TopkIndex>
__global__ __launch_bounds__(256, 1) void sm89_fp8_channelwise_mega_moe_pre_dispatch(
    __ppu_bfloat16* hidden_states, const TopkIndex* topk_ids, float* topk_weights, uint8_t* input_token,
    float* input_scale, int64_t* input_topk_idx, float* input_topk_weights, int num_tokens, int capacity,
    layout::SymBuffer<8> peers) {
    if (blockIdx.x >= num_tokens) {
        detail::invalidate_unused_routes<TopK>(input_topk_idx, input_topk_weights, num_tokens, capacity, num_tokens);
        return;
    }
    mega_moe::fp8_channelwise::fp8_mega_moe_pre_dispatch_kernel_device<Hidden, TopK, 256>(
        hidden_states, topk_ids, topk_weights, input_token, input_scale, input_topk_idx, input_topk_weights,
        (uint32_t)num_tokens);
}

} // namespace deep_gemm::mega_moe::fp8_channelwise
