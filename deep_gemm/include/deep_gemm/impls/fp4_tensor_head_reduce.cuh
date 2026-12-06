#pragma once

#include <deep_gemm/impls/mqa_logits_utils.cuh>

namespace deep_gemm {

// FP4 C and BF16 A use the same 16x16 lane/value layout. Two m16n8k16
// instructions reduce 32 heads; the eight output columns are duplicates.
// This uses FP32 head accumulation rather than sequential BF16 rounding.
template <typename AccTensor, typename WeightTensor>
CUTLASS_DEVICE cute::tuple<float, float> fp4_tensor_head_sum(
        const AccTensor& accum, int m, const WeightTensor& weights) {
    using namespace cute;
    using Fp4 = MMA_Traits<PPU0015_16x16x64_F32F4F4F32_TN>;
    using Bf16 = MMA_Traits<PPU0015_16x16x16_F32BF16BF16F32_TN>;
    static_assert(cute::is_same_v<typename Fp4::CLayout, typename Bf16::ALayout>);
    CUTE_STATIC_ASSERT_V(size<0>(accum) == Int<8>{});
    CUTE_STATIC_ASSERT_V(size<2>(accum) == Int<2>{});
    uint32_t converted[8];
    cvt_accum_to_bf16x2_buf<8>(accum, m, converted);
    __ppu_sched_bound();
    float result[4] = {0, 0, 0, 0};
    for_each(make_int_sequence<2>{}, [&](auto n) {
        const __ppu_bfloat162 w01 = {weights(0, n), weights(1, n)};
        const __ppu_bfloat162 w89 = {weights(4, n), weights(5, n)};
        const uint32_t b0 = reinterpret_cast<const uint32_t&>(w01);
        const uint32_t b1 = reinterpret_cast<const uint32_t&>(w89);
        const uint32_t* a = converted + 4 * n;
        PPU0015_16x8x16_F32BF16BF16F32_TN::fma(
            result[0], result[1], result[2], result[3],
            a[0], a[1], a[2], a[3], b0, b1,
            result[0], result[1], result[2], result[3]);
    });
    // C value bit1 selects row+8. Value bit0 selects another duplicate column.
    return cute::make_tuple(result[0], result[2]);
}

template <typename AccTensor, typename WeightTensor>
CUTLASS_DEVICE __ppu_bfloat162 fp4_tensor_head_reduce(
        const AccTensor& accum, int m, const WeightTensor& weights) {
    auto values = fp4_tensor_head_sum(accum, m, weights);
    uint32_t packed = tix::cvt_rte_bf16x2_f32(cute::get<1>(values), cute::get<0>(values));
    return reinterpret_cast<const __ppu_bfloat162&>(packed);
}

} // namespace deep_gemm
