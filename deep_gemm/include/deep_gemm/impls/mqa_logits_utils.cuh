#pragma once
#include <ppu_include.hpp>
#include <deep_gemm/common/api_builtin.cuh>
#include <deep_gemm/common/cute_tie.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/impls/mqa_logits_types.cuh>
#include <deep_gemm/common/utils_cutlass3.cuh>
#include <deep_gemm/tix/ld_st.cuh>
#include <deep_gemm/tix/cvt.cuh>

namespace deep_gemm {

// ============================================================
// Non-paged block scheduler helpers
// ============================================================

// Public bounds are INT32 even when a kernel's argument mirror uses uint32.
// Clamp before converting to an unsigned byte/element offset.
__forceinline__ __device__
uint32_t load_mqa_bound(const uint32_t* bounds, uint32_t query, uint32_t num_keys) {
    const int32_t value = __ldg(reinterpret_cast<const int32_t*>(bounds) + query);
    return min(static_cast<uint32_t>(max(value, int32_t{0})), num_keys);
}

template <int BLOCK_Q, int kNumQStages, int BLOCK_KV, bool kIsCompressedLogits,
          typename SeqLenType, typename CuSeqLenPtrType>
__forceinline__ __device__
cute::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>
load_schedule(uint32_t block_q_idx, uint32_t q_iter_idx, uint32_t q_iter_offset,
              SeqLenType seq_len_q, SeqLenType seq_len_k,
              CuSeqLenPtrType cu_seq_len_k_start, CuSeqLenPtrType cu_seq_len_k_end,
              uint32_t* seq_k_start, uint32_t* seq_k_end) {
    uint32_t start = cute::numeric_limits<uint32_t>::max();
    uint32_t end = cute::numeric_limits<uint32_t>::min();
    #pragma unroll
    for (uint32_t i = 0; i < BLOCK_Q; ++i) {
        const auto& q_idx = min(block_q_idx * BLOCK_Q + i, static_cast<uint32_t>(seq_len_q) - 1);
        if constexpr (kIsCompressedLogits) {
            seq_k_start[i] = static_cast<uint32_t>(min(__ldg(cu_seq_len_k_start + q_idx), seq_len_k));
            seq_k_end[i]   = static_cast<uint32_t>(min(__ldg(cu_seq_len_k_end + q_idx), seq_len_k));
            start = min(start, seq_k_start[i]);
            end   = max(end,   seq_k_end[i]);
        } else {
            start = min(start, static_cast<uint32_t>(min(__ldg(cu_seq_len_k_start + q_idx), seq_len_k)));
            end = max(end, static_cast<uint32_t>(min(__ldg(cu_seq_len_k_end + q_idx), seq_len_k)));
        }
    }
    start = start / 4 * 4;
    return {(q_iter_idx + q_iter_offset) % kNumQStages,
            ((q_iter_idx + q_iter_offset) / kNumQStages) & 1,
            start, end, math::ceil_div(end - start, static_cast<uint32_t>(BLOCK_KV))};
}

__forceinline__ __device__
cute::tuple<uint32_t, uint32_t>
get_next_block_q_idx(uint32_t block_q_idx, uint32_t q_iter_idx) {
    return {block_q_idx + gridDim.x, q_iter_idx + 1};
}

// ============================================================
// Weights s2r: load from smem copy view to weights register array
// Used by fp4 kernels (SmemTiledCopyWeights approach)
// ============================================================

// For SmemTiledCopyWeights approach (fp4 kernels):
// - bf16 weights or float logits: direct copy
// - float weights + bf16 logits: cvt f32 pairs to bf16x2
template <typename ElementWeights, typename ElementLogits,
          typename TCrWCopyView, typename TWeights>
__forceinline__ __device__ void load_weights_from_copy_view(
        TCrWCopyView& tCrW_copy_view, TWeights* weights, int elem_weights) {
    if constexpr (cute::is_same_v<ElementWeights, __ppu_bfloat16> ||
                  cute::is_same_v<ElementLogits, float>) {
        for (int j = 0; j < elem_weights; j++) {
            weights[j] = tCrW_copy_view(j);
        }
    } else {
        for (int j = 0; j < elem_weights; j += 2) {
            *reinterpret_cast<uint32_t*>(&weights[j]) = tix::cvt_rte_bf16x2_f32(tCrW_copy_view(j + 1), tCrW_copy_view(j));
        }
    }
}

// For ld_shared approach (int8/bf16/fp8 kernels):
// - bf16 weights: read as uint32_t pairs from smem
// - float weights + float logits: read as float from smem
// - float weights + bf16 logits: read as float, cvt to bf16x2
template <typename ElementWeights, typename ElementLogits, uint32_t kNumHeads, typename TSmemSlice>
__forceinline__ __device__ void load_weights_from_smem_ld_shared(
        const TSmemSlice& sSFB_slice, ElementLogits* weights,
        uint32_t lane_idx, uint32_t warp_q_idx) {
    constexpr uint32_t elem_weights = kNumHeads / 4;
    if constexpr (cute::is_same_v<ElementWeights, __ppu_bfloat16>) {
        // BF16 weights: read 2 BF16 at a time as uint32_t from smem
        uint32_t* smem_w_u32 = reinterpret_cast<uint32_t*>(sSFB_slice.data().get());
        smem_w_u32 += warp_q_idx * (kNumHeads / 2);
#if __HGGC_ARCH__ == 150
        #pragma unroll
        for (uint32_t j = 0; j < elem_weights; j += 2) {
            uint32_t off = ((j / 2) * 8 + (lane_idx % 4) * 2) / 2;
            uint32_t packed = tix::ld_shared_u32(smem_w_u32 + off);
            *reinterpret_cast<uint32_t*>(&weights[j]) = packed;
        }
#else
        __ppu_bfloat16* smem_w = reinterpret_cast<__ppu_bfloat16*>(smem_w_u32);
        #pragma unroll
        for (uint32_t j = 0; j < elem_weights; ++j) {
            uint32_t off = (j / 2) * 8 + (j & 1) * 4 + lane_idx % 4;
            weights[j] = smem_w[off];
        }
#endif
    } else if constexpr (cute::is_same_v<ElementLogits, float>) {
        float* smem_weights_staged = sSFB_slice.data().get();
        smem_weights_staged += warp_q_idx * kNumHeads;
        #pragma unroll
        for (uint32_t j = 0; j < elem_weights; ++j) {
#if __HGGC_ARCH__ == 150
            weights[j] = tix::ld_shared(smem_weights_staged + (j / 2) * 8 + (j & 1) + (lane_idx % 4) * 2);
#else
            weights[j] = tix::ld_shared(smem_weights_staged + (j / 2) * 8 + (j & 1) * 4 + lane_idx % 4);
#endif
        }
    } else {
        float* smem_weights_staged = sSFB_slice.data().get();
        smem_weights_staged += warp_q_idx * kNumHeads;
        #pragma unroll
        for (uint32_t j = 0; j < elem_weights; j += 2) {
            float w0, w1;
#if __HGGC_ARCH__ == 150
            w0 = tix::ld_shared(smem_weights_staged + (j / 2) * 8 + (j & 1) + (lane_idx % 4) * 2);
            w1 = tix::ld_shared(smem_weights_staged + ((j + 1) / 2) * 8 + ((j + 1) & 1) + (lane_idx % 4) * 2);
#else
            w0 = tix::ld_shared(smem_weights_staged + (j / 2) * 8 + (j & 1) * 4 + lane_idx % 4);
            w1 = tix::ld_shared(smem_weights_staged + ((j + 1) / 2) * 8 + ((j + 1) & 1) * 4 + lane_idx % 4);
#endif
            *reinterpret_cast<uint32_t*>(&weights[j]) = tix::cvt_rte_bf16x2_f32(w1, w0);
        }
    }
}

// ============================================================
// Epilogue common patterns (shared across all 4 MQA logits kernels)
// ============================================================

// Float inter-thread reduction: 2 rounds of shfl_xor_sync
__forceinline__ __device__
void shfl_xor_reduce_2(float& v_0, float& v_1) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const auto offset = static_cast<int>(1u << j);
        v_0 += __shfl_xor_sync(0xffffffffu, v_0, offset);
        v_1 += __shfl_xor_sync(0xffffffffu, v_1, offset);
    }
}

// BF16 packed inter-thread reduction: pack v0/v1 into bf162, 2 rounds of shfl_xor_sync
__forceinline__ __device__
__ppu_bfloat162 shfl_xor_reduce_bf16x2(__ppu_bfloat162 packed) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint32_t bits = reinterpret_cast<uint32_t&>(packed);
        uint32_t received_bits = __shfl_xor_sync(0xffffffffu, bits, 1u << j);
        __ppu_bfloat162 received = reinterpret_cast<__ppu_bfloat162&>(received_bits);
        packed = __hadd2(packed, received);
    }
    return packed;
}

// Cvt phase: convert accum to bf16x2 buffer
template <int kTotalTransforms, typename AccTensor>
__forceinline__ __device__
void cvt_accum_to_bf16x2_buf(const AccTensor& accum, int m,
                              uint32_t (&cvt_buf)[kTotalTransforms], int first_n = 0) {
    #pragma unroll
    for (int idx = 0; idx < kTotalTransforms; idx++) {
        int n = first_n + idx / 4;
        int sub = idx % 4;
        int j = sub * 2;
        cvt_buf[idx] = tix::cvt_rte_bf16x2_f32_relu(accum(j + 1, m, n), accum(j, m, n));
    }
}

// FP4 float epilogue reduce: weight access via tCrW tensor (no arch branching)
template <typename AccTensor, typename TCrW>
__forceinline__ __device__
void float_epilogue_reduce_tCrW(const AccTensor& accum, int m,
                                 const TCrW& tCrW,
                                 float& v_0, float& v_1) {
    auto transform = [&](int j, int n) {
        return fmaxf(accum(j, m, n), 0) * tCrW(j, n);
    };
    v_0 = 0; v_1 = 0;
    #pragma unroll
    for (int n = 0; n < cute::size<2>(accum); n++) {
        v_0 += transform(0, n);
        v_0 += transform(1, n);
        v_1 += transform(2, n);
        v_1 += transform(3, n);
        v_0 += transform(4, n);
        v_0 += transform(5, n);
        v_1 += transform(6, n);
        v_1 += transform(7, n);
    }
}

// Non-FP4 float epilogue reduce: weight access via weights[] array with arch branching
template <typename AccTensor, typename ElementLogits>
__forceinline__ __device__
void float_epilogue_reduce_weights(const AccTensor& accum, int m,
                                    ElementLogits* weights,
                                    float& v_0, float& v_1) {
    auto transform = [&](uint32_t j, uint32_t n) {
#if __HGGC_ARCH__ == 150
        return fmaxf(accum(j, m, n), 0) * weights[n * 4 + (j / 4) * 2 + (j & 1)];
#else
        return fmaxf(accum(j, m, n), 0) * weights[n * 4 + j % 4];
#endif
    };
    v_0 = 0; v_1 = 0;
    #pragma unroll
    for (uint32_t n = 0; n < cute::size<2>(accum); ++n) {
#if __HGGC_ARCH__ == 150
        v_0 += transform(0, n);
        v_0 += transform(1, n);
        v_1 += transform(2, n);
        v_1 += transform(3, n);
        v_0 += transform(4, n);
        v_0 += transform(5, n);
        v_1 += transform(6, n);
        v_1 += transform(7, n);
#else
        v_0 += transform(0, n);
        v_0 += transform(1, n);
        v_0 += transform(2, n);
        v_0 += transform(3, n);
        v_1 += transform(4, n);
        v_1 += transform(5, n);
        v_1 += transform(6, n);
        v_1 += transform(7, n);
#endif
    }
}

// Distribute H8 outputs over all four lanes: parity owns the KV row half,
// bit 1 owns the query. Preserve the adjacent-head pair sums, then gather
// the other head half. The large tile scatters the row half first, needing
// three shuffles. Small tiles retain the five-shuffle form: its shorter
// register lifetime allows more resident CTAs on M890.
template <bool kReduceScatter, typename AccTensor>
__forceinline__ __device__
float float_epilogue_reduce_weights_h8_output(const AccTensor& accum, int m,
                                             const float* weights, uint32_t lane_idx, int n = 0) {
    float partial[2];
    #pragma unroll
    for (int token = 0; token < 2; ++token) {
        const int j = token * 4;
        float lo = fmaxf(accum(j, m, n), 0) * weights[token * 2]
                 + fmaxf(accum(j + 1, m, n), 0) * weights[token * 2 + 1];
        float hi = fmaxf(accum(j + 2, m, n), 0) * weights[token * 2]
                 + fmaxf(accum(j + 3, m, n), 0) * weights[token * 2 + 1];
        if constexpr (kReduceScatter) {
            const float own_half = lane_idx & 1 ? hi : lo;
            const float other_half = lane_idx & 1 ? lo : hi;
            partial[token] = own_half + __shfl_xor_sync(0xffffffffu, other_half, 1);
        } else {
            lo += __shfl_xor_sync(0xffffffffu, lo, 1);
            hi += __shfl_xor_sync(0xffffffffu, hi, 1);
            partial[token] = lane_idx & 1 ? hi : lo;
        }
    }
    const float own = lane_idx & 2 ? partial[1] : partial[0];
    const float other = lane_idx & 2 ? partial[0] : partial[1];
    return own + __shfl_xor_sync(0xffffffffu, other, 2);
}

// Avg (unweighted) epilogue reduce: plain ReLU sum over heads, same j->v_0/v_1
// grouping as `float_epilogue_reduce_weights` (only the weights multiply is dropped)
template <typename AccTensor>
__forceinline__ __device__
void float_epilogue_reduce_avg(const AccTensor& accum, int m,
                               float& v_0, float& v_1) {
    auto transform = [&](uint32_t j, uint32_t n) {
        return fmaxf(accum(j, m, n), 0);
    };
    v_0 = 0; v_1 = 0;
    #pragma unroll
    for (uint32_t n = 0; n < cute::size<2>(accum); ++n) {
#if __HGGC_ARCH__ == 150
        v_0 += transform(0, n);
        v_0 += transform(1, n);
        v_1 += transform(2, n);
        v_1 += transform(3, n);
        v_0 += transform(4, n);
        v_0 += transform(5, n);
        v_1 += transform(6, n);
        v_1 += transform(7, n);
#else
        v_0 += transform(0, n);
        v_0 += transform(1, n);
        v_1 += transform(2, n);
        v_1 += transform(3, n);
        v_1 += transform(4, n);
        v_1 += transform(5, n);
        v_0 += transform(6, n);
        v_0 += transform(7, n);
#endif
    }
}

// ============================================================
// WARP_Q == 4 (4 heads) epilogue helpers: a warp covers 4 q tokens x 4 heads
// (WARP_QH = 16). C-fragment mapping per docs/mma/ppu_mma_thread_distribution.html.
// Arch 150 only: PPU 1.0 has no fp8 MMA, so the 4-head fp8 tiles that instantiate
// WARP_Q == 4 never compile there. Avg-only (the host rejects weighted H = 4).
// ============================================================

// 810E INT8 accumulator j maps to row=lane/4+8*(j/4), column=lane%4+4*(j%4).
// A 16-column warp tile contains four H4 queries or two H8 queries.
// Reduce heads in FP32, then assign each (query, KV row) to one lane.
template <uint32_t Heads, typename AccTensor>
__forceinline__ __device__
void int8_avg_head_sum(const AccTensor& accum, int m, const float (&scales)[4],
                       uint32_t lane, float (&totals)[2]) {
    static_assert(Heads == 4 || Heads == 8);
    const uint32_t row = lane & 1;
    float halves[16 / Heads];
    #pragma unroll
    for (int q = 0; q < 16 / Heads; ++q) {
        float sums[2] = {0.0f, 0.0f};
        #pragma unroll
        for (int h = 0; h < Heads / 4; ++h) {
            const int col = q * (Heads / 4) + h;
            #pragma unroll
            for (int r = 0; r < 2; ++r)
                sums[r] += fmaxf(float(accum(col + 4 * r, m, 0)), 0.0f) * scales[col];
        }
        halves[q] = sums[row] + __shfl_xor_sync(0xffffffffu, sums[row ^ 1], 1);
    }
    #pragma unroll
    for (int t = 0; t < (Heads == 4 ? 2 : 1); ++t) {
        const uint32_t q = 2 * t + (lane % 4) / 2;
        totals[t] = halves[q] + __shfl_xor_sync(0xffffffffu, halves[q ^ 1], 2);
    }
}

// 4-head in-thread head sums (requires MmaIterN == 1, accum(j, m, 0)):
// lane T holds heads {2*(T&1), 2*(T&1)+1} of q_{T/2} (j 0-3) and q_{2+T/2} (j 4-7).
// sums[t][r] is the row-G/row-(G+8) half of warp-local q token 2*t + T/2.
template <typename AccTensor>
__forceinline__ __device__
void float_epilogue_reduce_wq4(const AccTensor& accum, int m,
                               float (&sums)[2][2]) {
    auto transform = [&](int j) {
        return fmaxf(accum(j, m, 0), 0);
    };
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        sums[0][r] = transform(2 * r) + transform(2 * r + 1);         // q_{T/2}
        sums[1][r] = transform(4 + 2 * r) + transform(5 + 2 * r);     // q_{2+T/2}
    }
}

// Cross-lane merge for the 4-head layout: a single xor round suffices —
// lane T^1 holds the complementary head pair of the same q tokens
__forceinline__ __device__
void shfl_xor_reduce_wq4(float (&sums)[2][2]) {
    #pragma unroll
    for (int t = 0; t < 2; ++t)
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            sums[t][r] += __shfl_xor_sync(0xffffffffu, sums[t][r], 1);
}

// H8 AVG keeps the 16-column MMA tile: each quad lane T contributes heads
// {2*T, 2*T+1} to both queries, with j=4*q+2*r+h for row r in {G,G+8}.
// Return one full head sum per lane: query T/2, row T&1. All four lanes
// must participate before the caller applies query/KV bounds or stores.
template <typename AccTensor>
__forceinline__ __device__
__ppu_bfloat16 bf16_epilogue_reduce_wq2(const AccTensor& accum, int m, uint32_t lane_idx) {
    const uint32_t row = lane_idx & 1;
    const uint32_t query = (lane_idx % 4) / 2;
    // Keep packed rows in scalars to avoid local-memory array indexing.
    // Round each ReLU result before the pair/xor1/xor2 BF16 addition tree.
    uint32_t a0 = tix::cvt_rte_bf16x2_f32_relu(accum(4, m, 0), accum(0, m, 0));
    uint32_t b0 = tix::cvt_rte_bf16x2_f32_relu(accum(5, m, 0), accum(1, m, 0));
    const __ppu_bfloat162 pair0 = __hadd2(reinterpret_cast<__ppu_bfloat162&>(a0),
                                       reinterpret_cast<__ppu_bfloat162&>(b0));
    const uint32_t row0 = reinterpret_cast<const uint32_t&>(pair0);
    uint32_t a1 = tix::cvt_rte_bf16x2_f32_relu(accum(6, m, 0), accum(2, m, 0));
    uint32_t b1 = tix::cvt_rte_bf16x2_f32_relu(accum(7, m, 0), accum(3, m, 0));
    const __ppu_bfloat162 pair1 = __hadd2(reinterpret_cast<__ppu_bfloat162&>(a1),
                                       reinterpret_cast<__ppu_bfloat162&>(b1));
    const uint32_t row1 = reinterpret_cast<const uint32_t&>(pair1);
    const uint32_t mine = row ? row1 : row0;
    const uint32_t peer = row ? row0 : row1;
    const uint32_t other_row = __shfl_xor_sync(0xffffffffu, peer, 1);
    const __ppu_bfloat162 halves = __hadd2(reinterpret_cast<const __ppu_bfloat162&>(mine),
                                        reinterpret_cast<const __ppu_bfloat162&>(other_row));
    const uint32_t other_half = __shfl_xor_sync(0xffffffffu, reinterpret_cast<const uint32_t&>(halves), 2);
    const __ppu_bfloat162 totals = __hadd2(halves, reinterpret_cast<const __ppu_bfloat162&>(other_half));
    return query ? DG_HIGH2BF16(totals) : DG_LOW2BF16(totals);
}

template <int kRowStride, typename ScaleSource, typename ScaleFragment>
__forceinline__ __device__
void load_fp4_kv_scale_group(const ScaleSource& source, ScaleFragment& fragment, int group, int stage) {
    CUTE_STATIC_ASSERT_V(cute::size<2>(fragment) == cute::_2{});
    // Each KV row contains both K halves as consecutive UE8M0 halfwords.
    const auto* rows = reinterpret_cast<const uint32_t*>(&source(0, group, 0, stage));
    const uint32_t row0 = rows[0];
    const uint32_t row1 = rows[kRowStride];
    fragment(0, group, 0) = __byte_perm(row0, row1, 0x5410);
    fragment(0, group, 1) = __byte_perm(row0, row1, 0x7632);
}

__forceinline__ __device__
__ppu_bfloat162 sum_bf16_head_pairs(__ppu_bfloat162 column0, __ppu_bfloat162 column1) {
    // Pack the same head position from both KV columns, then add the head pairs.
    const uint32_t a = reinterpret_cast<const uint32_t&>(column0);
    const uint32_t b = reinterpret_cast<const uint32_t&>(column1);
    const uint32_t lo = __byte_perm(a, b, 0x5410);
    const uint32_t hi = __byte_perm(a, b, 0x7632);
    return __hadd2(reinterpret_cast<const __ppu_bfloat162&>(lo),
                   reinterpret_cast<const __ppu_bfloat162&>(hi));
}

// FP4 fma2 phase: weight access via tCrW tensor (no arch branching)
template <int kTotalTransforms, typename TCrW>
__forceinline__ __device__
void fma2_phase_tCrW(uint32_t (&cvt_buf)[kTotalTransforms],
                      const TCrW& tCrW,
                      __ppu_bfloat162& sum_0, __ppu_bfloat162& sum_1, int first_n = 0) {
    #pragma unroll
    for (int idx = 0; idx < kTotalTransforms; idx++) {
        int n = first_n + idx / 4;
        int sub = idx % 4;
        int j = sub * 2;
        __ppu_bfloat162 a = reinterpret_cast<__ppu_bfloat162&>(cvt_buf[idx]);
        __ppu_bfloat162 b = {tCrW(j, n), tCrW(j + 1, n)};
        if (sub % 2 == 0) {
            sum_0 = __hfma2(a, b, sum_0);
        } else {
            sum_1 = __hfma2(a, b, sum_1);
        }
    }
}

// FP8/int8 fma2 phase: weight access via weights[] array with arch branching
template <int kTotalTransforms, typename ElementLogits>
__forceinline__ __device__
void fma2_phase_weights(uint32_t (&cvt_buf)[kTotalTransforms],
                         ElementLogits* weights,
                         __ppu_bfloat162& sum_0, __ppu_bfloat162& sum_1) {
    #pragma unroll
    for (int idx = 0; idx < kTotalTransforms; idx++) {
        int n = idx / 4;
        int sub = idx % 4;
        int j = sub * 2;
        __ppu_bfloat162 a = reinterpret_cast<__ppu_bfloat162&>(cvt_buf[idx]);
#if __HGGC_ARCH__ == 150
        __ppu_bfloat162 b = *reinterpret_cast<__ppu_bfloat162*>(&weights[n * 4 + (j / 4) * 2]);
        if (sub % 2 == 0) {
            sum_0 = __hfma2(a, b, sum_0);
        } else {
            sum_1 = __hfma2(a, b, sum_1);
        }
#else
        __ppu_bfloat162 b = *reinterpret_cast<__ppu_bfloat162*>(&weights[n * 4 + ((j % 4) / 2) * 2]);
        if (sub < 2) {
            sum_0 = __hfma2(a, b, sum_0);
        } else {
            sum_1 = __hfma2(a, b, sum_1);
        }
#endif
    }
}

} // namespace deep_gemm

// ============================================================
// Macro: Define FP4 SFA/SFB/Weight s2r layouts inside a kernel class
// Usage: Call inside class body with the appropriate template params
// ============================================================
// Identical between fp4_mqa_logits.cuh and fp4_paged_mqa_logits.cuh

#define MQA_DEFINE_FP4_S2R_LAYOUTS(WarpOnM_, MmaIterM_, kNumKVStages_, BLOCK_M_, \
                                    WarpOnN_, MmaIterN_, kNumQStages_, BLOCK_N_) \
    using sSFATransLayout = Layout<Shape<Shape<Int<WarpOnM_>, Int<MmaIterM_>>, Shape<_2, _8, _2>, Int<kNumKVStages_>>, \
                                   Stride<Stride<Int<MmaIterM_ * 32>, _32>, Stride<_16, _2, _1>, Int<BLOCK_M_ * 2>>>; \
    using SmemTiledCopySFA = decltype(make_tiled_copy( \
        Copy_Atom<UniversalCopy<uint16_t>, uint16_t>{}, \
        Layout<Shape<Shape<Int<WarpOnM_>, _4>, _8>, Stride<Stride<_32, _1>, _4>>{}, Layout<Shape<_1, _2>>{})); \
    \
    using sSFBTransLayout = Layout<Shape<Shape<Int<WarpOnN_>, Int<MmaIterN_>>, Shape<_2, _8, _2>, Int<kNumQStages_>>, \
                                   Stride<Stride<Int<MmaIterN_ * 32>, _32>, Stride<_16, _2, _1>, Int<BLOCK_N_ * 2>>>; \
    using SmemTiledCopySFB = decltype(make_tiled_copy( \
        Copy_Atom<UniversalCopy<uint16_t>, uint16_t>{}, \
        Layout<Shape<Shape<Int<WarpOnN_>, _4>, _8>, Stride<Stride<_32, _1>, _4>>{}, Layout<Shape<_1, _2>>{})); \
    \
    using sWCopyLayout = Layout< \
        Shape<Shape<_2, _4, Int<WarpOnN_>, _2, Int<MmaIterN_>>, _1, Int<kNumQStages_>>, \
        Stride<Stride<_1, _2, Int<WARP_N>, _8, _16>, _1, Int<BLOCK_N_>>, >; \
    using WeightRegLayout = Layout<Shape<Shape<_2, _2, _2>, Int<MmaIterN_>>, Stride<Stride<_1, _0, _2>, _4>>;

// ============================================================
// Warp interleave template functions
// Usage: deep_gemm::warp_interleave_start<WarpInterleaving>(warp_group_id, thread_count)
// ============================================================

namespace deep_gemm {

template <bool WarpInterleaving>
__forceinline__ __device__ void warp_interleave_start(int warp_group_id, int thread_count) {
    if constexpr (WarpInterleaving) {
        if (warp_group_id == 1) {
            __ppu_barrier_arrive(5, thread_count, 0);
        }
    }
}

template <bool WarpInterleaving>
__forceinline__ __device__ void warp_interleave_sync(int warp_group_id, int) {
    if constexpr (WarpInterleaving) {
        __ppu_barrier_sync_nocnt(5 + warp_group_id, 0);
    }
}

template <bool WarpInterleaving>
__forceinline__ __device__ void warp_interleave_arrive(int warp_group_id, int thread_count) {
    if constexpr (WarpInterleaving) {
        __ppu_barrier_arrive(6 - warp_group_id, thread_count, 0);
    }
}

template <bool WarpInterleaving>
__forceinline__ __device__ void warp_interleave_end(int warp_group_id, int thread_count) {
    if constexpr (WarpInterleaving) {
        if (warp_group_id == 0) {
            __ppu_barrier_sync(5, thread_count, 0);
        }
    }
}

// TC02 BF16 head reduction used by wide compressed FP4 DSA (kRounds=4, kPairs=1).
template <int kRounds, int kPairs = 1>
__forceinline__ __device__ void tc02_reduce_bf16(
        const uint32_t (&cvt)[kPairs][4 * kRounds], const uint32_t (&tc_w)[2 * kRounds],
        uint32_t (&lo)[kPairs], uint32_t (&hi)[kPairs]) {
    #pragma unroll
    for (int p = 0; p < kPairs; ++p)
        lo[p] = hi[p] = 0u;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    #pragma unroll
    for (int i = 0; i < kRounds; ++i)
        #pragma unroll
        for (int p = 0; p < kPairs; ++p)
            cute::PPU0015_16x8x16_BF16BF16BF16BF16_TN::fma(
                lo[p], hi[p], cvt[p][4 * i], cvt[p][4 * i + 1], cvt[p][4 * i + 2], cvt[p][4 * i + 3],
                tc_w[2 * i], tc_w[2 * i + 1], lo[p], hi[p]);
#else
    (void)cvt; (void)tc_w;
#endif
}

} // namespace deep_gemm
