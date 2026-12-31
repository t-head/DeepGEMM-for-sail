// Ported from DeepGEMM 5081f8513af57e61696de4f4f04b0e707ffb503e (MIT).
#pragma once
#include <cmath>
#include <cstdint>
#include <hggc_runtime.h>
#include <acrand_philox4x32_x.h>
#include <deep_gemm/epilogue/ppu0010_mega_gate_common.cuh>

namespace deep_gemm::epilogue::mega_gate {

// Store GEMM scores and defer any invalid-score trap until synchronization completes.
template <ScoreFunc Score, int S>
__device__ __forceinline__ void store_checked_scores(const KernelArgs& a, int token, int expert, float* dst, float lo, float hi,
                                                      bool check_activated, bool& gate_is_valid) {
    bool valid;
    if constexpr (Score == kSigmoidScore) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
        const bool check_hi = expert + 4 < a.routing.num_routed_experts;
#else
        // tc02 pairs stay within the aligned expert range.
        constexpr bool check_hi = true;
#endif
        if (token >= a.num_tokens || expert >= a.routing.num_routed_experts) {
            valid = true;
        } else if constexpr (S == 1) {
            valid = !isnan(lo) && (!check_hi || !isnan(hi));
        } else {
            // Learned routing checks the reduced logits. Fixed/random routes skip that loop.
            const bool skips_reduction_check = (a.fix_routing_mask && a.fix_routing_mask[token]) ||
                                               (a.force_random && a.force_random[token]);
            valid = !skips_reduction_check || (isfinite(lo) && (!check_hi || isfinite(hi)));
        }
    } else {
        valid = check_activated ? lo < INFINITY && hi < INFINITY : isfinite(lo) && isfinite(hi);
    }
    // Masked input may contain NaN/inf. The final MMA tile can extend past the mask allocation.
    gate_is_valid &= valid || (a.mask && (token >= a.num_tokens || !a.mask[token]));
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
    // Adjacent tc01 accumulator registers hold scores four experts apart.
    dst[0] = lo;
    dst[4] = hi;
#else
    *reinterpret_cast<float2*>(dst) = make_float2(lo, hi);
#endif
}

template <uint32_t kNumExpertWaves, uint32_t kNumTopk>
__device__ __forceinline__ void select_warp_topk(float (&scores)[kNumExpertWaves * kNumExpertsPerLaneVector], int& selected_expert_idx) {
    static_assert(kNumExpertsPerLaneVector == 4, "The lane vector is sorted with a 4-element network");
    uint32_t permutations[kNumExpertWaves];
    #pragma unroll
    for (uint32_t expert_wave_idx = 0; expert_wave_idx < kNumExpertWaves; ++ expert_wave_idx) {
        const auto local_expert_base_idx = expert_wave_idx * kNumExpertsPerLaneVector;
        permutations[expert_wave_idx] = sort4_best_first(scores[local_expert_base_idx + 0],
                                                         scores[local_expert_base_idx + 1],
                                                         scores[local_expert_base_idx + 2],
                                                         scores[local_expert_base_idx + 3]);
    }

    // Every round, each lane offers the best unconsumed candidate of each wave (a 3-bit cursor into the
    // 2-bit permutation), the warp picks the best one and only the winning lane advances that cursor
    const auto lane_idx = (threadIdx.x % 32);
    uint32_t packed_cursors = 0;
    #pragma unroll
    for (uint32_t output_idx = 0; output_idx < kNumTopk; ++ output_idx) {
        auto best_score = -INFINITY;
        int best_expert_idx = -1;
        uint32_t best_expert_wave_idx = 0;
        #pragma unroll
        for (uint32_t expert_wave_idx = 0; expert_wave_idx < kNumExpertWaves; ++ expert_wave_idx) {
            const auto cursor = packed_cursors >> (expert_wave_idx * 3) & 7;
            const auto local_expert_base_idx = expert_wave_idx * kNumExpertsPerLaneVector;
            const auto candidate_score = cursor == 4 ? -INFINITY :
                                         cursor & 2 ? (cursor & 1 ? scores[local_expert_base_idx + 3] : scores[local_expert_base_idx + 2]) :
                                                      (cursor & 1 ? scores[local_expert_base_idx + 1] : scores[local_expert_base_idx + 0]);
            const auto candidate_offset = permutations[expert_wave_idx] >> (cursor * 2) & 3;
            const auto candidate_expert_idx = static_cast<int>(expert_wave_idx * kNumExpertsPerWave +
                                                               lane_idx * kNumExpertsPerLaneVector + candidate_offset);
            if (candidate_score > best_score) {
                best_score = candidate_score;
                best_expert_idx = candidate_expert_idx;
                best_expert_wave_idx = expert_wave_idx;
            }
        }
        const auto local_best_expert_idx = best_expert_idx;
        warp_reduce_best(best_score, best_expert_idx);
        if (local_best_expert_idx == best_expert_idx)
            packed_cursors += 1u << (best_expert_wave_idx * 3);
        if (lane_idx == output_idx)
            selected_expert_idx = best_expert_idx;
    }
}

template <uint32_t kNumTopk, bool kHasUnmappedTopkIdx, bool kHasPhysicalMap>
__device__ __forceinline__ void store_random_topk_token(const RoutingArgs& args, const uint32_t& global_token_idx, const uint32_t& lane_idx) {
    const auto num_physical_topk = kNumTopk + args.num_shared_experts;
    auto num_physical_experts = args.num_routed_experts + args.num_shared_experts;
    if constexpr (kHasPhysicalMap) {
        auto local_count = 0u;
        for (uint32_t logical_expert_idx = lane_idx; logical_expert_idx < num_physical_experts; logical_expert_idx += 32)
            local_count += static_cast<uint32_t>(args.logical_count[logical_expert_idx]);
        num_physical_experts = math::warp_reduce_sum<32>(local_count);
    }
    device_check(num_physical_experts >= num_physical_topk);

    // Sample `num_physical_topk` distinct experts: lane `i` draws from `n - i`, then ranks below every earlier draw
    // that is not larger shift up by one
    acrand_state_philox4x32_10 rng_state;
    acrand_init(args.rank_idx, global_token_idx * 32 + lane_idx, 0, &rng_state);
    // Match acrand_uniform(&rng_state) in <acrand_uniform.h> without pulling <acrand_mtgp32.h> -> <driver_types.h>,
    // which triggers hggcError* enum redefinition under HGRTC -pch.
    const auto random_weight = ACRAND_2POW32_INV / 2.0f + acrand(&rng_state) * ACRAND_2POW32_INV;
    constexpr uint32_t kInvalidIdx = 0xffffffffu;
    auto candidate_idx = lane_idx < num_physical_topk ?
        acrand(&rng_state) % (num_physical_experts - lane_idx) : kInvalidIdx;
    auto selected_expert_idx = kInvalidIdx;
    for (uint32_t output_idx = 0; output_idx < num_physical_topk; ++ output_idx) {
        const auto min_candidate_idx = __reduce_min_sync(0xffffffff, candidate_idx);
        const auto min_lane_idx = __reduce_min_sync(0xffffffff, candidate_idx == min_candidate_idx ? lane_idx : kInvalidIdx);
        if (candidate_idx != kInvalidIdx) {
            if (min_lane_idx == lane_idx) {
                selected_expert_idx = candidate_idx;
                candidate_idx = kInvalidIdx;
            } else if (candidate_idx >= min_candidate_idx and min_lane_idx < lane_idx) {
                ++ candidate_idx;
            }
        }
    }
    store_token_outputs<kNumTopk, kHasUnmappedTopkIdx>(args, global_token_idx, lane_idx,
                                                       static_cast<int64_t>(selected_expert_idx), random_weight, -1);
}

} // namespace deep_gemm::epilogue::mega_gate
