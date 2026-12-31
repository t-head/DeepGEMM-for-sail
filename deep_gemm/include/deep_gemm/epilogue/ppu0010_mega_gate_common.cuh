// Ported from DeepGEMM 5081f8513af57e61696de4f4f04b0e707ffb503e (MIT).
#pragma once
#include <cstdint>
#include <cutlass/cutlass.h>
#include <cutlass/platform/platform.h>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/layout/mega_gate.cuh>
#include <deep_gemm/tix/utils.cuh>

namespace deep_gemm::epilogue::mega_gate {

using namespace layout::mega_gate;

constexpr float kNegInf = -__builtin_inff();

__device__ __forceinline__ void device_check(bool condition) {
    if (!condition) __builtin_trap();
}

__device__ __forceinline__ float sqrt_softplus(const float& value) {
    const auto softplus_precise = log1pf(expf(value));
    const auto softplus = value > 20.0f ? value : softplus_precise;
    return sqrtf(softplus);
}

template <uint32_t kNumValues>
__device__ __forceinline__ void sqrt_softplus(float (&values)[kNumValues]) {
    float exponentials[kNumValues], softplus[kNumValues];
    #pragma unroll
    for (uint32_t value_idx = 0; value_idx < kNumValues; ++ value_idx)
        exponentials[value_idx] = expf(values[value_idx]);
    #pragma unroll
    for (uint32_t value_idx = 0; value_idx < kNumValues; ++ value_idx)
        softplus[value_idx] = log1pf(exponentials[value_idx]);
    #pragma unroll
    for (uint32_t value_idx = 0; value_idx < kNumValues; ++ value_idx)
        values[value_idx] = sqrtf(values[value_idx] > 20.0f ? values[value_idx] : softplus[value_idx]);
}

template <uint32_t N>
__device__ __forceinline__ void warp_softmax(float (&values)[N], int lane, uint32_t num_routed_experts) {
    float local_max = kNegInf;
    #pragma unroll
    for (uint32_t v = 0; v < N; ++v) {
        const uint32_t expert = (v / 4) * kNumExpertsPerWave + static_cast<uint32_t>(lane) * kNumExpertsPerLaneVector + v % 4;
        if (expert < num_routed_experts)
            local_max = fmaxf(local_max, values[v]);
    }
    const float row_max = tix::reduce_max_sync(local_max);
    float local_sum = 0.0f;
    #pragma unroll
    for (uint32_t v = 0; v < N; ++v) {
        const uint32_t expert = (v / 4) * kNumExpertsPerWave + static_cast<uint32_t>(lane) * kNumExpertsPerLaneVector + v % 4;
        const float e = expert < num_routed_experts ? expf(values[v] - row_max) : 0.0f;
        values[v] = e;
        local_sum += e;
    }
    const float inv_sum = 1.0f / math::warp_reduce_sum<32>(local_sum);
    #pragma unroll
    for (uint32_t v = 0; v < N; ++v)
        values[v] *= inv_sum;
}

template <uint32_t kNumTopk>
__device__ __forceinline__ float topk_softmax_exp(float logit, int lane) {
    const float max_logit = tix::reduce_max_sync(lane < kNumTopk ? logit : kNegInf);
    return lane < kNumTopk ? expf(logit - max_logit) : 0.0f;
}

template <ScoreFunc Score>
__device__ __forceinline__ float gate_score(float value) {
    static_assert(Score != kSoftmaxScore, "Softmax requires a reduction across experts");
    if constexpr (Score == kSigmoidScore)
        // Equivalent to: 1.0f / (1.0f + expf(-value)).
        return __ppu_sgmdf(value);
    else
        return sqrt_softplus(value);
}

template <ScoreFunc Score, uint32_t N>
__device__ __forceinline__ void gate_score(float (&values)[N], int lane, uint32_t num_routed_experts) {
    if constexpr (Score == kSoftmaxScore) {
        warp_softmax(values, lane, num_routed_experts);
    } else if constexpr (Score == kSigmoidScore) {
        #pragma unroll
        for (uint32_t i = 0; i < N; ++i)
            // Equivalent to: 1.0f / (1.0f + expf(-values[i])).
            values[i] = __ppu_sgmdf(values[i]);
    } else {
        sqrt_softplus(values);
    }
}

__device__ __forceinline__ void warp_reduce_best(const float& score, int& expert_idx) {
    const auto best_score = tix::reduce_max_sync(score);
    // Ties resolve to the smallest expert index
    const auto tied_expert_idx = score == best_score and expert_idx >= 0 ?
        static_cast<uint32_t>(expert_idx) : 0xffffffffu;
    expert_idx = static_cast<int>(__reduce_min_sync(0xffffffff, tied_expert_idx));
}

__device__ __forceinline__ void compare_swap_best_first(float& lhs_score, int& lhs_expert_idx, float& rhs_score, int& rhs_expert_idx) {
    if (rhs_score > lhs_score or (rhs_score == lhs_score and rhs_expert_idx < lhs_expert_idx)) {
        const auto score = lhs_score;
        const auto expert_idx = lhs_expert_idx;
        lhs_score = rhs_score, lhs_expert_idx = rhs_expert_idx;
        rhs_score = score, rhs_expert_idx = expert_idx;
    }
}

__device__ __forceinline__ uint32_t sort4_best_first(float& score_0, float& score_1, float& score_2, float& score_3) {
    int idx_0 = 0, idx_1 = 1, idx_2 = 2, idx_3 = 3;
    compare_swap_best_first(score_0, idx_0, score_1, idx_1);
    compare_swap_best_first(score_2, idx_2, score_3, idx_3);
    compare_swap_best_first(score_0, idx_0, score_2, idx_2);
    compare_swap_best_first(score_1, idx_1, score_3, idx_3);
    compare_swap_best_first(score_1, idx_1, score_2, idx_2);
    return static_cast<uint32_t>(idx_0 | idx_1 << 2 | idx_2 << 4 | idx_3 << 6);
}

__device__ __forceinline__ uint32_t ordered_score_key(float value) {
    const uint32_t bits = __float_as_uint(value == 0.0f ? 0.0f : value);
    return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}

__device__ __forceinline__ uint32_t warp_max_key(uint32_t key) {
    return __reduce_max_sync(0xffffffffu, key);
}

template <bool Rounded>
struct TopkCandidate {
    using Key = cutlass::platform::conditional_t<Rounded, uint32_t, uint2>;
    static constexpr uint32_t EmptyScore = 0u;
    static constexpr uint32_t IdMask = 0xffffu;

    __device__ static Key encode(uint32_t ordered, uint32_t expert) {
        if constexpr (Rounded)
            return (ordered & 0xffff0000u) | (IdMask - expert);
        else
            return make_uint2(ordered, expert);
    }

    __device__ static Key empty() {
        if constexpr (Rounded) return EmptyScore;
        else return make_uint2(EmptyScore, 0xffffffffu);
    }

    __device__ static uint32_t expert(Key key) {
        if constexpr (!Rounded) return key.y;
        else return IdMask - (key & IdMask);
    }

    __device__ static float logit(Key key) {
        uint32_t score;
        if constexpr (Rounded) score = key;
        else score = key.x;
        const uint32_t bits = (score & 0x80000000u) ? score ^ 0x80000000u : ~score;
        return __uint_as_float(Rounded ? bits & 0xffff0000u : bits);
    }

    __device__ static bool better(Key a, Key b) {
        if constexpr (Rounded) return a > b;
        else if (a.x == b.x) return a.y < b.y;
        else return a.x > b.x;
    }

    __device__ static bool same(Key a, Key b) {
        if constexpr (Rounded) return a == b;
        else return a.y == b.y;
    }

    __device__ static Key winner(Key key) {
        if constexpr (Rounded) return warp_max_key(key);
        else {
            const uint32_t score = warp_max_key(key.x);
            return make_uint2(score, __reduce_min_sync(0xffffffffu, key.x == score ? key.y : 0xffffffffu));
        }
    }
};

// Stripe a partial final wave across lanes. Full waves keep four adjacent experts per lane.
template <int Tail>
__device__ __forceinline__ int expert_at(int wave, int lane, int slot, int waves) {
    return wave * 128 + (Tail && wave == waves - 1 ? lane + 32 * slot : lane * 4 + slot);
}

// Keep each sorted four-entry list's head in a fixed register slot. Ordered
// keys avoid the per-round float/key round trip and packed-cursor gathers.
template <int Waves, int Topk, bool LongMerge, bool ReturnLogit = false, bool Rounded = false, bool Packed = false, int Tail = 0>
__device__ __forceinline__ float select_merge_topk(float (&scores)[Waves * 4], int& selected) {
    const int lane = threadIdx.x % 32;
    static_assert(!Packed || (ReturnLogit && Rounded));
    constexpr bool FloatHeads = LongMerge && !ReturnLogit && Waves >= 3;
    static_assert(!Tail || FloatHeads);
    uint32_t keys[Waves * 4];
    uint32_t permutations[Packed ? 1 : Waves];
    float selected_logit = 0.0f;
    #pragma unroll
    for (int w = 0; w < Waves; ++w) {
        if (Tail && Tail <= 32 && w == Waves - 1) {
            if constexpr (!Packed) permutations[w] = 0;
            continue;
        }
        const uint32_t perm = sort4_best_first(
            scores[w*4], scores[w*4+1], scores[w*4+2], scores[w*4+3]);
        if constexpr (!Packed) permutations[w] = perm;
        if constexpr (FloatHeads) continue;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            keys[w*4+v] = scores[w*4+v] == scores[w*4+v] ? ordered_score_key(scores[w*4+v]) : 0x007fffffu;
            // BF16 leaves the low 16 bits free for the tie-breaking expert index.
            if constexpr (Packed) {
                const auto expert = w*128 + lane*4 + ((perm >> (2*v)) & 3);
                keys[w*4+v] = TopkCandidate<true>::encode(keys[w*4+v], expert);
            }
        }
    }
    #pragma unroll
    for (int output = 0; output < Topk; ++output) {
        if constexpr (FloatHeads) {
            // Only the winning list advances. Visit higher waves first so
            // equal scores select the lowest logical expert, even across waves.
            float best = kNegInf;
            #pragma unroll
            for (int w = 0; w < Waves; ++w) best = fmaxf(best, scores[w*4]);
            const float key = tix::reduce_max_sync(best);
            uint32_t id = 0xffffffffu;
            #pragma unroll
            for (int w = Waves - 1; w >= 0; --w)
                if (scores[w*4] == key) id = expert_at<Tail>(w, lane, permutations[w] & 3, Waves);
            const uint32_t winner = __reduce_min_sync(0xffffffffu, key > kNegInf ? id : 0xffffffffu);
            if (lane == output) selected = int(winner);
            #pragma unroll
            for (int w = 0; w < Waves; ++w) {
                const bool last = Tail && w == Waves - 1;
                if (last ? (winner / 128 == w && winner % 32 == lane) : (winner >> 2) == uint32_t(w * 32 + lane)) {
                    if (last && Tail <= 32) {
                        scores[w*4] = kNegInf;
                        continue;
                    }
                    #pragma unroll
                    for (int v = 0; v < 3; ++v) scores[w*4+v] = scores[w*4+v+1];
                    scores[w*4+3] = kNegInf;
                    permutations[w] >>= 2;
                }
            }
            continue;
        }
        uint32_t best = keys[0];
        int best_wave = 0;
        #pragma unroll
        for (int w = 1; w < Waves; ++w) {
            if (keys[w*4] > best) best = keys[w*4], best_wave = w;
        }
        int offered = 0;
        if constexpr (!Packed) {
            #pragma unroll
            for (int w = 0; w < Waves; ++w)
                if (best_wave == w) offered = w*128 + lane*4 + int(permutations[w] & 3);
        }
        uint32_t winner_lane;
        if constexpr (ReturnLogit) {
            using Candidate = TopkCandidate<Rounded>;
            typename Candidate::Key head;
            if constexpr (Packed) head = best;
            else head = Candidate::encode(best, offered);
            const auto winner = Candidate::winner(head);
            const uint32_t expert = Candidate::expert(winner);
            if (lane == output) {
                selected = int(expert);
                selected_logit = Candidate::logit(winner);
            }
            winner_lane = (expert / 4) % 32;
        } else {
            const uint32_t winner_key = warp_max_key(best);
            const uint32_t winner = __reduce_min_sync(0xffffffff,
                best == winner_key and best > 0x007fffffu ? (uint32_t(offered) << 5) | uint32_t(lane) : 0xffffffffu);
            if (lane == output) selected = int(winner >> 5);
            winner_lane = winner & 31;
        }
        #pragma unroll
        for (int w = 0; w < Waves; ++w) {
            if (lane == int(winner_lane) and best_wave == w) {
                #pragma unroll
                for (int v = 0; v < 3; ++v) keys[w*4+v] = keys[w*4+v+1];
                keys[w*4+3] = Packed ? TopkCandidate<true>::empty() : 0x007fffffu;
                if constexpr (!Packed) permutations[w] >>= 2;
            }
        }
    }
    return selected_logit;
}

template <uint32_t kNumExpertWaves>
__device__ __forceinline__ float select_warp_expert_value(const float (&values)[kNumExpertWaves * kNumExpertsPerLaneVector],
                                              const int& expert_idx) {
    const auto selected_value_idx = expert_idx >= 0 ?
        expert_idx / static_cast<int>(kNumExpertsPerWave) * static_cast<int>(kNumExpertsPerLaneVector) +
        expert_idx % static_cast<int>(kNumExpertsPerLaneVector) : -1;
    const auto source_lane_idx = expert_idx >= 0 ?
        static_cast<uint32_t>(expert_idx % static_cast<int>(kNumExpertsPerWave) / static_cast<int>(kNumExpertsPerLaneVector)) : 0u;
    auto selected_value = 0.0f;
    #pragma unroll
    for (uint32_t value_idx = 0; value_idx < kNumExpertWaves * kNumExpertsPerLaneVector; ++ value_idx) {
        const auto exchanged = __shfl_sync(0xffffffff, values[value_idx], source_lane_idx);
        if (selected_value_idx == static_cast<int>(value_idx))
            selected_value = exchanged;
    }
    return selected_value;
}

template <uint32_t kNumTopk, bool kHasUnmappedTopkIdx>
__device__ __forceinline__ void store_token_outputs(const RoutingArgs& args, const uint32_t& global_token_idx, const uint32_t& lane_idx,
                                        const int64_t& physical_expert_idx, const float& weight, const int64_t& logical_expert_idx) {
    const auto num_physical_topk = kNumTopk + args.num_shared_experts;
    if (lane_idx < num_physical_topk) {
        const auto output_idx = global_token_idx * num_physical_topk + lane_idx;
        args.topk_idx[output_idx] = physical_expert_idx;
        args.topk_weights[output_idx] = weight;
    }
    if constexpr (kHasUnmappedTopkIdx) {
        if (lane_idx < kNumTopk)
            args.unmapped_topk_idx[global_token_idx * args.unmapped_topk_idx_stride + lane_idx] = logical_expert_idx;
    }
}

template <uint32_t kNumTopk, bool kHasUnmappedTopkIdx, bool kHasPhysicalMap, ScoreFunc Score>
__device__ __forceinline__ bool store_topk_token(const RoutingArgs& args,
                                     const uint32_t& global_token_idx, const uint32_t& lane_idx,
                                     int selected_expert_idx, const float& selected_unbiased_score) {
    static_assert(kNumTopk <= 32, "Top-k slots exceed a warp");
    const int max_expert = static_cast<int>(args.num_routed_experts) - 1;
    const bool valid = lane_idx >= kNumTopk or
        (selected_expert_idx >= 0 and selected_expert_idx <= max_expert);
    // Like upstream, keep an invalid selection in bounds until the final gate assertion.
    if (lane_idx < kNumTopk) {
        const int clamped = selected_expert_idx > 0 ? selected_expert_idx : 0;
        selected_expert_idx = clamped < max_expert ? clamped : max_expert;
    }
    const auto num_physical_topk = kNumTopk + args.num_shared_experts;
    // The shared experts follow the routed ones and take the slots after the top-k
    if (lane_idx >= kNumTopk and lane_idx < num_physical_topk)
        selected_expert_idx = static_cast<int>(lane_idx + args.num_routed_experts - kNumTopk);

    // Fetch the count and the first physical ID independently, before normalization.
    const int* replicas = nullptr;
    uint32_t num_duplicates = 1;
    auto physical_expert_idx = selected_expert_idx;
    if constexpr (kHasPhysicalMap) {
        if (lane_idx < num_physical_topk) {
            num_duplicates = args.logical_count[selected_expert_idx];
            replicas = args.to_physical_map + selected_expert_idx * args.num_duplicate_experts;
            physical_expert_idx = replicas[0];
        }
    }

    // The smallest shuffle width covering the routed lanes, the other lanes hold zero
    constexpr uint32_t kSumWidth = kNumTopk <= 8 ? 8 : (kNumTopk <= 16 ? 16 : 32);
    const float sum = math::warp_reduce_sum<kSumWidth>(selected_unbiased_score);
    // For any K split count, sigmoid/softmax divide by the sum of the selected, unbiased scores.
    // Even a tiny positive sum gives routed weights that sum to 1 before scaling.
    // When all scores are zero, a denominator of 1 keeps all weights zero.
    // DeepSeek V4.1 sqrtsoftplus uses sum + 1e-20.
    const float topk_sum = Score == kSqrtSoftplusScore ? sum + 1e-20f : (sum > 0.0f ? sum : 1.0f);
    const auto selected_weight = lane_idx < kNumTopk ? selected_unbiased_score / topk_sum * args.routed_scaling_factor : 1.0f;

    if constexpr (kHasPhysicalMap) {
        if (lane_idx < num_physical_topk) {
            device_check(num_duplicates > 0 and num_duplicates <= args.num_duplicate_experts);
            // Spread the tokens of a logical expert over its duplicates, differently on every rank
            const auto token_hash = args.rank_idx + global_token_idx * 23333u;
            // Exact for every power-of-two count; retain the general modulo fallback.
            auto duplicate_idx = token_hash & (num_duplicates - 1u);
            if ((num_duplicates & (num_duplicates - 1u)) != 0)
                duplicate_idx = token_hash % num_duplicates;
            if (duplicate_idx != 0)
                physical_expert_idx = replicas[duplicate_idx];
        }
    }
    store_token_outputs<kNumTopk, kHasUnmappedTopkIdx>(args, global_token_idx, lane_idx,
                                                       physical_expert_idx, selected_weight, selected_expert_idx);
    return valid;
}

// Defined in ppu0010_mega_gate.cuh so Pass-1 avoids pulling <acrand_philox4x32_x.h>.
template <uint32_t kNumTopk, bool kHasUnmappedTopkIdx, bool kHasPhysicalMap>
__device__ __forceinline__ void store_random_topk_token(const RoutingArgs& args, const uint32_t& global_token_idx, const uint32_t& lane_idx);

} // namespace deep_gemm::epilogue::mega_gate
