#pragma once
#include <hggc_runtime.h>
#include <hggc_bf16.h>
#include <cooperative_groups.h>
#include <type_traits>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/layout/mega_gate.cuh>
#include <deep_gemm/tix/utils.cuh>
#include <deep_gemm/epilogue/ppu_mega_gate.cuh>
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 100
#include <deep_gemm/cute_free/copy/aiu_g2s_atom.cuh>
#include <deep_gemm/cute_free/copy/tsm_s2r_atom.cuh>
#include <deep_gemm/cute_free/mma/mma_atom.cuh>
#include <deep_gemm/cute_free/mainloop/mainloop.cuh>
#include <deep_gemm/cute_free/epilogue/warp_k_reduce.cuh>
#endif

namespace deep_gemm {
namespace mega_gate_detail {

// Coordinates of the first score in an MMA accumulator register pair.
__device__ __forceinline__ void score_coords(int tile_token, int tile_expert, int lane, int r,
                                             int& token, int& expert) {
#if __HGGC_ARCH__ == 100
    token = tile_token + lane / 4 + (r / 4) * 8;
    expert = tile_expert + (lane % 4) + (r % 4) * 4;
#else
    token = tile_token + lane / 4 + ((r / 2) % 2) * 8;
    expert = tile_expert + (lane % 4) * 2 + (r / 4) * 8;
#endif
}

__device__ __forceinline__ uint32_t ordered_score_key(float value) {
    const uint32_t bits = __float_as_uint(value == 0.0f ? 0.0f : value);
    return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}
__device__ __forceinline__ uint32_t warp_max_key(uint32_t key) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    return __reduce_max_sync(0xffffffff,key);
#else
    #pragma unroll
    for (int offset=1;offset<32;offset*=2) {
        const uint32_t other=__shfl_xor_sync(0xffffffff,key,offset);
        key=key>other?key:other;
    }
    return key;
#endif
}

struct ScoreBarrier {
    // Only for a co-resident cooperative grid. Counts advance monotonically:
    // a fast producer may enter the next round before another waiter observes this one.
    __device__ static void arrive_and_wait(int* counter, int target) {
        asm volatile("ppu.fence.acq_rel.gpu;" ::: "memory");
        atomicAdd(counter, 1);
        int state;
        do {
            asm volatile("ppu.ld.global.acquire.gpu.b32 %0, [%1];"
                         : "=r"(state) : "l"(counter) : "memory");
        } while (state < target);
    }
};

template<int E, bool CompactScores, int ScoreStride, int ScoreBlockTokens>
__device__ __forceinline__ float* score_ptr(const mega_gate_layout::KernelArgs& a, int token, int expert) {
    const int row = token - a.scratch_token_base;
    const int64_t offset = CompactScores ? int64_t(row) * a.routing.num_routed_experts :
        (int64_t(row / ScoreBlockTokens) * ScoreStride * ScoreBlockTokens + row % ScoreBlockTokens) * E;
    return a.scratch + offset + expert;
}

template<int E, int S, bool CompactScores=false, int ScoreStride=S, int ScoreBlockTokens=1>
__device__ __forceinline__ float reduced_score(const mega_gate_layout::KernelArgs& a, int token, int expert) {
    static_assert(!CompactScores or S == 1);
    const float* p = score_ptr<E, CompactScores, ScoreStride, ScoreBlockTokens>(a, token, expert);
    float value = p[0];
    #pragma unroll
    for (int s = 1; s < S; ++s) value += p[s * ScoreBlockTokens * E];
    return value;
}


// Use native integer min on 810E. 890P also provides a native max.
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
constexpr bool kMinSoftmaxKey = true;
#else
constexpr bool kMinSoftmaxKey = false;
#endif

template<bool Rounded>
struct SoftmaxCandidate {
    using Key = std::conditional_t<Rounded, uint32_t, uint2>;
    static constexpr uint32_t EmptyScore = kMinSoftmaxKey ? 0xffffffffu : 0u;
    static constexpr uint32_t IdMask = 0xffffu;

    __device__ static Key encode(uint32_t ordered, uint32_t expert) {
        const uint32_t score = kMinSoftmaxKey ? ~ordered : ordered;
        if constexpr (Rounded)
            return (score & 0xffff0000u) | (kMinSoftmaxKey ? expert : IdMask - expert);
        else
            return make_uint2(score, expert);
    }

    __device__ static Key empty() {
        if constexpr (Rounded) return EmptyScore;
        else return make_uint2(EmptyScore, 0xffffffffu);
    }

    __device__ static uint32_t expert(Key key) {
        if constexpr (!Rounded) return key.y;
        else return kMinSoftmaxKey ? key & IdMask : IdMask - (key & IdMask);
    }

    __device__ static float logit(Key key) {
        uint32_t score;
        if constexpr (Rounded) score = key;
        else score = key.x;
        if constexpr (kMinSoftmaxKey) score = ~score;
        const uint32_t bits = (score & 0x80000000u) ? score ^ 0x80000000u : ~score;
        return __uint_as_float(Rounded ? bits & 0xffff0000u : bits);
    }

    __device__ static bool better(Key a, Key b) {
        if constexpr (Rounded) return kMinSoftmaxKey ? a < b : a > b;
        else if (a.x == b.x) return a.y < b.y;
        else return kMinSoftmaxKey ? a.x < b.x : a.x > b.x;
    }

    __device__ static bool same(Key a, Key b) {
        if constexpr (Rounded) return a == b;
        else return a.y == b.y;
    }

    __device__ static uint32_t reduce_score(uint32_t score) {
        if constexpr (kMinSoftmaxKey) return __reduce_min_sync(0xffffffffu, score);
        else return warp_max_key(score);
    }

    __device__ static Key winner(Key key) {
        if constexpr (Rounded) return reduce_score(key);
        else {
            const uint32_t score = reduce_score(key.x);
            return make_uint2(score, __reduce_min_sync(0xffffffffu, key.x == score ? key.y : 0xffffffffu));
        }
    }
};

// Keep each sorted four-entry list's head in a fixed register slot. Ordered
// keys avoid the per-round float/key round trip and packed-cursor gathers.
template<int Waves, int Topk, bool ReturnLogit = false, bool Rounded = false>
__device__ __forceinline__ float select_merge_topk(float (&scores)[Waves * 4], int& selected) {
    const int lane = threadIdx.x % 32;
    uint32_t keys[Waves * 4], permutations[Waves];
    float selected_logit = 0.0f;
    #pragma unroll
    for (int w = 0; w < Waves; ++w) {
        permutations[w] = epilogue::mega_gate::sort4_best_first(
            scores[w*4], scores[w*4+1], scores[w*4+2], scores[w*4+3]);
        #pragma unroll
        for (int v = 0; v < 4; ++v) // A NaN head offers no candidate, matching the upstream float comparison.
            keys[w*4+v] = scores[w*4+v] == scores[w*4+v] ? ordered_score_key(scores[w*4+v]) : 0x007fffffu;
    }
    #pragma unroll
    for (int output = 0; output < Topk; ++output) {
        uint32_t best = keys[0];
        int best_wave = 0;
        #pragma unroll
        for (int w = 1; w < Waves; ++w) {
            if (keys[w*4] > best) best = keys[w*4], best_wave = w;
        }
        int offered = 0;
        #pragma unroll
        for (int w = 0; w < Waves; ++w)
            if (best_wave == w) offered = w*128 + lane*4 + int(permutations[w] & 3);
        uint32_t winner_lane;
        if constexpr (ReturnLogit) {
            using Candidate = SoftmaxCandidate<Rounded>;
            const auto winner = Candidate::winner(Candidate::encode(best, offered));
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
                keys[w*4+3] = 0x007fffffu;
                permutations[w] >>= 2;
            }
        }
    }
    return selected_logit;
}


// Each row group writes warp-local Top-k lists, then its first warp merges them.
// Every thread in the CTA must call this helper, including inactive row groups.
template<int E, int S, int Topk, int Threads, bool Rounded, bool CheckRow, int ScoreBlockTokens,
         bool HasPhysicalMap, bool HasUnmapped>
__device__ __forceinline__ void route_softmax_row(
        const mega_gate_layout::KernelArgs& a, int token, typename SoftmaxCandidate<Rounded>::Key* lists,
        bool& gate_is_valid) {
    using Candidate = SoftmaxCandidate<Rounded>;
    using Key = typename Candidate::Key;
    constexpr int Warps = Threads / 32, Lists = (E < Threads ? E : Threads) / 32;
    constexpr int Items = (E + Threads - 1) / Threads;
    static_assert(Items <= 8 && Warps <= 32 && Topk <= 32);
    const int tid = threadIdx.x % Threads, lane = tid % 32, warp = tid / 32;
    const bool active = !CheckRow || token < a.num_tokens;
    auto load = [&](int expert) -> Key {
        if (!active || expert >= a.routing.num_routed_experts) return Candidate::empty();
        float logit = reduced_score<E, S, false, S, ScoreBlockTokens>(a, token, expert);
        if constexpr (Rounded) logit = __bfloat162float(__float2bfloat16_rn(logit));
        gate_is_valid &= isfinite(logit);
        return Candidate::encode(ordered_score_key(logit), expert);
    };
    if (Lists == Warps || warp < Lists) {
        const Key first = load(tid), second = Items > 1 ? load(tid + Threads) : Candidate::empty();
        Key extra[Items > 2 ? Items - 2 : 1];
        #pragma unroll
        for (int j = 2; j < Items; ++j) extra[j - 2] = load(tid + j * Threads);
        Key head = first, next = second, picked = Candidate::empty();
        if constexpr (Rounded) {
            head = kMinSoftmaxKey ? min(first, second) : max(first, second);
            next = kMinSoftmaxKey ? max(first, second) : min(first, second);
        } else if (Candidate::better(second, first)) {
            head = second;
            next = first;
        }
        #pragma unroll
        for (int i = 0; i < Topk; ++i) {
            Key best = head;
            #pragma unroll
            for (int j = 2; j < Items; ++j) {
                if constexpr (Rounded)
                    best = kMinSoftmaxKey ? min(best, extra[j - 2]) : max(best, extra[j - 2]);
                else if (Candidate::better(extra[j - 2], best))
                    best = extra[j - 2];
            }
            const Key winner = Candidate::winner(best);
            #pragma unroll
            for (int j = 2; j < Items; ++j)
                if (Candidate::same(extra[j - 2], winner)) extra[j - 2] = Candidate::empty();
            if (lane == i) picked = winner;
            if (Candidate::same(head, winner)) { head = next; next = Candidate::empty(); }
        }
        if (lane < Topk) lists[warp * Topk + lane] = picked;
    }
    __syncthreads();
    if (warp != 0 || !active) return;

    int cursor = 0;
    Key head = lane < Lists ? lists[lane * Topk] : Candidate::empty(), picked = Candidate::empty();
    #pragma unroll
    for (int i = 0; i < Topk; ++i) {
        const Key winner = Candidate::winner(head);
        if (lane == i) picked = winner;
        if (lane < Lists && Candidate::same(head, winner) && i + 1 < Topk)
            head = lists[lane * Topk + ++cursor];
    }
    const float logit = Candidate::logit(picked);
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
    const float score = epilogue::mega_gate::topk_softmax_exp<Topk>(logit, lane);
#else
    const float max_logit = __shfl_sync(0xffffffffu, logit, 0);
    const float score = lane < Topk ? expf(logit - max_logit) : 0.0f;
#endif
    gate_is_valid &= epilogue::mega_gate::store_topk_token<Topk, HasUnmapped, HasPhysicalMap, mega_gate_layout::kSoftmaxScore>(
        a.routing, a.routing.logical_count, token, lane, Candidate::expert(picked), score);
}

// Keep the low-latency packed-max path for a single row per 890P CTA.
template<int E, int S, int Topk, int Threads, bool CheckRow>
__device__ __forceinline__ void route_rounded_softmax_row(
        const mega_gate_layout::KernelArgs& a, int token, uint32_t* lists, bool& gate_is_valid) {
    constexpr int Warps = Threads / 32;
    static_assert(E <= 8 * Threads && E <= 0xffff && Warps <= 32 && Topk <= 32);
    const int tid = threadIdx.x % Threads, lane = tid % 32, warp = tid / 32;
    const bool active = !CheckRow || token < a.num_tokens;
    auto expert_key = [&](int expert) -> uint32_t {
        if (!active || expert >= a.routing.num_routed_experts) return 0;
        const float logit = __bfloat162float(__float2bfloat16_rn(reduced_score<E, S>(a, token, expert)));
        gate_is_valid &= isfinite(logit);
        return (ordered_score_key(logit) & 0xffff0000u) | (0xffffu - expert);
    };
    constexpr int Items = (E + Threads - 1) / Threads;
    const uint32_t first = expert_key(tid), second = Items > 1 ? expert_key(tid + Threads) : 0;
    uint32_t extra[Items > 2 ? Items - 2 : 1];
    #pragma unroll
    for (int j = 2; j < Items; ++j) extra[j - 2] = expert_key(tid + j * Threads);
    uint32_t head = max(first, second), next = min(first, second), picked = 0;
    #pragma unroll
    for (int i = 0; i < Topk; ++i) {
        uint32_t best = head;
        #pragma unroll
        for (int j = 2; j < Items; ++j) best = max(best, extra[j - 2]);
        const uint32_t winner = warp_max_key(best);
        #pragma unroll
        for (int j = 2; j < Items; ++j)
            if (extra[j - 2] == winner) extra[j - 2] = 0;
        if (lane == i) picked = winner;
        if (head == winner) { head = next; next = 0; }
    }
    if (lane < Topk) lists[warp * Topk + lane] = picked;
    __syncthreads();
    if (warp != 0 || !active) return;

    int cursor = 0;
    head = lane < Warps ? lists[lane * Topk] : 0;
    #pragma unroll
    for (int i = 0; i < Topk; ++i) {
        const uint32_t winner = warp_max_key(head);
        if (lane == i) picked = winner;
        if (lane < Warps && head == winner && i + 1 < Topk)
            head = lists[lane * Topk + ++cursor];
    }
    const int expert = 0xffffu - (picked & 0xffffu);
    const uint32_t bits = (picked & 0x80000000u) ? picked ^ 0x80000000u : ~picked;
    const float logit = __uint_as_float(bits & 0xffff0000u);
    const float max_logit = __shfl_sync(0xffffffffu, logit, 0);
    const float score = lane < Topk ? expf(logit - max_logit) : 0.0f;
    gate_is_valid &= epilogue::mega_gate::store_topk_token<Topk, false, false, mega_gate_layout::kSoftmaxScore>(
        a.routing, a.routing.logical_count, token, lane, expert, score);
}

} // namespace mega_gate_detail

template<int E, int S, int Topk, bool HasPhysicalMap, bool HasUnmapped, int Threads, int BlockTokens=16,
         bool CompactScores=false, int ScoreStride=S, bool PreActivated=false, int Features=-1, int ScoreBlockTokens=1, bool WarpLocal=false, int RowGroups=1>
__device__ __forceinline__ void ppu_mega_gate_topk_impl(mega_gate_layout::KernelArgs a, int token_base, bool& gate_is_valid, int row_group=0) {
    using namespace mega_gate_layout;
    using namespace epilogue::mega_gate;
    constexpr int M = BlockTokens, Warps = Threads / 32;
    if constexpr (!(Features & kTokenMask)) a.mask = nullptr;
    if constexpr (!(Features & kForceRandom)) a.force_random = nullptr;
    if constexpr (!(Features & kFixRouting)) a.fix_routing_mask = nullptr;
    if constexpr (!(Features & kExpertBias)) a.bias = nullptr;
    if constexpr (!(Features & kImageTokenMask)) a.image_token_mask = nullptr, a.image_bias = nullptr;
    if constexpr (!(Features & kSharedExperts)) a.routing.num_shared_experts = 0;
    constexpr ScoreFunc Score = decode_score_func<Features>();
    // Rank rounded sigmoid scores even without bias so saturation ties use expert ID.
    const bool score_for_ranking = Score == kSigmoidScore or
        (Features < 0 ? (a.bias or a.image_token_mask) : bool(Features & (kExpertBias | kImageTokenMask)));
    constexpr bool RoundLogits = Features >= 0 and (Features & kRoundLogitsToBf16);
    const int lane = threadIdx.x % 32, warp = WarpLocal ? 0 : threadIdx.x / 32;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
    constexpr bool single_candidate_path = true;
    if constexpr (WarpLocal && Features >= 0 && (Features & kTokenMask)) {
        static_assert(M == 1 && RowGroups == 1);
        if (!a.mask[token_base]) {
            store_token_outputs<Topk, HasUnmapped>(a.routing, token_base, lane, -1, 0.0f, -1);
            return;
        }
        a.mask = nullptr;  // This warp has already consumed its single row mask.
    }
#else
    constexpr bool single_candidate_path = !WarpLocal;
#endif
    // The candidate bound below is specific to sqrtsoftplus.
    constexpr bool PruneCandidates = Score == kSqrtSoftplusScore and !PreActivated and !CompactScores and E >= 256 and ((M >= 32 and M > Warps) or (WarpLocal and Topk * 2 <= E / 32)) and Features >= 0 and (Features & kExpertBias) and !(Features & kImageTokenMask);
    constexpr bool CacheBias = Features >= 0 and (Features & kExpertBias) and !(Features & kImageTokenMask) and (M > Warps or WarpLocal);
    float bias_cache[E / 32];
    if constexpr (CacheBias) {
        #pragma unroll
        for (int v=0;v<E/32;++v) {
            const int expert=(v/4)*128+lane*4+v%4;
            bias_cache[v]=expert<a.routing.num_routed_experts?a.bias[expert]:-INFINITY;
        }
    }
    int seed_expert = -1;
    float seed_bias = 0.0f;
    bool seed_bias_finite = true;
    if constexpr (PruneCandidates) {
        constexpr int Waves = E / kNumExpertsPerWave, Values = Waves * kNumExpertsPerLaneVector;
        float best_bias = -INFINITY;
        int offered = -1;
        #pragma unroll
        for (int v=0;v<Values;++v) {
            const int expert=(v/4)*128+lane*4+v%4;
            const float bias=expert<a.routing.num_routed_experts?bias_cache[v]:-INFINITY;
            seed_bias_finite &= expert>=a.routing.num_routed_experts or isfinite(bias);
            if (bias>best_bias) best_bias=bias,offered=expert;
        }
        if constexpr (WarpLocal) {
            seed_expert = offered;
            seed_bias = best_bias;
        } else {
            uint32_t bias_key = mega_gate_detail::ordered_score_key(best_bias);
            #pragma unroll
            for (int output=0;output<Topk;++output) {
                const uint32_t best = mega_gate_detail::warp_max_key(bias_key);
                const int winner = int(__reduce_min_sync(0xffffffff, bias_key==best and offered>=0?uint32_t(offered):0xffffffffu));
                if (lane==output) {
                    seed_expert=winner;
                    seed_bias=__uint_as_float(best & 0x80000000u ? best ^ 0x80000000u : ~best);
                }
                if (offered==winner) offered=-1,bias_key=0x007fffffu;
            }
        }
    }
    bool worth_pruning = true;
    if constexpr (PruneCandidates) {
        const float bias_floor = WarpLocal ? tix::reduce_max_sync(seed_bias) :
            -tix::reduce_max_sync(lane < Topk ? -seed_bias : -INFINITY);
        int eligible = 0;
        #pragma unroll
        for (int v=0;v<E/32;++v) {
            const int expert=(v/4)*128+lane*4+v%4;
            eligible += expert<a.routing.num_routed_experts and bias_cache[v]>=bias_floor;
        }
        // ponytail: diffuse bias uses the full selector; a larger compact
        // list is only worthwhile if this fallback becomes a bottleneck.
        // Non-finite bias is legal upstream; use the full selector for those rows.
        worth_pruning = math::warp_reduce_sum<32>(seed_bias_finite ? eligible : E) <= 64;
    }
    // A cooperative expert group distributes rows across all producer CTAs.
    for (int token = token_base + warp * RowGroups + row_group;
         token < token_base + M and token < a.num_tokens; token += Warps * RowGroups) {
        if (a.mask and !a.mask[token]) {
            store_token_outputs<Topk, HasUnmapped>(a.routing, token, lane, -1, 0.0f, -1);
            continue;
        }
        if (a.force_random and a.force_random[token]) {
            store_random_topk_token<Topk, HasUnmapped, HasPhysicalMap>(a.routing, token, lane);
            continue;
        }
        if (a.fix_routing_mask and a.fix_routing_mask[token]) {
            int selected = -1;
            float value = 0.0f;
            if (lane < Topk) {
                const int64_t fixed = a.routing.unmapped_topk_idx[int64_t(token) * a.routing.unmapped_topk_idx_stride + lane];
                device_check(fixed >= 0 and fixed < a.routing.num_routed_experts);
                selected = int(fixed);
                value = mega_gate_detail::reduced_score<E,S,CompactScores,ScoreStride,ScoreBlockTokens>(a, token, selected);
                if constexpr (RoundLogits)
                    value = __bfloat162float(__float2bfloat16_rn(value));
                if constexpr (Score == kSoftmaxScore && (S > 1 || RoundLogits))
                    gate_is_valid &= isfinite(value);
                if constexpr (Score != kSoftmaxScore) {
                    if (!PreActivated or !score_for_ranking) value = gate_score<Score>(value);
                }
            }
            if constexpr (Score == kSoftmaxScore) value = topk_softmax_exp<Topk>(value, lane);
            gate_is_valid &= store_topk_token<Topk, HasUnmapped, HasPhysicalMap, Score>(a.routing, a.routing.logical_count, token, lane, selected, value);
            continue;
        }
        const float* bias = a.image_token_mask and a.image_token_mask[token] ? a.image_bias : a.bias;
        // Upstream activates all rows when either bias path exists, including
        // non-image rows of an image-only invocation.
        constexpr int Waves = E / kNumExpertsPerWave, Values = Waves * kNumExpertsPerLaneVector;
        float seed_logit = 0.0f;
        if constexpr (PruneCandidates and !WarpLocal) {
            if (worth_pruning) {
                if (lane < Topk)
                    seed_logit = mega_gate_detail::reduced_score<E,S,CompactScores,ScoreStride,ScoreBlockTokens>(a, token, seed_expert);
            }
        }
        float values[Values], ranking[Values];
        #pragma unroll
        for (int v = 0; v < Values; ++v) {
            const int expert = (v / 4) * 128 + lane * 4 + v % 4;
            values[v] = CompactScores and expert >= a.routing.num_routed_experts ? 0.0f :
                mega_gate_detail::reduced_score<E,S,CompactScores,ScoreStride,ScoreBlockTokens>(a, token, expert);
            if constexpr (RoundLogits)
                values[v] = __bfloat162float(__float2bfloat16_rn(values[v]));
            if constexpr (Score == kSigmoidScore && S > 1)
                gate_is_valid &= expert >= a.routing.num_routed_experts || !isnan(values[v]);
            if constexpr (Score == kSoftmaxScore && (S > 1 || RoundLogits))
                gate_is_valid &= expert >= a.routing.num_routed_experts || isfinite(values[v]);
        }
        if constexpr (PruneCandidates) {
            if (worth_pruning) {
                float threshold;
                if constexpr (WarpLocal) {
                    // Each lane offers a distinct expert. Their k-th highest actual rank
                    // lower-bounds the k-th rank across the whole row, including ties.
                    float rank = -INFINITY;
                    if (seed_expert >= 0) {
                        seed_logit = mega_gate_detail::reduced_score<E,S,CompactScores,ScoreStride,ScoreBlockTokens>(a, token, seed_expert);
                        if constexpr (RoundLogits) seed_logit = __bfloat162float(__float2bfloat16_rn(seed_logit));
                        rank = sqrt_softplus(seed_logit) + seed_bias;
                    }
                    #pragma unroll
                    for (int i = 1; i < Topk; ++i) {
                        const float best = tix::reduce_max_sync(rank);
                        const auto ties = __ballot_sync(0xffffffff, rank == best);
                        if (lane == __ffs(ties) - 1) rank = -INFINITY;
                    }
                    threshold = tix::reduce_max_sync(rank);
                } else {
                    const float seed_rank = lane < Topk ? sqrt_softplus(seed_logit) + seed_bias : INFINITY;
                    threshold = -tix::reduce_max_sync(-seed_rank);
                }
                uint32_t candidates[Values];
                int count = 0;
                #pragma unroll
                for (int v = 0; v < Values; ++v) {
                    const int expert = (v / 4) * 128 + lane * 4 + v % 4;
                    // softplus(x) <= max(x,0)+3/4, and softplus''(x) <= 1/4.
                    // sqrt(u) <= u/2+1/2 and sqrt(u) <= u/4+1 (u >= 0).
                    // Their linear/quadratic bounds only prune; output scores
                    // still use the original expf/log1pf/sqrtf implementation.
                    const float positive = fmaxf(values[v], 0.0f);
                    const float quadratic = (0.0625f * values[v] + 0.25f) * values[v] + 0.875f;
                    const float upper = fminf(quadratic, fminf(0.5f * positive + 0.875f, 0.25f * positive + 1.1875f)) + bias_cache[v];
                    candidates[v] = __ballot_sync(0xffffffff, expert < a.routing.num_routed_experts and upper >= threshold);
                    count += __popc(candidates[v]);
                }
                if (count >= Topk and count <= 64) {
                    // All raw row values are now in registers. Reuse the row for
                    // the compact list; no extra shared/global workspace is needed.
                    float* compact = mega_gate_detail::score_ptr<E, false, ScoreStride, ScoreBlockTokens>(a, token, 0);
                    uint2* records = reinterpret_cast<uint2*>(compact);
                    __syncwarp();
                    int prefix = 0;
                    #pragma unroll
                    for (int v = 0; v < Values; ++v) {
                        const bool active = candidates[v] & (1u << lane);
                        const int position = prefix + __popc(candidates[v] & ((1u << lane) - 1));
                        // Inactive lanes use disjoint, unused row slots, keeping
                        // these vector stores branch-free without write races.
                        records[active ? position : E/2-32+lane] = make_uint2(__float_as_uint(values[v]), (v / 4) * 128 + lane * 4 + v % 4);
                        prefix += __popc(candidates[v]);
                    }
                    __syncwarp();
                    int experts[2];
                    float scores[2], ranks[2];
                    #pragma unroll
                    for (int v=0;v<2;++v) {
                        const uint2 item = lane+v*32 < count ? records[lane+v*32] : make_uint2(0, 0xffffffffu);
                        experts[v] = int(item.y);
                        scores[v] = __uint_as_float(item.x);
                    }
                    if constexpr (single_candidate_path) {
                        // One candidate per lane: select indices first and
                        // shuffle each output score only once after selection.
                        if (count <= 32) {
                            // Issue the independent bias load before the activation chain.
                            // Padded lanes read slot zero; their rank stays -INFINITY.
                            const float candidate_bias = a.bias[experts[0] >= 0 ? experts[0] : 0];
                            const float score = sqrt_softplus(scores[0]);
                            const float rank = experts[0] >= 0 ? score + candidate_bias : -INFINITY;
                            uint32_t key = mega_gate_detail::ordered_score_key(rank);
                            const uint32_t location = experts[0] >= 0 ? (uint32_t(experts[0]) << 5) | uint32_t(lane) : 0xffffffffu;
                            int selected = -1, selected_lane = 0;
                            #pragma unroll 1
                            for (int output=0; output<Topk; ++output) {
                                const uint32_t best = mega_gate_detail::warp_max_key(key);
                                const uint32_t winner = __reduce_min_sync(0xffffffff, key == best ? location : 0xffffffffu);
                                const int source = winner & 31;
                                if (lane == output) selected = int(winner >> 5), selected_lane = source;
                                if (lane == source) key = 0x007fffffu;
                            }
                            const float chosen_score = __shfl_sync(0xffffffff, score, selected_lane);
                            const float selected_score = lane < Topk ? chosen_score : 0.0f;
                            gate_is_valid &= store_topk_token<Topk, HasUnmapped, HasPhysicalMap, Score>(a.routing, a.routing.logical_count, token, lane, selected, selected_score);
                            continue;
                        }
                    }
                    if (count <= 32) scores[0] = sqrt_softplus(scores[0]);
                    else sqrt_softplus(scores);
                    #pragma unroll
                    for (int v=0;v<2;++v) {
                        ranks[v] = experts[v] >= 0 ? scores[v]+a.bias[experts[v]] : -INFINITY;
                    }
                    if (ranks[1] > ranks[0] or (ranks[1]==ranks[0] and experts[1]<experts[0])) {
                        float tmp=ranks[0];ranks[0]=ranks[1];ranks[1]=tmp;
                        tmp=scores[0];scores[0]=scores[1];scores[1]=tmp;
                        int idx=experts[0];experts[0]=experts[1];experts[1]=idx;
                    }
                    uint32_t rank_keys[2]={mega_gate_detail::ordered_score_key(ranks[0]),mega_gate_detail::ordered_score_key(ranks[1])};
                    int selected=-1;
                    float selected_score=0.0f;
                    #pragma unroll 1
                    for (int output=0;output<Topk;++output) {
                        const uint32_t best=mega_gate_detail::warp_max_key(rank_keys[0]);
                        const uint32_t local=rank_keys[0]==best and experts[0]>=0?(uint32_t(experts[0])<<5)|uint32_t(lane):0xffffffffu;
                        const uint32_t winner=__reduce_min_sync(0xffffffff, local);
                        const int source=winner&31;
                        const float winner_score=__shfl_sync(0xffffffff,scores[0],source);
                        if (lane==output) selected=int(winner>>5),selected_score=winner_score;
                        if (lane==source) {
                            rank_keys[0]=rank_keys[1];experts[0]=experts[1];scores[0]=scores[1];
                            rank_keys[1]=0x007fffffu;experts[1]=-1;scores[1]=0.0f;
                        }
                    }
                    gate_is_valid &= store_topk_token<Topk, HasUnmapped, HasPhysicalMap, Score>(a.routing, a.routing.logical_count, token, lane, selected, selected_score);
                    continue;
                }
            }
        }
        if (score_for_ranking and !PreActivated) gate_score<Score>(values, lane, a.routing.num_routed_experts);
        #pragma unroll
        for (int v = 0; v < Values; ++v) {
            const int expert = (v / 4) * 128 + lane * 4 + v % 4;
            ranking[v] = expert < a.routing.num_routed_experts ? values[v] + (CacheBias ? bias_cache[v] : (bias ? bias[expert] : 0.0f)) : -INFINITY;
        }
        int selected = -1;
        float value = 0.0f;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 100
        // Wider split-score rows can keep the cheaper index-only warp fallback on 890P.
        constexpr bool return_logit = (S == 1 && RowGroups > 1) ||
            (WarpLocal && (__HGGC_ARCH__ == 100 || Waves <= 4));
        if constexpr (return_logit && Score == kSoftmaxScore && Features >= 0 &&
                      !(Features & (kExpertBias | kImageTokenMask))) {
            static_assert(E <= 65535);
            value = mega_gate_detail::select_merge_topk<Waves, Topk, true, RoundLogits>(ranking, selected);
        } else
#endif
        {
            if constexpr ((PreActivated and ScoreStride > 1 and M >= 32) or WarpLocal)
                mega_gate_detail::select_merge_topk<Waves, Topk>(ranking, selected);
            else
                select_warp_topk<Waves, Topk>(ranking, selected);
            if constexpr (PreActivated and ScoreStride > 1 and M >= 32) {
                if (lane < Topk)
                    value = mega_gate_detail::reduced_score<E, 1, CompactScores, ScoreStride, ScoreBlockTokens>(a, token, selected);
            } else {
                value = select_warp_expert_value<Waves>(values, selected);
            }
        }
        if (!score_for_ranking) {
            if constexpr (Score == kSoftmaxScore) value = topk_softmax_exp<Topk>(value, lane);
            else if (lane < Topk) value = sqrt_softplus(value);
        }
        gate_is_valid &= store_topk_token<Topk, HasUnmapped, HasPhysicalMap, Score>(a.routing, a.routing.logical_count, token, lane, selected, value);
    }
}

template<int H, int E, int S, int Topk, bool HasPhysicalMap, bool HasUnmapped,
         int N=128, int K=64, int Stages=2, int WarpK=1, int M=16,
         int Features=-1, int WarpNOverride=0, int WarpMOverride=0, bool Cooperative=false, bool Persistent=false>
__device__ void ppu_bf16_mega_gate_impl(mega_gate_layout::KernelArgs a) {
    using namespace mega_gate_layout;
    using namespace epilogue::mega_gate;
    // Specialize optional routing controls so unused RNG/control paths cannot
    // inflate the GEMM kernel's register footprint.
    if constexpr (!(Features & kTokenMask)) a.mask = nullptr;
    if constexpr (!(Features & kForceRandom)) a.force_random = nullptr;
    if constexpr (!(Features & kFixRouting)) a.fix_routing_mask = nullptr;
    if constexpr (!(Features & kExpertBias)) a.bias = nullptr;
    if constexpr (!(Features & kImageTokenMask)) a.image_token_mask = nullptr, a.image_bias = nullptr;
    if constexpr (!(Features & kSharedExperts)) a.routing.num_shared_experts = 0;
    constexpr int WarpM = WarpMOverride ? WarpMOverride : M >= 128 ? 64 : M >= 32 ? 32 : 16;
    constexpr int WarpN = WarpNOverride ? WarpNOverride : N >= 256 ? 64 : M >= 32 ? 32 : 16;
    constexpr int WarpsM = M / WarpM, WarpsN = N / WarpN, WarpsMN = WarpsM * WarpsN;
    constexpr int Threads = WarpsMN * WarpK * 32;
    constexpr int Warps = Threads / 32, Groups = E / N, Producers = Groups * S;
    constexpr bool PersistentGroups = Cooperative and Persistent;
    static_assert(Producers == 1 or Cooperative, "Multiple producers require a resident cooperative grid");
    static_assert(H % (S * K) == 0 and E % N == 0 and E <= kMaxRoutedExperts);
    constexpr ScoreFunc Score = decode_score_func<Features>();
    constexpr bool PruneAfterReduction = S > 1 and Groups == 1 and E >= 256 and M >= 32 and M > Warps and
        Features >= 0 and (Features & kExpertBias) and !(Features & kImageTokenMask);
    // Wide-K routers benefit from contiguous rows within each K plane; shorter
    // reductions retain the cheaper legacy indexing at the measured crossover.
    constexpr bool GroupedScores = PruneAfterReduction and H >= 16 * E;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    // Short, K-split grids traverse M before N and K, as in BF16 GEMM.
    // Adjacent CTAs reuse the same weight tile across token tiles; producer
    // identity and per-token ScoreBarrier ownership remain unchanged.
    constexpr bool MFirst = S > 1 and M >= 32;
    const int token_tiles = PersistentGroups ? (int(a.num_tokens) + M - 1) / M : gridDim.x / Producers;
    const int resident_groups = gridDim.x / Producers;
    const int first_token_tile = MFirst ? blockIdx.x % resident_groups : blockIdx.x / Producers;
    const int producer = MFirst ? blockIdx.x / resident_groups : blockIdx.x % Producers;
    const int split = producer / Groups;
    const int expert_base = producer % Groups * N;
    a.scratch_token_base = 0;
    const auto* x = static_cast<const __ppu_bfloat16*>(a.x);
    const auto* weight = static_cast<const __ppu_bfloat16*>(a.weight);
    extern __shared__ __align__(128) char smem[];
    if constexpr (PersistentGroups) {
        if (producer == 0 and tid == 0) a.score_barriers[first_token_tile] = 0;
        // Initialization is part of this kernel, including Graph replays.
        cooperative_groups::this_grid().sync();
    }
    const int tile_stride = PersistentGroups ? gridDim.x / Producers : token_tiles;
    const int rounds = PersistentGroups ? (token_tiles - first_token_tile + tile_stride - 1) / tile_stride : 1;
    bool gate_is_valid = true;
    const bool check_activated = Score == kSqrtSoftplusScore and S == 1 and
        (Features < 0 ? (a.bias or a.image_token_mask) : bool(Features & (kExpertBias | kImageTokenMask)));
    for (int round = 0; round < rounds; ++round) {
    const int token_tile = first_token_tile + round * tile_stride;
    const int token_base = token_tile * M;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 100
    {
        // Reuse the library's AIU + swizzled TSM + register-buffered MMA pipeline.
        using Element = cutlass::bfloat16_t;
        using Mainloop = mainloop::Mainloop<Element,
            copy::AiuG2SAtom<Element, M, K>, copy::AiuG2SAtom<Element, N, K>,
            copy::TsmS2RAtom<Element, M, K, false>, copy::TsmS2RAtom<Element, N, K, true>,
            mma::Bf16MmaAtom, M, N, K, WarpM, WarpN, K / WarpK, Stages, true, false>;
        typename Mainloop::Params params{
            reinterpret_cast<const Element*>(x) + split * (H / S),
            reinterpret_cast<const Element*>(weight) + split * (H / S),
            int(a.num_tokens), int(a.routing.num_routed_experts), H / S, H, H};
        float acc[WarpM / 16][WarpN / 16][8] = {};
        const int warp_mn = warp % WarpsMN, warp_k = warp / WarpsMN;
        const int warp_m = warp_mn / WarpsN, warp_n = warp_mn % WarpsN;
        Mainloop::run(params, smem, warp, warp_m, warp_n, warp_k, token_base, expert_base, acc);
        if constexpr (Cooperative and WarpK > 1 and
                      ((WarpM / 16) * (WarpN / 16) * 8) % (2 * WarpK) == 0 and
                      WarpK * M * N <= Stages * (M + N) * K / 2) {
            // Distribute the final warp-K reduction and partial stores over all
            // warp groups, preserving the original ascending-K addition order.
            constexpr int Values = (WarpM / 16) * (WarpN / 16) * 8;
            constexpr int Plane = WarpsMN * 32 * Values;
            static_assert(WarpK * Plane <= Stages * (M + N) * K / 2);
            static_assert(Values % (2 * WarpK) == 0);
            float* partial = reinterpret_cast<float*>(smem);
            #pragma unroll
            for (int mi = 0; mi < WarpM / 16; ++mi)
                #pragma unroll
                for (int ni = 0; ni < WarpN / 16; ++ni)
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int e = (mi * (WarpN / 16) + ni) * 8 + r;
                        partial[warp_k * Plane + warp_mn * 32 * Values + e * 32 + lane] = acc[mi][ni][r];
                    }
            __syncthreads();
            #pragma unroll
            for (int v = 0; v < Values / (2 * WarpK); ++v) {
                const int e = (v * WarpK + warp_k) * 2;
                const int base = warp_mn * 32 * Values + e * 32 + lane;
                float lo = partial[base], hi = partial[base + 32];
                #pragma unroll
                for (int k = 1; k < WarpK; ++k) {
                    lo += partial[k * Plane + base];
                    hi += partial[k * Plane + base + 32];
                }
                const int mi = e / (8 * (WarpN / 16)), ni = (e / 8) % (WarpN / 16), r = e % 8;
                int token, expert;
                mega_gate_detail::score_coords(token_base + warp_m * WarpM + mi * 16,
                                               expert_base + warp_n * WarpN + ni * 16, lane, r, token, expert);
                const int64_t score_row = GroupedScores ?
                    (int64_t(token / M) * S + split) * M + token % M : int64_t(token) * S + split;
                store_checked_scores<Score, S>(a, token, expert, a.scratch + score_row * E + expert, lo, hi, check_activated, gate_is_valid);
            }
        } else {
        epilogue::WarpKReduce<WarpK, WarpsMN, WarpM / 16, WarpN / 16, 8, Stages * (M + N) * K / 2>::run(
            acc, reinterpret_cast<float*>(smem), warp_mn, warp_k, lane);
        if constexpr (Producers == 1) {
            a.scratch = reinterpret_cast<float*>(smem);
            a.scratch_token_base = token_base;
        }
        if (warp_k == 0) {
            #pragma unroll
            for (int mi = 0; mi < WarpM / 16; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < WarpN / 16; ++ni) {
                    #pragma unroll
                    for (int r = 0; r < 8; r += 2) {
                        int token, expert;
                        mega_gate_detail::score_coords(token_base + warp_m * WarpM + mi * 16,
                                                       expert_base + warp_n * WarpN + ni * 16, lane, r, token, expert);
                        const int row = token - a.scratch_token_base;
                        const int64_t score_row = GroupedScores ?
                            (int64_t(row / M) * S + split) * M + row % M : int64_t(row) * S + split;
                        store_checked_scores<Score, S>(a, token, expert, a.scratch + score_row * E + expert, acc[mi][ni][r],
                                             acc[mi][ni][r + 1], check_activated, gate_is_valid);
                    }
                }
            }
        }
        }
    }
#endif
    if constexpr (PersistentGroups) __threadfence();
    __syncthreads();
    if constexpr (PersistentGroups) {
        if (tid == 0)
            mega_gate_detail::ScoreBarrier::arrive_and_wait(a.score_barriers + first_token_tile, (round + 1) * Producers);
        __syncthreads();
    }
    if constexpr (Cooperative) {
        if constexpr (!PersistentGroups) cooperative_groups::this_grid().sync();
        if constexpr (S == 1) {
            ppu_mega_gate_topk_impl<E, S, Topk, HasPhysicalMap, HasUnmapped, Threads, M,
                                    false, S, false, Features, 1, false, Producers>(a, token_base, gate_is_valid, producer);
        } else {
        constexpr int RowsPerProducer = (M + Producers - 1) / Producers;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 100
        constexpr bool Rounded = Features & kRoundLogitsToBf16;
        using Key = typename mega_gate_detail::SoftmaxCandidate<Rounded>::Key;
        constexpr int max_items = parallel_topk_items_per_lane(Features);
        constexpr bool ListsFit = Stages * (M + N) * K * 2 >= Warps * Topk * sizeof(Key);
#if __HGGC_ARCH__ == 100
        if constexpr (max_items > 0 && !PersistentGroups && M <= Producers * 4 && E <= Threads * 2 &&
                      Warps > 1 && Warps <= 32 && Stages * (M + N) * K * 2 >= Warps * Topk * sizeof(uint2) &&
                      Stages * (M + N) * K * 2 >= E * sizeof(float)) {
            auto route = [&](int token) {
                mega_gate_detail::route_softmax_row<E, S, Topk, Threads, Rounded, false,
                    GroupedScores ? M : 1, HasPhysicalMap, HasUnmapped>(
                        a, token, reinterpret_cast<Key*>(smem), gate_is_valid);
            };
            if constexpr (M <= Producers) {
                const int token = token_base + producer;
                if (producer < M && token < a.num_tokens) route(token);
            } else {
                // After grid sync all scores are visible. Share a short tail across
                // CTAs only when that removes an entire Top-k pass from the busiest CTA.
                constexpr int passes = (M + Producers - 1) / Producers;
                const int tokens = int(a.num_tokens);
                const bool share_tail = tokens > M && int64_t(passes-1) * gridDim.x >= tokens;
                const int first = share_tail ? int(blockIdx.x) : token_base + producer;
                const int stride = share_tail ? int(gridDim.x) : Producers;
                const int end = share_tail || tokens < token_base + M ? tokens : token_base + M;
                for (int token = first; token < end; token += stride) {
                    route(token);
                    if (token + stride < end) __syncthreads();
                }
            }
            break;
        }
#elif __HGGC_ARCH__ == 150
        constexpr int RowThreads = (Warps / RowsPerProducer) * 32;
        if constexpr (!HasPhysicalMap && !HasUnmapped && !PersistentGroups &&
                      E <= max_items * RowThreads && RowThreads / 32 <= 32 && ListsFit) {
            const int first = producer * RowsPerProducer;
            if (first < M && token_base + first < a.num_tokens) {
                const int group = tid / RowThreads;
                const int row = first + group;
                const int token = group < RowsPerProducer && row < M ? token_base + row : a.num_tokens;
                auto* lists = reinterpret_cast<Key*>(smem) + group * (RowThreads / 32) * Topk;
                if constexpr (Rounded && RowsPerProducer == 1) {
                    mega_gate_detail::route_rounded_softmax_row<E, S, Topk, RowThreads, false>(
                        a, token, lists, gate_is_valid);
                } else {
                    mega_gate_detail::route_softmax_row<E, S, Topk, RowThreads, Rounded, (RowsPerProducer > 1),
                        GroupedScores ? M : 1, HasPhysicalMap, HasUnmapped>(a, token, lists, gate_is_valid);
                }
            }
            break;
        }
#endif
#endif
        for (int row = producer * RowsPerProducer + warp;
             row < (producer + 1) * RowsPerProducer and row < M; row += Warps) {
            const int token = token_base + row;
            if (token < a.num_tokens)
                ppu_mega_gate_topk_impl<E, S, Topk, HasPhysicalMap, HasUnmapped, 32, 1,
                                        false, S, false, Features, GroupedScores ? M : 1, true>(a, token, gate_is_valid);
        }
        }
        if constexpr (PersistentGroups) {
            __syncthreads();
            continue;
        }
        break;
    }
    if constexpr (Producers == 1) {
        ppu_mega_gate_topk_impl<E, S, Topk, HasPhysicalMap, HasUnmapped, Threads, M, false, S, false, Features>(a, token_base, gate_is_valid);
        break;
    }
    }
    // No producer can trap for a bad GEMM score before completing its rounds.
    device_check(gate_is_valid);
}
} // namespace deep_gemm
