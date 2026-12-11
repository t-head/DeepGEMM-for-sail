#pragma once
#include <hggc_runtime.h>
#include <hggc_bf16.h>
#include <deep_gemm/common/api_builtin.cuh>
#if !DG_PPU_USE_LEGACY_SDK_API
#include <sail/cooperative_groups.h>
#else
#include <cooperative_groups.h>
namespace sail { namespace cooperative_groups = ::cooperative_groups; }
#endif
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
    return __reduce_max_sync(0xffffffffu, key);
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

template<int E, int S, int ScoreBlockTokens>
__device__ __forceinline__ float* score_ptr(const mega_gate_layout::KernelArgs& a, int token, int expert) {
    const int row = token - a.scratch_token_base;
    const int64_t offset =
        (int64_t(row / ScoreBlockTokens) * S * ScoreBlockTokens + row % ScoreBlockTokens) * E;
    return a.scratch + offset + expert;
}

template<int E, int S, int ScoreBlockTokens=1>
__device__ __forceinline__ float reduced_score(const mega_gate_layout::KernelArgs& a, int token, int expert) {
    const float* p = score_ptr<E, S, ScoreBlockTokens>(a, token, expert);
    float value = p[0];
    #pragma unroll
    for (int s = 1; s < S; ++s) value += p[s * ScoreBlockTokens * E];
    return value;
}


template<bool Rounded>
struct TopkCandidate {
    using Key = std::conditional_t<Rounded, uint32_t, uint2>;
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

// Keep each sorted four-entry list's head in a fixed register slot. Ordered
// keys avoid the per-round float/key round trip and packed-cursor gathers.
template<int Waves, int Topk, bool ReturnLogit = false, bool Rounded = false, bool Packed = false>
__device__ __forceinline__ float select_merge_topk(float (&scores)[Waves * 4], int& selected) {
    const int lane = threadIdx.x % 32;
    static_assert(!Packed || (ReturnLogit && Rounded));
    uint32_t keys[Waves * 4], permutations[Waves];
    float selected_logit = 0.0f;
    #pragma unroll
    for (int w = 0; w < Waves; ++w) {
        permutations[w] = epilogue::mega_gate::sort4_best_first(
            scores[w*4], scores[w*4+1], scores[w*4+2], scores[w*4+3]);
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            keys[w*4+v] = scores[w*4+v] == scores[w*4+v] ? ordered_score_key(scores[w*4+v]) : 0x007fffffu;
            // BF16 leaves the low 16 bits free for the tie-breaking expert index.
            if constexpr (Packed) {
                const auto expert = w*128 + lane*4 + ((permutations[w] >> (2*v)) & 3);
                keys[w*4+v] = TopkCandidate<true>::encode(keys[w*4+v], expert);
            }
        }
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
            if (!Packed && best_wave == w) offered = w*128 + lane*4 + int(permutations[w] & 3);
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


// Each row group writes warp-local Top-k lists, then its first warp merges them.
// Every thread in the CTA must call this helper, including inactive row groups.
template<int E, int S, int Topk, int Threads, bool Rounded, bool CheckRow, int ScoreBlockTokens,
         bool HasPhysicalMap, bool HasUnmapped, mega_gate_layout::ScoreFunc Score, bool HasBias, bool SpareWarps, bool Masked>
__device__ __forceinline__ void route_parallel_row(
        const mega_gate_layout::KernelArgs& a, int token, typename TopkCandidate<Rounded>::Key* lists,
        bool& gate_is_valid, bool enabled, const float* bias) {
    using Candidate = TopkCandidate<Rounded>;
    using Key = typename Candidate::Key;
    constexpr int Warps = Threads / 32, Lists = (E < Threads ? E : Threads) / 32;
    constexpr int Items = (E + Threads - 1) / Threads;
    static_assert(Items <= 8 && Warps <= 32 && Topk <= 32);
    const int tid = threadIdx.x % Threads, lane = tid % 32, warp = tid / 32;
    const bool active = !CheckRow || token < a.num_tokens;
    float logits[Items];
    auto load = [&](int expert) -> Key {
        const bool valid = active && expert < a.routing.num_routed_experts;
        if (!HasBias && !valid) return Candidate::empty();
        float logit = HasBias ? logits[expert / Threads]
                                : reduced_score<E, S, ScoreBlockTokens>(a, token, expert);
        if constexpr (Rounded) logit = DG_BF162FLOAT(DG_FLOAT2BF16_RN(logit));
        if constexpr (HasBias) {
            auto* scores = reinterpret_cast<float*>(lists + Warps * Topk);
            if constexpr (Score == mega_gate_layout::kSigmoidScore)
                gate_is_valid &= !valid || !isnan(logit);
            const float score = epilogue::mega_gate::gate_score<Score>(logit);
            if (valid) scores[expert] = score;
            logit = score + bias[expert / Threads];
            if (!valid || !(logit > -INFINITY)) return Candidate::empty();
        } else gate_is_valid &= isfinite(logit);
        return Candidate::encode(ordered_score_key(logit), expert);
    };
    Key picked = Candidate::empty();
    if (enabled && (!SpareWarps || active) && (Lists == Warps || warp < Lists)) {
        // Issue independent split loads before the first activation.
        if constexpr (HasBias) {
            #pragma unroll
            for (int j = 0; j < Items; ++j) {
                const int e = tid + j * Threads;
                logits[j] = reduced_score<E, S, ScoreBlockTokens>(
                    a, token, e < a.routing.num_routed_experts ? e : 0);
            }
        }
        const Key first = load(tid), second = Items > 1 ? load(tid + Threads) : Candidate::empty();
        Key extra[Items > 2 ? Items - 2 : 1];
        #pragma unroll
        for (int j = 2; j < Items; ++j) extra[j - 2] = load(tid + j * Threads);
        // Later items have larger expert IDs, so a tie keeps the earlier item.
        Key head = first, next = second;
        if constexpr (Rounded) {
            head = max(first, second);
            next = min(first, second);
        } else if (HasBias ? second.x > first.x : Candidate::better(second, first)) {
            head = second;
            next = first;
        }
        #pragma unroll
        for (int i = 0; i < Topk; ++i) {
            Key best = head;
            #pragma unroll
            for (int j = 2; j < Items; ++j) {
                if constexpr (Rounded)
                    best = max(best, extra[j - 2]);
                else if (HasBias ? extra[j - 2].x > best.x : Candidate::better(extra[j - 2], best))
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

    if (!enabled) {
        epilogue::mega_gate::store_token_outputs<Topk, HasUnmapped>(a.routing, token, lane, -1, 0.0f, -1);
        return;
    }
    if constexpr (HasBias) {
        using namespace epilogue::mega_gate;
        // Merge up to two candidates per lane. Normalize with the unbiased scores.
        static_assert(Lists * Topk <= 64);
        Key head = lane < Lists * Topk ? lists[lane] : Candidate::empty();
        Key next = Candidate::empty();
        if constexpr (Lists * Topk > 32) {
            if (lane + 32 < Lists * Topk) next = lists[lane + 32];
            if (Candidate::better(next, head)) {
                const Key tmp = next;
                next = head;
                head = tmp;
            }
        }
        int selected = -1;
        #pragma unroll
        for (int i = 0; i < Topk; ++i) {
            const Key best = Candidate::winner(head);
            if (lane == i) selected = int(Candidate::expert(best));
            if (Candidate::same(head, best)) {
                head = next;
                next = Candidate::empty();
            }
        }
        auto* scores = reinterpret_cast<float*>(lists + Warps * Topk);
        const float value = static_cast<uint32_t>(selected) < a.routing.num_routed_experts ? scores[selected] : 0.0f;
        gate_is_valid &= store_topk_token<Topk, HasUnmapped, HasPhysicalMap, Score>(
            a.routing, token, lane, selected, value);
        return;
    }
    // Each lane merges a sorted subsequence. Bound the register queue for long lists.
    constexpr int Stripes = 32 / Lists, Depth = (Topk + Stripes - 1) / Stripes;
    // Reuse the packed winner. Avoid keeping a two-word FP32 key live across the barrier.
    if constexpr (!Rounded) picked = Candidate::empty();
    if constexpr (Masked && !Rounded && Depth <= 4) {
        Key queue[Depth];
        #pragma unroll
        for (int j = 0; j < Depth; ++j) {
            const int rank = lane / Lists + j * Stripes;
            queue[j] = lane < Lists * Stripes && rank < Topk ?
                lists[(lane % Lists) * Topk + rank] : Candidate::empty();
        }
        #pragma unroll
        for (int i = 0; i < Topk; ++i) {
            const Key winner = Candidate::winner(queue[0]);
            if (lane == i) picked = winner;
            if (Candidate::same(queue[0], winner)) {
                #pragma unroll
                for (int j = 1; j < Depth; ++j) queue[j-1] = queue[j];
                queue[Depth-1] = Candidate::empty();
            }
        }
    } else {
        int cursor = 0;
        Key head = lane < Lists ? lists[lane * Topk] : Candidate::empty();
        #pragma unroll
        for (int i = 0; i < Topk; ++i) {
            const Key winner = Candidate::winner(head);
            if (lane == i) picked = winner;
            if (lane < Lists && Candidate::same(head, winner) && i + 1 < Topk)
                head = lists[lane * Topk + ++cursor];
        }
    }
    const float logit = Candidate::logit(picked);
    const float max_logit = __shfl_sync(0xffffffffu, logit, 0);
    const float score = lane < Topk ? expf(logit - max_logit) : 0.0f;
    gate_is_valid &= epilogue::mega_gate::store_topk_token<Topk, HasUnmapped, HasPhysicalMap, mega_gate_layout::kSoftmaxScore>(
        a.routing, token, lane, Candidate::expert(picked), score);
}

} // namespace mega_gate_detail

template<int E, int S, int Topk, bool HasPhysicalMap, bool HasUnmapped, int Threads, int BlockTokens,
         bool HasBias, bool HasImageTokenMask, bool HasMask, mega_gate_layout::ScoreFunc Score, bool RoundLogits,
         int ScoreBlockTokens=1, bool WarpLocal=false, int RowGroups=1>
__device__ __forceinline__ void ppu_mega_gate_topk_impl(mega_gate_layout::KernelArgs a, int token_base, bool& gate_is_valid, int row_group=0, bool row_enabled=true) {
    using namespace mega_gate_layout;
    using namespace epilogue::mega_gate;
    constexpr int M = BlockTokens, Warps = Threads / 32;
    // Rank rounded sigmoid scores even without bias so saturation ties use expert ID.
    constexpr bool score_for_ranking = Score == kSigmoidScore || HasBias || HasImageTokenMask;
    const int lane = threadIdx.x % 32, warp = WarpLocal ? 0 : threadIdx.x / 32;
    // Reuse sorted heads when a warp handles several rows of a complete score tile.
    constexpr bool MergeRows = S == 1 && M > Warps * RowGroups &&
                               Score != kSqrtSoftplusScore;
    if constexpr (WarpLocal && HasMask) {
        static_assert(M == 1 && RowGroups == 1);
        if (!row_enabled || (a.mask && !a.mask[token_base])) {
            store_token_outputs<Topk, HasUnmapped>(a.routing, token_base, lane, -1, 0.0f, -1);
            return;
        }
        a.mask = nullptr;  // This warp has already consumed its single row mask.
    }
    // The candidate bound below is specific to sqrtsoftplus.
    constexpr bool PruneCandidates = Score == kSqrtSoftplusScore and
        E >= 256 and ((M >= 32 and M > Warps) or (WarpLocal and Topk * 2 <= E / 32)) and HasBias and !HasImageTokenMask;
    constexpr bool CacheBias = HasBias and !HasImageTokenMask and (M > Warps or WarpLocal);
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
        // Keep the nonnegative row offset 32-bit for indexed mask loads.
        if (a.mask and !a.mask[uint32_t(token)]) {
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
                value = mega_gate_detail::reduced_score<E, S, ScoreBlockTokens>(a, token, selected);
                if constexpr (RoundLogits)
                    value = DG_BF162FLOAT(DG_FLOAT2BF16_RN(value));
                if constexpr (Score == kSoftmaxScore && (S > 1 || RoundLogits))
                    gate_is_valid &= isfinite(value);
                if constexpr (Score != kSoftmaxScore) value = gate_score<Score>(value);
            }
            if constexpr (Score == kSoftmaxScore) value = topk_softmax_exp<Topk>(value, lane);
            gate_is_valid &= store_topk_token<Topk, HasUnmapped, HasPhysicalMap, Score>(a.routing, token, lane, selected, value);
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
                    seed_logit = mega_gate_detail::reduced_score<E, S, ScoreBlockTokens>(a, token, seed_expert);
            }
        }
        float values[Values], ranking[Values];
        #pragma unroll
        for (int v = 0; v < Values; ++v) {
            const int expert = (v / 4) * 128 + lane * 4 + v % 4;
            values[v] = mega_gate_detail::reduced_score<E, S, ScoreBlockTokens>(a, token, expert);
            if constexpr (RoundLogits)
                values[v] = DG_BF162FLOAT(DG_FLOAT2BF16_RN(values[v]));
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
                        seed_logit = mega_gate_detail::reduced_score<E, S, ScoreBlockTokens>(a, token, seed_expert);
                        if constexpr (RoundLogits) seed_logit = DG_BF162FLOAT(DG_FLOAT2BF16_RN(seed_logit));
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
                    float* compact = mega_gate_detail::score_ptr<E, S, ScoreBlockTokens>(a, token, 0);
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
                        gate_is_valid &= store_topk_token<Topk, HasUnmapped, HasPhysicalMap, Score>(a.routing, token, lane, selected, selected_score);
                        continue;
                    }
                    sqrt_softplus(scores);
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
                    gate_is_valid &= store_topk_token<Topk, HasUnmapped, HasPhysicalMap, Score>(a.routing, token, lane, selected, selected_score);
                    continue;
                }
            }
        }
        if constexpr (score_for_ranking) gate_score<Score>(values, lane, a.routing.num_routed_experts);
        #pragma unroll
        for (int v = 0; v < Values; ++v) {
            const int expert = (v / 4) * 128 + lane * 4 + v % 4;
            ranking[v] = expert < a.routing.num_routed_experts ? values[v] + (CacheBias ? bias_cache[v] : (bias ? bias[expert] : 0.0f)) : -INFINITY;
        }
        int selected = -1;
        float value = 0.0f;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 100
        // Rounded logits and expert IDs fit in one key even for wide rows.
        constexpr bool return_logit = MergeRows || (S == 1 && RowGroups > 1) ||
            (WarpLocal && (RoundLogits || Waves <= 4));
        if constexpr (return_logit && Score == kSoftmaxScore && !HasBias && !HasImageTokenMask) {
            static_assert(E <= 65535);
            value = mega_gate_detail::select_merge_topk<Waves, Topk, true, RoundLogits, (MergeRows || WarpLocal) && RoundLogits>(ranking, selected);
        } else
#endif
        {
            if constexpr (WarpLocal or MergeRows)
                mega_gate_detail::select_merge_topk<Waves, Topk>(ranking, selected);
            else
                select_warp_topk<Waves, Topk>(ranking, selected);
            if constexpr (MergeRows && Score == kSigmoidScore && RowGroups == 1 && !RoundLogits) {
                // The full logit row is still in shared memory. Avoid shuffling every expert value.
                if (lane < Topk && static_cast<uint32_t>(selected) < a.routing.num_routed_experts)
                    value = gate_score<Score>(mega_gate_detail::reduced_score<E, S>(a, token, selected));
            } else {
                value = select_warp_expert_value<Waves>(values, selected);
            }
        }
        if (!score_for_ranking) {
            if constexpr (Score == kSoftmaxScore) value = topk_softmax_exp<Topk>(value, lane);
            else if (lane < Topk) value = sqrt_softplus(value);
        }
        gate_is_valid &= store_topk_token<Topk, HasUnmapped, HasPhysicalMap, Score>(a.routing, token, lane, selected, value);
    }
}

template<int H, int E, int S, int Topk, int N, int K, int Stages, int WarpK, int M,
         int WarpN, int WarpM, bool Cooperative, bool Persistent,
         bool HasBias, bool HasImageTokenMask, bool HasMask, bool HasFixRoutingMask, bool HasForceRandom,
         bool HasSharedExperts, bool HasPhysicalMap, bool HasUnmapped, mega_gate_layout::ScoreFunc Score, bool RoundLogits>
__device__ void ppu_bf16_mega_gate_impl(mega_gate_layout::KernelArgs a) {
    using namespace mega_gate_layout;
    using namespace epilogue::mega_gate;
    // Specialize optional routing controls so unused RNG/control paths cannot
    // inflate the GEMM kernel's register footprint.
    if constexpr (!HasMask) a.mask = nullptr;
    if constexpr (!HasForceRandom) a.force_random = nullptr;
    if constexpr (!HasFixRoutingMask) a.fix_routing_mask = nullptr;
    if constexpr (!HasBias) a.bias = nullptr;
    if constexpr (!HasImageTokenMask) a.image_token_mask = nullptr, a.image_bias = nullptr;
    if constexpr (!HasSharedExperts) a.routing.num_shared_experts = 0;
    constexpr int WarpsM = M / WarpM, WarpsN = N / WarpN, WarpsMN = WarpsM * WarpsN;
    constexpr int Threads = WarpsMN * WarpK * 32;
    constexpr int Warps = Threads / 32, Groups = E / N, Producers = Groups * S;
    constexpr bool PersistentGroups = Cooperative and Persistent;
    static_assert(Producers == 1 or Cooperative, "Multiple producers require a resident cooperative grid");
    static_assert(H % (S * K) == 0 and E % N == 0 and E <= kMaxRoutedExperts);
    constexpr bool PruneAfterReduction = S > 1 and Groups == 1 and E >= 256 and M >= 32 and M > Warps and
        HasBias and !HasImageTokenMask;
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
        sail::cooperative_groups::this_grid().sync();
    }
    const int tile_stride = PersistentGroups ? gridDim.x / Producers : token_tiles;
    const int rounds = PersistentGroups ? (token_tiles - first_token_tile + tile_stride - 1) / tile_stride : 1;
    bool gate_is_valid = true;
    constexpr bool check_activated = Score == kSqrtSoftplusScore && S == 1 && (HasBias || HasImageTokenMask);
    for (int round = 0; round < rounds; ++round) {
    const int token_tile = first_token_tile + round * tile_stride;
    const int token_base = token_tile * M;
    constexpr int Rows = (M + Producers - 1) / Producers;
    bool enabled = true;
    uint32_t row_mask = 0;
    using Key = typename mega_gate_detail::TopkCandidate<RoundLogits>::Key;
    // Bias routing merges at most two candidates per lane and saves the unbiased scores.
    constexpr int Available = Warps / Rows;
    constexpr int Budget = HasBias && Available > 64 / Topk ? 64 / Topk : Available;
    constexpr int RowWarps = Budget > 0 ? Budget : 1;
    constexpr int RowLanes = RowWarps * 32, Items = (E + RowLanes - 1) / RowLanes;
    constexpr bool SpareWarps = RowWarps * Rows < Warps;
    // Each FP32 key holds two words, so E / 2 keys cover E unbiased scores.
    constexpr int RowKeys = RowWarps * Topk + (HasBias ? E / 2 : 0);
    constexpr int SmemKeys = HasBias ? Rows * RowKeys : Warps * Topk;
    constexpr bool Parallel = Cooperative && !PersistentGroups && S > 1 &&
        !HasImageTokenMask && !HasForceRandom && !HasFixRoutingMask &&
        SmemKeys * sizeof(Key) <= Stages * (M + N) * K * 2 &&
        (HasBias ? Score != kSoftmaxScore && Budget >= 2 && Items <= 8
                 : Score == kSoftmaxScore && !HasSharedExperts && Budget >= 1 && Budget <= 32 &&
                   Items <= 8 * sizeof(uint32_t) / sizeof(Key));
    constexpr bool ParallelBias = Parallel && HasBias;
    constexpr bool ParallelSoftmax = Parallel && !HasBias;
    // Keeping a mask live across GEMM can cost a resident CTA on large warp-local tiles.
    constexpr bool DeferMask = (Score == kSigmoidScore && Groups == 1 && Rows > Warps) ||
                               (RoundLogits && !ParallelSoftmax && Rows >= Warps);
    constexpr bool PrefetchMask = Cooperative && S > 1 && !PersistentGroups && !ParallelBias &&
                                  HasMask && Rows <= 32 * Warps && !DeferMask;
    constexpr bool LateMask = ParallelSoftmax && !RoundLogits && Rows == 1 && WarpK > 1 && HasMask;
    // Keep the bias row bounds check at prefetch and form its output token after GEMM.
    int route_token = 0;
    // Avoid keeping long bias lists live through GEMM in large or partially used masked CTAs.
    constexpr bool EarlyBias = Items <= 4 || (Warps < 32 && !(SpareWarps && HasMask));
    constexpr bool EarlyRouting = (ParallelBias && EarlyBias) || (PrefetchMask && !LateMask);
    float cached_bias[ParallelBias ? Items : 1];
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 100
    {
        // Reuse the library's AIU + swizzled TSM + register-buffered MMA pipeline.
        using Element = cutlass::bfloat16_t;
        using Mainloop = mainloop::Mainloop<Element,
            copy::AiuG2SAtom<Element, M, K>, copy::AiuG2SAtom<Element, N, K>,
            copy::TsmS2RAtom<Element, M, K, false>, copy::TsmS2RAtom<Element, N, K, true>,
            mma::Bf16MmaAtom, M, N, K, WarpM, WarpN, K / WarpK, Stages, true, EarlyRouting>;
        typename Mainloop::Params params{
            reinterpret_cast<const Element*>(x) + split * (H / S),
            reinterpret_cast<const Element*>(weight) + split * (H / S),
            int(a.num_tokens), int(a.routing.num_routed_experts), H / S, H, H};
        float acc[WarpM / 16][WarpN / 16][8] = {};
        const int warp_mn = warp % WarpsMN, warp_k = warp / WarpsMN;
        const int warp_m = warp_mn / WarpsN, warp_n = warp_mn % WarpsN;
        const auto load_bias = [&] {
            const int row = producer * Rows + tid / RowLanes;
            enabled = (!SpareWarps || tid / RowLanes < Rows) && row < M && token_base + row < a.num_tokens &&
                      (!a.mask || a.mask[token_base + row]);
            #pragma unroll
            for (int i = 0; i < Items; ++i) {
                const int e = tid % RowLanes + i * RowLanes;
                cached_bias[i] = e < a.routing.num_routed_experts ? a.bias[e] : -INFINITY;
            }
        };
        if constexpr (EarlyRouting)
            Mainloop::issue_prologue_stage0(smem, warp, params, token_base, expert_base);
        if constexpr (PrefetchMask && Rows > Warps) {
            // Lane i loads the mask for the i-th row assigned to this warp.
            const int offset = warp + lane * Warps, row = producer * Rows + offset;
            row_mask = __ballot_sync(0xffffffffu, offset < Rows && row < M &&
                                     token_base + row < a.num_tokens && a.mask[token_base + row]);
        } else if constexpr (ParallelSoftmax || PrefetchMask) {
            const int group = ParallelSoftmax ? tid / RowLanes : warp, row = producer * Rows + group;
            route_token = group < Rows && row < M ? token_base + row : int(a.num_tokens);
            if constexpr (!LateMask) enabled = !a.mask || (route_token < a.num_tokens && a.mask[route_token]);
        }
        if constexpr (ParallelBias && EarlyRouting) load_bias();
        Mainloop::run(params, smem, warp, warp_m, warp_n, warp_k, token_base, expert_base, acc);
        if constexpr (LateMask) enabled = route_token < a.num_tokens && a.mask[route_token];
        if constexpr (ParallelBias && !EarlyRouting) load_bias();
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
            // Each 890P lane writes two rows per MMA tile. Apply the mask once per
            // row after checking all its score pairs, keeping the final trap deferred.
            constexpr bool CheckRows = __HGGC_ARCH__ == 150 && S == 1 && M > Warps * Groups &&
                                       HasMask;
            auto scores = a;
            if constexpr (CheckRows) scores.mask = nullptr;
            #pragma unroll
            for (int mi = 0; mi < WarpM / 16; ++mi) {
                bool valid_rows[2] = {true, true};
                int tokens[2];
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
                        const int h = (r / 2) % 2;
                        if constexpr (CheckRows) tokens[h] = token;
                        store_checked_scores<Score, S>(CheckRows ? scores : a, token, expert, a.scratch + score_row * E + expert, acc[mi][ni][r],
                                             acc[mi][ni][r + 1], check_activated, CheckRows ? valid_rows[h] : gate_is_valid);
                    }
                }
                if constexpr (CheckRows) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int token = tokens[h];
                        gate_is_valid &= valid_rows[h] || token >= a.num_tokens || !a.mask[token];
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
        if constexpr (!PersistentGroups) sail::cooperative_groups::this_grid().sync();
        if constexpr (S == 1) {
            ppu_mega_gate_topk_impl<E, S, Topk, HasPhysicalMap, HasUnmapped, Threads, M,
                                    HasBias, HasImageTokenMask, HasMask, Score, RoundLogits, 1, false, Producers>(
                                        a, token_base, gate_is_valid, producer);
        } else {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 100
        if constexpr (Parallel) {
            const int group = tid / RowLanes;
            const bool spare = SpareWarps && group >= Rows;
            const int row = producer * Rows + group;
            const int token = HasBias ? (!spare && row < M ? token_base + row : int(a.num_tokens))
                                      : route_token;
            if constexpr (!HasBias) {
                const int first = producer * Rows;
                if (first >= M || token_base + first >= a.num_tokens) break;
                // Only a single-row CTA can skip the whole block barrier.
                if (Rows == 1 && !enabled) {
                    if (warp == 0) store_token_outputs<Topk, HasUnmapped>(a.routing, token, lane, -1, 0.0f, -1);
                    break;
                }
            }
            // Spare warps join the barrier without accessing another row's scores.
            auto* lists = reinterpret_cast<Key*>(smem) + (spare ? 0 : group) * RowKeys;
            mega_gate_detail::route_parallel_row<E, S, Topk, RowLanes, RoundLogits, (HasBias || Rows > 1),
                GroupedScores ? M : 1, HasPhysicalMap, HasUnmapped, Score, HasBias, SpareWarps, HasMask>(
                    a, token, lists, gate_is_valid, enabled, cached_bias);
            break;
        }
#endif
        // Score validation needs the original mask. Warp-local routing uses the prefetched bits.
        if constexpr (PrefetchMask) a.mask = nullptr;
        for (int row = producer * Rows + warp;
             row < (producer + 1) * Rows and row < M; row += Warps) {
            const int token = token_base + row;
            if constexpr (PrefetchMask && Rows > Warps) {
                enabled = row_mask & 1u;
                row_mask >>= 1;
            }
            if (token < a.num_tokens)
                ppu_mega_gate_topk_impl<E, S, Topk, HasPhysicalMap, HasUnmapped, 32, 1,
                                        HasBias, HasImageTokenMask, HasMask, Score, RoundLogits, GroupedScores ? M : 1, true>(
                                            a, token, gate_is_valid, 0, enabled);
        }
        }
        if constexpr (PersistentGroups) {
            __syncthreads();
            continue;
        }
        break;
    }
    if constexpr (Producers == 1) {
        ppu_mega_gate_topk_impl<E, S, Topk, HasPhysicalMap, HasUnmapped, Threads, M,
                                HasBias, HasImageTokenMask, HasMask, Score, RoundLogits>(a, token_base, gate_is_valid);
        break;
    }
    }
    // No producer can trap for a bad GEMM score before completing its rounds.
    device_check(gate_is_valid);
}
} // namespace deep_gemm
