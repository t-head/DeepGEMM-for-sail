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
#include <deep_gemm/epilogue/ppu0010_mega_gate.cuh>
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 100
#include <deep_gemm/cute_free/copy/aiu_g2s_atom.cuh>
#include <deep_gemm/cute_free/copy/tsm_s2r_atom.cuh>
#include <deep_gemm/cute_free/mma/mma_atom.cuh>
#include <deep_gemm/cute_free/mainloop/mainloop.cuh>
#include <deep_gemm/cute_free/epilogue/warp_k_reduce.cuh>
#endif

namespace deep_gemm {
namespace mega_gate_detail {

#if defined(__HGGC_ARCH__)
constexpr bool kTc01 = __HGGC_ARCH__ == 100;
#else
constexpr bool kTc01 = false;
#endif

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

// A tc01 lane produces experts x, x+4, x+8, x+12 in each 8x16 MMA half.
// Keep those four scores together so a warp writes 128 consecutive floats.
template<int E, int S>
__device__ __forceinline__ int64_t fragment_offset(int token, int expert) {
    return int64_t(token & ~7) * S * E + (expert & ~15) * 8 +
           (token & 7) * 16 + (expert & 3) * 4 + ((expert >> 2) & 3);
}

template<int E, int S, int ScoreBlockTokens>
__device__ __forceinline__ float* score_ptr(const mega_gate_layout::KernelArgs& a, int token, int expert) {
    const int row = token - a.scratch_token_base;
    const int64_t offset =
        (int64_t(row / ScoreBlockTokens) * S * ScoreBlockTokens + row % ScoreBlockTokens) * E;
    return a.scratch + offset + expert;
}

// tc02 stores each lane's two adjacent pairs (0,1,8,9) in one float4.
__device__ __forceinline__ int tc02_slot(int e) {
    return (e & ~14) | ((e & 6) << 1) | ((e & 8) >> 2);
}

template<int E, int S, int ScoreBlockTokens=1, bool FragmentScores=false>
__device__ __forceinline__ float reduced_score(const mega_gate_layout::KernelArgs& a, int token, int expert) {
    if constexpr (FragmentScores && !kTc01) expert = tc02_slot(expert);
    constexpr int stride = (FragmentScores && kTc01 ? 8 : ScoreBlockTokens) * E;
    const float* p = FragmentScores && kTc01 ? a.scratch + fragment_offset<E, S>(token, expert)
                                    : score_ptr<E, S, ScoreBlockTokens>(a, token, expert);
    float value = p[0];
    #pragma unroll
    for (int s = 1; s < S; ++s) value += p[s * stride];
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

// Stripe a partial final wave across lanes. Full waves keep four adjacent experts per lane.
template<int Tail>
__device__ __forceinline__ int expert_at(int wave, int lane, int slot, int waves) {
    return wave * 128 + (Tail && wave == waves - 1 ? lane + 32 * slot : lane * 4 + slot);
}

// Keep each sorted four-entry list's head in a fixed register slot. Ordered
// keys avoid the per-round float/key round trip and packed-cursor gathers.
template<int Waves, int Topk, bool LongMerge, bool ReturnLogit = false, bool Rounded = false, bool Packed = false, int Tail = 0>
__device__ __forceinline__ float select_merge_topk(float (&scores)[Waves * 4], int& selected) {
    const int lane = threadIdx.x % 32;
    static_assert(!Packed || (ReturnLogit && Rounded));
    constexpr bool FloatHeads = LongMerge && !ReturnLogit && Waves >= 3;
    static_assert(!Tail || FloatHeads);
    uint32_t keys[Waves * 4], permutations[Waves];
    float selected_logit = 0.0f;
    #pragma unroll
    for (int w = 0; w < Waves; ++w) {
        if (Tail && Tail <= 32 && w == Waves - 1) {
            permutations[w] = 0;
            continue;
        }
        permutations[w] = epilogue::mega_gate::sort4_best_first(
            scores[w*4], scores[w*4+1], scores[w*4+2], scores[w*4+3]);
        if constexpr (FloatHeads) continue;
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
        if constexpr (FloatHeads) {
            // Only the winning list advances. Visit higher waves first so
            // equal scores select the lowest logical expert, even across waves.
            float best = -INFINITY;
            #pragma unroll
            for (int w = 0; w < Waves; ++w) best = fmaxf(best, scores[w*4]);
            const float key = tix::reduce_max_sync(best);
            uint32_t id = 0xffffffffu;
            #pragma unroll
            for (int w = Waves - 1; w >= 0; --w)
                if (scores[w*4] == key) id = expert_at<Tail>(w, lane, permutations[w] & 3, Waves);
            const uint32_t winner = __reduce_min_sync(0xffffffffu, key > -INFINITY ? id : 0xffffffffu);
            if (lane == output) selected = int(winner);
            #pragma unroll
            for (int w = 0; w < Waves; ++w) {
                const bool last = Tail && w == Waves - 1;
                if (last ? (winner / 128 == w && winner % 32 == lane) : (winner >> 2) == uint32_t(w * 32 + lane)) {
                    if (last && Tail <= 32) {
                        scores[w*4] = -INFINITY;
                        continue;
                    }
                    #pragma unroll
                    for (int v = 0; v < 3; ++v) scores[w*4+v] = scores[w*4+v+1];
                    scores[w*4+3] = -INFINITY;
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


// All CTA warps participate in the barriers, including spare and masked warps.
// tc02 keeps exponentials read-only. Each warp computes the same inverse sum
// and applies it at ranking and output, avoiding two CTA barriers.
template<int E, int S, int Threads, bool RoundLogits, int ScoreBlockTokens, bool FragmentScores>
__device__ __forceinline__ float prepare_softmax_row(const mega_gate_layout::KernelArgs& a,
        int token, bool active, float* partial, float* scores, bool& gate_is_valid) {
    constexpr int Warps = Threads / 32, Items = (E + Threads - 1) / Threads;
    const int tid = threadIdx.x % Threads, warp = tid / 32, lane = tid % 32;
    float values[Items];
    if (active) {
        float mx = -INFINITY;
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            const int e = tid + i * Threads;
            const bool valid = e < a.routing.num_routed_experts;
            float x = reduced_score<E, S, ScoreBlockTokens, FragmentScores>(a, token, valid ? e : 0);
            if constexpr (RoundLogits) x = DG_BF162FLOAT(DG_FLOAT2BF16_RN(x));
            gate_is_valid &= !valid || isfinite(x);
            values[i] = valid ? x : -INFINITY;
            mx = fmaxf(mx, values[i]);
        }
        mx = tix::reduce_max_sync(mx);
        if (!lane) partial[warp] = mx;
    }
    __syncthreads();
    if (active) {
        const float mx = tix::reduce_max_sync(lane < Warps ? partial[lane] : -INFINITY);
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            const int e = tid + i * Threads;
            if (e < E) scores[e] = expf(values[i] - mx);
        }
    }
    __syncthreads();
    float scale = 1.0f;
    if (active && (!kTc01 || warp == 0)) {
        // Match warp_softmax's FP32 addition order, including the per-lane four-element vectors.
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < E / 32; ++i)
            sum += scores[(i / 4) * 128 + lane * 4 + i % 4];
        const float inv = 1.0f / math::warp_reduce_sum<32>(sum);
        if constexpr (!kTc01) scale = inv;
        else if (!lane) partial[0] = inv;
    }
    if constexpr (!kTc01) return scale;
    __syncthreads();
    if (active) {
        const float inv = partial[0];
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            const int e = tid + i * Threads;
            if (e < E) scores[e] *= inv;
        }
    }
    __syncthreads();
    return scale;
}

// Each row group writes warp-local Top-k lists, then its first warp merges them.
// Every thread in the CTA must call this helper, including inactive row groups.
template<int E, int S, int Topk, int Threads, bool Rounded, bool CheckRow, int ScoreBlockTokens,
         bool HasPhysicalMap, bool HasUnmapped, mega_gate_layout::ScoreFunc Score, bool HasBias,
         bool SpareWarps, bool Masked, bool FragmentScores, bool UseQueues>
__device__ __forceinline__ void route_parallel_row(
        const mega_gate_layout::KernelArgs& a, int token, typename TopkCandidate<Rounded>::Key* lists,
        bool& gate_is_valid, bool enabled, const float* bias, float scale) {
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
        float logit = 0.0f;
        if constexpr (!HasBias) logit = reduced_score<E, S, ScoreBlockTokens>(a, token, expert);
        else if constexpr (Score != mega_gate_layout::kSoftmaxScore) logit = logits[expert / Threads];
        if constexpr (Rounded) logit = DG_BF162FLOAT(DG_FLOAT2BF16_RN(logit));
        // Finite split partials can overflow when summed, even before activation.
        if constexpr (Score == mega_gate_layout::kSqrtSoftplusScore && S > 1)
            gate_is_valid &= !valid || isfinite(logit);
        if constexpr (HasBias) {
            auto* scores = reinterpret_cast<float*>(lists + Warps * Topk);
            if constexpr (Score == mega_gate_layout::kSigmoidScore)
                gate_is_valid &= !valid || !isnan(logit);
            float score;
            if constexpr (Score == mega_gate_layout::kSoftmaxScore) {
                score = valid ? scores[expert] : 0.0f;
                if constexpr (!kTc01) score = __fmul_rn(score, scale);
            } else {
                score = epilogue::mega_gate::gate_score<Score>(logit);
                if (valid) scores[expert] = score;
            }
            logit = score + bias[expert / Threads];
            if (!valid || !(logit > -INFINITY)) return Candidate::empty();
        } else if constexpr (Score == mega_gate_layout::kSoftmaxScore) gate_is_valid &= isfinite(logit);
        return Candidate::encode(ordered_score_key(logit), expert);
    };
    Key picked = Candidate::empty();
    if (enabled && (!SpareWarps || active) && (Lists == Warps || warp < Lists)) {
        // Issue independent split loads before the first activation.
        if constexpr (HasBias && Score != mega_gate_layout::kSoftmaxScore) {
            #pragma unroll
            for (int j = 0; j < Items; ++j) {
                const int e = tid + j * Threads;
                const int limit = FragmentScores ? E : a.routing.num_routed_experts;
                logits[j] = reduced_score<E, S, ScoreBlockTokens, FragmentScores>(a, token, e < limit ? e : 0);
            }
        }
        if constexpr (UseQueues) {
            constexpr int Queues = (Items + 2) / 3;
            // Stable adjacent swaps keep smaller IDs first. Earlier queues also own smaller IDs.
            Key keys[Queues * 3];
            #pragma unroll
            for (int j = 0; j < Queues * 3; ++j)
                keys[j] = j < Items ? load(tid + j * Threads) : Candidate::empty();
            #pragma unroll
            for (int j = 0; j < Queues * 3; j += 3) {
                #pragma unroll
                for (int round = 0; round < 3; ++round) {
                    const int h = j + round % 2;
                    if (keys[h + 1].x > keys[h].x) {
                        Key tmp = keys[h]; keys[h] = keys[h + 1]; keys[h + 1] = tmp;
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < Topk; ++i) {
                Key best = keys[0];
                #pragma unroll
                for (int j = 3; j < Queues * 3; j += 3)
                    if (keys[j].x > best.x) best = keys[j];
                const Key winner = Candidate::winner(best);
                if (lane == i) picked = winner;
                #pragma unroll
                for (int j = 0; j < Queues * 3; j += 3)
                    if (Candidate::same(keys[j], winner)) {
                        keys[j] = keys[j + 1]; keys[j + 1] = keys[j + 2]; keys[j + 2] = Candidate::empty();
                    }
            }
        } else {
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
        float value = static_cast<uint32_t>(selected) < a.routing.num_routed_experts ? scores[selected] : 0.0f;
        if constexpr (!kTc01 && Score == mega_gate_layout::kSoftmaxScore) value = __fmul_rn(value, scale);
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
    float score = 0.0f;
    if constexpr (Score == mega_gate_layout::kSoftmaxScore) {
        const float max_logit = __shfl_sync(0xffffffffu, logit, 0);
        if (lane < Topk) score = expf(logit - max_logit);
    } else if (lane < Topk) score = epilogue::mega_gate::sqrt_softplus(logit);
    gate_is_valid &= epilogue::mega_gate::store_topk_token<Topk, HasUnmapped, HasPhysicalMap, Score>(
        a.routing, token, lane, Candidate::expert(picked), score);
}

} // namespace mega_gate_detail

template<int E, int S, int Topk, bool HasPhysicalMap, bool HasUnmapped, int Threads, int BlockTokens,
         bool HasBias, bool HasImageTokenMask, bool HasMask, mega_gate_layout::ScoreFunc Score, bool RoundLogits,
         int ScoreBlockTokens=1, bool WarpLocal=false, int RowGroups=1, bool SaveValues=false, bool FragmentOrder=false, int Tail=0>
__device__ __forceinline__ void ppu_mega_gate_topk_impl(mega_gate_layout::KernelArgs a, int token_base, bool& gate_is_valid, int row_group=0, bool row_enabled=true) {
    using namespace mega_gate_layout;
    using namespace epilogue::mega_gate;
    constexpr int M = BlockTokens, Warps = Threads / 32;
    constexpr bool CheckFinite = (Score == kSqrtSoftplusScore && S > 1) ||
                                 (Score == kSoftmaxScore && (S > 1 || RoundLogits));
    // Rank rounded sigmoid scores even without bias so saturation ties use expert ID.
    constexpr bool score_for_ranking = Score == kSigmoidScore || HasBias || HasImageTokenMask;
    const int lane = threadIdx.x % 32, warp = WarpLocal ? 0 : threadIdx.x / 32;
    // Reuse sorted heads when a warp handles several rows of a complete score tile.
    constexpr bool MergeRows = (S == 1 || RowGroups > 1) && M > Warps * RowGroups &&
                               Score != kSqrtSoftplusScore;
    if constexpr (WarpLocal && HasMask) {
        static_assert(M == 1 && RowGroups == 1);
        if (!row_enabled || (a.mask && !a.mask[token_base])) {
            store_token_outputs<Topk, HasUnmapped>(a.routing, token_base, lane, -1, 0.0f, -1);
            return;
        }
        a.mask = nullptr;  // This warp has already consumed its single row mask.
    }
    constexpr bool HasImageBias = HasBias && HasImageTokenMask;
    constexpr bool FullRow = S == 1 && RowGroups == 1;
    // A grouped softmax warp can reuse both bias vectors across its token rows.
    constexpr bool GroupedSoftmax = !mega_gate_detail::kTc01 && Score == kSoftmaxScore && RowGroups > 1 && M >= 4 * Warps * RowGroups;
    constexpr bool CacheImage = HasImageBias && M > Warps && !WarpLocal && !FragmentOrder &&
                                ((FullRow && !RoundLogits) || GroupedSoftmax);
    constexpr bool RowBias = HasImageBias && (S > 1 || Score == kSoftmaxScore);
    // The candidate bound below is specific to sqrtsoftplus.
    constexpr bool PruneCandidates = Score == kSqrtSoftplusScore and
        E >= 256 and ((M >= 32 and M > Warps) or (WarpLocal and Topk * 2 <= E / 32)) and HasBias and (!HasImageTokenMask or CacheImage);
    constexpr bool PruneImage = PruneCandidates && HasImageTokenMask;
    constexpr bool CacheBias = CacheImage || (HasBias && !HasImageTokenMask && (M > Warps || WarpLocal));
    // tc02 omits the padding columns in shared memory, but ranks a full final wave.
    constexpr bool Compact = Tail && !mega_gate_detail::kTc01;
    constexpr int Stride = Compact ? E - kNumExpertsPerWave + Tail : E;
    const int valid_experts = Compact ? Stride : a.routing.num_routed_experts;
    const auto expert_at_slot = [=](int v) {
        return mega_gate_detail::expert_at<Tail>(v / 4, lane, v % 4, E / 128);
    };
    // On a full row tile, lane i fetches both mask bits for warp iteration i.
    constexpr bool BatchMask = !mega_gate_detail::kTc01 && (PruneImage || (Tail && CacheImage)) && HasMask && FullRow && M <= Warps * 32;
    unsigned mask_bits = 0, image_bits = 0;
    if constexpr (BatchMask) {
        const int row = warp + lane * Warps;
        const bool valid = row < M && token_base + row < a.num_tokens;
        mask_bits = __ballot_sync(0xffffffff, valid && a.mask[token_base + row]);
        image_bits = __ballot_sync(0xffffffff, valid && a.image_token_mask[token_base + row]);
    }
    float bias_cache[E / 32], image_cache[CacheImage ? E / 32 : 1];
    if constexpr (CacheBias) {
        #pragma unroll
        for (int v = 0; v < E / 32; ++v) {
            const int expert = expert_at_slot(v);
            bias_cache[v] = expert < valid_experts ? a.bias[expert] : -INFINITY;
            if constexpr (CacheImage)
                image_cache[v] = expert < valid_experts ? a.image_bias[expert] : -INFINITY;
        }
    }
    const auto prepare_seeds = [&](const float* bias_cache, int& seed_expert, float& seed_bias) {
        bool seed_bias_finite = true;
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
        return math::warp_reduce_sum<32>(seed_bias_finite ? eligible : E) <= 64;
    };
    int text_id = -1, image_id = -1;
    float text_seed = 0, image_seed = 0;
    bool text_ok = false, image_ok = false;
    if constexpr (PruneCandidates)
        text_ok = prepare_seeds(bias_cache, text_id, text_seed);
    if constexpr (PruneImage)
        image_ok = prepare_seeds(image_cache, image_id, image_seed);
    // A cooperative expert group distributes rows across all producer CTAs.
    for (int token = token_base + warp * RowGroups + row_group;
         token < token_base + M and token < a.num_tokens; token += Warps * RowGroups) {
        // Keep the nonnegative row offset 32-bit for indexed mask loads.
        const bool img = image_bits & 1u;
        const bool masked = !(mask_bits & 1u);
        image_bits >>= 1; mask_bits >>= 1;
        if (BatchMask ? masked : (a.mask and !a.mask[uint32_t(token)])) {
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
                value = mega_gate_detail::reduced_score<Stride, S, ScoreBlockTokens>(a, token, selected);
                if constexpr (RoundLogits)
                    value = DG_BF162FLOAT(DG_FLOAT2BF16_RN(value));
                if constexpr (CheckFinite)
                    gate_is_valid &= isfinite(value);
                if constexpr (Score != kSoftmaxScore) value = gate_score<Score>(value);
            }
            if constexpr (Score == kSoftmaxScore) value = topk_softmax_exp<Topk>(value, lane);
            gate_is_valid &= store_topk_token<Topk, HasUnmapped, HasPhysicalMap, Score>(a.routing, token, lane, selected, value);
            continue;
        }
        const float* bias = (BatchMask ? img : a.image_token_mask and a.image_token_mask[token]) ? a.image_bias : a.bias;
        if constexpr (RowBias && !CacheImage) {
            #pragma unroll
            for (int v = 0; v < E / 32; ++v) {
                const int expert = (v / 4) * 128 + lane * 4 + v % 4;
                bias_cache[v] = expert < a.routing.num_routed_experts ? bias[expert] : -INFINITY;
            }
        }
        const bool image = CacheImage && bias == a.image_bias;
        const bool worth_pruning = image ? image_ok : text_ok;
        const int seed_expert = image ? image_id : text_id;
        const float seed_bias = image ? image_seed : text_seed;
        // Upstream activates all rows when either bias path exists, including
        // non-image rows of an image-only invocation.
        constexpr int Waves = E / kNumExpertsPerWave, Values = Waves * kNumExpertsPerLaneVector;
        float seed_logit = 0.0f;
        if constexpr (PruneCandidates and !WarpLocal) {
            if (worth_pruning) {
                if (lane < Topk)
                    seed_logit = mega_gate_detail::reduced_score<Stride, S, ScoreBlockTokens>(a, token, seed_expert);
            }
        }
        // Mask padding once before warp softmax, keeping its FP32 sum in logical order.
        constexpr bool MaskPadding = Score == kSoftmaxScore && RowBias;
        float values[Values], ranking[Values];
        #pragma unroll
        for (int v = 0; v < Values; ++v) {
            const int col = expert_at_slot(v);
            values[v] = Tail && col >= E - 128 + Tail ? -INFINITY :
                        mega_gate_detail::reduced_score<Stride, S, ScoreBlockTokens, FragmentOrder && !mega_gate_detail::kTc01>(a, token, col);
        }
        // Restore logical expert order by swapping the lane and register bits of each 4x4 fragment.
        if constexpr (FragmentOrder && mega_gate_detail::kTc01) {
            #pragma unroll
            for (int bit = 1; bit <= 2; bit *= 2) {
                #pragma unroll
                for (int j = 0; j < Values; ++j) {
                    if (j & bit) continue;
                    const float src = (lane & bit) ? values[j] : values[j + bit];
                    const float x = __shfl_xor_sync(0xffffffff, src, bit);
                    if (lane & bit) values[j] = x;
                    else values[j + bit] = x;
                }
            }
        }
        #pragma unroll
        for (int v = 0; v < Values; ++v) {
            const int expert = (v / 4) * 128 + lane * 4 + v % 4;
            if constexpr (RoundLogits)
                values[v] = DG_BF162FLOAT(DG_FLOAT2BF16_RN(values[v]));
            if constexpr (Score == kSigmoidScore && S > 1)
                gate_is_valid &= expert >= a.routing.num_routed_experts || !isnan(values[v]);
            if constexpr (CheckFinite)
                gate_is_valid &= expert >= a.routing.num_routed_experts || isfinite(values[v]);
            if constexpr (MaskPadding)
                if (expert >= a.routing.num_routed_experts) values[v] = -INFINITY;
        }
        if constexpr (PruneCandidates) {
            if (worth_pruning) {
                float threshold;
                if constexpr (WarpLocal) {
                    // Each lane offers a distinct expert. Their k-th highest actual rank
                    // lower-bounds the k-th rank across the whole row, including ties.
                    float rank = -INFINITY;
                    if (seed_expert >= 0) {
                        seed_logit = mega_gate_detail::reduced_score<Stride, S, ScoreBlockTokens>(a, token, seed_expert);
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
                    const float upper = fminf(quadratic, fminf(0.5f * positive + 0.875f, 0.25f * positive + 1.1875f)) + (image ? image_cache[v] : bias_cache[v]);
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
                        const float candidate_bias = bias[experts[0] >= 0 ? experts[0] : 0];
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
                        ranks[v] = experts[v] >= 0 ? scores[v]+bias[experts[v]] : -INFINITY;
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
        if constexpr (score_for_ranking)
            gate_score<Score>(values, lane, MaskPadding ? E : a.routing.num_routed_experts);
        extern __shared__ __align__(128) char smem[];
        // Use one row per warp in the retired GEMM buffer. Complete reads
        // before a warp reuses its row for the next token.
        constexpr bool ReuseRow = SaveValues && FullRow;
        const int row_slot = ReuseRow ? token - token_base : threadIdx.x / 32;
        float* row_scores = SaveValues ? reinterpret_cast<float*>(smem) + row_slot * E : nullptr;
        if constexpr (SaveValues) {
            if constexpr (ReuseRow) __syncwarp();
            #pragma unroll
            for (int v = 0; v < Values; ++v) row_scores[(v / 4) * 128 + lane * 4 + v % 4] = values[v];
            __syncwarp();
        }
        #pragma unroll
        for (int v = 0; v < Values; ++v) {
            const int expert = expert_at_slot(v);
            ranking[v] = expert < valid_experts ? values[v] + (CacheBias || RowBias ? (image ? image_cache[v] : bias_cache[v]) : (bias ? bias[expert] : 0.0f)) : -INFINITY;
        }
        int selected = -1;
        float value = 0.0f;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 100
        // Rounded logits and expert IDs fit in one key even for wide rows.
        constexpr bool return_logit = MergeRows || (S == 1 && RowGroups > 1) ||
            (WarpLocal && (RoundLogits || Waves <= 4));
        if constexpr (return_logit && Score == kSoftmaxScore && !HasBias && !HasImageTokenMask) {
            static_assert(E <= 65535);
            value = mega_gate_detail::select_merge_topk<Waves, Topk, false, true, RoundLogits, (MergeRows || WarpLocal) && RoundLogits>(ranking, selected);
        } else
#endif
        {
            // Use FP32 list heads for long tc01 merges and tc02 biased routing.
            constexpr bool LongMerge = mega_gate_detail::kTc01
                ? S > 1 || (MergeRows && (RowGroups == 1 || Score == kSoftmaxScore))
                : Tail != 0 || ((MergeRows || WarpLocal) && Score == kSoftmaxScore && HasBias) ||
                  (WarpLocal && SaveValues && HasImageBias && Score == kSqrtSoftplusScore);
            if constexpr (WarpLocal or MergeRows)
                mega_gate_detail::select_merge_topk<Waves, Topk, LongMerge, false, false, false, Tail>(ranking, selected);
            else
                select_warp_topk<Waves, Topk>(ranking, selected);
            if constexpr (MergeRows && Score == kSigmoidScore && RowGroups == 1 && !RoundLogits) {
                // The full logit row is still in shared memory. Avoid shuffling every expert value.
                if (lane < Topk && static_cast<uint32_t>(selected) < a.routing.num_routed_experts)
                    value = gate_score<Score>(mega_gate_detail::reduced_score<Stride, S>(a, token, selected));
            } else {
                if constexpr (SaveValues) {
                    if (lane < Topk && static_cast<uint32_t>(selected) < a.routing.num_routed_experts)
                        value = row_scores[selected];
                    __syncwarp();
                } else value = select_warp_expert_value<Waves>(values, selected);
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
    using mega_gate_detail::kTc01;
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
    constexpr int Rows = (M + Producers - 1) / Producers;
    constexpr bool PersistentGroups = Cooperative and Persistent;
    static_assert(Producers == 1 or Cooperative, "Multiple producers require a resident cooperative grid");
    static_assert(H % K == 0 && H / K >= S && (E % N == 0 || (Producers == 1 && N < E && E - N < kExpertAlignment)) && E <= kMaxRoutedExperts);
#if __HGGC_ARCH__ != 100
    static_assert(H % (S * K) == 0);
#endif
    constexpr bool HasImageBias = HasBias && HasImageTokenMask;
    constexpr bool PackMasked = kTc01 && HasMask && S > 1 && !RoundLogits && Stages == 2 &&
                                M < N && (HasBias ? Score == kSigmoidScore && WarpM > 32 : Score == kSoftmaxScore && Rows <= Warps);
    constexpr bool PruneAfterReduction = S > 1 and Groups == 1 and E >= 256 and M >= 32 and M > Warps and
        HasBias and !HasImageTokenMask;
    // Wide-K routers benefit from contiguous rows within each K plane; shorter
    // reductions retain the cheaper legacy indexing at the measured crossover.
    constexpr bool GroupedScores = PruneAfterReduction and H >= 16 * E;
    const int tid = threadIdx.x, lane = tid % 32;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
    // Keep the lighter tail CTAs together so they spread across CUs.
    constexpr bool CanGroup = !PersistentGroups && (HasImageBias || PackMasked) && WarpK == 1 && M < N;
    constexpr bool CompactTail = CanGroup && S > 1 && Stages == 2 && WarpsM > 1 &&
                                 (WarpM > 32 || (WarpM == 32 && WarpN > WarpM && S > 2));
    // With a shallow pipeline or few warps, keep producers of one row
    // tile together to reuse its input across expert groups before the grid sync.
    constexpr bool GroupProducers = CompactTail || (CanGroup && (Warps < 8 || (Stages == 2 && Groups > 2)));
    // Keep the warp coordinates uniform through the tc01 address calculations.
    constexpr bool UniformWarp = S > 1 && WarpK == 1 && HasBias &&
                                 (Score != kSigmoidScore || M == N || (GroupProducers && Warps < 2 * Rows));
    const int warp = UniformWarp ? __shfl_sync(0xffffffffu, tid / 32, 0) : tid / 32;
#else
    const int warp = tid / 32;
    constexpr bool GroupProducers = false, CompactTail = false;
#endif
    // Otherwise traverse M first to reuse the weight tile across token tiles.
    constexpr bool MFirst = S > 1 && M >= 32 && !GroupProducers;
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
    unsigned invalid_rows = 0;
    bool enabled = true;
    uint32_t row_mask = 0, image_mask = 0;
    constexpr bool BiasSoftmax = HasBias && Score == kSoftmaxScore;
    constexpr bool StandardRouting = !PersistentGroups && !HasFixRoutingMask && !HasForceRandom;
    constexpr bool DirectSplit = StandardRouting && S > 1 && WarpK == 1;
    // Adding bias requires an FP32 ranking key even for BF16-rounded logits.
    constexpr bool Packed = RoundLogits && !BiasSoftmax;
    using Key = typename mega_gate_detail::TopkCandidate<Packed>::Key;
    // Bias routing merges at most two candidates per lane and saves the unbiased scores.
    constexpr int Available = Warps / Rows;
    constexpr int Budget = HasBias && Available > 64 / Topk ? 64 / Topk : Available;
    constexpr int RowWarps = Budget > 0 ? Budget : 1;
    constexpr int RowLanes = RowWarps * 32, Items = (E + RowLanes - 1) / RowLanes;
    constexpr bool SpareWarps = RowWarps * Rows < Warps;
    // Each FP32 key holds two words, so E / 2 keys cover E unbiased scores.
    constexpr int RowKeys = RowWarps * Topk + (HasBias ? E / 2 : 0);
    constexpr int SmemKeys = HasBias ? Rows * RowKeys : Warps * Topk;
    constexpr bool Parallel = Cooperative && StandardRouting && S > 1 && (!HasImageTokenMask || HasBias) &&
        SmemKeys * sizeof(Key) <= Stages * (M + N) * K * 2 &&
        (HasBias ? Budget >= 2 && Items <= 8
                 : (Score == kSoftmaxScore || (kTc01 && Score == kSqrtSoftplusScore && !RoundLogits)) &&
                   !HasSharedExperts && Budget >= 1 && Budget <= 32 &&
                   Items <= 8 * sizeof(uint32_t) / sizeof(Key));
    constexpr bool ParallelBias = Parallel && HasBias;
    constexpr bool ParallelLogits = Parallel && !HasBias;
    // Pack split scores when the consumers can amortize the slot permutation.
    // Grouped sqrtsoftplus rows can use the same float4 stores without changing token ownership.
    constexpr bool PackSplit = Parallel && HasImageBias && Score == kSqrtSoftplusScore && Groups > 1;
    constexpr bool Tc02Pack = !kTc01 && DirectSplit && (BiasSoftmax || PackSplit) &&
                              (Parallel || (S == 2 && Rows <= Warps));
    // Stripe parallel rows across the resident grid to spread tail tokens.
    constexpr bool StripedRows = ParallelBias && (kTc01 ? Items > 4 && Warps > 2 * Rows
                                                       : Tc02Pack && BiasSoftmax && Rows > 1);
    constexpr bool FragmentScores = (kTc01 || Tc02Pack) && ParallelBias && WarpK == 1;
    // Store tc01 vectors by row and transpose once per warp after merging K slices.
    constexpr bool PackGroups = HasBias && HasMask && !RoundLogits && Score == kSigmoidScore && Groups > 2;
    constexpr bool Tc01Order = kTc01 && (HasImageBias || PackMasked || PackGroups) && !Parallel && WarpK == 1 &&
                               (S > 1 || Score == kSoftmaxScore) && StandardRouting;
    constexpr bool PackedRows = Tc01Order || Tc02Pack;
    // Packed rows interleave splits per token, even for wide-K routers.
    constexpr int ScoreBlockTokens = GroupedScores && !PackedRows ? M : 1;
    // Only the single-CTA sigmoid merge reads the shortened row directly.
    constexpr int Tail = Producers == 1 && N < E && E >= 3 * kExpertAlignment &&
                         Score == kSigmoidScore && !RoundLogits && M > Warps && !Tc01Order
                         ? N % kExpertAlignment : 0;
    // Keeping a mask live across GEMM can cost a resident CTA on large warp-local tiles.
    constexpr bool DeferMask = (Score == kSigmoidScore && Groups == 1 && Rows > Warps) ||
                               (RoundLogits && !ParallelLogits && Rows >= Warps);
    constexpr bool PrefetchMask = Cooperative && S > 1 && !PersistentGroups && !ParallelBias &&
                                  HasMask && Rows <= 32 * Warps && !DeferMask;
    // Pack one image bit per row alongside the validity bits while GEMM loads.
    constexpr bool PrefetchImage = PrefetchMask && Rows > Warps &&
                                   HasImageBias && Score == kSqrtSoftplusScore;
    constexpr bool FitsScores = E * Warps * sizeof(float) <= Stages * (M + N) * K * 2;
    constexpr bool SaveSoftmax = FitsScores && BiasSoftmax && (!kTc01 || HasImageTokenMask) && M > 3 * Warps * Producers;
    constexpr bool SingleRowBias = !kTc01 && HasImageBias && PrefetchMask && Rows == Warps &&
                                   Score == kSqrtSoftplusScore && WarpK == 1;
    constexpr bool SaveSplit = FitsScores && !PersistentGroups && S > 1 && WarpK == 1 && Score == kSqrtSoftplusScore &&
                               (PrefetchImage || SingleRowBias || (kTc01 && HasImageBias && Rows <= Warps));
    constexpr bool LateMask = ParallelLogits && !RoundLogits && Rows == 1 && WarpK > 1 && HasMask;
    // Keep the bias row bounds check at prefetch and form its output token after GEMM.
    int route_token = 0;
    // Avoid keeping long bias lists live through GEMM in large or partially used masked CTAs.
    constexpr bool EarlyBias = Items <= 4 || (BiasSoftmax ? M >= N && !SpareWarps
                                                        : Warps < 32 && !(SpareWarps && HasMask));
    // Keep the bias vector out of the MMA live range on dense tc01 producer grids.
    constexpr bool LateBias = kTc01 && !HasImageBias && Score == kSigmoidScore && Stages == 2 && S >= Warps && Rows < Warps;
    constexpr bool EarlyRouting = (ParallelBias && EarlyBias && !LateBias) || (PrefetchMask && !LateMask);
    float cached_bias[ParallelBias ? Items : 1];
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 100
    {
        // Reuse the library's AIU + swizzled TSM + register-buffered MMA pipeline.
        using Element = cutlass::bfloat16_t;
        using Mainloop = mainloop::Mainloop<Element,
            copy::AiuG2SAtom<Element, M, K>, copy::AiuG2SAtom<Element, N, K>,
            copy::TsmS2RAtom<Element, M, K, false>, copy::TsmS2RAtom<Element, N, K, true>,
            mma::Bf16MmaAtom, M, N, K, WarpM, WarpN, K / WarpK, Stages, true, EarlyRouting>;
        // Give the first splits one extra BK tile when K does not divide evenly.
        constexpr int TilesPerSplit = H / K / S;
        constexpr int Extra = H / K % S;
        const int k_start = Extra ? (split * TilesPerSplit + (split < Extra ? split : Extra)) * K
                                  : split * (H / S);
        const int k_depth = Extra ? (TilesPerSplit + int(split < Extra)) * K : H / S;
        typename Mainloop::Params params{
            reinterpret_cast<const Element*>(x) + k_start,
            reinterpret_cast<const Element*>(weight) + k_start,
            int(a.num_tokens), int(a.routing.num_routed_experts), k_depth, H, H};
        float acc[WarpM / 16][WarpN / 16][8] = {};
        const int warp_mn = warp % WarpsMN, warp_k = warp / WarpsMN;
        const int warp_m = warp_mn / WarpsN, warp_n = warp_mn % WarpsN;
        const auto load_bias = [&] {
            const float* bias;
            if constexpr (StripedRows) {
                const int group = tid / RowLanes;
                route_token = SpareWarps && group >= Rows ? int(a.num_tokens) : int(blockIdx.x + gridDim.x * group);
                enabled = route_token < a.num_tokens && (!a.mask || a.mask[route_token]);
                bias = HasImageTokenMask && enabled && a.image_token_mask[route_token] ? a.image_bias : a.bias;
            } else {
                const int row = producer * Rows + tid / RowLanes;
                enabled = (!SpareWarps || tid / RowLanes < Rows) && row < M && token_base + row < a.num_tokens &&
                          (!a.mask || a.mask[token_base + row]);
                bias = HasImageTokenMask && enabled && a.image_token_mask[token_base + row]
                                  ? a.image_bias : a.bias;
            }
            #pragma unroll
            for (int i = 0; i < Items; ++i) {
                const int e = tid % RowLanes + i * RowLanes;
                cached_bias[i] = e < a.routing.num_routed_experts ? bias[e] : -INFINITY;
            }
        };
        constexpr bool CompactN = kTc01 && (HasImageBias || PackGroups) && !PersistentGroups &&
            S > 1 && WarpK == 1 && !CompactTail && N < E && WarpN > 16 && Score == kSigmoidScore;
        // A fully padded group has no inputs. It still writes zeros and participates in routing.
        const bool padded = CompactN && !Parallel && N < kExpertAlignment && expert_base >= a.routing.num_routed_experts;
        if (EarlyRouting && !padded)
            Mainloop::issue_prologue_stage0(smem, warp, params, token_base, expert_base);
        if constexpr (PrefetchMask && Rows > Warps) {
            // Lane i loads the mask for the i-th row assigned to this warp.
            const int offset = warp + lane * Warps, row = producer * Rows + offset;
            const bool valid = offset < Rows && row < M && token_base + row < a.num_tokens;
            row_mask = __ballot_sync(0xffffffffu, valid && a.mask[token_base + row]);
            if constexpr (PrefetchImage)
                image_mask = __ballot_sync(0xffffffffu, valid && a.image_token_mask[token_base + row]);
        } else if constexpr (ParallelLogits || PrefetchMask) {
            const int group = ParallelLogits ? tid / RowLanes : warp, row = producer * Rows + group;
            route_token = group < Rows && row < M ? token_base + row : int(a.num_tokens);
            if constexpr (!LateMask) enabled = !a.mask || (route_token < a.num_tokens && a.mask[route_token]);
        }
        // Each active warp owns one token. Resolve its bias while the first
        // GEMM stage loads instead of waiting until after the grid barrier.
        if constexpr (SingleRowBias || (kTc01 && HasImageBias && PrefetchMask && Rows <= Warps &&
                      Warps < 2 * Rows && (Score == kSigmoidScore || WarpK > 1))) {
            if (enabled && a.image_token_mask[route_token]) a.bias = a.image_bias;
            a.image_token_mask = nullptr;
        }
        if constexpr (ParallelBias && EarlyRouting) load_bias();
        // A padded expert group can be narrower than the nominal N tile.
        // Keep all participating warps and the same AIU transfer dimensions.
        int active_rows = WarpM, active_cols = WarpN;
        if constexpr ((CompactTail || CompactN) && !Parallel) {
            // Reuse the full AIU prologue and TSM layout, shortening only the
            // warp MMA and writeback. All warps still reach the grid barrier.
            const int remaining = int(a.num_tokens) - token_base;
            const auto run_tail = [&](auto rows, auto cols) {
                constexpr int WM = decltype(rows)::value, WN = decltype(cols)::value;
                using Tail = mainloop::Mainloop<Element,
                    copy::AiuG2SAtom<Element, M, K>, copy::AiuG2SAtom<Element, N, K>,
                    copy::TsmS2RAtom<Element, M, K, false>, copy::TsmS2RAtom<Element, N, K, true>,
                    mma::Bf16MmaAtom, M, N, K, WM, WN, K, Stages, true, EarlyRouting>;
                typename Tail::Params tail{params.ptr_A, params.ptr_B, params.M, params.N, params.K, H, H};
                float tmp[WM / 16][WN / 16][8] = {};
                Tail::run(tail, smem, warp, warp_m, warp_n, 0, token_base, expert_base, tmp);
                #pragma unroll
                for (int i = 0; i < WM / 16; ++i)
                    #pragma unroll
                    for (int j = 0; j < WN / 16; ++j)
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) acc[i][j][r] = tmp[i][j][r];
                active_rows = WM;
                active_cols = WN;
            };
            if constexpr (CompactN) {
                if (padded) active_cols = 0;
                else if (expert_base + WarpsN * 16 >= a.routing.num_routed_experts)
                    run_tail(std::integral_constant<int, WarpM>{}, std::integral_constant<int, 16>{});
            } else {
                if (remaining <= WarpsM * 16)
                    run_tail(std::integral_constant<int, 16>{}, std::integral_constant<int, WarpN>{});
                else if (WarpM > 32 && remaining <= WarpsM * 32)
                    run_tail(std::integral_constant<int, 32>{}, std::integral_constant<int, WarpN>{});
            }
        }
        if (active_rows == WarpM && active_cols == WarpN)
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
            // For tc01, four adjacent lanes hold consecutive columns of a row.
            // Transpose the lane and register indices on load to write contiguous vectors.
            constexpr bool VectorStore = kTc01 && HasImageBias && S > 1 && WarpK == 2 &&
                                         Score != kSoftmaxScore && StandardRouting;
            // Rotate four adjacent vectors through different TSM banks.
            float* partial = reinterpret_cast<float*>(smem);
            #pragma unroll
            for (int mi = 0; mi < WarpM / 16; ++mi)
                #pragma unroll
                for (int ni = 0; ni < WarpN / 16; ++ni)
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int e = (mi * (WarpN / 16) + ni) * 8 + r;
                        partial[warp_k * Plane + warp_mn * 32 * Values + e * 32 + (VectorStore ? (lane ^ ((e % 4) * 8)) : lane)] = acc[mi][ni][r];
                    }
            __syncthreads();
            constexpr int Width = VectorStore ? 4 : 2;
            #pragma unroll
            for (int v = 0; v < Values / (Width * WarpK); ++v) {
                const int e = (v * WarpK + warp_k) * Width;
                const int mi = e / (8 * (WarpN / 16)), ni = (e / 8) % (WarpN / 16), r = e % 8;
                int token, expert;
                mega_gate_detail::score_coords(token_base + warp_m * WarpM + mi * 16,
                                               expert_base + warp_n * WarpN + ni * 16, lane, r, token, expert);
                const int64_t score_row = GroupedScores ?
                    (int64_t(token / M) * S + split) * M + token % M : int64_t(token) * S + split;
                float* dst = a.scratch + score_row * E + expert;
                if constexpr (VectorStore) {
                    const int base = warp_mn * 32 * Values + (e + lane % 4) * 32 + (((lane / 4) * 4) ^ ((lane % 4) * 8));
                    const auto x = *reinterpret_cast<const float4*>(partial + base);
                    const auto y = *reinterpret_cast<const float4*>(partial + Plane + base);
                    const float4 sum{x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w};
                    // Learned sigmoid routing checks the merged logits, including NaNs from reduction.
                    if constexpr (Score != kSigmoidScore) {
                        const bool valid = isfinite(sum.x) && isfinite(sum.y) && isfinite(sum.z) && isfinite(sum.w);
                        if (__builtin_expect(!valid, 0) && (!a.mask || (token < a.num_tokens && a.mask[token])))
                            gate_is_valid = false;
                    }
                    *reinterpret_cast<float4*>(dst + 3 * (lane % 4)) = sum;
                } else {
                    const int base = warp_mn * 32 * Values + e * 32 + lane;
                    float lo = partial[base], hi = partial[base + 32];
                    #pragma unroll
                    for (int k = 1; k < WarpK; ++k) {
                        lo += partial[k * Plane + base];
                        hi += partial[k * Plane + base + 32];
                    }
                    store_checked_scores<Score, S>(a, token, expert, dst, lo, hi, check_activated, gate_is_valid);
                }
            }
        } else {
        epilogue::WarpKReduce<WarpK, WarpsMN, WarpM / 16, WarpN / 16, 8, Stages * (M + N) * K / 2>::run(
            acc, reinterpret_cast<float*>(smem), warp_mn, warp_k, lane);
        if constexpr (Producers == 1) {
            a.scratch = reinterpret_cast<float*>(smem);
            a.scratch_token_base = token_base;
        }
        if constexpr (FragmentScores || PackedRows) {
            // The split workspace includes the padded rows of the final M tile.
            #pragma unroll
            for (int mi = 0; mi < WarpM / 16; ++mi) {
                #pragma unroll
                for (int r = 0; r < 8; r += 4) {
                    if (mi * 16 >= active_rows) continue;
                    const int token = token_base + warp_m * active_rows + mi * 16 + lane / 4 + r * 2;
                    bool valid = true;
                    #pragma unroll
                    for (int ni = 0; ni < WarpN / 16; ++ni) {
                        const int col = active_cols == WarpN ? warp_n * WarpN + ni * 16 : (ni * WarpsN + warp_n) * 16;
                        const int expert = expert_base + col + lane % 4;
                        const auto offset = PackedRows ? int64_t(token - a.scratch_token_base) * S * E + col + expert_base + 4 * (lane % 4)
                                                      : mega_gate_detail::fragment_offset<E, S>(token, expert);
                        const float* v = &acc[mi][ni][kTc01 ? r : r / 2];
                        const float4 scores = make_float4(v[0], v[1], v[kTc01 ? 2 : 4], v[kTc01 ? 3 : 5]);
                        *reinterpret_cast<float4*>(a.scratch + offset + split * (PackedRows ? 1 : 8) * E) = scores;
                        // Learned sigmoid routing validates the reduced logit during Top-k.
                        if constexpr (Score != kSigmoidScore)
                            valid &= isfinite(scores.x) && isfinite(scores.y) && isfinite(scores.z) && isfinite(scores.w);
                    }
                    if constexpr (FragmentScores && Score == kSqrtSoftplusScore && M > N && WarpM >= 32 && WarpM <= 256)
                        invalid_rows |= unsigned(!valid) << (mi * 2 + r / 4);
                    else if (__builtin_expect(!valid, 0) && (!a.mask || (token < a.num_tokens && a.mask[token])))
                        gate_is_valid = false;
                }
            }
        } else if (warp_k == 0) {
            // Combine the two score pairs for a lane before checking the row mask.
            constexpr bool CheckRows = HasMask && S == 1 && M > Warps * Groups &&
                (__HGGC_ARCH__ == 150 || (__HGGC_ARCH__ == 100 && Score == kSoftmaxScore && M % (Warps * Groups) == 0));
            auto scores = a;
            if constexpr (CheckRows) scores.mask = nullptr;
            #pragma unroll
            for (int mi = 0; mi < WarpM / 16; ++mi) {
                if (mi * 16 >= active_rows) continue;
                bool valid_rows[2] = {true, true};
                int tokens[2];
                #pragma unroll
                for (int ni = 0; ni < WarpN / 16; ++ni) {
                    #pragma unroll
                    for (int r = 0; r < 8; r += 2) {
                        int token, expert;
                        // In a short N tile the first fragment of every warp
                        // covers the real columns. Zero-fill the remaining bands.
                        const int col = active_cols == WarpN ? warp_n * WarpN + ni * 16 : (ni * WarpsN + warp_n) * 16;
                        mega_gate_detail::score_coords(token_base + warp_m * active_rows + mi * 16,
                                                       expert_base + col, lane, r, token, expert);
                        const int row = token - a.scratch_token_base;
                        const int64_t score_row = GroupedScores ?
                            (int64_t(row / M) * S + split) * M + row % M : int64_t(row) * S + split;
                        const int h = __HGGC_ARCH__ == 100 ? r / 4 : (r / 2) % 2;
                        if constexpr (CheckRows) tokens[h] = token;
                        store_checked_scores<Score, S>(CheckRows ? scores : a, token, expert, a.scratch + score_row * (Tail && !kTc01 ? N : E) + expert, acc[mi][ni][r],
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
    // Other selectors still read the full aligned row.
    if constexpr (Producers == 1 && N < E && !Tail) {
        for (int i = tid; i < M * (E - N); i += Threads)
            a.scratch[(i / (E - N)) * E + N + i % (E - N)] = -INFINITY;
    }
    // On a resident grid, grid.sync() includes a CTA barrier before arrival.
    if constexpr (PersistentGroups || !Cooperative || !kTc01 || !HasBias) __syncthreads();
    if constexpr (PersistentGroups) {
        if (tid == 0)
            mega_gate_detail::ScoreBarrier::arrive_and_wait(a.score_barriers + first_token_tile, (round + 1) * Producers);
        __syncthreads();
    }
    if constexpr (Cooperative) {
        if constexpr (!PersistentGroups) sail::cooperative_groups::this_grid().sync();
        // Defer exceptional mask loads until every producer has published its scores.
        while (__builtin_expect(invalid_rows != 0, 0)) {
            const int token = token_base + (warp / WarpsN) * WarpM + (__ffs(invalid_rows) - 1) * 8 + lane / 4;
            if (!a.mask || (token < a.num_tokens && a.mask[token])) gate_is_valid = false;
            invalid_rows &= invalid_rows - 1;
        }
    }
    constexpr bool GroupSplit = !kTc01 && DirectSplit && SaveSoftmax && M >= 4 * Warps * Producers;
    if constexpr (S == 1 || GroupSplit) {
        // A single CTA can reuse its on-chip score row. Grouped CTAs need separate score storage.
        constexpr bool SaveRow = Cooperative ? SaveSoftmax :
            !kTc01 && BiasSoftmax && !RoundLogits && M >= 2 * Warps && N == E;
        ppu_mega_gate_topk_impl<E, S, Topk, HasPhysicalMap, HasUnmapped, Threads, M,
                                HasBias, HasImageTokenMask, HasMask, Score, RoundLogits, ScoreBlockTokens, false, Producers,
                                SaveRow, Tc01Order, Cooperative ? 0 : Tail>(a, token_base, gate_is_valid, producer);
    } else {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 100
        if constexpr (Parallel) {
            const int group = tid / RowLanes;
            const bool spare = SpareWarps && group >= Rows;
            const int row = producer * Rows + group;
            const int token = HasBias && !StripedRows ? (!spare && row < M ? token_base + row : int(a.num_tokens))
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
            float scale = 1.0f;
            if constexpr (BiasSoftmax) {
                scale = mega_gate_detail::prepare_softmax_row<E, S, RowLanes, RoundLogits, ScoreBlockTokens, FragmentScores>(
                    a, token, enabled, reinterpret_cast<float*>(lists),
                    reinterpret_cast<float*>(lists + RowWarps * Topk), gate_is_valid);
            }
            // Keep short-M warps on the scan path: extra queue registers can reduce CTA residency.
            constexpr bool UseQueues = StripedRows || (FragmentScores && Score == kSqrtSoftplusScore &&
                                                       !Packed && M > N && WarpM >= 32 && Items > 3);
            mega_gate_detail::route_parallel_row<E, S, Topk, RowLanes, Packed, (HasBias || Rows > 1),
                ScoreBlockTokens, HasPhysicalMap, HasUnmapped, Score, HasBias, SpareWarps, HasMask, FragmentScores, UseQueues>(
                    a, token, lists, gate_is_valid, enabled, cached_bias, scale);
            break;
        }
#endif
        // Score validation needs the original mask. Warp-local routing uses the prefetched bits.
        if constexpr (PrefetchMask) a.mask = nullptr;
        const float* text_bias = a.bias;
        if constexpr (PrefetchImage) a.image_token_mask = nullptr;
        for (int row = producer * Rows + warp;
             row < (producer + 1) * Rows and row < M; row += Warps) {
            const int token = token_base + row;
            if constexpr (PrefetchMask && Rows > Warps) {
                enabled = row_mask & 1u;
                row_mask >>= 1;
                if constexpr (PrefetchImage) {
                    a.bias = (image_mask & 1u) ? a.image_bias : text_bias;
                    image_mask >>= 1;
                }
            }
            if (token < a.num_tokens)
                ppu_mega_gate_topk_impl<E, S, Topk, HasPhysicalMap, HasUnmapped, 32, 1,
                                        HasBias, HasImageTokenMask, HasMask, Score, RoundLogits, ScoreBlockTokens, true, 1,
                                        SaveSplit, PackedRows>(
                                            a, token, gate_is_valid, 0, enabled);
        }
    }
    if constexpr (PersistentGroups) {
        __syncthreads();
        continue;
    }
    break;
    }
    // No producer can trap for a bad GEMM score before completing its rounds.
    device_check(gate_is_valid);
}
} // namespace deep_gemm
