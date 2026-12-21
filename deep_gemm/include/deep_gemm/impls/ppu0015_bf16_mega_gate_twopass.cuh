#pragma once
#include <cstdint>
#include <cutlass/bfloat16.h>
#include <deep_gemm/epilogue/ppu0010_mega_gate_common.cuh>
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 100
#include <deep_gemm/cute_free/copy/aiu_g2s_atom.cuh>
#include <deep_gemm/cute_free/copy/tsm_s2r_atom.cuh>
#include <deep_gemm/cute_free/mma/mma_atom.cuh>
#include <deep_gemm/cute_free/mainloop/mainloop.cuh>
#endif

namespace deep_gemm {
namespace mega_gate_twopass {

using namespace epilogue::mega_gate;

__device__ __forceinline__ bool is_finite_f32(float x) {
    return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u;
}

__device__ __forceinline__ float round_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7f800000u) == 0x7f800000u) return x;
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
}

// Provably valid global upper bound on sqrt(softplus(x)) for all finite FP32 |x| < 1e6
// (exhaustively verified across all 2^32 FP32 bit patterns on ZW-M890P with 0 failures).
// Used solely for mathematically exact candidate pruning; output scores use exact sqrt_softplus.
__device__ __forceinline__ float sqrt_softplus_ub(float x) {
    const float p = fmaxf(x, 0.0f);
    const float u0 = fmaxf(0.22095f, fmaf(0.255157f, x, 0.98640f));
    const float u1 = fmaxf(0.44930f, fmaf(0.289285f, x, 0.88322f));
    const float u2 = fmaf(0.301974f, p, 0.85496f);
    const float u3 = fmaf(0.203667f, p, 1.22850f);
    const float u4 = fmaf(0.111804f, p, 2.23660f);
    return fminf(fminf(u0, u1), fminf(fminf(u2, u3), u4));
}

__device__ __forceinline__ float4 load_bias4(const float* __restrict__ bias, int e4) {
    if ((reinterpret_cast<uintptr_t>(bias) & 15u) == 0u)
        return __ldg(reinterpret_cast<const float4*>(bias + e4));
    return make_float4(__ldg(bias + e4), __ldg(bias + e4 + 1), __ldg(bias + e4 + 2), __ldg(bias + e4 + 3));
}

template<int E, int S>
__device__ __forceinline__ float4 load_reduced4(const float* __restrict__ scratch, int token, int e4) {
    const float* p = scratch + int64_t(token) * S * E + e4;
    float4 acc = *reinterpret_cast<const float4*>(p);
    #pragma unroll
    for (int s = 1; s < S; s += 2) {
        const float4 p0 = *reinterpret_cast<const float4*>(p + int64_t(s) * E);
        acc.x += p0.x; acc.y += p0.y; acc.z += p0.z; acc.w += p0.w;
        if (s + 1 < S) {
            const float4 p1 = *reinterpret_cast<const float4*>(p + int64_t(s + 1) * E);
            acc.x += p1.x; acc.y += p1.y; acc.z += p1.z; acc.w += p1.w;
        }
    }
    return acc;
}

// ============================================================================
// Pass-1: Non-cooperative Split-K BF16 GEMM -> FP32 Scratch [num_tokens, S, E]
// ============================================================================
template<int H, int E, int S, int M, int N, int K, int WarpM, int WarpN, int Stages>
__device__ void ppu_bf16_mega_gate_p1_impl(
        const cutlass::bfloat16_t* __restrict__ x,
        const cutlass::bfloat16_t* __restrict__ weight,
        float* __restrict__ scratch,
        int num_tokens) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    constexpr int WarpsN = N / WarpN, Groups = E / N, Producers = Groups * S;
    constexpr int TotalKTiles = H / K, BaseKTiles = TotalKTiles / S, ExtraKTiles = TotalKTiles % S;
    static_assert(H % K == 0 && TotalKTiles >= S && E % N == 0);
    static_assert(M % WarpM == 0 && N % WarpN == 0 && WarpM % 16 == 0 && WarpN % 16 == 0);

    const int tid = threadIdx.x, lane = tid & 31;
    const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
    const int warp_m = warp / WarpsN, warp_n = warp % WarpsN;

    extern __shared__ __align__(128) char smem[];
    using Element = cutlass::bfloat16_t;
    using Mainloop = mainloop::Mainloop<Element,
        copy::AiuG2SAtom<Element, M, K>, copy::AiuG2SAtom<Element, N, K>,
        copy::TsmS2RAtom<Element, M, K, false>, copy::TsmS2RAtom<Element, N, K, true>,
        mma::Bf16MmaAtom, M, N, K, WarpM, WarpN, K, Stages, true, false>;

    const int m_tiles = gridDim.x / Producers;
    const int token_base = (blockIdx.x % m_tiles) * M;
    const int producer = blockIdx.x / m_tiles;
    const int split = producer / Groups;
    const int expert_base = (producer % Groups) * N;
    const int k_start = (ExtraKTiles == 0) ? (split * (H / S))
        : ((split * BaseKTiles + (split < ExtraKTiles ? split : ExtraKTiles)) * K);
    const int k_len = (ExtraKTiles == 0) ? (H / S)
        : ((BaseKTiles + (split < ExtraKTiles ? 1 : 0)) * K);

    typename Mainloop::Params params{x + k_start, weight + k_start, num_tokens, E, k_len, H, H};
    float acc[WarpM / 16][WarpN / 16][8] = {};
    Mainloop::run(params, smem, warp, warp_m, warp_n, 0, token_base, expert_base, acc);

    #pragma unroll
    for (int mi = 0; mi < WarpM / 16; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < WarpN / 16; ++ni) {
            #pragma unroll
            for (int r = 0; r < 8; r += 2) {
                const int token = token_base + warp_m * WarpM + mi * 16 + lane / 4 + ((r / 2) % 2) * 8;
                const int expert = expert_base + warp_n * WarpN + ni * 16 + (lane % 4) * 2 + (r / 4) * 8;
                if (token < num_tokens) {
                    const int64_t idx = (int64_t(token) * S + split) * E + expert;
                    *reinterpret_cast<float2*>(scratch + idx) = make_float2(acc[mi][ni][r], acc[mi][ni][r + 1]);
                }
            }
        }
    }
#endif
}

// ============================================================================
// Pass-2: Pure Warp-Level (1 Warp/Token) Full-Grid Routing
// ============================================================================
template<int E, int S, int Topk, int WPB, ScoreFunc Score, bool HasBias, bool RoundBF16,
         bool HasMask, bool HasPhysicalMap, bool HasUnmapped, bool HasForceRandom>
__device__ void ppu_bf16_mega_gate_p2_impl(
        const float* __restrict__ scratch, const float* __restrict__ bias, const bool* __restrict__ mask,
        const bool* __restrict__ force_random, RoutingArgs out, int num_tokens) {
    static_assert(E % 128 == 0 && Topk >= 1 && Topk <= 16);
    constexpr int Waves = E / 128, Values = Waves * 4;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int token = blockIdx.x * WPB + warp;
    if (token >= num_tokens) return;
    if constexpr (HasMask) {
        if (!mask[token]) {
            store_token_outputs<Topk, HasUnmapped>(out, token, lane, -1, 0.0f, -1);
            return;
        }
    }
    if constexpr (HasForceRandom) {
        // A warp owns the entire token. Padding takes precedence over sampling.
        if (force_random[token]) {
            store_random_topk_token<Topk, HasUnmapped, HasPhysicalMap>(out, token, lane);
            return;
        }
    }

    if constexpr (Score == kSqrtSoftplusScore) {
        static_assert(HasBias && !RoundBF16);
        // Each warp owns an isolated union so concurrent fast/fallback warps in the same CTA never alias.
        union WarpStorage {
            struct { uint2 cands[32]; float bias[32]; } fast;
            struct { float sc[E]; uint32_t key[E]; } fb;
        };
        __shared__ WarpStorage sm[WPB];
        auto& storage = sm[warp];

        bool fast_done = false;
        {
            float vals[Values], bcache[Values];
            float best_app = kNegInf, best_val = 0.0f, best_b = 0.0f;
            bool lane_ok = true;
            #pragma unroll
            for (int w = 0; w < Waves; ++w) {
                const int e4 = w * 128 + lane * 4;
                const float4 b4 = load_bias4(bias, e4);
                const float4 v4 = load_reduced4<E, S>(scratch, token, e4);
                vals[w * 4 + 0] = v4.x; vals[w * 4 + 1] = v4.y; vals[w * 4 + 2] = v4.z; vals[w * 4 + 3] = v4.w;
                bcache[w * 4 + 0] = b4.x; bcache[w * 4 + 1] = b4.y; bcache[w * 4 + 2] = b4.z; bcache[w * 4 + 3] = b4.w;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float v = vals[w * 4 + r], b = bcache[w * 4 + r];
                    lane_ok &= is_finite_f32(b) && fabsf(b) < 1e30f && is_finite_f32(v) && fabsf(v) < 1e6f;
                    const float app = fmaf(0.28f, v, b);
                    if ((w == 0 && r == 0) || app > best_app) { best_app = app; best_val = v; best_b = b; }
                }
            }
            if (__builtin_expect(__all_sync(0xffffffffu, lane_ok), 1)) {
                float r_tmp = sqrt_softplus(best_val) + best_b;
                #pragma unroll
                for (int i = 1; i < Topk; ++i) {
                    const float best = tix::reduce_max_sync(r_tmp);
                    const uint32_t ties = __ballot_sync(0xffffffffu, r_tmp == best);
                    if (lane == __ffs(ties) - 1) r_tmp = kNegInf;
                }
                const float threshold = tix::reduce_max_sync(r_tmp);
                int prefix = 0;
                #pragma unroll
                for (int v = 0; v < Values; ++v) {
                    const uint32_t m = __ballot_sync(0xffffffffu, !(sqrt_softplus_ub(vals[v]) + bcache[v] < threshold));
                    if (m) {
                        const int n = __popc(m);
                        if (prefix + n <= 32 && (m & (1u << lane))) {
                            const int pos = prefix + __popc(m & ((1u << lane) - 1u));
                            storage.fast.cands[pos] = make_uint2(__float_as_uint(vals[v]), uint32_t((v / 4) * 128 + lane * 4 + (v & 3)));
                            storage.fast.bias[pos] = bcache[v];
                        }
                        prefix += n;
                    }
                }
                __syncwarp();
                if (__builtin_expect(prefix >= Topk && prefix <= 32, 1)) {
                    const uint2 item = lane < prefix ? storage.fast.cands[lane] : make_uint2(0u, 0xffffffffu);
                    const int exp_id = int(item.y);
                    const float sc = lane < prefix ? sqrt_softplus(__uint_as_float(item.x)) : 0.0f;
                    const float rk = lane < prefix ? (sc + storage.fast.bias[lane]) : kNegInf;
                    uint32_t key = (rk > kNegInf) ? ordered_score_key(rk) : 0x007fffffu;
                    const uint32_t loc = lane < prefix ? ((uint32_t(exp_id) << 5) | uint32_t(lane)) : 0xffffffffu;
                    int selected = -1, sel_lane = 0;
                    #pragma unroll
                    for (int o = 0; o < Topk; ++o) {
                        const uint32_t best = warp_max_key(key);
                        const uint32_t win = __reduce_min_sync(0xffffffffu, (key == best && key > 0x007fffffu) ? loc : 0xffffffffu);
                        if (win == 0xffffffffu) break;
                        const int src = win & 31;
                        if (lane == o) { selected = int(win >> 5); sel_lane = src; }
                        if (lane == src) key = 0x007fffffu;
                    }
                    const float chosen = __shfl_sync(0xffffffffu, sc, sel_lane);
                    device_check(store_topk_token<Topk, HasUnmapped, HasPhysicalMap, kSqrtSoftplusScore>(
                        out, token, lane, selected, (lane < Topk && selected >= 0) ? chosen : 0.0f));
                    fast_done = true;
                }
            }
        }
        if (__builtin_expect(fast_done, 1)) return;

        // Rare exact fallback: single vectorized pass into per-warp SMEM, then exact Topk selection.
        __syncwarp();
        #pragma unroll 1
        for (int w = 0; w < Waves; ++w) {
            const int e4 = w * 128 + lane * 4;
            const float4 b4 = load_bias4(bias, e4);
            const float4 v4 = load_reduced4<E, S>(scratch, token, e4);
            const float vs[4] = {v4.x, v4.y, v4.z, v4.w}, bs[4] = {b4.x, b4.y, b4.z, b4.w};
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                device_check(is_finite_f32(vs[r]));
                const float sc = sqrt_softplus(vs[r]);
                const float rk = sc + bs[r];
                storage.fb.sc[e4 + r] = sc;
                storage.fb.key[e4 + r] = (rk > kNegInf) ? ordered_score_key(rk) : 0x007fffffu;
            }
        }
        __syncwarp();
        int selected = -1;
        float selected_score = 0.0f;
        #pragma unroll 1
        for (int o = 0; o < Topk; ++o) {
            uint32_t local_best = 0x007fffffu;
            int local_exp = -1;
            #pragma unroll 1
            for (int e = lane; e < E; e += 32) {
                const uint32_t k = storage.fb.key[e];
                if (k > local_best || (k == local_best && k > 0x007fffffu && (local_exp < 0 || e < local_exp))) {
                    local_best = k;
                    local_exp = e;
                }
            }
            const uint32_t wmax = warp_max_key(local_best);
            const uint32_t loc = (local_best == wmax && wmax > 0x007fffffu && local_exp >= 0)
                ? ((uint32_t(local_exp) << 5) | uint32_t(lane)) : 0xffffffffu;
            const uint32_t win = __reduce_min_sync(0xffffffffu, loc);
            if (win == 0xffffffffu) break;
            const int win_exp = int(win >> 5);
            if (lane == 0) storage.fb.key[win_exp] = 0x007fffffu;
            __syncwarp();
            if (lane == o) { selected = win_exp; selected_score = storage.fb.sc[win_exp]; }
        }
        device_check(store_topk_token<Topk, HasUnmapped, HasPhysicalMap, kSqrtSoftplusScore>(
            out, token, lane, selected, selected_score));
        return;
    }

    // Sigmoid or Softmax: reuse shared warp-level sort-merge Top-K and epilogue store.
    constexpr bool NeedFullScores = (Score == kSigmoidScore) || HasBias;
    constexpr bool PackedBF16 = (Score == kSoftmaxScore) && !HasBias && RoundBF16;
    float scores[NeedFullScores ? Values : 1];
    float ranks[Values];
    if constexpr (Score == kSigmoidScore) {
        static_assert(!RoundBF16);
        #pragma unroll
        for (int w = 0; w < Waves; ++w) {
            const int e4 = w * 128 + lane * 4;
            const float4 v4 = load_reduced4<E, S>(scratch, token, e4);
            const float vs[4] = {v4.x, v4.y, v4.z, v4.w};
            float4 b4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if constexpr (HasBias) b4 = load_bias4(bias, e4);
            const float bs[4] = {b4.x, b4.y, b4.z, b4.w};
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                device_check(vs[r] == vs[r]);
                const float sc = gate_score<kSigmoidScore>(vs[r]);
                scores[w * 4 + r] = sc;
                const float rk = HasBias ? (sc + bs[r]) : sc;
                ranks[w * 4 + r] = (rk > kNegInf) ? rk : kNegInf;
            }
        }
    } else {
        float vals[Values];
        #pragma unroll
        for (int w = 0; w < Waves; ++w) {
            const float4 v4 = load_reduced4<E, S>(scratch, token, w * 128 + lane * 4);
            vals[w * 4 + 0] = v4.x; vals[w * 4 + 1] = v4.y; vals[w * 4 + 2] = v4.z; vals[w * 4 + 3] = v4.w;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if constexpr (RoundBF16) vals[w * 4 + r] = round_to_bf16_rn(vals[w * 4 + r]);
                device_check(is_finite_f32(vals[w * 4 + r]));
            }
        }
        if constexpr (HasBias) {
            warp_softmax<Values>(vals, lane, E);
            #pragma unroll
            for (int w = 0; w < Waves; ++w) {
                const float4 b4 = load_bias4(bias, w * 128 + lane * 4);
                const float bs[4] = {b4.x, b4.y, b4.z, b4.w};
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    scores[w * 4 + r] = vals[w * 4 + r];
                    const float rk = vals[w * 4 + r] + bs[r];
                    ranks[w * 4 + r] = (rk > kNegInf) ? rk : kNegInf;
                }
            }
        } else {
            #pragma unroll
            for (int v = 0; v < Values; ++v) ranks[v] = vals[v];
        }
    }

    int selected = -1;
    const float sel_logit = select_merge_topk<Waves, Topk, false, !NeedFullScores, RoundBF16, PackedBF16>(ranks, selected);
    float sel_sc = 0.0f;
    if constexpr (NeedFullScores)
        sel_sc = select_warp_expert_value<Waves>(scores, selected);
    else
        sel_sc = topk_softmax_exp<Topk>(sel_logit, lane);
    device_check(store_topk_token<Topk, HasUnmapped, HasPhysicalMap, Score>(out, token, lane, selected, sel_sc));
}

} // namespace mega_gate_twopass
} // namespace deep_gemm
