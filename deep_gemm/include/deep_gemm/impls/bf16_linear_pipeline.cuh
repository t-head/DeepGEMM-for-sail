#pragma once

#include <deep_gemm/cute_free/mainloop/bf16_linear.cuh>

namespace deep_gemm {

// Native short projections accumulate even and odd 64-element K tiles separately.
template<class Atom>
struct InterleavedLoad : Atom {
    using T = cutlass::bfloat16_t;
    static __device__ __forceinline__ void load(T* dst, const T* src, int rows, int ld, int pos, int k) {
        Atom::load(dst, src, rows, ld, pos, k * 2);
    }
};

template <bool NT, int BN, int WN, int Stages = 4, bool AlignedN = true, class Params>
static __device__ __forceinline__ void linear_split_k(const Params& p, char* smem, int panel = -1) {
    using T = cutlass::bfloat16_t;
    using Tile = LinearTile<64, BN, 64, 16, WN, 64, Stages, true, false, AlignedN, true,
        cutlass::platform::integral_constant<GemmType, GemmType::Normal>, T, 1, false, false, false, false, !NT, 1, 1>;
    using Loop = mainloop::LinearMainloop<T, InterleavedLoad<typename Tile::G2SAtomA>,
        InterleavedLoad<typename Tile::G2SAtomB>, typename Tile::S2RAtomA, typename Tile::S2RAtomB,
        typename Tile::MmaAtom, 64, BN, 64, 16, WN, 64, Stages, true, false>;
    const int warp = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0);
    const int row = warp / (BN / WN), col = warp % (BN / WN), n = (panel < 0 ? int(blockIdx.x) : panel) * BN;
    typename Loop::Params even{p.ptr_A, p.ptr_B, p.M, p.N, p.K / 2, p.lda, p.ldb};
    typename Loop::Params odd{p.ptr_A + 64, p.ptr_B + (NT ? 64 : 64 * p.N), p.M, p.N, p.K / 2, p.lda, p.ldb};
    typename Tile::Accumulator a{}, b{};
    Loop::run(even, smem, warp, row, col, 0, 0, n, a);
    Loop::run(odd, smem, warp, row, col, 0, 0, n, b);
    #pragma unroll
    for (int i = 0; i < WN / 16; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) a[0][i][j] += b[0][i][j];
    Tile::Epilogue::template store_with_c<false>(0, n, row, col, threadIdx.x % 32, p.ptr_D, p.N, p.M, p.N, a);
}

// Visit two adjacent column tiles before advancing along M. This keeps
// two panels of the weight matrix hot across the persistent grid.
struct ColumnPairScheduler : DenseGemmScheduler<256, 256, 1> {
    using DenseGemmScheduler::DenseGemmScheduler;

    __device__ __forceinline__ bool fetch_next_work(uint32_t& mb, uint32_t& nb) {
        const uint32_t idx = current_iter++ * gridDim.x + blockIdx.x;
        if (idx >= num_blocks) return false;
        locate(idx, mb, nb);
        return true;
    }

    __device__ __forceinline__ void locate(uint32_t idx, uint32_t& mb, uint32_t& nb) const {
        const uint32_t first = idx / (2 * num_aligned_m_blocks) * 2;
        const uint32_t local = idx - first * num_aligned_m_blocks;
        const uint32_t cols = min(2u, num_n_blocks - first);
        mb = local / cols;
        nb = first + local % cols;
    }
};

// Forward and dX use whole rings. For dW the reduction length is the token count.
// The last loads fetch the next output tile. Its first register fragments
// stay live across the store, so the main loop only drains once per CTA.
template <class Kernel, bool WithBias, bool VectorStore, bool Compact = false, bool Fold = false,
          bool Interleave = false, int OddStageWarp = 0,
          mainloop::CopyOrder Order = mainloop::CopyOrder::Default, int stages = 4, int LastSteps = 4>
struct LinearPipeline {
    using Loop = typename Kernel::Mainloop;
    using Epilogue = typename Kernel::Epilogue;
    using Params = typename Kernel::CommonParams;
    using Element = cutlass::bfloat16_t;
    using Fragment = uint32_t[2][4][4];
    using Accumulator = float[4][4][8];
    static_assert(stages >= 2 && stages <= 4);

    static __device__ __forceinline__ void step(
            const typename Loop::Params& q, char* smem, int warp, int stage, int m, int n, int k,
            Accumulator& acc, Fragment& a, Fragment& b, bool ready, bool load,
            bool first_done = false, bool defer_last = false) {
        // Rotate only the copy issuer. MMA coordinates and async group order stay fixed.
        const int issuer = (stage & 1) * OddStageWarp;
        Loop::template mma_tile<Interleave, Order>(stage, warp / 4, warp % 4, 0, smem, acc, warp ^ issuer, load,
            Loop::a_slot(smem, stage), Loop::b_slot(smem, stage), q, m, n, k, ready,
            (stage + 1) % stages, a, b, first_done, defer_last);
    }

    template <bool PartialRing = false, bool Unroll = false, bool OneRing = false, bool SingleTile = false, class Scheduler>
    static __device__ __forceinline__ void run(const Params& p, const Element* bias, char* smem,
                                               Scheduler scheduler) {
        const int raw = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0);
        const int warp = [&] {
            if constexpr (Compact && !PartialRing) return Scheduler::map_warp(raw);
            return raw;
        }();
        const int lane = threadIdx.x % 32;
        typename Loop::Params q{p.ptr_A, p.ptr_B, p.M, p.N, p.K, p.lda, p.ldb};
        uint32_t mb = 0, nb = 0;
        if (!scheduler.fetch_next_work(mb, nb)) return;
        int m = mb * 256, n = nb * 256;
        static_assert(!SingleTile || (OneRing && stages == 2));
        auto ahead = scheduler;
        uint32_t look_m = mb, look_n = nb;
        if constexpr (SingleTile) ahead.fetch_next_work(look_m, look_n);
        #pragma unroll
        for (int s = 0; s < stages; ++s) {
            if (warp == 0) {
                Kernel::G2SAtomA::load(Loop::a_slot(smem, s), p.ptr_A, p.M, p.lda, SingleTile && s ? look_m * 256 : m, SingleTile ? 0 : s * 64);
                Kernel::G2SAtomB::load(Loop::b_slot(smem, s), p.ptr_B, p.N, p.ldb, SingleTile && s ? look_n * 256 : n, SingleTile ? 0 : s * 64);
            }
            cutlass::arch::cp_async_fence();
        }
        cutlass::arch::cp_async_wait<stages - 1>();
        __syncthreads();
        Fragment a, b;
        bool first = true;
        int cursor = 0;
        static_assert(!PartialRing || Compact);
        static_assert(OneRing || stages != 3, "Only a single ring can have three stages");
        static_assert(!Fold || Loop::kUseKPairUnroll);
        Accumulator acc = {};
        for (;;) {
            const bool more = scheduler.fetch_next_work(mb, nb);
            const int next_m = mb * 256, next_n = nb * 256;
            typename Epilogue::BiasPairs pairs;
            if constexpr (WithBias)
                Epilogue::load_row_bias(bias, n, warp % 4, lane, pairs);
            if constexpr (SingleTile) {
                // Two slots rotate between consecutive dW tiles with a single K slice.
                const bool load = more && ahead.fetch_next_work(look_m, look_n);
                step(q, smem, warp, cursor, look_m * 256, look_n * 256, 0,
                     acc, a, b, !first, load, !first, true);
                cursor ^= 1;
            } else if constexpr (Compact) {
                static_assert(!WithBias && Fold);
                // A partial ring rotates the first slot of the next output tile.
                // For K <= 256 the prologue covers the entire reduction. Refill
                // slot zero from the next output tile. The tensor loads zero-fill K tails.
                const int end = OneRing ? stages : PartialRing ? (p.K + 63) / 64 : p.K / 64;
                if constexpr (OneRing)
                    step(q, smem, warp, cursor, next_m, next_n, 0, acc, a, b, !first, more, !first);
                else
                    step(q, smem, warp, cursor, m, n, stages * 64, acc, a, b, !first, true, !first);
                if constexpr (Unroll) {
                    static_assert(!PartialRing);
                    #pragma unroll
                    for (int s = 1; s < stages; ++s)
                        step(q, smem, warp, s, m, n, (s + stages) * 64, acc, a, b, true, true);
                    #pragma unroll 1
                    for (int t = stages; t < end - stages; t += stages) {
                        #pragma unroll
                        for (int s = 0; s < stages; ++s)
                            step(q, smem, warp, s, m, n, (t + s + stages) * 64, acc, a, b, true, true);
                    }
                    #pragma unroll
                    for (int s = 0; s < stages - 1; ++s)
                        step(q, smem, warp, s, next_m, next_n, s * 64, acc, a, b, true, more);
                } else if constexpr (OneRing) {
                    #pragma unroll
                    for (int s = 1; s < stages - 1; ++s)
                        step(q, smem, warp, s, next_m, next_n, s * 64, acc, a, b, true, more);
                } else {
                    #pragma unroll 1
                    for (int t = cursor + 1; t < cursor + end - 1; ++t) {
                        const int j = t - cursor;
                        const bool next = j + stages >= end;
                        const int slot = t & (stages - 1);
                        step(q, smem, warp, slot, next ? next_m : m, next ? next_n : n,
                             (j + stages - (next ? end : 0)) * 64, acc, a, b, true, !next || more);
                    }
                }
                const int last = PartialRing && !OneRing ? (cursor + end - 1) & (stages - 1) : stages - 1;
                if constexpr (LastSteps == 4) {
                    step(q, smem, warp, last, next_m, next_n,
                         (stages - 1) * 64, acc, a, b, true, more, false, true);
                } else {
                    // Keep the last valid fragment for the fused dW store.
                    static_assert(PartialRing && LastSteps > 0 && LastSteps < 4);
                    const int row = warp / 4, col = warp % 4;
                    if constexpr (LastSteps == 1) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                a[1][i][j] = a[0][i][j];
                                b[1][i][j] = b[0][i][j];
                            }
                        }
                    } else {
                        Loop::template prefetch_stage<Order, 1>(smem, last, row, col, a[1], b[1]);
                        Loop::template mma_range<0, 16>(acc, a[0], b[0]);
                        if constexpr (LastSteps == 3) {
                            Loop::template mma_range<0, 16>(acc, a[1], b[1]);
                            Loop::template prefetch_stage<Order, 2>(smem, last, row, col, a[1], b[1]);
                        }
                    }
                    Loop::template issue_g2s_and_wait<Order>(warp, more,
                        Loop::a_slot(smem, last), Loop::b_slot(smem, last), q,
                        next_m, next_n, (stages - 1) * 64);
                    Loop::template prefetch_stage<Order>(smem, (last + 1) % stages, row, col, a[0], b[0]);
                }
                if constexpr (PartialRing && !OneRing)
                    cursor = (cursor + end) & (stages - 1);
            } else {
                if constexpr (Fold) {
                    #pragma unroll
                    for (int s = 0; s < stages; ++s)
                        step(q, smem, warp, s, m, n, (s + stages) * 64, acc, a, b,
                             !first || s, true, !first && s == 0);
                }
                #pragma unroll 1
                for (int j = Fold ? stages : 0; j < p.K / 64 - stages; j += stages) {
                    #pragma unroll
                    for (int s = 0; s < stages; ++s)
                        step(q, smem, warp, s, m, n, (j + s + stages) * 64,
                             acc, a, b, !first || j || s, true);
                }
                #pragma unroll
                for (int s = 0; s < stages; ++s)
                    step(q, smem, warp, s, next_m, next_n, s * 64, acc, a, b, true, more, false, Fold && s == stages - 1);
            }
            if constexpr (Fold) {
                using Row = epilogue::Epilogue<Element, typename Epilogue::CLayout, 16, 64, true, true, /*Linear=*/true>;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if constexpr (Order == mainloop::CopyOrder::SplitWeight) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            mma::Bf16MmaAtom::mma(acc[i][j], a[0][i], b[0][j], acc[i][j]);
                        if (i == 3) {
                            Loop::prefetch_stage(smem, 0, warp / 4, warp % 4, a[0], b[0]);
                        }
                    }
                    float strip[1][4][8];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        mma::Bf16MmaAtom::mma(strip[0][j], a[1][i], b[1][j], acc[i][j]);
                    if constexpr (WithBias)
                        Row::add_row_bias(pairs, strip);
                    Row::template store_bf16_vector<WithBias>(
                        m + i * 16, n, warp / 4 * 4, warp % 4, lane, p.ptr_D, p.N, p.M, strip);
                    if constexpr (Order != mainloop::CopyOrder::SplitWeight) {
                        float zero[8] = {};
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            mma::Bf16MmaAtom::mma(acc[i][j], a[0][i], b[0][j], zero);
                    }
                }
                if constexpr (Order == mainloop::CopyOrder::SplitWeight) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float zero[8] = {};
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            mma::Bf16MmaAtom::mma(acc[i][j], a[0][i], b[0][j], zero);
                    }
                }
            } else {
                if constexpr (WithBias)
                    Epilogue::add_row_bias(pairs, acc);
                if constexpr (VectorStore)
                    Epilogue::store_bf16_vector(m, n, warp / 4, warp % 4, lane, p.ptr_D, p.N, p.M, acc);
                else
                    Epilogue::store(m, n, warp / 4, warp % 4, lane, p.ptr_D, p.N, p.M, p.N, acc);
                #pragma unroll
                for (auto& strip : acc)
                    for (auto& atom : strip)
                        for (auto& value : atom) value = 0;
            }
            if (!more) break;
            first = false;
            m = next_m;
            n = next_n;
        }
        cutlass::arch::cp_async_wait<0>();
        __syncthreads();
    }
};

} // namespace deep_gemm
