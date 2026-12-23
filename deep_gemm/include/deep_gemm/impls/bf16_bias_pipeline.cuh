#pragma once
#include <deep_gemm/impls/ppu0015_bf16_gemm_cute_free.cuh>

namespace deep_gemm::kernel {

// Apply the column vector after the final K reduction and before converting to the output dtype.
template <typename E>
__device__ __forceinline__ void add_row_bias(
      int n_offset, int warp_col, int lane, int max_col, const typename E::ElementOutput* bias,
      float (&accum)[E::kMmasPerWarpM][E::kMmasPerWarpN][E::kAccumPerThread]) {
    const int first = n_offset + warp_col * (E::kMmasPerWarpN * E::kMmaN) + (lane % E::kThreadsCol) * E::kColsPerThread;
    #pragma unroll
    for (int ni = 0; ni < E::kMmasPerWarpN; ++ni) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col = first + ni * E::kMmaN + (j / 2) * E::kHalfMmaN + j % 2;
        const float value = (E::kIsAlignedN || col < max_col) ? float(bias[col]) : 0.f;
        const int idx = (j / 2) * 4 + j % 2;
        #pragma unroll
        for (int mi = 0; mi < E::kMmasPerWarpM; ++mi) {
          accum[mi][ni][idx] += value;
          accum[mi][ni][idx + 2] += value;
        }
      }
    }
}

template <typename Base>
struct RowBiasEpilogue : Base {
    using Output = typename Base::ElementOutput;

    template <typename Accumulator>
    static __device__ __forceinline__ void store(
        int m, int n, int wm, int wn, int lane, Output* d, int ldd, int rows, int cols,
        Accumulator& acc, const Output* bias) {
        add_row_bias<Base>(n, wn, lane, cols, bias, acc);
        Base::store(m, n, wm, wn, lane, d, ldd, rows, cols, acc);
    }
};

template <typename Base>
struct BiasGemm : Base {
    __device__ void operator()(const typename Base::Params& p, char* smem, const typename Base::ElementOutput* bias) {
        this->run(p, smem, bias);
    }
};

// Carry the K ring across consecutive output tiles on the same CTA. The
// original mainloop preloads the first register fragment of the next panel
// before each step ends. Reuse it across the register-only epilogue too.
template <class Base, int BM, int BN, int BK, int Stages, int WideK = 0>
struct TilePipeline : Base {
    using Loop = typename Base::Mainloop;
    using Output = typename Base::ElementOutput;
    using Params = typename Base::Params;
    static_assert(Base::kWarpsK == 1);

    __device__ void operator()(const Params& p, char* smem, const Output* bias = nullptr) {
        constexpr bool columns = WideK != 0;
        static_assert(!columns || (BM == BN && WideK % (BK * Stages) == 0 && WideK >= 2 * BK * Stages));
        auto order = p.scheduler;
        if constexpr (columns) {
            order.shape_m = p.N;
            order.shape_n = p.M;
        }
        DenseGemmScheduler<BM, BN> scheduler(order);
        uint32_t m, n;
        auto fetch = [&]() { return scheduler.fetch_next_work(columns ? n : m, columns ? m : n); };
        if (!fetch()) return;
        const int warp = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0);
        const int wm = warp / Base::kWarpsN, wn = warp % Base::kWarpsN;
        const int count = columns ? WideK / BK : math::ceil_div(p.K, BK);
        typename Loop::Params args{p.ptr_A, p.ptr_B, p.M, p.N, p.K, p.lda, p.ldb};
        Loop::issue_prologue(args, smem, warp, m * BM, n * BN, Stages, 0);
        cutlass::arch::cp_async_wait<Stages - 1>();
        __syncthreads();
        int slot = 0;
        uint32_t a[2][Base::kMmasPerWarpM][4], b[2][Base::kMmasPerWarpN][4];
        bool ready = false;
        for (;;) {
            const int row = m * BM, col = n * BN;
            const bool more = fetch();
            typename Base::Accumulator acc = {};
            auto step = [&](int g, int s) __attribute__((always_inline)) {
                const int load = g + Stages;
                const bool carry = load >= count;
                const int producer = columns ? warp ^ (s & 1) : warp;
                Loop::mma_tile(s, wm, wn, 0, smem, acc, producer, !carry || more,
                               Loop::a_slot(smem, s), Loop::b_slot(smem, s),
                               args, carry ? int(m) * BM : row, carry ? int(n) * BN : col,
                               (carry ? load - count : load) * BK, ready, (s + 1) % Stages, a, b);
                ready = true;
            };
            if constexpr (columns) {
                // Full rings start at slot zero. Peel the first and last ring.
                #pragma unroll
                for (int j = 0; j < Stages; ++j) step(j, j);
                #pragma unroll 2
                for (int j = Stages; j < count - Stages; ++j) step(j, j % Stages);
                #pragma unroll
                for (int j = 0; j < Stages; ++j) step(count - Stages + j, j);
                Base::Epilogue::template store_with_c<false>(
                    row, col, wm, wn, threadIdx.x % 32, p.ptr_D, p.ldd, p.M, p.N, acc);
            } else {
                for (int g = 0; g < count; ++g) {
                    step(g, slot);
                    slot = slot + 1 == Stages ? 0 : slot + 1;
                }
                Base::finish_tile(p, bias, smem, row, col, wm, wn, 0, threadIdx.x % 32, acc);
            }
            if (!more) break;
        }
    }
};

// Only one tile per CTA. Issue the first operand transfers before loading
// column pairs. Add bias after FP32 accumulation and before conversion.
template <class Base, int BM, int BN, int BK, int Stages>
struct BiasSingleWave : Base {
    using Loop = typename Base::Mainloop;
    using Output = typename Base::ElementOutput;
    using Params = typename Base::Params;
    static_assert(Base::kWarpsK == 1);

    __device__ void operator()(const Params& p, char* smem, const Output* bias) {
        DenseGemmScheduler<BM, BN> scheduler(p.scheduler);
        uint32_t m, n;
        if (!scheduler.fetch_next_work(m, n)) return;
        const int warp = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0);
        const int wm = warp / Base::kWarpsN, wn = warp % Base::kWarpsN;

        typename Loop::Params args{p.ptr_A, p.ptr_B, p.M, p.N, p.K, p.lda, p.ldb};
        const int row = m * BM, col = n * BN, lane = threadIdx.x % 32;
        Loop::issue_prologue(args, smem, warp, row, col, 1, 0);
        constexpr int cols = Base::kMmasPerWarpN;
        static_assert(cutlass::platform::is_same_v<Output, cutlass::bfloat16_t>);
        const int first = col + wn * cols * 16 + lane % 4 * 2;
        uint32_t pairs[cols][2];
        #pragma unroll
        for (int j = 0; j < cols; ++j) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int c = first + j * 16 + h * 8;
                pairs[j][h] = (Base::Epilogue::kIsAlignedN || c < p.N)
                    ? *reinterpret_cast<const uint32_t*>(bias + c) : 0;
            }
        }
        typename Base::Accumulator acc = {};
        Loop::run(args, smem, warp, wm, wn, 0, row, col, acc);
        #pragma unroll
        for (int j = 0; j < cols; ++j) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float lo = __uint_as_float(pairs[j][h] << 16);
                const float hi = __uint_as_float(pairs[j][h] & 0xffff0000u);
                #pragma unroll
                for (int i = 0; i < Base::kMmasPerWarpM; ++i) {
                    acc[i][j][h * 4] += lo;
                    acc[i][j][h * 4 + 1] += hi;
                    acc[i][j][h * 4 + 2] += lo;
                    acc[i][j][h * 4 + 3] += hi;
                }
            }
        }
        Base::Epilogue::store(row, col, wm, wn, lane, p.ptr_D, p.ldd, p.M, p.N, acc);
    }
};
}  // namespace deep_gemm::kernel

namespace deep_gemm {

template <int BM, int BN, int BK, int WM, int WN, int WK, int Stages,
          bool S2, bool Overlap, bool Aligned, bool Packed, typename Tag,
          typename Out, int Cache, bool NonPersistent>
using BF16RowBias = kernel::BiasGemm<BF16GemmWithEpilogue<
    BM, BN, BK, WM, WN, WK, Stages, S2, Overlap, Tag,
    kernel::RowBiasEpilogue<epilogue::Epilogue<Out, mma::Bf16MmaAtom::CLayout, WM, WN, Aligned, Packed>>,
    Cache, NonPersistent>>;

template <int BM, int BN, int BK, int WM, int WN, int WK, int Stages,
          bool S2, bool Overlap, bool Aligned, bool Packed, typename Tag,
          typename Out, int Cache, bool NonPersistent>
using BF16PreloadBias = kernel::BiasSingleWave<
    BF16GemmCuteFreeKernel<BM, BN, BK, WM, WN, WK, Stages, S2, Overlap, Aligned, Packed,
                           Tag, Out, Cache, NonPersistent>,
    BM, BN, BK, Stages>;

template <int BM, int BN, int BK, int WM, int WN, int WK, int Stages,
          bool S2, bool Overlap, bool Aligned, bool Packed, typename Tag,
          typename Out, int Cache, bool NonPersistent>
using BF16StreamBias = kernel::TilePipeline<
    BF16RowBias<BM, BN, BK, WM, WN, WK, Stages, S2, Overlap, Aligned, Packed, Tag, Out, Cache, NonPersistent>,
    BM, BN, BK, Stages>;

}  // namespace deep_gemm
