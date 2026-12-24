#pragma once

#include <deep_gemm/impls/ppu0015_bf16_gemm_cute_free.cuh>

namespace deep_gemm {

// Walk wide NT grids by column and carry complete K rings across tiles.
template <int N, int K, int Stages,
          class Base = BF16GemmCuteFreeKernel<256, 256, 64, 64, 64, 64, Stages, true, true, true, true,
              cutlass::platform::integral_constant<GemmType, GemmType::Normal>>>
struct Bf16WideNtKernel : Base {
    using Loop = typename Base::Mainloop;
    using Params = typename Base::Params;
    static constexpr int BM = 256, BN = 256, BK = 64, count = K / BK;
    static_assert(N % BN == 0 && K % (BK * Stages) == 0 && count >= 2 * Stages);

    __device__ void operator()(const Params& p, char* smem) {
        auto order = p.scheduler;
        order.shape_m = p.N;
        order.shape_n = p.M;
        DenseGemmScheduler<BN, BM> scheduler(order);
        uint32_t m, n;
        if (!scheduler.fetch_next_work(n, m)) return;
        const int warp = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0);
        const int wm = warp / Base::kWarpsN, wn = warp % Base::kWarpsN;
        typename Loop::Params args{p.ptr_A, p.ptr_B, p.M, p.N, p.K, p.lda, p.ldb};
        Loop::issue_prologue(args, smem, warp, m * BM, n * BN, Stages, 0);
        cutlass::arch::cp_async_wait<Stages - 1>();
        __syncthreads();
        uint32_t a[2][Base::kMmasPerWarpM][4], b[2][Base::kMmasPerWarpN][4];
        bool ready = false;
        for (;;) {
            const int row = m * BM, col = n * BN;
            const bool more = scheduler.fetch_next_work(n, m);
            typename Base::Accumulator acc = {};
            auto step = [&](int g, int s) __attribute__((always_inline)) {
                const int load = g + Stages;
                const bool carry = load >= count;
                const int producer = warp ^ (s & 1);
                Loop::mma_tile(s, wm, wn, 0, smem, acc, producer, !carry || more,
                               Loop::a_slot(smem, s), Loop::b_slot(smem, s),
                               args, carry ? int(m) * BM : row, carry ? int(n) * BN : col,
                               (carry ? load - count : load) * BK, ready, (s + 1) % Stages, a, b);
                ready = true;
            };
            // Full rings start at slot zero. Peel the first and last ring.
            #pragma unroll
            for (int j = 0; j < Stages; ++j) step(j, j);
            #pragma unroll 2
            for (int j = Stages; j < count - Stages; ++j) step(j, j % Stages);
            #pragma unroll
            for (int j = 0; j < Stages; ++j) step(count - Stages + j, j);
            Base::Epilogue::template store_with_c<false>(
                row, col, wm, wn, threadIdx.x % 32, p.ptr_D, p.ldd, p.M, p.N, acc);
            if (!more) break;
        }
    }
};

} // namespace deep_gemm
