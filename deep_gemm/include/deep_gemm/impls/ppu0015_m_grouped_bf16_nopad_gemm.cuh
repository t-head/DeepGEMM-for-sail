#pragma once

#include <deep_gemm/impls/bf16_buffered_output.cuh>
#include <deep_gemm/scheduler/m_grouped_nopad_scheduler.cuh>

namespace deep_gemm {

template <bool AlignedN, bool TransposeWeight>
__device__ __forceinline__ void expert_projection_tile(const cutlass::bfloat16_t* dy, const int64_t* weights,
                                                 cutlass::bfloat16_t* dx, const int* ends,
                                                 int groups, int m, int n, int k, char* shared) {
    using Tag = cutlass::platform::integral_constant<GemmType, GemmType::Normal>;
    // Forward reads [N,K] and input gradients read [K,N] from the same weight.
    using Kernel = BF16GemmCuteFreeKernel<256, 256, 64, 64, 64, 64, 3, true, true, AlignedN, true,
                                          Tag, cutlass::bfloat16_t, 1, true, false, false, false, !TransposeWeight>;
    const int warp = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0);
    MGroupedNopadScheduler scheduler{ends, weights, groups, m, (n + 255) / 256};
    auto advance = [&](typename Kernel::Params& p, int& row, int& col) {
        int start;
        int64_t weight;
        if (!scheduler.fetch_next_work(row, col, start, p.M, weight)) return false;
        p.ptr_A = dy + int64_t(start) * k;
        p.ptr_B = reinterpret_cast<const cutlass::bfloat16_t*>(weight);
        p.ptr_D = dx + int64_t(start) * n;
        return true;
    };
    const int ldb = TransposeWeight ? k : n;
    typename Kernel::Params p{dy, nullptr, dx, m, n, k, k, ldb, n, {}};
    using Loop = typename Kernel::Mainloop;
    auto operands = [&]() { return typename Loop::Params{p.ptr_A, p.ptr_B, p.M, n, k, k, ldb}; };
    int row = 0, col = 0;
    bool valid = advance(p, row, col);
    // Overlap the next tile’s operand copies with the current tile stores.
    auto prime = [&](int r, int c) {
        const auto args = operands();
        #pragma unroll
        for (int stage = 0; stage < 3; ++stage) {
            if (warp == 0)
                Loop::load_ab(Loop::a_slot(shared, stage), Loop::b_slot(shared, stage), args, r, c, stage * 64);
            cutlass::arch::cp_async_fence();
        }
    };
    if (valid) prime(row, col);
    while (valid) {
        typename Kernel::Accumulator acc = {};
        Loop::template run<typename Loop::NoProgress, 3>(operands(), shared, warp, warp / 4, warp % 4, 0, row, col, acc);
        int next_row = 0, next_col = 0;
        auto* dst = p.ptr_D;
        const int rows = p.M;
        valid = advance(p, next_row, next_col);
        if (valid) prime(next_row, next_col);
        using Store = BufferedBf16Epilogue<64, false>;
        __shared__ __align__(128) char scratch[16 * Store::kWarpBytes];
        Store::template store<true, !AlignedN>(scratch + warp * Store::kWarpBytes,
                                               row, col, warp / 4, warp % 4, threadIdx.x % 32, dst, n, rows, n, acc);
        if (warp == 0) asm volatile("ppu.bar.sync %0, %1;" :: "r"(10), "r"(512) : "memory");
        else asm volatile("ppu.bar.arrive %0, %1;" :: "r"(10), "r"(512) : "memory");
        row = next_row;
        col = next_col;
    }
}

template <bool TransposeWeight>
__device__ __forceinline__ void run_expert_projection(const cutlass::bfloat16_t* dy, const int64_t* weights,
                                                 cutlass::bfloat16_t* dx, const int* ends,
                                                 int groups, int m, int n, int k, char* shared) {
    if (n % 256 == 0)
        expert_projection_tile<true, TransposeWeight>(dy, weights, dx, ends, groups, m, n, k, shared);
    else
        expert_projection_tile<false, TransposeWeight>(dy, weights, dx, ends, groups, m, n, k, shared);
}

}  // namespace deep_gemm
