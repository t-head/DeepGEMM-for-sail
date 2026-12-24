#pragma once

#include <deep_gemm/impls/ppu0015_bf16_gemm_cute_free.cuh>

namespace deep_gemm {

// Each expert owns [floor(start/256)+g, floor(end/256)+g+1) tile IDs.
// This leaves at most one unused tile per expert and needs no host routing read.
template <bool AlignedN, bool TransposeWeight>
__device__ __forceinline__ void expert_projection_tile(const cutlass::bfloat16_t* dy, const int64_t* weights,
                                                 cutlass::bfloat16_t* dx, const int* ends,
                                                 int groups, int m, int n, int k, char* shared) {
    using Tag = cutlass::platform::integral_constant<GemmType, GemmType::Normal>;
    // Forward reads [N,K] and input gradients read [K,N] from the same weight.
    using Kernel = BF16GemmCuteFreeKernel<256, 256, 64, 64, 64, 64, 3, true, false, AlignedN, true,
                                          Tag, cutlass::bfloat16_t, 1, true, false, false, false, !TransposeWeight>;
    const int tile = blockIdx.x;
    int lo = 0, hi = groups;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (ends[mid] / 256 + mid < tile)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo == groups) return;
    const int start = lo ? ends[lo - 1] : 0;
    const int end = ends[lo];
    if (start < 0 || end < start || end > m) {
        asm("ppu.trap;");
        return;
    }
    const int row = (tile - lo - start / 256) * 256;
    if (row >= end - start) return;
    const int col = blockIdx.y * 256;
    const auto* weight = reinterpret_cast<const cutlass::bfloat16_t*>(weights[lo]);
    const int ldb = TransposeWeight ? k : n;
    typename Kernel::Params p{dy + int64_t(start) * k, weight, dx + int64_t(start) * n,
                              end - start, n, k, k, ldb, n, {}};
    typename Kernel::Mainloop::Params inputs{p.ptr_A, p.ptr_B, p.M, n, k, k, ldb};
    const int warp = threadIdx.x / 32;
    typename Kernel::Accumulator acc = {};
    Kernel::Mainloop::run(inputs, shared, warp, warp / 4, warp % 4, 0, row, col, acc);
    Kernel::finish_tile(p, nullptr, shared, row, col, warp / 4, warp % 4, 0, threadIdx.x % 32, acc);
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
