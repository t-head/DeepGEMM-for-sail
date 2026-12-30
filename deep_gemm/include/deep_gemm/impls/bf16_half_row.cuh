#pragma once

#include <deep_gemm/impls/ppu0015_bf16_gemm_cute_free.cuh>

namespace deep_gemm {

template <class Full>
struct Bf16HalfRow : Full {
  using Params = typename Full::Params;
  using Tag = cutlass::platform::integral_constant<GemmType, GemmType::Normal>;
  using Tail = BF16GemmCuteFreeKernel<128, 256, 64, 32, 64, 64, 4, true, false, true, true, Tag>;
  static_assert(Tail::MaxThreadsPerBlock == Full::MaxThreadsPerBlock);
  static_assert(Tail::SharedStorageSize <= Full::SharedStorageSize);
  static_assert(Tail::kWarpsK == 1 && Tail::kWarpsN == 4);

  __device__ void operator()(Params const& p, char* smem) {
    // Complete pairs use the original loop with exactly the same global offsets.
    const int first = (p.M / 256) * 256;
    Params prefix = p;
    prefix.scheduler.shape_m = first;
    Full::run(prefix, smem, nullptr);

    // The scheduler enumerates the unpaired row linearly. It fits one wave.
    const unsigned cols = p.N / 256;
    const unsigned start = ((first / 256) * cols) % gridDim.x;
    const unsigned col = (blockIdx.x + gridDim.x - start) % gridDim.x;
    if (col >= cols) return;
    __syncthreads();  // All readers must retire before the new A/B scratch layout.
    const int warp = __shfl_sync(0xFFFFFFFFU, threadIdx.x / 32, 0);
    const int wr = warp / 4, wc = warp % 4;
    typename Tail::Mainloop::Params ml{p.ptr_A, p.ptr_B, p.M, p.N, p.K, p.lda, p.ldb};
    typename Tail::Accumulator acc = {};
    Tail::Mainloop::run(ml, smem, warp, wr, wc, 0, first, int(col) * 256, acc);
    Tail::finish_tile(p, nullptr, smem, first, int(col) * 256, wr, wc, 0, threadIdx.x % 32, acc);
  }
};

} // namespace deep_gemm
