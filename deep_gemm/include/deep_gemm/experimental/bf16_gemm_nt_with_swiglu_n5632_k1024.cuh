#pragma once

#include <deep_gemm/experimental/bf16_gemm_nt_with_add_norm_n1024_k2816.cuh>

namespace deep_gemm::dense_fused {

__device__ void swiglu(RowArgs p) {
    const int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
    const auto row = idx / 2816;
    const auto gate = p.product[row * 5632 + idx % 2816];
    const auto up = p.product[row * 5632 + idx % 2816 + 2816];
    static_cast<BF16*>(p.out)[idx] = BF16((gate * __ppu_sgmdf(gate)) * up);
}

__device__ void vector_swiglu(RowArgs p) {
    const int64_t row = blockIdx.x;
    for (int col = threadIdx.x + blockIdx.y*blockDim.x; col < 704; col += blockDim.x*gridDim.y) {
        const auto gate = reinterpret_cast<const F32x4*>(p.product)[row*1408+col];
        const auto up = reinterpret_cast<const F32x4*>(p.product)[row*1408+704+col];
        BF16x4 out;
        #pragma unroll
        for (int v=0; v<4; ++v) out[v] = BF16((gate[v]*__ppu_sgmdf(gate[v]))*up[v]);
        static_cast<BF16x4*>(p.out)[row*704+col] = out;
    }
}

}  // namespace deep_gemm::dense_fused
