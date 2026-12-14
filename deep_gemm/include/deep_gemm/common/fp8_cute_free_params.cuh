#pragma once

#include <cstdint>

namespace deep_gemm {

// Host/device parameter block for Cute-Free FP8 E4M3 PTPC -> BF16 dense (G=1) and batched (G>=1) GEMM.
struct Fp8DenseCuteFreeParams {
  void const *ptr_A, *ptr_B;
  float const *ptr_scale_A, *ptr_scale_B;
  void* ptr_D;
  int M, N, K, G;
  int64_t stride_a_m, stride_a_g, stride_b_n, stride_b_g;
  int64_t stride_sa_m, stride_sa_g, stride_sb_n, stride_sb_g;
  int64_t stride_d_m, stride_d_g;
};

} // namespace deep_gemm
