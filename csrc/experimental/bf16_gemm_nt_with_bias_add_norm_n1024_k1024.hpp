#pragma once

#include "bf16_gemm_nt_with_add_norm_n1024_k2816.hpp"

namespace deep_gemm::dense_fused {

static void bf16_gemm_nt_with_bias_add_norm_n1024_k1024(const Tensor& a, const Tensor& b,
                                                          const Tensor& bias, const Tensor& gamma,
                                                          const Tensor& residual, const Tensor& d) {
    norm_project(a, b, d, residual, gamma, bias);
}
}  // namespace deep_gemm::dense_fused
