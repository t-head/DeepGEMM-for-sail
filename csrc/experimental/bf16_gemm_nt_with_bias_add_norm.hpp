/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
 * SPDX-License-Identifier: MIT
 **************************************************************************************************/

#pragma once

#include "bf16_gemm_nt_with_add_norm.hpp"

namespace deep_gemm::dense_fused {

// Adds the product of `a[M, 1024]` and transposed `b[1024, 1024]`, plus
// column-wise `bias`, to `residual[M, 1024]` in place. Writes RMSNorm of the
// rounded residual to `d[M, 1024]` using the 1024 weights in `gamma`. All
// buffers are contiguous BF16; the two writes require disjoint storage.
static void bf16_gemm_nt_with_bias_add_norm(const Tensor& a, const Tensor& b,
                                            const Tensor& bias, const Tensor& gamma,
                                            const Tensor& residual, const Tensor& d) {
    norm_project(a, b, d, residual, gamma, bias);
}
}  // namespace deep_gemm::dense_fused
