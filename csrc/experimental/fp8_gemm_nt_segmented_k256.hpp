#pragma once

#include "../jit_kernels/impls/dense_fused.hpp"

namespace deep_gemm::dense_fused {

static void fp8_gemm_nt_segmented_k256(const Pair& a, const Pair& b, const Tensor& d) {
    raw_gemm(a, b, d, std::nullopt, Recipe{1, 1, 32}, std::nullopt, std::nullopt, true);
}
}  // namespace deep_gemm::dense_fused
