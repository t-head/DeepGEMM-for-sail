#pragma once

#include "../jit_kernels/impls/dense_fused.hpp"

namespace deep_gemm::dense_fused {

// a and b are (FP8 E4M3FN data, packed MN-major UE8M0 scales) pairs.
// A has shape [M, S, 256] with a 384-byte segment stride. B has shape [N, K]
// with contiguous K, where K = S * 256. Write the scaled A * B^T into the
// preallocated BF16 output d of shape [M, N].
static void fp8_gemm_nt_segmented_k256(const Pair& a, const Pair& b, const Tensor& d) {
    // raw_gemm validates the operands and dispatches the quantized GEMM.
    // Pass no C addend. The shared recipe {A rows, B rows, K elements} assigns
    // one scale per row and per 32 K elements to each operand. Leave both
    // per-operand recipes unset and enable the segmented A layout with true.
    raw_gemm(a, b, d, std::nullopt, Recipe{1, 1, 32}, std::nullopt, std::nullopt, true);
}
}  // namespace deep_gemm::dense_fused
