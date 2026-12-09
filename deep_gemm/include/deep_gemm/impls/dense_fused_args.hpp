#pragma once
#include <stdint.h>

namespace deep_gemm::dense_fused {
struct RowArgs {
    const float* product;
    const void* bias;
    const void* gamma;
    void* residual;
    void* out;
};

}  // namespace deep_gemm::dense_fused
