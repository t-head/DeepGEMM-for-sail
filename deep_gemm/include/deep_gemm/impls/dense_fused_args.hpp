#pragma once
#include <stdint.h>

namespace deep_gemm::dense_fused {
struct RepackArgs {
    const uint8_t* input;
    uint8_t* output;
    int rows, k;
};
}  // namespace deep_gemm::dense_fused
