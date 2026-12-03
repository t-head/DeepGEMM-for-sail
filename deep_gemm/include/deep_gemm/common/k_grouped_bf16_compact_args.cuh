#pragma once

#include <cstdint>

namespace deep_gemm {

struct KGroupedCompactGemmArgs {
    const void* a_ptr;
    const void* b_ptr;
    void* c_ptr;
    const int32_t* grouped_layout;
    const void* source_c_ptr;
    int32_t k_capacity;
};

}  // namespace deep_gemm
