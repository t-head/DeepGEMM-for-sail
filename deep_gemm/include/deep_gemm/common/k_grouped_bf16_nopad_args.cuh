#pragma once

#include <cstdint>

namespace deep_gemm {

enum class PackedWgradRows { Any, Short, Long };
inline constexpr int kPackedWgradMinRowsPerExpert = 2048;

struct KGroupedNopadGemmArgs {
    const void* a_ptr;
    const void* b_ptr;
    void* c_ptr;
    const int32_t* grouped_layout;
    const void* source_c_ptr;  // FP32 addend, or expert destination table in indirect mode.
    int32_t k_capacity;
    int32_t shape_m, shape_n, num_groups;
};

}  // namespace deep_gemm
