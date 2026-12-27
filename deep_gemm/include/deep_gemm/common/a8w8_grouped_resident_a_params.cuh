#pragma once

#include <cstdint>

namespace deep_gemm {

// Plain POD parameter block shared verbatim between host runtime and
// PPU0015 MGroupedNoPad Resident-A device kernel.
struct A8W8GroupedResidentAParams {
    const void* ptr_A;
    const void* ptr_B;
    const float* ptr_scale_A;
    const float* ptr_scale_B;
    void* ptr_D;
    int64_t ldd;
    const int32_t* grouped_layout;
};
static_assert(sizeof(A8W8GroupedResidentAParams) == 56,
              "A8W8GroupedResidentAParams must remain a 56-byte packed POD");

} // namespace deep_gemm
