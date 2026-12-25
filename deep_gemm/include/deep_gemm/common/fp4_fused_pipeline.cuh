#pragma once

#include <cutlass/detail/helper_macros.hpp>

namespace deep_gemm {

// Four 16-column MMA atoms per warp form one 32-pair MXFP4 group.
CUTLASS_HOST_DEVICE constexpr bool fp4_situ_tile(int bn, int wn) {
    return (bn == 128 || bn == 256) && wn == 64;
}

} // namespace deep_gemm
