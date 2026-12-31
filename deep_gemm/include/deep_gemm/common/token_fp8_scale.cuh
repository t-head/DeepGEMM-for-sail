#pragma once

#include <hggc_runtime.h>

namespace deep_gemm {

// The activation and its FP32 dequantization scale must use the same divisor.
__device__ __forceinline__ void compute_token_fp8_scale(float maximum, float& scale, float& inverse) {
#if DG_DSV41_DENSE_POW2
    const float raw = fmaxf(maximum, 1e-4f) * (1.0f / 448.0f);
    scale = __uint_as_float((__float_as_uint(raw) + 0x7fffffu) & 0xff800000u);
    inverse = __fdividef(1.0f, scale);
#else
    const float amax = fmaxf(maximum, 1e-10f);
    scale = amax * (1.0f / 448.0f);
    inverse = __fdividef(448.0f, amax);
#endif
}

} // namespace deep_gemm
