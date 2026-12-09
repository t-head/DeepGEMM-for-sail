#pragma once
#include <cutlass/bfloat16.h>
#include <cutlass/array.h>
#include <deep_gemm/cute_free/arch/ppu_common.cuh>
#include <deep_gemm/impls/dense_fused_args.hpp>

namespace deep_gemm::dense_fused {
using BF16 = cutlass::bfloat16_t;

}  // namespace deep_gemm::dense_fused
