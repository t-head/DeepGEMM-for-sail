#pragma once

#include <deep_gemm/common/types.cuh>
#include <cute/int_tuple.hpp>
#include <cutlass/numeric_types.h>

namespace deep_gemm {

// Blockwise output uses packed UE8M0 SFD; channelwise output uses FP32 row scales.
template <class ThreadParams, class ElementD = cutlass::float_e4m3_t>
struct PPUStoreCDArguments {
    ThreadParams callback{};
    const cutlass::bfloat16_t* ptr_C = nullptr;
    cute::Stride<int64_t, cute::Int<1>, int64_t> dC{};
    ElementD* ptr_D = nullptr;
    cute::Stride<int64_t, cute::Int<1>, int64_t> dD{};
    EpilogueOperatorArgs epilogue_args{};
    int batch_idx = 0;
};

} // namespace deep_gemm
