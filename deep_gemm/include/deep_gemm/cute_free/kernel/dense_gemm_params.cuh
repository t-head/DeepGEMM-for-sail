#pragma once

#include <deep_gemm/scheduler/densegemm_scheduler_cutlass3.cuh>

namespace deep_gemm::kernel {

// Actual by-value launch ABI, shared by the host launcher and the JIT kernel.
// lda/ldb are physical row strides. C and D are row-major [M,N].
template <typename Element, typename Output, bool WithC = false>
struct DenseGemmParams {
    Element const* ptr_A;
    Element const* ptr_B;
    Output* ptr_D;
    int M, N, K;
    int lda, ldb, ldd;
    DenseGemmTileSchedulerArguments scheduler;
};

template <typename Element, typename Output>
struct DenseGemmParams<Element, Output, true> {
    DenseGemmParams<Element, Output> common;
    Output const* ptr_C;  // C has the same leading dimension as D.
};

// The tail launch carries the parent grid and subdivides only its last wave.
template <class Element>
struct DenseGemmTailParams {
    const Element *a, *b;
    Element* d;
    int m, n, k, lda, ldb, ldd;
    uint32_t start, count, rows, cols, group, reverse, split_m, split_n;
};

} // namespace deep_gemm::kernel
