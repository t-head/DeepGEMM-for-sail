#pragma once

#include <deep_gemm/scheduler/densegemm_scheduler_cutlass3.cuh>

namespace deep_gemm::kernel {

// Actual by-value launch ABI, shared by the host launcher and the JIT kernel.
// A[M,K], B[N,K], D[M,N] and optional independent C[M,N] are row-major.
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

} // namespace deep_gemm::kernel
