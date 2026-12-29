#pragma once

// =============================================================================
// BF16 instance of the cute-free GEMM kernel.
//
// The pipeline / orchestration lives in the data-type-generic
// kernel::GemmKernel (deep_gemm/cute_free/kernel/gemm.cuh). This
// header only assembles the bf16 copy / mma / epilogue atoms and binds them to
// that orchestrator. To support a new data type or platform, add the
// corresponding atoms and write a thin instance header like this one.
//
// Layering (cutlass3-style, all under deep_gemm/cute_free/):
//   kernel/gemm.cuh          : generic orchestrator (prologue/mainloop/epilogue)
//   copy/*, mma/*, epilogue/*: atoms (data type / platform specific)
//   arch/*                   : low-level instruction wrappers
// =============================================================================

#include <cstdint>
#include <cutlass/bfloat16.h>
#include <deep_gemm/cute_free/copy/aiu_g2s_atom.cuh>
#include <deep_gemm/cute_free/copy/tsm_s2r_atom.cuh>
#include <deep_gemm/cute_free/mma/mma_atom.cuh>
#include <deep_gemm/cute_free/epilogue/epilogue.cuh>
#include <deep_gemm/cute_free/kernel/gemm.cuh>

namespace deep_gemm {

template <int BLOCK_M, int BLOCK_N, int BLOCK_K,
          int WARP_M, int WARP_N, int WARP_K, int STAGES,
          bool DenseS2Opt, bool OverlapPrologue, typename GemmTypeTag, typename Epilogue,
          int BCachePolicy = 1, bool NonPersistent = false, bool WithC = false,
          bool PrefetchCInPrologue = false, bool AMajorM = false, bool BMajorN = false, int SchedulerGroup = 2>
using BF16GemmWithEpilogue = kernel::GemmKernel<
    cutlass::bfloat16_t,
    copy::AiuG2SAtom<cutlass::bfloat16_t, AMajorM ? BLOCK_K : BLOCK_M, AMajorM ? BLOCK_M : BLOCK_K>,
    copy::AiuG2SAtom<cutlass::bfloat16_t, BMajorN ? BLOCK_K : BLOCK_N,
                     BMajorN ? (BLOCK_N > 64 ? (BLOCK_N + 63) / 64 * 64 : BLOCK_N) : BLOCK_K, BCachePolicy>,
    copy::TsmS2RAtom<cutlass::bfloat16_t, BLOCK_M, BLOCK_K, /*SwapLboSbo=*/false, AMajorM>,
    copy::TsmS2RAtom<cutlass::bfloat16_t, BLOCK_N, BLOCK_K, /*SwapLboSbo=*/true, BMajorN>,
    mma::Bf16MmaAtom, Epilogue,
    BLOCK_M, BLOCK_N, BLOCK_K, WARP_M, WARP_N, WARP_K, STAGES, DenseS2Opt, OverlapPrologue,
    GemmTypeTag, NonPersistent, WithC, PrefetchCInPrologue, SchedulerGroup>;

// IsAlignedN replaces the old SHAPE_N template parameter: the DenseGemm path no
// longer passes the problem shape at compile time, so the host computes
// (shape_n % block_n == 0) and hands the result in as a bool literal -- same
// convention as DenseBF16GemmCuteFreeRuntime::generate_impl. This keeps the
// epilogue's compile-time boundary-check elimination intact.
template <int BLOCK_M, int BLOCK_N, int BLOCK_K,
          int WARP_M, int WARP_N, int WARP_K, int STAGES,
          bool DenseS2Opt,
          bool OverlapPrologue,
          bool IsAlignedN,
          bool UsePackedStore,
          typename GemmTypeTag, typename ElementOutput = cutlass::bfloat16_t,
          int BCachePolicy = 1, bool NonPersistent = false, bool WithC = false,
          bool PrefetchCInPrologue = false, bool AMajorM = false, bool BMajorN = false, int SchedulerGroup = 2,
          bool WriteThrough = AMajorM && BMajorN>
using BF16GemmCuteFreeKernel = BF16GemmWithEpilogue<
    BLOCK_M, BLOCK_N, BLOCK_K, WARP_M, WARP_N, WARP_K, STAGES, DenseS2Opt, OverlapPrologue, GemmTypeTag,
    epilogue::Epilogue<ElementOutput, mma::Bf16MmaAtom::CLayout, WARP_M, WARP_N, IsAlignedN, UsePackedStore,
                       BMajorN && WARP_N == 64 && BLOCK_K == WARP_K && !WithC &&
                           (WARP_M == 64 || (WARP_M > 64 && BLOCK_M >= 256)),
                       WriteThrough>,
    BCachePolicy, NonPersistent, WithC, PrefetchCInPrologue, AMajorM, BMajorN, SchedulerGroup>;

} // namespace deep_gemm
