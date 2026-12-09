/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
 * SPDX-License-Identifier: MIT
 **************************************************************************************************/

#pragma once

#include <deep_gemm/cute_free/epilogue/epilogue.cuh>
#include <deep_gemm/cute_free/mma/mma_atom.cuh>
#include <deep_gemm/impls/dense_fused.cuh>

namespace deep_gemm::dense_fused {

__device__ void gemm_swiglu_unaligned(SwiGLUArgs p) {
    using namespace swiglu_config;
    using Mma = mma::Bf16MmaAtom;
    using Epilogue = epilogue::Epilogue<BF16, Mma::CLayout, kMmaRows, kMmaColumns, true, false>;
    static_assert(kOutputWidth % (kMmaColumns * kWarpsPerBlock) == 0);
    static_assert(kProjectionK % Mma::kMmaK == 0);
    const int row = int(blockIdx.x) * kMmaRows;
    const int warp = threadIdx.x / kWarpThreads, lane = threadIdx.x % kWarpThreads;
    const int col = (int(blockIdx.y) * kWarpsPerBlock + warp) * kMmaColumns;
    const auto* a = static_cast<const BF16*>(p.a);
    const auto* gate = static_cast<const BF16*>(p.b);
    const auto* up = gate + kOutputWidth * kProjectionK;
    float gate_acc[1][1][Mma::kAccumPerThread] = {};
    float up_acc[Mma::kAccumPerThread] = {};
    for (int k = 0; k < kProjectionK; k += Mma::kMmaK) {
        uint32_t a_fragment[Mma::kFragA], gate_fragment[Mma::kFragB], up_fragment[Mma::kFragB];
        load_bf16_fragment<false>(a, p.rows, kProjectionK, row, k, lane, a_fragment);
        load_bf16_fragment<true>(gate, kOutputWidth, kProjectionK, col, k, lane, gate_fragment);
        load_bf16_fragment<true>(up, kOutputWidth, kProjectionK, col, k, lane, up_fragment);
        Mma::mma(gate_acc[0][0], a_fragment, gate_fragment, gate_acc[0][0]);
        Mma::mma(up_acc, a_fragment, up_fragment, up_acc);
    }
    #pragma unroll
    for (int i = 0; i < Mma::kAccumPerThread; ++i) {
        const float g = gate_acc[0][0][i];
        gate_acc[0][0][i] = (g * __ppu_sgmdf(g)) * up_acc[i];
    }
    Epilogue::store(row, col, 0, 0, lane, static_cast<BF16*>(p.out), kOutputWidth, p.rows,
                    kOutputWidth, gate_acc);
}

}  // namespace deep_gemm::dense_fused
