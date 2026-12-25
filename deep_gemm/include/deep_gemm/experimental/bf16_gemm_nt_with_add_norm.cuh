/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
 * SPDX-License-Identifier: MIT
 **************************************************************************************************/

#pragma once

#if __has_include(<sail/cooperative_groups.h>)
#include <sail/cooperative_groups.h>
namespace norm_groups = ::sail::cooperative_groups;
#else
#include <cooperative_groups.h>
namespace norm_groups = ::cooperative_groups;
#endif


#include <hggc_bf16.h>
#include <deep_gemm/common/api_builtin.cuh>
#include <deep_gemm/impls/bf16_bias_pipeline.cuh>
#include <deep_gemm/impls/dense_fused.cuh>
#include <deep_gemm/tix/ld_st.cuh>

namespace deep_gemm::dense_fused {

// Add the residual before conversion so the RMS reduction sees the stored BF16 result.
template <typename E, bool UsePackedStore>
__device__ __forceinline__ void add_residual(
      int m_offset, int n_offset, int warp_row, int warp_col, int lane,
      BF16 const* residual, int ldd, int max_row, int max_col,
      float (&accum)[E::kMmasPerWarpM][E::kMmasPerWarpN][E::kAccumPerThread]) {
    const int first_m = m_offset + warp_row * (E::kMmasPerWarpM * E::kMmaM) + lane / E::kThreadsCol;
    const int first_n = n_offset + warp_col * (E::kMmasPerWarpN * E::kMmaN) + lane % E::kThreadsCol * E::kColsPerThread;
    #pragma unroll
    for (int mi = 0; mi < E::kMmasPerWarpM; ++mi) {
      #pragma unroll
      for (int ni = 0; ni < E::kMmasPerWarpN; ++ni) {
        #pragma unroll
        for (int r = 0; r < E::kAccumPerThread; r += 2) {
          const int m = first_m + mi * E::kMmaM + (r / 2 % 2) * E::kHalfMmaM;
          const int n = first_n + ni * E::kMmaN + (r / 4) * E::kHalfMmaN;
          if (m < max_row && (E::kIsAlignedN || n < max_col)) {
            const BF16* ptr = residual + int64_t(m) * ldd + n;
            if constexpr (UsePackedStore) {
              // The packed-store contract guarantees pair alignment and even N.
              using Pair = cutlass::AlignedArray<BF16, 2, 2 * sizeof(BF16)>;
              const auto pair = *reinterpret_cast<const Pair*>(ptr);
              accum[mi][ni][r] += float(pair[0]);
              accum[mi][ni][r + 1] += float(pair[1]);
            } else {
              accum[mi][ni][r] += float(ptr[0]);
              if (E::kIsAlignedN || n + 1 < max_col) accum[mi][ni][r + 1] += float(ptr[1]);
            }
          }
        }
      }
    }
}

template <typename Base, bool VectorIO>
struct ResidualEpilogue : Base {
    template <typename Accumulator>
    static __device__ __forceinline__ void store(
        int m, int n, int wm, int wn, int lane, BF16* residual, int ldd, int rows, int cols,
        Accumulator& acc, const BF16* = nullptr) {
        add_residual<Base, VectorIO>(m, n, wm, wn, lane, residual, ldd, rows, cols, acc);
        Base::store(m, n, wm, wn, lane, residual, ldd, rows, cols, acc);
    }
};

template <bool Bias, bool UseAIU, bool VectorIO>
__device__ void gemm_add_norm(AddNormArgs p, char* smem) {
    using namespace add_norm_config;
    using Mma = mma::Bf16MmaAtom;
    using Gemm = BF16GemmCuteFreeKernel<kTileRows, kTileColumns, kTileK, Mma::kMmaM, Mma::kMmaN,
        kTileK, kStages, true, false, true, true,
        std::integral_constant<GemmType, GemmType::Normal>>;
    using Mainloop = typename Gemm::Mainloop;
    using Epilogue = typename Gemm::Epilogue;
    using Vector = cutlass::AlignedArray<BF16, kElementsPerVector, kBf16VectorAlignmentBytes>;

    constexpr int kWarpThreads = 32;
    constexpr unsigned kFullWarpMask = 0xffffffffu;
    constexpr int kWarps = kThreads / kWarpThreads;
    static_assert(kThreads == Gemm::kThreads && Gemm::kWarpsK == 1 && Gemm::kWarpsM == 1);
    static_assert(Gemm::SharedStorageSize == kPipelineBytes);
    static_assert(kWarps == 8, "RMSNorm combines two groups of four warp sums");

    const int tid = threadIdx.x, warp = tid / kWarpThreads, lane = tid % kWarpThreads;
    const int first_row = int(blockIdx.x) * kTileRows;
    const int tile_rows = min(kTileRows, p.rows - first_row);
    const auto* a = static_cast<const BF16*>(p.a);
    const auto* b = static_cast<const BF16*>(p.b);
    auto* residual = static_cast<BF16*>(p.residual);
    auto* rounded = reinterpret_cast<BF16*>(smem + kPipelineBytes);
    const typename Mainloop::Params inputs{a, b, p.rows, kOutputWidth, p.k, p.k, p.k};

    // A CTA owns the full set of channels for its rows. Keep the rounded
    // residual in shared memory until every N tile has contributed.
    for (int n = 0; n < kOutputWidth; n += kTileColumns) {
        float acc[1][1][Mma::kAccumPerThread] = {};
        if constexpr (UseAIU) {
            Mainloop::run(inputs, smem, warp, 0, warp, 0, first_row, n, acc);
        } else {
            const int first_col = n + warp * Mma::kMmaN;
            for (int k = 0; k < p.k; k += Mma::kMmaK) {
                uint32_t frag_a[Mma::kFragA], frag_b[Mma::kFragB];
                load_bf16_fragment<false>(a, p.rows, p.k, first_row, k, lane, frag_a);
                load_bf16_fragment<true>(b, kOutputWidth, p.k, first_col, k, lane, frag_b);
                Mma::mma(acc[0][0], frag_a, frag_b, acc[0][0]);
            }
        }
        if constexpr (Bias)
            kernel::add_row_bias<Epilogue>(n, warp, lane, kOutputWidth, static_cast<const BF16*>(p.bias), acc);
        add_residual<Epilogue, VectorIO>(first_row, n, 0, warp, lane, residual,
                                      kOutputWidth, p.rows, kOutputWidth, acc);
        Epilogue::store(0, n, 0, warp, lane, rounded, kOutputWidth, tile_rows, kOutputWidth, acc);
    }
    __syncthreads();

    const auto* gamma = static_cast<const BF16*>(p.gamma);
    auto* out = static_cast<BF16*>(p.out);
    const int col = tid * kElementsPerVector;
    __shared__ float warp_sum[kWarps];
    for (int row = 0; row < tile_rows; ++row) {
        const auto x = *reinterpret_cast<const Vector*>(rounded + row * kOutputWidth + col);
        float sum = 0.f;
        #pragma unroll
        for (int j = 0; j < kElementsPerVector; ++j)
            sum = fmaf(float(x[j]), float(x[j]), sum);
        #pragma unroll
        for (int delta = kWarpThreads / 2; delta; delta /= 2)
            sum += __shfl_down_sync(kFullWarpMask, sum, delta);
        if (lane == 0) warp_sum[warp] = sum;
        __syncthreads();
        const float total = ((warp_sum[0] + warp_sum[1]) + (warp_sum[2] + warp_sum[3])) +
                            ((warp_sum[4] + warp_sum[5]) + (warp_sum[6] + warp_sum[7]));
        const float inv = rsqrtf(total / kOutputWidth + kRmsNormEpsilon);
        const int64_t offset = int64_t(first_row + row) * kOutputWidth + col;
        if constexpr (VectorIO) {
            const auto g = *reinterpret_cast<const Vector*>(gamma + col);
            Vector y;
            #pragma unroll
            for (int j = 0; j < kElementsPerVector; ++j)
                y[j] = BF16((float(x[j]) * float(g[j])) * inv);
            *reinterpret_cast<Vector*>(residual + offset) = x;
            *reinterpret_cast<Vector*>(out + offset) = y;
        } else {
            #pragma unroll
            for (int j = 0; j < kElementsPerVector; ++j) {
                residual[offset + j] = x[j];
                out[offset + j] = BF16((float(x[j]) * float(gamma[col + j])) * inv);
            }
        }
        __syncthreads();
    }
}

template <int Warps>
__device__ __forceinline__ void copy_norm_rows(
    BF16* dest, const BF16* residual, const int rows, const int64_t first_row, const int warp) {
    constexpr int kWidth = add_norm_config::kOutputWidth;
    constexpr int kTransferCols = 64;
    constexpr int kPanels = kWidth / kTransferCols;
    constexpr uint64_t kPanelBytes = kTransferCols * sizeof(BF16);
    constexpr uint64_t kRowBytes = kWidth * sizeof(BF16);
    if (warp == 0) {
        const uint32_t shared_addr = arch::smem_ptr_to_uint(dest);
        const int limit = min(int64_t(Warps), int64_t(rows) - first_row);
        const auto* source = residual + int64_t(first_row) * kWidth;
        asm volatile(
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b16 "
            "[%0], [%1], {%2, %3, %4}, {%2, %3, %5}, {%6, %7}, {%8, %8, %8}, %8;"
            :: "r"(shared_addr), "l"(source), "r"(kTransferCols), "r"(kPanels), "r"(limit),
               "r"(Warps), "l"(kPanelBytes), "l"(kRowBytes), "r"(0) : "memory");
    }
    cutlass::arch::cp_async_fence();
}

__device__ __forceinline__ void norm_bf16x8(
    uint4* output, const uint4* input, const uint4* gamma, int lane) {
    constexpr int kWarpThreads = 32;
    constexpr int kElementsPerPack = 8;
    constexpr int kPieces = add_norm_config::kOutputWidth / (kWarpThreads * kElementsPerPack);
    constexpr unsigned kMask = 0xffffffffu;
    uint4 packs[kPieces];
    float partial[kPieces] = {};
    #pragma unroll
    for (int group = 0; group < kPieces; ++group) {
        const int col = group * kWarpThreads + lane;
        packs[group] = input[col];
        const auto* x = reinterpret_cast<const __ppu_bfloat162*>(&packs[group]);
        #pragma unroll
        for (int j = 0; j < kElementsPerPack / 2; ++j) {
            const float2 pair = DG_BF1622FLOAT2(x[j]);
            partial[group] = fmaf(pair.x, pair.x, partial[group]);
            partial[group] = fmaf(pair.y, pair.y, partial[group]);
        }
    }
    static_assert(kPieces == 4);
    float sum = (partial[0] + partial[1]) + (partial[2] + partial[3]);
    #pragma unroll
    for (int delta = kWarpThreads / 2; delta; delta /= 2)
        sum += __shfl_down_sync(kMask, sum, delta);
    const float inv = rsqrtf(__shfl_sync(kMask, sum, 0) / add_norm_config::kOutputWidth + add_norm_config::kRmsNormEpsilon);
    #pragma unroll
    for (int group = 0; group < kPieces; ++group) {
        const int col = group * kWarpThreads + lane;
        const auto& g = gamma[group];
        const auto* x = reinterpret_cast<const __ppu_bfloat162*>(&packs[group]);
        const auto* w = reinterpret_cast<const __ppu_bfloat162*>(&g);
        uint4 y;
        auto* pairs = reinterpret_cast<__ppu_bfloat162*>(&y);
        #pragma unroll
        for (int j = 0; j < kElementsPerPack / 2; ++j) {
            const float2 vx = DG_BF1622FLOAT2(x[j]);
            const float2 vw = DG_BF1622FLOAT2(w[j]);
            pairs[j] = DG_FLOATS2BF162_RN((vx.x * vw.x) * inv, (vx.y * vw.y) * inv);
        }
        output[col] = y;
    }
}

template <bool Prefetch, int Warps>
__device__ __forceinline__ void wide_norm_rows(AddNormArgs p, char* smem) {
    using namespace add_norm_config;
    constexpr int kWarpThreads = 32;
    constexpr int kElemsPerPack = 8;
    constexpr int kRowPacks = kOutputWidth / kElemsPerPack;
    constexpr int kPieces = kRowPacks / kWarpThreads;
    constexpr int kStageElements = Warps * kOutputWidth;
    const int warp = threadIdx.x / kWarpThreads, lane = threadIdx.x % kWarpThreads;
    const auto* gamma = static_cast<const uint4*>(p.gamma);
    auto* dst = static_cast<uint4*>(p.out);
    auto* r = static_cast<const BF16*>(p.residual);
    uint4 cached_gamma[kPieces];
    #pragma unroll
    for (int i = 0; i < kPieces; ++i)
        cached_gamma[i] = gamma[i * kWarpThreads + lane];
    const int64_t stride = int64_t(gridDim.x) * Warps;
    const int64_t first = int64_t(blockIdx.x) * Warps;
    if constexpr (Prefetch) {
        if (first >= p.rows) return;
        auto* stages = reinterpret_cast<BF16*>(smem);
        copy_norm_rows<Warps>(stages, r, p.rows, first, warp);
        int slot = 0;
        for (int64_t begin = first; begin < p.rows; begin += stride) {
            const auto next = begin + stride;
            if (next < p.rows) {
                copy_norm_rows<Warps>(stages + (slot ^ 1) * kStageElements, r, p.rows, next, warp);
                cutlass::arch::cp_async_wait<1>();
            } else {
                cutlass::arch::cp_async_wait<0>();
            }
            __syncthreads();
            if (begin + warp < p.rows) {
                const auto* values = reinterpret_cast<const uint4*>(stages + slot * kStageElements);
                norm_bf16x8(dst + (begin + warp) * kRowPacks,
                    values + warp * kRowPacks, cached_gamma, lane);
            }
            __syncthreads();
            slot ^= 1;
        }
    } else {
        const auto* values = reinterpret_cast<const uint4*>(r);
        for (int64_t row = first + warp; row < p.rows; row += stride)
            norm_bf16x8(dst + row * kRowPacks,
                values + row * kRowPacks, cached_gamma, lane);
    }
}

template <int Rows, int Columns>
__device__ __forceinline__ void issue_residual_stage(BF16* stage, const BF16* residual, int rows,
                                                    int first_row, int first_col, int warp) {
    constexpr int kWidth = add_norm_config::kOutputWidth;
    constexpr int kPanelColumns = 64;
    constexpr int kRowsPerCopy = 32;
    constexpr int kSourcePanels = kWidth / kPanelColumns;
    constexpr int kStagePanels = Columns / kPanelColumns;
    constexpr uint64_t kPanelBytes = kPanelColumns * sizeof(BF16);
    constexpr uint64_t kRowBytes = kWidth * sizeof(BF16);
    static_assert(Rows % kRowsPerCopy == 0 && Columns % kPanelColumns == 0);
    if (warp == 0) {
        #pragma unroll
        for (int row = 0; row < Rows; row += kRowsPerCopy) {
            const int global_row = first_row + row;
            if (global_row >= rows) break;
            const auto* src = residual + int64_t(global_row) * kWidth;
            const auto addr = arch::smem_ptr_to_uint(stage + row * Columns);
            const int live_rows = min(kRowsPerCopy, rows - global_row);
            asm volatile(
                "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b16 "
                "[%0], [%1], {%2, %3, %4}, {%2, %5, %6}, {%7, %8}, {%9, %10, %9}, %9;"
                :: "r"(addr), "l"(src), "r"(kPanelColumns), "r"(kSourcePanels), "r"(live_rows),
                   "r"(kStagePanels), "r"(kRowsPerCopy), "l"(kPanelBytes), "l"(kRowBytes), "r"(0),
                   "r"(first_col / kPanelColumns) : "memory");
        }
    }
}

template <bool Bias, int TileN, typename Gemm>
__device__ __forceinline__ void store_staged_residual(
    const BF16* stage, BF16* residual, const BF16* bias, int first_row, int first_col, int rows, int lane,
    const float (&acc)[Gemm::kMmasPerWarpM][Gemm::kMmasPerWarpN][Gemm::kAccumPerThread]) {
    constexpr int kWidth = add_norm_config::kOutputWidth;
    constexpr int kMmaM = Gemm::kMmaM, kMmaN = Gemm::kMmaN;
    constexpr int kWarpThreads = 32;
    constexpr int kRowHalves = 2;
    constexpr int kElementsPerPair = 2;
    constexpr int kLaneColumns = kWarpThreads / (kMmaM / kRowHalves);
    constexpr int kPairsPerRow = Gemm::kMmasPerWarpN * kRowHalves;
    const int row = lane / kLaneColumns;
    const int col = lane % kLaneColumns * kElementsPerPair;
    float2 bias_pairs[kPairsPerRow];
    if constexpr (Bias) {
        #pragma unroll
        for (int j = 0; j < kPairsPerRow; ++j) {
            const auto* values = bias + first_col + col + j * kMmaN / kRowHalves;
            bias_pairs[j] = DG_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(values));
        }
    }
    // Follow the MMA accumulator layout and round only after both addends.
    #pragma unroll
    for (int mi = 0; mi < Gemm::kMmasPerWarpM; ++mi) {
        #pragma unroll
        for (int half = 0; half < kRowHalves; ++half) {
            const int local_row = row + mi * kMmaM + half * kMmaM / kRowHalves;
            if (local_row < rows) {
                const auto* src = stage + local_row * TileN + col;
                auto* dst = residual + int64_t(first_row + local_row) * kWidth + first_col + col;
                #pragma unroll
                for (int j = 0; j < kPairsPerRow; ++j) {
                    const int offset = j * kMmaN / kRowHalves;
                    const int idx = half * kElementsPerPair + (j % kRowHalves) * kRowHalves * kElementsPerPair;
                    const auto r = DG_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(src + offset));
                    float x = acc[mi][j / kRowHalves][idx], y = acc[mi][j / kRowHalves][idx + 1];
                    if constexpr (Bias) {
                        x += bias_pairs[j].x;
                        y += bias_pairs[j].y;
                    }
                    *reinterpret_cast<__ppu_bfloat162*>(dst + offset) = DG_FLOATS2BF162_RN(x + r.x, y + r.y);
                }
            }
        }
    }
}

template <bool Bias, int TileM, int TileN, int TileK, int WarpM, int WarpN, int Stages, bool Overlap, typename Gemm>
__device__ void gemm_stage_residual(const typename Gemm::Params& params, const BF16* bias, char* shared) {
    using Mainloop = typename Gemm::Mainloop;
    constexpr int kStageElements = TileM * TileK;
    constexpr int kRowsPerStage = TileK;
    constexpr int kStagesForResidual = TileM / (2 * kRowsPerStage);
    constexpr int kWarpThreads = 32;
    const int warp = threadIdx.x / kWarpThreads, lane = threadIdx.x % kWarpThreads;
    const int warp_m = warp / Gemm::kWarpsN, warp_n = warp % Gemm::kWarpsN;
    const int k_tiles = params.K / TileK;
    auto* a_slots = reinterpret_cast<BF16*>(shared);
    auto* b_slots = a_slots + Stages * kStageElements;
    const typename Mainloop::Params input{params.ptr_A, params.ptr_B, params.M, params.N, params.K,
                                         params.lda, params.ldb};
    DenseGemmScheduler<TileM, TileN> scheduler(params.scheduler);
    uint32_t mt = 0, nt = 0;
    bool valid = scheduler.fetch_next_work(mt, nt);
    if constexpr (Overlap) {
        if (valid) Mainloop::issue_prologue_stage0(shared, warp, input, mt * TileM, nt * TileN);
    }
    while (valid) {
        const int m = mt * TileM, n = nt * TileN;
        // Both released A/B slots hold one residual slice per warp row.
        const auto prefetch = [&](int index, int stage) {
            if (index < kStagesForResidual) {
                const int first_row = m + index * 2 * kRowsPerStage;
                issue_residual_stage<kRowsPerStage, TileN>(a_slots + stage * kStageElements,
                    params.ptr_D, params.M, first_row, n, warp);
                issue_residual_stage<kRowsPerStage, TileN>(b_slots + stage * kStageElements,
                    params.ptr_D, params.M, first_row + kRowsPerStage, n, warp);
            }
        };
        float acc[Gemm::kMmasPerWarpM][Gemm::kMmasPerWarpN][Gemm::kAccumPerThread] = {};
        // Only this path reuses drained A/B stages for the residual.
        static_assert(kStagesForResidual < Stages);
        if constexpr (Overlap) {
            #pragma unroll
            for (int slot = 1; slot < Stages; ++slot) {
                if (warp == 0)
                    Mainloop::load_ab(Mainloop::a_slot(shared, slot), Mainloop::b_slot(shared, slot),
                                      input, m, n, slot * TileK);
                cutlass::arch::cp_async_fence();
            }
        } else {
            Mainloop::issue_prologue(input, shared, warp, m, n, k_tiles, 0);
        }
        cutlass::arch::cp_async_wait<Stages - 1>();
        __syncthreads();
        uint32_t ar[2][Gemm::kMmasPerWarpM][4], br[2][Gemm::kMmasPerWarpN][4];
        int slot = 0;
        for (int tile = 0; tile < k_tiles; ++tile) {
            const bool last = tile + 1 == k_tiles;
            const bool refill = tile + Stages < k_tiles;
            // The next slot may already hold a residual. Keep the unused final lookahead in this slot.
            const int next = last ? slot : (slot + 1) % Stages;
            Mainloop::mma_tile(slot, warp_m, warp_n, 0, shared, acc, warp, refill,
                Mainloop::a_slot(shared, slot), Mainloop::b_slot(shared, slot), input, m, n,
                (tile + Stages) * TileK, tile != 0, next, ar, br);
            if (!refill && !last) prefetch(tile + Stages - k_tiles, slot);
            slot = next;
        }
        cutlass::arch::cp_async_wait<0>();
        __syncthreads();
        const int stage = (k_tiles - Stages + warp_m / 2) % Stages;
        const auto* values = (warp_m % 2 ? b_slots : a_slots) + stage * kStageElements + warp_n * WarpN;
        const int first_row = m + warp_m * WarpM;
        const int live_rows = min(WarpM, params.M - first_row);
        if (live_rows > 0)
            store_staged_residual<Bias, TileN, Gemm>(values, params.ptr_D, bias, first_row,
                                                      n + warp_n * WarpN, live_rows, lane, acc);
        __syncthreads();
        valid = scheduler.fetch_next_work(mt, nt);
        if constexpr (Overlap) {
            if (valid) Mainloop::issue_prologue_stage0(shared, warp, input, mt * TileM, nt * TileN);
        }
    }
}

template <bool Bias, bool VectorIO, int TileM, int TileN, int TileK, int WarpM, int WarpN,
          int WarpK, int Stages, bool Overlap, bool WideIO, bool PrefetchRows, bool StageResidual>
__device__ void gemm_add_norm_cooperative(AddNormArgs p, char* smem) {
    using namespace add_norm_config;
    using Vector = cutlass::AlignedArray<BF16, kElementsPerVector, kBf16VectorAlignmentBytes>;
    constexpr bool kAlignedN = kOutputWidth % TileN == 0;
    using Store = epilogue::Epilogue<BF16, mma::Bf16MmaAtom::CLayout, WarpM, WarpN, kAlignedN, VectorIO>;
    using Residual = ResidualEpilogue<Store, VectorIO>;
    using Epilogue = std::conditional_t<Bias, kernel::RowBiasEpilogue<Residual>, Residual>;
    using Gemm = BF16GemmWithEpilogue<TileM, TileN, TileK, WarpM, WarpN, WarpK, Stages, true,
        Overlap, std::integral_constant<GemmType, GemmType::Normal>, Epilogue>;
    constexpr int kWarpThreads = 32;
    constexpr unsigned kFullWarpMask = 0xffffffffu;
    constexpr int kWarps = Gemm::kThreads / kWarpThreads;
    constexpr int kColumnsPerStep = kWarpThreads * kElementsPerVector;
    constexpr int kSteps = kOutputWidth / kColumnsPerStep;
    const int warp = threadIdx.x / kWarpThreads;
    const int lane = threadIdx.x % kWarpThreads;
    auto* residual = static_cast<BF16*>(p.residual);
    auto* out = static_cast<BF16*>(p.out);
    const auto* gamma = static_cast<const BF16*>(p.gamma);
    const int first_col = lane * kElementsPerVector;
    const typename Gemm::Params params{
        static_cast<const BF16*>(p.a), static_cast<const BF16*>(p.b), residual,
        p.rows, kOutputWidth, p.k, p.k, p.k, kOutputWidth,
        {static_cast<uint32_t>(p.rows), kOutputWidth, static_cast<uint32_t>(p.k), nullptr}
    };
    if constexpr (StageResidual) {
        static_assert(WideIO && VectorIO && TileM == TileN && WarpM == TileK && WarpK == TileK);
        gemm_stage_residual<Bias, TileM, TileN, TileK, WarpM, WarpN, Stages, Overlap, Gemm>(
            params, static_cast<const BF16*>(p.bias), smem);
    } else {
        Gemm{}.run(params, smem, Bias ? static_cast<const BF16*>(p.bias) : nullptr);
    }

    // The GEMM emits the rounded residual in place. Each row reduction starts
    // after every column tile has written its part of the row.
    norm_groups::this_grid().sync();

    if constexpr (WideIO) {
        static_assert(!PrefetchRows || Gemm::SharedStorageSize >= 2 * kWarps * kOutputWidth * sizeof(BF16));
        wide_norm_rows<PrefetchRows, kWarps>(p, smem);
        return;
    }
    for (int64_t row = int64_t(blockIdx.x) * kWarps + warp; row < p.rows; row += int64_t(gridDim.x) * kWarps) {
        Vector values[kSteps];
        float sum = 0.f;
        const int64_t offset = row * kOutputWidth;
        #pragma unroll
        for (int step = 0; step < kSteps; ++step) {
            const int col = first_col + step * kColumnsPerStep;
            if constexpr (VectorIO) {
                values[step] = *reinterpret_cast<const Vector*>(residual + offset + col);
            } else {
                #pragma unroll
                for (int j = 0; j < kElementsPerVector; ++j)
                    values[step][j] = residual[offset + col + j];
            }
            #pragma unroll
            for (int j = 0; j < kElementsPerVector; ++j)
                sum = fmaf(float(values[step][j]), float(values[step][j]), sum);
        }
        #pragma unroll
        for (int delta = kWarpThreads / 2; delta; delta /= 2)
            sum += __shfl_down_sync(kFullWarpMask, sum, delta);
        const float inv = rsqrtf(__shfl_sync(kFullWarpMask, sum, 0) / kOutputWidth + kRmsNormEpsilon);
        #pragma unroll
        for (int step = 0; step < kSteps; ++step) {
            const int col = first_col + step * kColumnsPerStep;
            if constexpr (VectorIO) {
                const auto g = *reinterpret_cast<const Vector*>(gamma + col);
                Vector y;
                #pragma unroll
                for (int j = 0; j < kElementsPerVector; ++j)
                    y[j] = BF16((float(values[step][j]) * float(g[j])) * inv);
                *reinterpret_cast<Vector*>(out + offset + col) = y;
            } else {
                #pragma unroll
                for (int j = 0; j < kElementsPerVector; ++j)
                    out[offset + col + j] = BF16((float(values[step][j]) * float(gamma[col + j])) * inv);
            }
        }
    }
}

template <bool Bias>
__device__ void gemm_add_norm_row_partials(AddNormArgs p, char* smem) {
    using namespace add_norm_config;
    using Gemm = BF16GemmCuteFreeKernel<kRowPartialTileM, kRowPartialTileN, kRowPartialTileK,
        kRowPartialWarpM, kRowPartialWarpN, kRowPartialTileK, kRowPartialStages,
        true, false, true, true, std::integral_constant<GemmType, GemmType::Normal>>;
    using Mainloop = typename Gemm::Mainloop;
    using Epilogue = typename Gemm::Epilogue;
    using Mma = typename Gemm::MmaAtom;
    using Layout = typename Mma::CLayout;
    constexpr unsigned kWarpMask = 0xffffffffu;
    constexpr int kRowsPerLane = 2;
    constexpr int kColPairs = Layout::kAccumPerThread / (2 * kRowsPerLane);
    constexpr int kLanesPerRow = Layout::kThreadsCol;
    static_assert(kOutputWidth % kRowPartialTileN == 0 && kRowPartialCtas == 2 && Gemm::kWarpsK == 1);
    static_assert(Gemm::kThreads == kRowPartialThreads && Gemm::SharedStorageSize == kRowPartialSharedBytes);
    static_assert(Gemm::SharedStorageSize >= kRowPartialTileM * Gemm::kWarpsN * sizeof(float));
    static_assert(Layout::kColsPerThread == 2);
    const int tid = threadIdx.x, warp = tid / kRowPartialWarpThreads, lane = tid % kRowPartialWarpThreads;
    const int warp_m = warp / Gemm::kWarpsN, warp_n = warp % Gemm::kWarpsN;
    const int groups = gridDim.x / kRowPartialCtas;
    const int group = blockIdx.x % groups;
    const int producer = blockIdx.x / groups;
    auto* arrival = p.group_arrivals + group;
    if (producer == 0 && tid == 0) *arrival = 0;
    norm_groups::this_grid().sync();

    auto* residual = static_cast<BF16*>(p.residual);
    auto* out = static_cast<BF16*>(p.out);
    const auto* bias = static_cast<const BF16*>(p.bias);
    const auto* gamma = static_cast<const BF16*>(p.gamma);
    const typename Mainloop::Params inputs{
        static_cast<const BF16*>(p.a), static_cast<const BF16*>(p.b), p.rows, kOutputWidth, p.k, p.k, p.k
    };
    const int n = producer * kRowPartialTileN;
    const int first_col = n + warp_n * kRowPartialWarpN + lane % kLanesPerRow * Layout::kColsPerThread;
    const int local_row = warp_m * kRowPartialWarpM + lane / kLanesPerRow;
    const int64_t first = int64_t(group) * kRowPartialTileM;
    const int rows = min(int64_t(kRowPartialTileM), int64_t(p.rows) - first);
    auto* warp_sums = reinterpret_cast<float*>(smem);
    auto* sums = p.row_partials + int64_t(group) * kRowPartialCtas * kRowPartialTileM;
    __ppu_bfloat162 values[Gemm::kMmasPerWarpM][Gemm::kMmasPerWarpN][kRowsPerLane][kColPairs];
    {
        float accum[Gemm::kMmasPerWarpM][Gemm::kMmasPerWarpN][Mma::kAccumPerThread] = {};
        Mainloop::run(inputs, smem, warp, warp_m, warp_n, 0, first, n, accum);
        if constexpr (Bias) kernel::add_row_bias<Epilogue>(n, warp_n, lane, kOutputWidth, bias, accum);
        add_residual<Epilogue, true>(first, n, warp_m, warp_n, lane, residual, kOutputWidth, p.rows, kOutputWidth, accum);
        // Reuse the drained GEMM pipeline storage and reduce the same rounded values that are stored to residual.
        #pragma unroll
        for (int mi = 0; mi < Gemm::kMmasPerWarpM; ++mi) {
            #pragma unroll
            for (int rh = 0; rh < kRowsPerLane; ++rh) {
                float even_sum = 0.f;
                float odd_sum = 0.f;
                #pragma unroll
                for (int ni = 0; ni < Gemm::kMmasPerWarpN; ++ni) {
                    #pragma unroll
                    for (int ch = 0; ch < kColPairs; ++ch) {
                        const int pair_index = 2 * (ch * kRowsPerLane + rh);
                        const auto pair = DG_FLOATS2BF162_RN(accum[mi][ni][pair_index], accum[mi][ni][pair_index + 1]);
                        values[mi][ni][rh][ch] = pair;
                        const float2 x = DG_BF1622FLOAT2(pair);
                        even_sum = fmaf(x.x, x.x, even_sum);
                        odd_sum = fmaf(x.y, x.y, odd_sum);
                    }
                }
                float sum = even_sum + odd_sum;
                #pragma unroll
                for (int delta = kLanesPerRow / 2; delta; delta /= 2)
                    sum += __shfl_xor_sync(kWarpMask, sum, delta);
                if (lane % kLanesPerRow == 0) {
                    const int row = local_row + mi * Layout::kMmaM + rh * Layout::kHalfMmaM;
                    warp_sums[warp_n * kRowPartialTileM + row] = sum;
                }
            }
        }
    }

    __syncthreads();
    if (tid < rows) {
        float sum = 0.f;
        #pragma unroll
        for (int w = 0; w < Gemm::kWarpsN; ++w)
            sum += warp_sums[w * kRowPartialTileM + tid];
        sums[producer * kRowPartialTileM + tid] = sum;
        __threadfence();
    }
    __syncthreads();
    if (tid == 0) {
        tix::atomic_add_rel(arrival, 1);
        while (tix::ld_acq(arrival) < kRowPartialCtas) {}
    }
    __syncthreads();

    if (tid < rows) {
        float sum = 0.f;
        #pragma unroll
        for (int part = 0; part < kRowPartialCtas; ++part)
            sum += sums[part * kRowPartialTileM + tid];
        warp_sums[tid] = rsqrtf(sum / kOutputWidth + kRmsNormEpsilon);
    }
    __syncthreads();
    #pragma unroll
    for (int mi = 0; mi < Gemm::kMmasPerWarpM; ++mi) {
        #pragma unroll
        for (int rh = 0; rh < kRowsPerLane; ++rh) {
            const int row = local_row + mi * Layout::kMmaM + rh * Layout::kHalfMmaM;
            if (row < rows) {
                const float inv = warp_sums[row];
                const int64_t base = (first + row) * kOutputWidth + first_col;
                #pragma unroll
                for (int ni = 0; ni < Gemm::kMmasPerWarpN; ++ni) {
                    #pragma unroll
                    for (int ch = 0; ch < kColPairs; ++ch) {
                        const int col = ni * Layout::kMmaN + ch * Layout::kHalfMmaN;
                        const auto v = values[mi][ni][rh][ch];
                        const float2 x = DG_BF1622FLOAT2(v);
                        const float2 w = DG_BF1622FLOAT2(*reinterpret_cast<const __ppu_bfloat162*>(gamma + first_col + col));
                        *reinterpret_cast<__ppu_bfloat162*>(residual + base + col) = v;
                        *reinterpret_cast<__ppu_bfloat162*>(out + base + col) =
                            DG_FLOATS2BF162_RN((x.x * w.x) * inv, (x.y * w.y) * inv);
                    }
                }
            }
        }
    }
}

}  // namespace deep_gemm::dense_fused
