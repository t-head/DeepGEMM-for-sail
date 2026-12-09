/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
 * SPDX-License-Identifier: MIT
 **************************************************************************************************/

#pragma once

#include <deep_gemm/impls/dense_fused_args.hpp>
#include <deep_gemm/impls/ppu0015_bf16xfp32_gemm_cute_free.cuh>

namespace deep_gemm::dense_fused::swiglu_config {

template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int WARP_M, int WARP_N, int STAGES,
          Store Output, Prefetch Fetch, bool StoreCoordinates>
struct SwiGLUKernel {
  using Base = BF16xFp32GemmCuteFreeKernel<BLOCK_M, BLOCK_N, BLOCK_K, WARP_M, WARP_N, BLOCK_K, STAGES,
      true, kOutputWidth % BLOCK_N == 0, std::integral_constant<GemmType, GemmType::Normal>>;
  using Params = typename Base::Params;
  using Mainloop = typename Base::Mainloop;
  using Epilogue = typename Base::Epilogue;
  using ElementOutput = typename Base::ElementOutput;
  using Accum = float[Base::kMmasPerWarpM][Base::kMmasPerWarpN][Base::kAccumPerThread];
  static constexpr int MaxThreadsPerBlock = Base::MaxThreadsPerBlock;
  static constexpr int SharedStorageSize = Base::SharedStorageSize;
  static constexpr int kThreads = Base::kThreads;
  static constexpr int kMmaM = Base::kMmaM;
  static constexpr int kMmaN = Base::kMmaN;
  static constexpr int kMmasPerWarpM = Base::kMmasPerWarpM;
  static constexpr int kMmasPerWarpN = Base::kMmasPerWarpN;
  static constexpr bool Buffered = Output != Store::kDirect;
  static constexpr bool PrefetchNext = Fetch != Prefetch::kNone;
  static constexpr bool PingPong = Output == Store::kPingPong;
  static constexpr bool WriteThrough = PingPong || Output == Store::kWriteThrough;
  static_assert(!PrefetchNext || Buffered);
  static_assert(!Buffered || (STAGES == 2 && kProjectionK % (STAGES * BLOCK_K) == 0 &&
                              kOutputWidth % BLOCK_N == 0 && WARP_N == kWarpThreads));

  // Stage-one weights can share a copy group with the next tile's A load.
  static __device__ __forceinline__ void load_weights(char* smem, int warp, const typename Mainloop::Params& p,
                                                     int n) {
    if (warp != 0) return;
    auto* buf = reinterpret_cast<typename Base::Element*>(smem) + BLOCK_N * BLOCK_K;
    Base::G2SAtomB::load(buf + Mainloop::kSmemAElements, p.ptr_B_high, p.N, p.ldb, n, BLOCK_K);
    Base::G2SAtomB::load(buf + Mainloop::kSmemBHighElements, p.ptr_B_low, p.N, p.ldb, n, BLOCK_K);
  }

  // The two-stage path consumes B_low before loading its next fragment.
  // Only A and B_high need two register buffers.
  static __device__ __forceinline__ void project(const typename Mainloop::Params& p, char* smem,
      int warp, int row, int col, int m, int n, Accum& high, Accum& low) {
    if constexpr (!PrefetchNext) Mainloop::issue_prologue_stage0(smem, warp, p, m, n);
    auto* a = reinterpret_cast<typename Base::Element*>(smem);
    auto* bh = a + Mainloop::kSmemAElements;
    auto* bl = a + Mainloop::kSmemBHighElements;
    constexpr int kASize = BLOCK_M * BLOCK_K;
    constexpr int kBSize = BLOCK_N * BLOCK_K;
    if (warp == 0) Base::G2SAtomA::load(a + kASize, p.ptr_A, p.M, p.lda, m, BLOCK_K);
    if constexpr (Fetch != Prefetch::kNextTileAndWeights) load_weights(smem, warp, p, n);
    cutlass::arch::cp_async_fence();
    cutlass::arch::cp_async_wait<1>();
    __syncthreads();

    constexpr int kScale = Mainloop::kSwzlW * sizeof(typename Base::Element) / sizeof(uint4);
    constexpr int kTiles = kProjectionK / BLOCK_K;
    constexpr int kSteps = Mainloop::kKStepsPerWarp;
    uint32_t ar[2][kMmasPerWarpM][4], gate[2][kMmasPerWarpN][4], up[kMmasPerWarpN][4];
    auto load_gate = [&](int stage, int step, int dst) {
      const int a_base = arch::smem_ptr_to_tsm_base(a + stage * kASize, row * WARP_M * kScale);
      const int b_base = arch::smem_ptr_to_tsm_base(bh + stage * kBSize, col * WARP_N * kScale);
      #pragma unroll
      for (int i = 0; i < kMmasPerWarpM; ++i)
        Base::S2RAtomA::load(a_base + i * kMmaM * kScale, step, ar[dst][i]);
      #pragma unroll
      for (int j = 0; j < kMmasPerWarpN; ++j)
        Base::S2RAtomB::load(b_base + j * kMmaN * kScale, step, gate[dst][j]);
    };
    auto load_up = [&](int stage, int step) {
      const int base = arch::smem_ptr_to_tsm_base(bl + stage * kBSize, col * WARP_N * kScale);
      #pragma unroll
      for (int j = 0; j < kMmasPerWarpN; ++j)
        Base::S2RAtomB::load(base + j * kMmaN * kScale, step, up[j]);
    };
    load_gate(0, 0, 0);
    load_up(0, 0);
    for (int tile = 0; tile < kTiles; ++tile) {
      const int stage = tile % STAGES;
      #pragma unroll
      for (int step = 0; step < kSteps; ++step) {
        const int buf = step % 2;
        const int next = (step + 1) % kSteps;
        const int src = next == 0 ? 1 - stage : stage;
        #pragma unroll
        for (int i = 0; i < kMmasPerWarpM; ++i) {
          #pragma unroll
          for (int j = 0; j < kMmasPerWarpN; ++j)
            Base::MmaAtom::mma(high[i][j], ar[buf][i], gate[buf][j], high[i][j]);
        }
        load_gate(src, next, 1 - buf);
        #pragma unroll
        for (int i = 0; i < kMmasPerWarpM; ++i) {
          #pragma unroll
          for (int j = 0; j < kMmasPerWarpN; ++j)
            Base::MmaAtom::mma(low[i][j], ar[buf][i], up[j], low[i][j]);
        }
        load_up(src, next);
        // Both projections now hold the last step in registers. Recycle the stage before crossing K tiles.
        if (step == kSteps - 2)
          Mainloop::issue_g2s_and_wait(warp, tile + STAGES < kTiles, a + stage * kASize,
              bh + stage * kBSize, bl + stage * kBSize, p, m, n, (tile + STAGES) * BLOCK_K);
      }
    }
    cutlass::arch::cp_async_wait<0>();
    __syncthreads();
  }

  static __device__ __forceinline__ void store_swiglu_buffered(
      const Params& p, char* smem, int warp, int lane, int warp_row, int warp_col,
      int m_offset, int n_offset,
      const Accum& high, const Accum& low) {
    using Traits = typename Epilogue::ElemTraits;
    constexpr int kVectorElements = sizeof(uint4) / sizeof(ElementOutput);
    constexpr int kRowsPerBatch = kMmaM / 2;
    constexpr int kScratchStride = WARP_N + kVectorElements;
    constexpr int kScratchPerBatch = kRowsPerBatch * kScratchStride;
    constexpr int kScratchBuffers = PingPong ? 2 : 1;
    constexpr int kScratchPerWarp = kScratchPerBatch * kScratchBuffers;
    constexpr int kVectorsPerRow = WARP_N / kVectorElements;
    static_assert(kThreads / 32 * kScratchPerWarp * sizeof(ElementOutput) <= SharedStorageSize);
    static_assert(kRowsPerBatch * kVectorsPerRow % 32 == 0);
    // The mainloop drains its copies and synchronizes before returning.
    static_assert(!PrefetchNext || kThreads / 32 * kScratchPerWarp <= BLOCK_M * BLOCK_K);
    // Keep the last A stage for output packing while the next A/B/B tile fills stage zero.
    constexpr int kScratchOffset = PrefetchNext ? (STAGES - 1) * BLOCK_M * BLOCK_K : 0;
    auto* const warp_scratch = reinterpret_cast<uint16_t*>(smem) + kScratchOffset + warp * kScratchPerWarp;
    const int lane_store_row = lane / kVectorsPerRow;
    const int lane_store_column = (lane % kVectorsPerRow) * kVectorElements;
    const int first_row = m_offset + warp_row * WARP_M + lane_store_row;
    const int first_col = n_offset + warp_col * WARP_N + lane_store_column;
    const int remaining_rows = p.M - first_row;
    const int64_t first_offset = int64_t(first_row) * p.ldd + first_col;
    auto put_vector = [&](const uint16_t* scratch, int r, int c, int64_t offset) {
      const uint4 value = *reinterpret_cast<const uint4*>(scratch + r * kScratchStride + c);
      auto* dst = reinterpret_cast<uint4*>(p.ptr_D + offset);
      if constexpr (WriteThrough) {
        asm volatile("ppu.st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(dst), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w) : "memory");
      } else {
        __stcg(dst, value);
      }
    };
    #pragma unroll
    for (int row_batch = 0; row_batch < WARP_M / kRowsPerBatch; ++row_batch) {
      auto* const scratch = warp_scratch + (row_batch % kScratchBuffers) * kScratchPerBatch;
      const int mma_m = row_batch / 2;
      const int row_half = row_batch % 2;
      const int rr = lane / Epilogue::kThreadsCol;
      const int cc = (lane % Epilogue::kThreadsCol) * Epilogue::kColsPerThread;
      #pragma unroll
      for (int ni = 0; ni < kMmasPerWarpN; ++ni) {
        #pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
          const int i = row_half * 2 + nh * 4;
          const float g0 = high[mma_m][ni][i];
          const float g1 = high[mma_m][ni][i + 1];
          const auto pair = Traits::cvt_pack((g1 * __ppu_sgmdf(g1)) * low[mma_m][ni][i + 1],
                                             (g0 * __ppu_sgmdf(g0)) * low[mma_m][ni][i]);
          auto* dst = scratch + rr * kScratchStride + cc + ni * kMmaN + nh * Epilogue::kHalfMmaN;
          *reinterpret_cast<uint32_t*>(dst) = pair;
        }
      }
      __syncwarp();
      if constexpr (StoreCoordinates && kRowsPerBatch * kVectorsPerRow == 32) {
        const int row_delta = row_batch * kRowsPerBatch;
        if (row_delta < remaining_rows &&
            (Epilogue::kIsAlignedN || first_col + kVectorElements <= p.N)) {
          put_vector(scratch, lane_store_row, lane_store_column, first_offset + int64_t(row_delta) * p.ldd);
        }
      } else {
        #pragma unroll
        for (int out = lane; out < kRowsPerBatch * kVectorsPerRow; out += 32) {
          const int r = out / kVectorsPerRow;
          const int c = (out % kVectorsPerRow) * kVectorElements;
          const int row = m_offset + warp_row * WARP_M + row_batch * kRowsPerBatch + r;
          const int col = n_offset + warp_col * WARP_N + c;
          if (row < p.M && (Epilogue::kIsAlignedN || col + kVectorElements <= p.N))
            put_vector(scratch, r, c, int64_t(row) * p.ldd + col);
        }
      }
      // The next batch's publish barrier also orders all reads
      // of the previous buffer before the warp can reuse that buffer.
      if constexpr (!PingPong) __syncwarp();
    }
    __syncthreads();
  }

  __device__ void operator()(Params p, char* smem) {
    constexpr int kRowGroup = 2;
    if constexpr (Buffered) {
      p.K = p.lda = p.ldb = kProjectionK;
      p.N = p.ldd = kOutputWidth;
    }
    DenseGemmScheduler<BLOCK_M, BLOCK_N, kRowGroup, Buffered ? kOutputWidth : 0> scheduler(p.scheduler);
    const int warp = __shfl_sync(0xFFFFFFFFU, threadIdx.x / kWarpThreads, 0);
    const int lane = threadIdx.x % kWarpThreads;
    const int row = warp / Base::kWarpsN;
    const int col = warp % Base::kWarpsN;
    typename Mainloop::Params inputs{p.ptr_A, p.ptr_B_high, p.ptr_B_low, p.M, p.N, p.K, p.lda, p.ldb};
    uint32_t mb = 0, nb = 0;
    auto advance = [&]() {
      if constexpr (Buffered) {
        const auto idx = scheduler.current_iter++ * gridDim.x + blockIdx.x;
        if (idx >= scheduler.num_blocks) return false;
        constexpr int kGroupTiles = kRowGroup * (kOutputWidth / BLOCK_N);
        const auto first = idx / kGroupTiles * kRowGroup;
        const auto local = idx % kGroupTiles;
        const bool paired = first + 1 < scheduler.num_aligned_m_blocks;
        mb = first + (paired ? local % kRowGroup : 0);
        nb = paired ? local / kRowGroup : local;
      } else if (!scheduler.fetch_next_work(mb, nb)) {
        return false;
      }
      if constexpr (PrefetchNext) {
        Mainloop::issue_prologue_stage0(smem, warp, inputs, mb * BLOCK_M, nb * BLOCK_N);
        if constexpr (Fetch == Prefetch::kNextTileAndWeights)
          load_weights(smem, warp, inputs, nb * BLOCK_N);
      }
      return true;
    };
    bool valid = advance();
    while (valid) {
      const int m = mb * BLOCK_M, n = nb * BLOCK_N;
      Accum high{}, low{};
      if constexpr (Buffered) {
        project(inputs, smem, warp, row, col, m, n, high, low);
        if constexpr (PrefetchNext) valid = advance();
        store_swiglu_buffered(p, smem, warp, lane, row, col, m, n, high, low);
      } else {
        Mainloop::run(inputs, smem, warp, row, col, 0, m, n, high, low);
        #pragma unroll
        for (int i = 0; i < kMmasPerWarpM; ++i) {
          #pragma unroll
          for (int j = 0; j < kMmasPerWarpN; ++j) {
            #pragma unroll
            for (int t = 0; t < Base::kAccumPerThread; ++t) {
              const float g = high[i][j][t];
              high[i][j][t] = (g * __ppu_sgmdf(g)) * low[i][j][t];
            }
          }
        }
        Epilogue::store(m, n, row, col, lane, p.ptr_D, p.ldd, p.M, p.N, high);
      }
      if constexpr (!PrefetchNext) valid = advance();
    }
  }
};

}  // namespace deep_gemm::dense_fused::swiglu_config
