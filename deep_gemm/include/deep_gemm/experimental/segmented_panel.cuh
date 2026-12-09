/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
 * Copyright (c) 2023 - 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

#pragma once
namespace cutlass::gemm::collective {
// Segmented A has one physical gap per K256. Keep the TSM ring alive across
// the store. The last Stages - 1 issues load panels of the next output tile.
// Base supplies the same A/B/scale descriptors and MMA layout as the dense path.
template <class Base, int Groups>
struct SegmentPanelPipeline : Base {
  using typename Base::Params;
  using typename Base::TileShape;
  using typename Base::ElementScale;
  using typename Base::ElementAccumulator;
  using typename Base::SmemLayoutA;
  using typename Base::SmemLayoutB;
  using typename Base::SharedStorage;
  using typename Base::RealSmemLayoutSFA;
  using typename Base::RealSmemLayoutSFB;
  using typename Base::TiledMma;
  using typename Base::SmemCopyAtomA;
  using typename Base::SmemCopyAtomB;
  using typename Base::SmemLayoutSFA;
  using typename Base::SmemLayoutSFB;
  using typename Base::DispatchPolicy;
  using typename Base::TransformA;
  using typename Base::TransformB;
  using Base::NumThreadsPerCTA;
  using Base::WarpInterleaving;
  using Base::ScaleMsPerTile;
  using Base::ScaleNsPerTile;
  using Base::ScaleKsPerTile;
  using Base::ScalePromotionInterval;
  using Base::ScaleGranularityK;
  using Base::gmem_tiled_copy_A;
  using Base::gmem_tiled_copy_B;
  using Base::gmem_tiled_copy_SFA;
  using Base::gmem_tiled_copy_SFB;
  template <
    class... Ts,
    class FrgTensorC
  >
  CUTLASS_DEVICE void
  run_segments (
      Params const& mainloop_params,
      cute::tuple<Ts...> const& load_inputs,
      FrgTensorC &accum,
      int thread_idx,
      char *smem_buf, cute::tuple<Ts...> const& next, bool has_next, bool& first_tile)
  {
    using namespace cute;

    static_assert(is_rmem<FrgTensorC>::value, "C tensor must be rmem resident.");
    static_assert(rank(SmemLayoutA{}) == 3,
      "MainloopPPUCpAsync must have a pipeline mode in the smem layout.");
    static_assert(rank(SmemLayoutB{}) == 3,
      "MainloopPPUCpAsync must have a pipeline mode in the smem layout.");

    int warp_idx = canonical_warp_idx_sync();
    int aiu_warp_group_thread_idx = warp_idx * 32;
    int warp_group_id = warp_idx / 8;

    Tensor gA = get<0>(load_inputs);
    Tensor gB = get<1>(load_inputs);

    // Construct shared memory tiles
    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem_buf);
    Tensor sA = make_tensor(make_smem_ptr(storage.smem_a.data()), SmemLayoutA{}); // (BLK_M,BLK_K,PIPE)
    Tensor sB = make_tensor(make_smem_ptr(storage.smem_b.data()), SmemLayoutB{}); // (BLK_N,BLK_K,PIPE)

    CUTE_STATIC_ASSERT_V(size<0>(gA) == size<0>(sA));                          // BLK_M
    CUTE_STATIC_ASSERT_V(size<1>(gA) == size<1>(sA));                          // BLK_K
    CUTE_STATIC_ASSERT_V(size<0>(gB) == size<0>(sB));                          // BLK_N
    CUTE_STATIC_ASSERT_V(size<1>(gB) == size<1>(sB));                          // BLK_K
    CUTE_STATIC_ASSERT_V(size<1>(sA) == size<1>(sB));                          // BLK_K
    CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sA));        // PIPE
    CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sB));        // PIPE

    // Partition the copying of A and B tiles across the threads
    auto gmem_thr_copy_A = gmem_tiled_copy_A.get_slice(thread_idx);
    auto gmem_thr_copy_B = gmem_tiled_copy_B.get_slice(thread_idx);

    Tensor tAgA = gmem_thr_copy_A.partition_S(gA);                             // (ACPY,ACPY_M,ACPY_K,k)
    Tensor tAsA = gmem_thr_copy_A.partition_D(sA);                             // (ACPY,ACPY_M,ACPY_K,PIPE)
    Tensor tBgB = gmem_thr_copy_B.partition_S(gB);                             // (BCPY,BCPY_N,BCPY_K,k)
    Tensor tBsB = gmem_thr_copy_B.partition_D(sB);                             // (BCPY,BCPY_N,BCPY_K,PIPE)

    Tensor gSFA = get<2>(load_inputs);
    Tensor gSFB = get<3>(load_inputs);

    auto sSFA = make_tensor(cute::make_smem_ptr(storage.smem_SFA.data()), RealSmemLayoutSFA{});
    auto sSFB = make_tensor(cute::make_smem_ptr(storage.smem_SFB.data()), RealSmemLayoutSFB{});

    auto gmem_thr_copy_SFA = gmem_tiled_copy_SFA.get_slice(thread_idx);
    Tensor tSFAgSFA = gmem_thr_copy_SFA.partition_S(gSFA);
    Tensor tSFAsSFA = gmem_thr_copy_SFA.partition_D(sSFA);

    auto gmem_thr_copy_SFB = gmem_tiled_copy_SFB.get_slice(thread_idx);
    Tensor tSFBgSFB = gmem_thr_copy_SFB.partition_S(gSFB);
    Tensor tSFBsSFB = gmem_thr_copy_SFB.partition_D(sSFB);

    Tensor next_a = gmem_thr_copy_A.partition_S(get<0>(next));
    Tensor next_b = gmem_thr_copy_B.partition_S(get<1>(next));
    Tensor next_sa = gmem_thr_copy_SFA.partition_S(get<2>(next));
    Tensor next_sb = gmem_thr_copy_SFB.partition_S(get<3>(next));
    auto prefetch_next = [&](auto role, int slot, int k_idx) {
      constexpr int producer = decltype(role)::value;
      if constexpr (producer == 0) {
        copy(gmem_tiled_copy_A, next_a(_,_,_,k_idx), tAsA(_,_,_,slot));
        copy(gmem_tiled_copy_B, next_b(_,_,_,k_idx), tBsB(_,_,_,slot));
      } else if constexpr (producer == 1) {
        copy(gmem_tiled_copy_SFB, next_sb(_,_,_,k_idx), tSFBsSFB(_,_,_,slot));
      } else if constexpr (producer == 2) {
        copy(gmem_tiled_copy_SFA, next_sa(_,_,_,k_idx), tSFAsSFA(_,_,_,slot));
      }
    };
    auto copy_to_tsm = [&](auto producer_tag, int k_pipe_write, int k_idx) {
      constexpr int ProducerWarpIdx = decltype(producer_tag)::value;
      if constexpr (ProducerWarpIdx == 0) {
        copy(gmem_tiled_copy_A, tAgA(_,_,_,k_idx), tAsA(_,_,_,k_pipe_write));
        copy(gmem_tiled_copy_B, tBgB(_,_,_,k_idx), tBsB(_,_,_,k_pipe_write));
      } else if constexpr (ProducerWarpIdx == 1 || ProducerWarpIdx == 2) {
        if constexpr (ProducerWarpIdx == 2) {
          copy(gmem_tiled_copy_SFA, tSFAgSFA(_,_,_,k_idx), tSFAsSFA(_,_,_,k_pipe_write));
        } else {
          copy(gmem_tiled_copy_SFB, tSFBgSFB(_,_,_,k_idx), tSFBsSFB(_,_,_,k_pipe_write));
        }
      }
    };

    constexpr int stages = DispatchPolicy::Stages;
    static_assert(Groups % stages == 0);
    constexpr int start = 0;
    if (first_tile) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < stages - 1; ++i) {
        if (warp_idx == 0) copy_to_tsm(Int<0>{}, i, i);
        if (warp_idx == 1) copy_to_tsm(Int<1>{}, i, i);
        if (warp_idx == 2) copy_to_tsm(Int<2>{}, i, i);
        cp_async_fence();
      }
    }
    // At iteration g, slot (start + g) % stages is consumed and the preceding
    // slot is free. After Groups iterations the read head advances by Groups.
    first_tile = false;
    int k_tile_count = Groups - (stages - 1);
    // MMA Atom partitioning
    //

    // Tile MMA compute thread partitions and allocate accumulators
    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    Tensor tCrA = thr_mma.partition_fragment_A(sA(_,_,_0{}));                     // (MMA,MMA_M,MMA_K)
    Tensor tCrB = thr_mma.partition_fragment_B(sB(_,_,_0{}));                     // (MMA,MMA_N,MMA_K)

    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum));                     // MMA_M
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum));                     // MMA_N
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                      // MMA_K

    using EngineAccum =  typename FrgTensorC::engine_type;
    using LayoutAccum =  typename FrgTensorC::layout_type;
    MixAccumulation<EngineAccum, LayoutAccum, ElementAccumulator> accumulation(accum, ScalePromotionInterval, size<2>(tCrA));

    //
    // Copy Atom retiling
    //
    auto smem_tiled_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
    auto smem_thr_copy_A   = smem_tiled_copy_A.get_thread_slice(aiu_warp_group_thread_idx);
    Tensor tCsA            = smem_thr_copy_A.partition_S(make_mix_tensor_like(sA));                  // (CPY,CPY_M,CPY_K,PIPE)

    Tensor tCrA_copy_view  = smem_thr_copy_A.retile_D(tCrA);                   // (CPY,CPY_M,CPY_K)
    CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));            // CPY_M
    CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCrA_copy_view));            // CPY_K

    auto smem_tiled_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
    auto smem_thr_copy_B   = smem_tiled_copy_B.get_thread_slice(aiu_warp_group_thread_idx);
    Tensor tCsB            = smem_thr_copy_B.partition_S(make_mix_tensor_like(sB));                  // (CPY,CPY_N,CPY_K,PIPE)
    Tensor tCrB_copy_view  = smem_thr_copy_B.retile_D(tCrB);                   // (CPY,CPY_N,CPY_K)
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // CPY_N
    CUTE_STATIC_ASSERT_V(size<2>(tCsB) == size<2>(tCrB_copy_view));            // CPY_K

    // Block scaling
    auto layout_sSFA_copy = make_layout(
      make_shape(shape<0>(SmemLayoutSFA{}), get<1>(TileShape{}),
                 make_shape(shape<1>(SmemLayoutSFA{}), shape<2>(SmemLayoutSFA{}))),
      make_stride(stride<0>(SmemLayoutSFA{}), _0{},
                  make_stride(stride<1>(SmemLayoutSFA{}), stride<2>(SmemLayoutSFA{}))));
    auto layout_sSFB_copy = make_layout(
      make_shape(get<0>(TileShape{}), shape<0>(SmemLayoutSFB{}),
                 make_shape(shape<1>(SmemLayoutSFB{}), shape<2>(SmemLayoutSFB{}))),
      make_stride(_0{}, stride<0>(SmemLayoutSFB{}),
                  make_stride(stride<1>(SmemLayoutSFB{}), stride<2>(SmemLayoutSFB{}))));
    Tensor sSFA_copy = make_tensor(cute::make_smem_ptr(storage.smem_SFA.data()), layout_sSFA_copy);
    Tensor sSFB_copy = make_tensor(cute::make_smem_ptr(storage.smem_SFB.data()), layout_sSFB_copy);

    Tensor tCsSFA = tiled_mma.get_slice(thread_idx).partition_C(sSFA_copy);
    Tensor tCsSFB = tiled_mma.get_slice(thread_idx).partition_C(sSFB_copy);
    Tensor tCrSFA = make_fragment_like<ElementScale>(tCsSFA(_, _, _, _0{}));
    Tensor tCrSFB = make_fragment_like<ElementScale>(tCsSFB(_, _, _, _0{}));

    //
    // PIPELINED MAIN LOOP
    //

    // Current pipe index in smem to read from
    int smem_pipe_read = start;
    // Current pipe index in smem to write to
    int smem_pipe_write = start ? start - 1 : stages - 1;

    int smem_scale_pipe_read = smem_pipe_read;

    Tensor tCsA_p = tCsA(_,_,_,smem_pipe_read);
    Tensor tCsB_p = tCsB(_,_,_,smem_pipe_read);

    // Size of the register pipeline
    auto K_BLOCK_MAX = size<2>(tCrA_copy_view);
    auto K_ATOM_PER_COPY = size<2>(tCrA) / size<2>(tCrA_copy_view);
    auto K_BLOCK_GROUP = K_BLOCK_MAX / Int<ScaleKsPerTile>{};

    // PREFETCH register pipeline
    if (K_BLOCK_MAX > 1) {
      // Wait until our first prefetched tile is loaded in
      cp_async_wait<DispatchPolicy::Stages-2>();
      __syncthreads();

      // Prefetch the first rmem from the first k-tile
      copy(smem_tiled_copy_A, tCsA_p(_,_,_0{}), tCrA_copy_view(_,_,_0{}));
      copy(smem_tiled_copy_B, tCsB_p(_,_,_0{}), tCrB_copy_view(_,_,_0{}));
      copy(tCsSFA(_,_,_,make_coord(_0{}, start)), tCrSFA);
      copy(tCsSFB(_,_,_,make_coord(_0{}, start)), tCrSFB);
    }
    if constexpr (WarpInterleaving) {
      if (warp_group_id == 1) {
        __ppu_barrier_arrive(5, NumThreadsPerCTA, 0);
      }
    }

    // Specialize barrier IDs by group while preserving the shared loop body.
    auto run_group = [&](auto group_tag, auto producer_tag) {
      constexpr int WarpGroupId = decltype(group_tag)::value;
      auto preprocess_scale = [&]() {
        clear(accumulation());
        if constexpr (WarpInterleaving) {
          __ppu_barrier_sync(5 + WarpGroupId, NumThreadsPerCTA, 0); // group 0 wait bar 5, group 1 wait bar 6
        }
        if constexpr (ScaleMsPerTile == 1 && ScaleNsPerTile == 1) {
          tCrSFA(_0{}) = tCrSFA(_0{}) * tCrSFB(_0{});
        }
        if constexpr (ScaleMsPerTile  > 1 && ScaleNsPerTile == 1) {
          ElementScale scale_b = tCrSFB(_0{});
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(filter_zeros(tCrSFA)); i++) {
            filter_zeros(tCrSFA)(i) = filter_zeros(tCrSFA)(i) * scale_b;
          }
        }
        if constexpr (ScaleMsPerTile == 1 && ScaleNsPerTile  > 1) {
          ElementScale scale_a = tCrSFA(_0{});
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(filter_zeros(tCrSFB)); i++) {
            filter_zeros(tCrSFB)(i) = filter_zeros(tCrSFB)(i) * scale_a;
          }
        }
      };

      auto process_scale_and_copy = [&](int k_pipe_read, int k_idx = _0{}) {
        // Block scale the accumulators with reg tensor `tCrSFA` and `tCrSFB`
        if constexpr (ScaleMsPerTile == 1 && ScaleNsPerTile == 1) {
          ElementScale scale_ab = tCrSFA(_0{});
          accumulation.scale(scale_ab);
        }
        if constexpr (ScaleMsPerTile  > 1 && ScaleNsPerTile == 1) {
          accumulation.scale(tCrSFA);
        }
        if constexpr (ScaleMsPerTile == 1 && ScaleNsPerTile  > 1) {
          accumulation.scale(tCrSFB);
        }
        if constexpr (ScaleMsPerTile  > 1 && ScaleNsPerTile  > 1) {
          accumulation.scale(tCrSFA, tCrSFB);
        }

        copy(tCsSFB(_,_,_,make_coord(k_idx, k_pipe_read)), tCrSFB);
        copy(tCsSFA(_,_,_,make_coord(k_idx, k_pipe_read)), tCrSFA);
      };

      CUTLASS_PRAGMA_NO_UNROLL
      while (k_tile_count > -(DispatchPolicy::Stages-1)) {
        // Pipeline the outer products with a static for loop.
        //
        // Note, the for_each() function is required here to ensure `k_block` is of type Int<x>.
        for_each(make_int_sequence<K_BLOCK_MAX>{}, [&] (auto k_block) {
          if (k_block == K_BLOCK_MAX - 1) {
            // Slice the smem_pipe_read smem
            tCsA_p = tCsA(_,_,_,smem_pipe_read);
            tCsB_p = tCsB(_,_,_,smem_pipe_read);

            // Commit the smem for smem_pipe_read
            cp_async_wait<DispatchPolicy::Stages-2>();
            if constexpr (WarpInterleaving) {
              __ppu_barrier_sync(3 + WarpGroupId, NumThreadsPerCTA / 2, 0);   // warp group sync
            } else {
              __syncthreads();
            }
          }
          if (k_block % K_BLOCK_GROUP == 0) {
            preprocess_scale();
          }
          // Load A, B shmem->regs for k_block+1
          auto k_block_next = (k_block + Int<1>{}) % K_BLOCK_MAX;  // static
          copy(smem_tiled_copy_A, tCsA_p(_,_,k_block_next), tCrA_copy_view(_,_,k_block_next));
          copy(smem_tiled_copy_B, tCsB_p(_,_,k_block_next), tCrB_copy_view(_,_,k_block_next));

          CUTLASS_PRAGMA_UNROLL
          for (int k_loop = 0; k_loop < K_ATOM_PER_COPY; k_loop++) {
            auto atom_idx = k_block * K_ATOM_PER_COPY + k_loop;
            if constexpr (WarpInterleaving)
              if (atom_idx == K_BLOCK_MAX * K_ATOM_PER_COPY - 1)
                __ppu_barrier_arrive(6 - WarpGroupId, NumThreadsPerCTA, 0);
            // Transform before compute
            cute::transform(tCrA(_,_,atom_idx), TransformA{});
            cute::transform(tCrB(_,_,atom_idx), TransformB{});
            // gemm for one tiled_mma atom on K
            cute::gemm(tiled_mma, tCrA(_,_,atom_idx), tCrB(_,_,atom_idx), accumulation());
          }
          // Issue the next tile after the first MMA block.
          if (k_block == 0) {
            if (k_tile_count > 0)
              copy_to_tsm(producer_tag, smem_pipe_write, Groups - k_tile_count);
            else if (has_next)
              prefetch_next(producer_tag, smem_pipe_write, -k_tile_count);
            cp_async_fence();

            // Advance the tile
            --k_tile_count;

            // Advance the pipe before the last-block wait.
            smem_pipe_write = smem_pipe_read;
            ++smem_pipe_read;
            smem_pipe_read = (smem_pipe_read == DispatchPolicy::Stages) ? 0 : smem_pipe_read;
          }
          if constexpr (ScaleKsPerTile > 1) {
            if (k_block_next % K_BLOCK_GROUP == 0) {    // ctaK = 256
              process_scale_and_copy(smem_scale_pipe_read, k_block_next / K_BLOCK_GROUP * ScaleGranularityK);
              smem_scale_pipe_read = smem_pipe_read;
            }
          } else {                                      // ctaK = 128
            if (k_block_next == 0) {
              process_scale_and_copy(smem_pipe_read);
            }
          }
        }); // for_each
      }
    };

    // Non-producer warps keep their original physical group; -1 disables gmem copies.
    auto run_non_producer = [&]() {
      if constexpr (WarpInterleaving) {
        if (warp_group_id == 0) {
          run_group(Int<0>{}, Int<-1>{});
        } else {
          run_group(Int<1>{}, Int<-1>{});
        }
      } else {
        run_group(Int<0>{}, Int<-1>{});
      }
    };

    // Select a producer role once, before entering the steady-state loop.
    switch (warp_idx) {
      case 0: run_group(Int<0>{}, Int<0>{}); break;  // A/B
      case 1: run_group(Int<0>{}, Int<1>{}); break;  // SFB
      case 2: run_group(Int<0>{}, Int<2>{}); break;  // SFA
      default: run_non_producer(); break;
    }
    if constexpr (WarpInterleaving) {
      if (warp_group_id == 0) {
        __ppu_barrier_sync(5, NumThreadsPerCTA, 0);
      }
    }

    if (!has_next) cp_async_wait<0>();
  }
};
}


namespace deep_gemm::dense_fused {
// The output is written from registers. Replace the unused final prefetches
// of one tile with the first K groups of the next tile on the same CU.
template <class Kernel, int K>
struct SegmentPanelKernel : Kernel {
    using Loop = cutlass::gemm::collective::SegmentPanelPipeline<typename Kernel::CollectiveMainloop, K / 128>;
    using Tile = typename Kernel::TileShape;
    using Epilogue = typename Kernel::CollectiveEpilogue;
    CUTLASS_DEVICE void operator()(const typename Kernel::Params& p, char* storage) {
        using namespace cute;
        auto& shared = reinterpret_cast<typename Kernel::SharedStorage*>(storage)->tensors;
        typename Kernel::TileScheduler scheduler{p.scheduler};
        const auto problem = p.problem_shape;
        const Tile tile{};
        typename Kernel::TiledMma mma;
        const int tid = threadIdx.x;
        bool first_tile = true;
        uint32_t im = 0, in = 0;
        bool active = scheduler.fetch_next_work(im, in);
        #pragma clang loop unroll(disable)
        while (active) {
            Loop loop;
            const auto block = make_coord(im, in, _, 0);
            auto inputs = loop.load_init(problem, block, p.mainloop);
            auto residue = make_tuple(get<0>(problem) - int(size<0>(tile)) * int(im),
                                      get<1>(problem) - int(size<1>(tile)) * int(in), 0);
            active = scheduler.fetch_next_work(im, in);
            auto next_block = make_coord(active ? im : 0, active ? in : 0, _, 0);
            auto next = loop.load_init(problem, next_block, p.mainloop);
            auto acc = partition_fragment_C(mma, take<0,2>(tile));
            clear(acc);
            loop.run_segments(p.mainloop, inputs, acc, tid, storage, next, active, first_tile);
            Epilogue epilogue{p.epilogue, shared.epilogue};
            epilogue(problem, tile, block, acc, mma, residue, tid, storage);
        }
    }
};
}
