#pragma once

#include <deep_gemm/impls/sm89_fp4_fp4_mega_moe.cuh>

namespace deep_gemm {

// Both projections use the same compact expert layout. GEMM1 publishes a tile
// after quantization. GEMM2 can consume earlier experts while later tiles drain.
template <int UpN, int UpK, int DownN, int DownK, int Groups, int Ranks, int TopK,
          int BM, int BN, int BK, int WM, int WN, int Stages, int Copies, int Stripe,
          int Smem, int Parts, int Reducers, int DownBN, int DownWN, int DownStages, Stage1RoutePolicy Routes,
          GatedActivation Activation, bool RegisterQuant = false, bool DynamicL1 = false,
          class Up = MegaMoEMxfp4Kernel<UpN, UpK, BM, BN, BK, WM, WN, Groups, Stages, Ranks,
                                       MegaMoEPhaseKind::Linear1, Copies, Stripe, TopK, true, false, false,
                                       Activation, true, true, false, Routes, RegisterQuant, DynamicL1>,
          class Down = MegaMoEMxfp4Kernel<DownN, DownK, BM, DownBN, BK, WM,
                                         DownWN, Groups, DownStages, Ranks,
                                         MegaMoEPhaseKind::Linear2>>
__global__
void sm89_fp4_mega_moe_decode(
        typename Up::Kernel::MainloopArguments up, typename Up::Kernel::EpilogueParams quant,
        sched::MegaMoESchedulerArguments scheduler, typename Down::Kernel::MainloopArguments down,
        typename Down::Kernel::EpilogueParams scatter, layout::MegaMoESignals* signals,
        layout::SymBuffer<Ranks> peers, MegaMoEReduceParams reduce) {
    using Tile = typename Down::Kernel::TileShape;
    // Both K dimensions count packed FP4 bytes. SwiGLU halves UpN.
    static_assert(UpK * 2 == DownN && UpN == 4 * DownK);
    static_assert(BM >= 32 && BN == 256 && BK == 64);
    static_assert(Up::Kernel::SharedStorageSize <= Smem && Down::Kernel::SharedStorageSize <= Smem);
    extern __shared__ char scratch[];
    const auto generation = comm::next_dispatch_generation(scheduler.sym_buffer);
    typename Up::Kernel{}(up, quant, scheduler, signals, scratch, {}, generation);

    const int tid = threadIdx.x;
    static_assert(Up::Kernel::MaxThreadsPerBlock == Down::Kernel::MaxThreadsPerBlock);
    using Scheduler = typename Down::Scheduler;
    const TileSchedulerArguments params{scheduler.shape_m, scheduler.grouped_layout};
    Scheduler state{params};
    sched::IndexedMegaMoEBlocks metadata{scheduler.copy_grouped_layout,
                                         static_cast<uint32_t>(scheduler.copy_grouped_layout[MegaMoEBlockTable::kBlockCount])};
    const sched::MegaMoEWorkQueue queue{scheduler.decode_queue(), reinterpret_cast<uint32_t*>(scratch)};
    #pragma clang loop licm(disable)
    while (true) {
        __syncthreads();
        queue.prime(tid);
        uint32_t m_block, n_block;
        if (!state.template select_work<BM, Scheduler::kNumNBlocks>(queue.current(), m_block, n_block, metadata))
            break;
        const int rows = state.curr_problem_m();
        if constexpr (DynamicL1 && DownBN == 256 && WM == 32 && DownWN == 64) {
            if (Up::has_m_pair(m_block, rows)) {
                using Hot = MegaMoEMxfp4Kernel<DownN, DownK, 2 * BM, DownBN / 2, BK, BM == 32 ? 32 : 64, BM == 32 ? 64 : 32, Groups, DownStages, Ranks,
                                             MegaMoEPhaseKind::Linear2>;
                using HotTile = typename Hot::Kernel::TileShape;
                static_assert(Hot::Kernel::MaxThreadsPerBlock == Down::Kernel::MaxThreadsPerBlock);
                static_assert(Hot::Kernel::SharedStorageSize <= Smem);
                typename Hot::Mainloop::Params h{{rows,DownN,DownK}, down.ptr_A + state.curr_offset_a(),down.dA,
                    down.ptr_B + state.curr_offset_b(),down.dB,
                    down.ptr_scale_A + state.curr_offset_mxfp4_scalea(),down.dSFA,
                    down.ptr_scale_B + state.curr_offset_mxfp4_scaleb(),down.dSFB};
                get<0>(h.dA) = DownK;
                get<0>(h.dB) = DownK;
                get<1>(h.dSFB) = DownN;
                if (tid == 0) {
                    auto* done = scheduler.decode_completion(state.curr_global_block_m_idx - (m_block & 1));
                    while (tix::ld_acq(done) != Up::Scheduler::kNumNBlocks) {}
                    while (tix::ld_acq(scheduler.decode_completion(state.curr_global_block_m_idx - (m_block & 1) + 1)) != Up::Scheduler::kNumNBlocks) {}
                }
                __syncthreads();
                typename Hot::Mma mma;
                auto acc = partition_fragment_C(mma, take<0, 2>(HotTile{}));
                auto coord = make_coord(m_block / 2, 2 * n_block + (m_block & 1), _, 0);
                auto shape = make_shape(rows, DownN, DownK, 1);
                auto residue = Hot::Mainloop::compute_tile(h, shape, coord, acc, tid, scratch);
                typename Hot::Epilogue ep{{scatter.thread, scatter.src_info, scatter.masked_m, scatter.token_capacity}, *reinterpret_cast<typename Hot::Epilogue::SharedStorage*>(scratch)};
                ep(shape, HotTile{}, coord, acc, mma, residue, tid, scratch, state.problem_index(), state.curr_offset_m(), peers);
                continue;
            }
        }
        typename Down::Mainloop::Params tile = down;
        tile.problem_shape = {rows, DownN, DownK};
        tile.ptr_A += state.curr_offset_a();
        tile.ptr_scale_A += state.curr_offset_mxfp4_scalea();
        tile.ptr_B += state.curr_offset_b();
        tile.ptr_scale_B += state.curr_offset_mxfp4_scaleb();
        get<0>(tile.dA) = DownK;
        get<0>(tile.dB) = DownK;
        get<1>(tile.dSFB) = DownN;

        // Every producer ticket for this block has already been issued. The
        // CTA barrier also protects scratch reuse after all warps read the ticket.
        if (tid == 0) {
            auto* done = scheduler.decode_completion(state.curr_global_block_m_idx);
            while (tix::ld_acq(done) != Up::Scheduler::kNumNBlocks) {}
            if constexpr (DynamicL1) {
                // Hot tiles split N. Both tickets must finish before either half of M is consumed.
                if (Up::has_m_pair(m_block, rows)) {
                    const auto first = state.curr_global_block_m_idx - (m_block & 1);
                    auto* other = scheduler.decode_completion(first + 1 - (m_block & 1));
                    while (tix::ld_acq(other) != Up::Scheduler::kNumNBlocks) {}
                }
            }
        }
        __syncthreads();
        typename Down::Mma mma;
        auto acc = partition_fragment_C(mma, take<0, 2>(Tile{}));
        auto coord = make_coord(m_block, n_block, _, 0);
        auto shape = make_shape(rows, DownN, DownK, 1);
        auto residue = Down::Mainloop::compute_tile(tile, shape, coord, acc, tid, scratch);
        typename Down::Epilogue ep{scatter, *reinterpret_cast<typename Down::Epilogue::SharedStorage*>(scratch)};
        ep(shape, Tile{}, coord, acc, mma, residue, tid, scratch, state.problem_index(), state.curr_offset_m(), peers);
    }
    comm::scatter_release<Ranks>(*signals, peers, gridDim.x, blockIdx.x, tid, generation, DownBN == 256 && !DynamicL1);
    comm::rank_barrier<Ranks, true>(signals->scatter_arrivals, generation, reinterpret_cast<uint32_t*>(scratch));
    mega_moe_reduce<typename Down::Kernel, Ranks, TopK, DownN, Groups, Parts, Reducers, true>(
        peers, scheduler.shape_m / Ranks, reduce, *reinterpret_cast<const uint64_t*>(scratch));
}

}  // namespace deep_gemm
