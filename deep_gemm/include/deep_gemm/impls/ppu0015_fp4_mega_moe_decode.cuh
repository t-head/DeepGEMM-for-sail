#pragma once

#include <deep_gemm/impls/ppu0015_fp4_fp4_mega_moe.cuh>

namespace deep_gemm {

// Both projections use the same compact expert layout. GEMM1 publishes a tile
// after quantization. GEMM2 can consume earlier experts while later tiles drain.
template <int UpN, int UpK, int DownN, int DownK, int Groups, int Ranks, int TopK,
          int BM, int BN, int BK, int WM, int WN, int Stages, int Copies, int Stripe,
          int Smem, int Parts, int Reducers, int DownBN, int DownWN, int DownStages, Stage1RoutePolicy Routes,
          GatedActivation Activation, bool ApplyClamp, bool HasLinearBeta,
          class SharedUp = void, class SharedDown = void,
          class Up = MegaMoEMxfp4Kernel<UpN, UpK, BM, BN, BK, WM, WN, Groups, Stages, Ranks,
                                       MegaMoEPhaseKind::Linear1, Copies, Stripe, TopK, ApplyClamp, false, false,
                                       Activation, HasLinearBeta, true, false, Routes>,
          class Down = MegaMoEMxfp4Kernel<DownN, DownK, BM, DownBN, BK, WM,
                                         DownWN, Groups, DownStages, Ranks,
                                         MegaMoEPhaseKind::Linear2, 0, 0, TopK>>
__global__ __launch_bounds__((BM / WM) * (BN / WN) * 32, 1)
void ppu0015_fp4_mega_moe_decode(
        typename Up::Kernel::MainloopArguments up, typename Up::Kernel::EpilogueParams quant,
        sched::MegaMoESchedulerArguments scheduler, typename Down::Kernel::MainloopArguments down,
        typename Down::Kernel::EpilogueParams scatter, layout::MegaMoESignals* signals,
        layout::SymBuffer<Ranks> peers, MegaMoEReduceParams reduce
#if DG_MEGAMOE_HAS_SHARED
        , SharedFP8Params local_up, SharedFP8Params local_down
#endif
        ) {
    using Tile = typename Down::Kernel::TileShape;
    // Both K dimensions count packed FP4 bytes. Gated activation halves UpN.
    static_assert(UpK * 2 == DownN && UpN == 4 * DownK);
    static_assert(BM >= 32 && BN == 256 && BK == 64);
    static_assert(Up::Kernel::SharedStorageSize <= Smem && Down::Kernel::SharedStorageSize <= Smem);
    extern __shared__ char scratch[];
    const auto generation = comm::next_dispatch_generation(scheduler.sym_buffer);
#if DG_MEGAMOE_HAS_SHARED
    static_assert(SharedUp::SharedStorageSize <= Smem && SharedDown::SharedStorageSize <= Smem);
    static_assert(SharedUp::MaxThreadsPerBlock == Up::Kernel::MaxThreadsPerBlock &&
                  SharedDown::MaxThreadsPerBlock == Down::Kernel::MaxThreadsPerBlock);
    const auto rows_shared = min(local_up.rows, local_up.control->rows);
    typename Up::Kernel op;
    op.template operator()<SharedUp>(up, quant, scheduler, signals, scratch, {}, generation,
                                     nullptr, &local_up, rows_shared);
    // First CTAs leaving the routed up queue can already compute local W2.
    // scatter_release joins these stores before the final reduce.
    SharedDown::run(local_down, rows_shared, scratch, SharedUp::template quantizers<Copies>(rows_shared));
#else
    typename Up::Kernel{}(up, quant, scheduler, signals, scratch, {}, generation);
#endif

    const int tid = threadIdx.x;
    static_assert(Up::Kernel::MaxThreadsPerBlock == Down::Kernel::MaxThreadsPerBlock);
    using Scheduler = typename Down::Scheduler;
    const TileSchedulerArguments params{scheduler.shape_m, scheduler.grouped_layout};
    Scheduler state{params};
    sched::IndexedMegaMoEBlocks metadata{scheduler.copy_grouped_layout,
                                         static_cast<uint32_t>(scheduler.copy_grouped_layout[MegaMoEBlockTable::kBlockCount])};
    const sched::MegaMoEWorkQueue queue{scheduler.decode_queue(), reinterpret_cast<uint32_t*>(scratch)};
    // A short M panel often has less than a full wave of down tiles.
    // Assign that wave directly and reserve the counter for overflow.
    bool first = BM == 32;
    #pragma clang loop licm(disable)
    while (true) {
        __syncthreads();
        uint32_t ticket = blockIdx.x;
        if (!first) {
            queue.prime(tid);
            ticket = (BM == 32 ? gridDim.x : 0) + queue.current();
        }
        first = false;
        uint32_t m_block, n_block;
        if (!state.template select_work<BM, Scheduler::kNumNBlocks>(ticket, m_block, n_block, metadata))
            break;
        const int rows = state.curr_problem_m();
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
    comm::scatter_release<Ranks>(*signals, peers, gridDim.x, blockIdx.x, tid, generation, DownBN == 256);
#if DG_MEGAMOE_HAS_SHARED
    // All local W2 readers have left the queue. Compute may run again on
    // the same staged inputs without another pre-dispatch.
    if (blockIdx.x == 0 && tid == 0) {
        local_up.control->up_ready = 0;
        local_up.control->quant_ready = 0;
    }
#endif
    comm::rank_barrier<Ranks, true>(signals->scatter_arrivals, generation, reinterpret_cast<uint32_t*>(scratch));
    mega_moe_reduce<typename Down::Kernel, Ranks, TopK, DownN, Groups, Parts, Reducers, true>(
        peers, scheduler.shape_m / Ranks, reduce, *reinterpret_cast<const uint64_t*>(scratch)
#if DG_MEGAMOE_HAS_SHARED
        , static_cast<const __ppu_bfloat16*>(local_down.output), rows_shared
#endif
        );
}

}  // namespace deep_gemm
