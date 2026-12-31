#pragma once

#include <deep_gemm/impls/ppu0015_fp4_fp4_mega_moe.cuh>

namespace deep_gemm {

// The projections share an expert layout. Grouped queues can start down tiles
// from the published prefix while the remaining up CTAs drain.
template <int UpN, int UpK, int DownN, int DownK, int Groups, int Ranks, int TopK,
          int BM, int BN, int BK, int WM, int WN, int Stages, int Copies, int Stripe,
          int Smem, int Parts, int Reducers, int DownBN, int DownWN, int DownStages, Stage1RoutePolicy Routes,
          GatedActivation Activation, bool ApplyClamp, bool HasLinearBeta, bool UpRegisterQuant, int Workers = 1,
          class Up = MegaMoEMxfp4Kernel<UpN, UpK, BM, BN, BK, WM, WN, Groups, Stages, Ranks,
                                       MegaMoEPhaseKind::Linear1, UpRegisterQuant, Copies, Stripe, TopK, ApplyClamp, false, false,
                                       Activation, HasLinearBeta, true, false, Routes, Workers, 1, false, (Workers > 1)>,
          class Down = MegaMoEMxfp4Kernel<DownN, DownK, BM, DownBN, BK, WM,
                                         DownWN, Groups, DownStages, Ranks,
                                         MegaMoEPhaseKind::Linear2, false, 0, 0, TopK>>
__global__ __launch_bounds__((BM / WM) * (BN / WN) * 32,
                             (BM <= 64 && WM == 32 && BK == 64 && BN == 256 && DownBN >= 128) ? 4 : 1)
void ppu0015_fp4_mega_moe_decode(
        typename Up::Kernel::MainloopArguments up, typename Up::Kernel::EpilogueParams quant,
        sched::MegaMoESchedulerArguments scheduler, typename Down::Kernel::MainloopArguments down,
        typename Down::Kernel::EpilogueParams scatter, layout::MegaMoESignals* signals,
        layout::SymBuffer<Ranks> peers, MegaMoEReduceParams reduce) {
    // Both K dimensions count packed FP4 bytes. Gated activation halves UpN.
    static_assert(UpK * 2 == DownN && UpN == 4 * DownK);
    static_assert(UpK > BK && DownK > BK);
    static_assert(BM >= 32 && BN == 256 && BK == 64);
    static_assert(Up::Kernel::SharedStorageSize <= Smem && Down::Kernel::SharedStorageSize <= Smem);
    extern __shared__ char scratch[];
    const auto generation = comm::next_dispatch_generation(scheduler.sym_buffer);
    typename Up::Kernel{}(up, quant, scheduler, signals, scratch, {}, generation);

    const int tid = threadIdx.x;
    uint32_t phase = 0;
    uint32_t pending = (tid == 0);
    if constexpr (Up::kJoinAfterUp) {
        static_assert(BN == DownBN);
        __syncthreads();
        if (tid == 0)
            phase = comm::grid_arrive(*signals, gridDim.x, blockIdx.x);
    }
    static_assert(Up::Kernel::MaxThreadsPerBlock == Down::Kernel::MaxThreadsPerBlock);
    using Scheduler = typename Down::Scheduler;
    const TileSchedulerArguments params{scheduler.shape_m, scheduler.grouped_layout};
    Scheduler state{params};
    sched::IndexedMegaMoEBlocks metadata{scheduler.copy_grouped_layout,
                                         static_cast<uint32_t>(scheduler.copy_grouped_layout[MegaMoEBlockTable::kBlockCount])};
    // The previous epilogue has already joined the CTA. Keep the next
    // ticket separate so it cannot alias the scatter or operand storage.
    __shared__ uint32_t down_ticket;
    const sched::MegaMoEWorkQueue queue{scheduler.decode_queue(), &down_ticket};
    // Avoid holding a down ticket across MMA on short, single-worker queues.
    constexpr bool claim_ahead = (Workers > 1 && Up::kPrefetchL1) || Up::kDecodeGroupM > 1;
    if constexpr (claim_ahead) queue.prime(tid);
    bool did_scatter = false;
    #pragma clang loop licm(disable)
    while (true) {
        if constexpr (!claim_ahead) queue.prime(tid);
        uint32_t m_block, n_block;
        if (!state.template select_work<BM, Scheduler::kNumNBlocks, Up::kDecodeGroupM>(queue.current(), m_block, n_block, metadata))
            break;
        did_scatter = true;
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

        // Grouped tickets need not follow M order. Use the actual panel index.
        if (pending) {
            if (Up::publish_panel(state.curr_global_block_m_idx)) {
                auto* done = scheduler.decode_completion(state.curr_global_block_m_idx);
                while (tix::ld_acq(done) != Up::Scheduler::kNumNBlocks) {}
#if defined(DG_MEGAMOE_DECODE_PAIR)
                // Each ticket writes half the gated columns of both panels.
                if (Up::pair_up(m_block, rows)) {
                    const auto sibling = state.curr_global_block_m_idx + 1u - 2u * (m_block & 1u);
                    if (Up::publish_panel(sibling)) {
                        auto* other = scheduler.decode_completion(sibling);
                        while (tix::ld_acq(other) != Up::Scheduler::kNumNBlocks) {}
                    } else {
                        comm::grid_wait(*signals, phase);
                        pending = 0;
                    }
                }
#endif
            } else {
                comm::grid_wait(*signals, phase);
                pending = 0;
            }
        }
        __syncthreads();
        // The CTA retired its ticket. MMA barriers publish the next claim.
        // Leave the operand producers free to issue the first loads.
        if constexpr (claim_ahead) {
            constexpr int threads = Down::Kernel::MaxThreadsPerBlock;
            constexpr int claimant = threads > 4 * 32 ? threads - 32 : 0;
            if (tid == claimant) queue.claim(0);
        }
        // Fetch the route after publication but before the down projection.
        layout::TokenSrcMetadata route{};
        if constexpr (Down::kEarlyRoute)
            route = Down::load_scatter_route(scatter.src_info, state.curr_offset_m(), m_block, rows, tid);

        // Keep one completion counter per original panel. Only the local
        // MMA shape changes, so the shortened tile must retain its row origin.
        auto compute = [&](auto height) {
            constexpr int h = decltype(height)::value;
            using Loop = typename Down::template MainloopFor<h>;
            using Tile = typename Loop::TileShape;
            static_assert(BM % h == 0 && sizeof(typename Loop::SharedStorage) <= Smem);
            typename Loop::Params params{tile.problem_shape, tile.ptr_A, tile.dA, tile.ptr_B, tile.dB,
                                         tile.ptr_scale_A, tile.dSFA, tile.ptr_scale_B, tile.dSFB};
            typename Down::Mma mma;
            auto acc = partition_fragment_C(mma, take<0, 2>(Tile{}));
            auto coord = make_coord(m_block * (BM / h), n_block, _, 0);
            auto shape = make_shape(rows, DownN, DownK, 1);
            auto residue = Loop::compute_tile(params, shape, coord, acc, tid, scratch);
            typename Down::Epilogue ep{scatter, *reinterpret_cast<typename Down::Epilogue::SharedStorage*>(scratch)};
            ep(shape, Tile{}, coord, acc, mma, residue, tid, scratch, state.problem_index(), state.curr_offset_m(), peers, route);
        };
        Up::decode_panel(rows - m_block * BM, compute);
    }
    // Even a CTA with no down work must drain the phase before scatter_release.
    if constexpr (Up::kJoinAfterUp) {
        if (pending) comm::grid_wait(*signals, phase);
    }
    comm::scatter_release<Ranks>(*signals, peers, gridDim.x, blockIdx.x, tid, generation, DownBN == 256, did_scatter);
    constexpr bool wait_by_rank = Up::kDecodeGroupM > 1 || Up::kJoinAfterUp;
    constexpr bool batch_reduce = (BM <= 64 && WM == 32 && BK == 64 && BN == 256 && TopK > 6);
    if constexpr (wait_by_rank) {
        static_assert(Down::Kernel::kWaitByRank);
        moe_reduce_dispatch<true, TopK, DownN, Ranks, Down::Kernel::MaxThreadsPerBlock,
                            Parts, Reducers, epilogue::kTokenPanelMask<DownN>, true, batch_reduce>(
            peers.template get_base_ptr<const __ppu_bfloat16*>(), reduce.ids, reduce.weights,
            static_cast<__ppu_bfloat16*>(reduce.output), scatter.token_capacity, Groups, reduce.tokens,
            0, signals->scatter_arrivals, generation);
    }
    // Drain unused ranks before the next dispatch reuses the same workspace.
    comm::rank_barrier<Ranks, true>(signals->scatter_arrivals, generation, reinterpret_cast<uint32_t*>(scratch));
    if constexpr (!wait_by_rank)
        mega_moe_reduce<typename Down::Kernel, Ranks, TopK, DownN, Groups, Parts, Reducers, true, batch_reduce>(
            peers, scheduler.shape_m / Ranks, reduce, *reinterpret_cast<const uint64_t*>(scratch));
}

}  // namespace deep_gemm
