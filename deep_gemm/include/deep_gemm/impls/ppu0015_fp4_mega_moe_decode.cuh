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
    bool grid_joined = false;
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
    __shared__ uint32_t down_next_ready;
    const sched::MegaMoEWorkQueue queue{scheduler.decode_queue(), &down_ticket};
    constexpr int threads = Down::Kernel::MaxThreadsPerBlock;
    constexpr int kBStageBytes = DownBN * BK;
    constexpr int kSlabBytes = (BM / WM) * 16 * DownBN * int(sizeof(cutlass::bfloat16_t));
    constexpr int kFreeDownStages = DownStages - math::ceil_div(2 * kSlabBytes, kBStageBytes);
#if defined(DG_MEGAMOE_DECODE_DOWN_OVERLAP)
    constexpr int kDownPreload = (kFreeDownStages >= 2 && DownK >= DownStages * BK && DownStages >= 3) ? 2 : 0;
    constexpr bool kOverlapDown = (kDownPreload > 0) && (DownStages - kDownPreload <= 2);
#else
    constexpr int kDownPreload = 0;
    constexpr bool kOverlapDown = false;
#endif
    static_assert(!kOverlapDown || (kBStageBytes >= kSlabBytes &&
                                    (DownStages - kDownPreload) * kBStageBytes >= 2 * kSlabBytes));

    auto panel_ready_now = [&](uint32_t panel, uint32_t m_blk, uint32_t rows) -> bool {
        if (Up::publish_panel(panel)) {
            if (tix::ld_acq(scheduler.decode_completion(panel)) != Up::Scheduler::kNumNBlocks)
                return false;
#if defined(DG_MEGAMOE_DECODE_PAIR)
            if (Up::pair_up(m_blk, rows)) {
                const auto sibling = panel + 1u - 2u * (m_blk & 1u);
                if (Up::publish_panel(sibling)) {
                    if (tix::ld_acq(scheduler.decode_completion(sibling)) != Up::Scheduler::kNumNBlocks)
                        return false;
                } else {
                    return ((tix::ld_acq(&signals->grid_sync_count) ^ phase) & comm::kGridFinishTag) != 0;
                }
            }
#endif
            return true;
        }
        if constexpr (Up::kJoinAfterUp)
            return ((tix::ld_acq(&signals->grid_sync_count) ^ phase) & comm::kGridFinishTag) != 0;
        return true;
    };

    // Avoid holding a down ticket across MMA on short, single-worker queues.
    constexpr bool claim_ahead = (Workers > 1 && Up::kPrefetchL1) || Up::kDecodeGroupM > 1 || kOverlapDown;
    if constexpr (claim_ahead) queue.prime(tid);
    uint32_t m_block = 0, n_block = 0;
    bool more = true;
    if constexpr (claim_ahead) {
        more = state.template select_work<BM, Scheduler::kNumNBlocks, Up::kDecodeGroupM>(
            queue.current(), m_block, n_block, metadata);
    }
    int preloaded = 0;
    int dn_pipe_base = 0;
    bool did_scatter = false;

    #pragma clang loop licm(disable)
    while (true) {
        if constexpr (!claim_ahead) {
            queue.prime(tid);
            more = state.template select_work<BM, Scheduler::kNumNBlocks, Up::kDecodeGroupM>(
                queue.current(), m_block, n_block, metadata);
        }
        if (!more) break;
        did_scatter = true;
        const uint32_t cur_m = m_block, cur_n = n_block;
        const uint32_t cur_rows = state.curr_problem_m();
        const uint32_t cur_expert = state.problem_index();
        const uint32_t cur_offset_m = state.curr_offset_m();
        const uint32_t cur_panel = state.curr_global_block_m_idx;
        typename Down::Mainloop::Params tile = down;
        tile.problem_shape = {cur_rows, DownN, DownK};
        tile.ptr_A += state.curr_offset_a();
        tile.ptr_scale_A += state.curr_offset_mxfp4_scalea();
        tile.ptr_B += state.curr_offset_b();
        tile.ptr_scale_B += state.curr_offset_mxfp4_scaleb();
        get<0>(tile.dA) = DownK;
        get<0>(tile.dB) = DownK;
        get<1>(tile.dSFB) = DownN;

        // Grouped tickets need not follow M order. Use the actual panel index.
        if (!preloaded && !grid_joined) {
            bool joined_now = false;
            if constexpr (Up::kJoinAfterUp)
                joined_now = !Up::publish_panel(cur_panel);
            if (pending) {
                if (Up::publish_panel(cur_panel)) {
                    auto* done = scheduler.decode_completion(cur_panel);
                    while (tix::ld_acq(done) != Up::Scheduler::kNumNBlocks) {}
#if defined(DG_MEGAMOE_DECODE_PAIR)
                    // Each ticket writes half the gated columns of both panels.
                    if (Up::pair_up(cur_m, cur_rows)) {
                        const auto sibling = cur_panel + 1u - 2u * (cur_m & 1u);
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
            if (joined_now) grid_joined = true;
        }
        // The CTA retired its ticket. MMA barriers publish the next claim.
        // Leave the operand producers free to issue the first loads.
        if constexpr (claim_ahead) {
            constexpr int claimant = threads > 4 * 32 ? threads - 32 : 0;
            if (tid == claimant) queue.claim(0);
        }
        // Fetch the route after publication but before the down projection.
        layout::TokenSrcMetadata route{};
        if constexpr (Down::kEarlyRoute)
            route = Down::load_scatter_route(scatter.src_info, cur_offset_m, cur_m, cur_rows, tid);

        // Keep one completion counter per original panel. Only the local
        // MMA shape changes, so the shortened tile must retain its row origin.
        auto compute = [&](auto height) {
            constexpr int h = decltype(height)::value;
            using Loop = typename Down::template MainloopFor<h>;
            using Tile = typename Loop::TileShape;
            static_assert(BM % h == 0 && sizeof(typename Loop::SharedStorage) <= Smem);
            typename Loop::Params lp_params{tile.problem_shape, tile.ptr_A, tile.dA, tile.ptr_B, tile.dB,
                                            tile.ptr_scale_A, tile.dSFA, tile.ptr_scale_B, tile.dSFB};
            typename Down::Mma mma;
            auto acc = partition_fragment_C(mma, take<0, 2>(Tile{}));
            auto coord = make_coord(cur_m * (BM / h), cur_n, _, 0);
            auto shape = make_shape(cur_rows, DownN, DownK, 1);
            char* ep_smem = scratch;
            char* ep_smem1 = nullptr;
            auto residue = [&]() {
                if constexpr (kOverlapDown) {
                    typename Loop::PipelineState lp{preloaded, dn_pipe_base, 0};
                    auto next_fn = [&]() {
                        more = state.template select_work<BM, Scheduler::kNumNBlocks, Up::kDecodeGroupM>(
                            queue.current(), m_block, n_block, metadata);
                        typename Loop::NextTileDesc desc{};
                        if (more) {
                            const uint32_t nr = state.curr_problem_m();
                            const uint32_t npanel = state.curr_global_block_m_idx;
                            uint32_t nh = BM;
                            constexpr int atom_rows = 16 * (BM / WM);
                            const uint32_t nlive = nr - m_block * BM;
                            if constexpr (BM > atom_rows && BM % atom_rows == 0) {
                                if (nlive <= atom_rows) nh = atom_rows;
                                else if constexpr (BM > 2 * atom_rows && BM % (2 * atom_rows) == 0) {
                                    if (nlive <= 2 * atom_rows) nh = 2 * atom_rows;
                                }
                            }
                            if (nh == h) {
                                bool rdy = grid_joined || (npanel == cur_panel);
                                if (!rdy) {
                                    if (tid == 0)
                                        down_next_ready = panel_ready_now(npanel, m_block, nr) ? 1u : 0u;
                                    __ppu_barrier_sync(0, threads, 1);
                                    rdy = down_next_ready != 0u;
                                    if (rdy) {
                                        const int w = tid / 32;
                                        if ((w == 0 || w == 2) && (tid & 31) == 0) {
                                            if (Up::publish_panel(npanel)) {
                                                (void)tix::ld_acq(scheduler.decode_completion(npanel));
#if defined(DG_MEGAMOE_DECODE_PAIR)
                                                if (Up::pair_up(m_block, nr)) {
                                                    const auto sibling = npanel + 1u - 2u * (m_block & 1u);
                                                    if (Up::publish_panel(sibling))
                                                        (void)tix::ld_acq(scheduler.decode_completion(sibling));
                                                    else if constexpr (Up::kJoinAfterUp)
                                                        (void)tix::ld_acq(&signals->grid_sync_count);
                                                }
#endif
                                            } else if constexpr (Up::kJoinAfterUp) {
                                                (void)tix::ld_acq(&signals->grid_sync_count);
                                            }
                                        }
                                        if constexpr (Up::kJoinAfterUp) {
                                            if (!Up::publish_panel(npanel)) {
                                                pending = 0;
                                                grid_joined = true;
                                            }
                                        }
                                    }
                                }
                                if (rdy) {
                                    desc.ok = true;
                                    desc.m = nr;
                                    desc.m_coord = m_block * (BM / h);
                                    desc.n_coord = n_block;
                                    desc.ptr_A = down.ptr_A + state.curr_offset_a();
                                    desc.ptr_B = down.ptr_B + state.curr_offset_b();
                                    desc.ptr_scale_A = down.ptr_scale_A + state.curr_offset_mxfp4_scalea();
                                    desc.ptr_scale_B = down.ptr_scale_B + state.curr_offset_mxfp4_scaleb();
                                }
                            }
                        }
                        return desc;
                    };
                    auto res = Loop::template compute_tile_overlap<kDownPreload>(
                        lp_params, shape, coord, acc, tid, scratch, lp, next_fn);
                    preloaded = lp.preloaded_stages;
                    dn_pipe_base = lp.pipe_base;
                    if (preloaded > 0) {
                        char* sb_base = scratch + offsetof(typename Loop::SharedStorage, smem_b);
                        ep_smem = sb_base + lp.free_slot * kBStageBytes;
                        if constexpr (2 * kSlabBytes > kBStageBytes) {
                            const int free_s1 = (lp.free_slot + 1 == DownStages) ? 0 : (lp.free_slot + 1);
                            ep_smem1 = sb_base + free_s1 * kBStageBytes;
                        }
                    }
                    return res;
                } else {
                    auto res = Loop::compute_tile(lp_params, shape, coord, acc, tid, scratch);
                    if constexpr (claim_ahead) {
                        more = state.template select_work<BM, Scheduler::kNumNBlocks, Up::kDecodeGroupM>(
                            queue.current(), m_block, n_block, metadata);
                    }
                    preloaded = 0;
                    dn_pipe_base = 0;
                    return res;
                }
            }();
            typename Down::Epilogue ep{scatter, *reinterpret_cast<typename Down::Epilogue::SharedStorage*>(ep_smem)};
            ep(shape, Tile{}, coord, acc, mma, residue, tid, ep_smem, cur_expert, cur_offset_m, peers, route, ep_smem1);
        };
        Up::decode_panel(cur_rows - cur_m * BM, compute);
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
