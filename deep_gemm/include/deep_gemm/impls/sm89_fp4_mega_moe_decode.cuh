#pragma once

#include <deep_gemm/impls/sm89_fp4_fp4_mega_moe.cuh>

namespace deep_gemm {

// Both projections use the same compact expert layout. GEMM1 publishes a tile
// after quantization. GEMM2 can consume earlier experts while later tiles drain.
template <int BM, int BN, int BK, int WM, int WN, int Stages, int Copies, int Stripe,
          int Smem, int Parts, int Reducers, bool NarrowDown,
          class Up = MegaMoEMxfp4Kernel<4608, 2560, BM, BN, BK, WM, WN, 48, Stages, 8,
                                       MegaMoEPhaseKind::Linear1, Copies, Stripe, 6, true, false, false,
                                       GatedActivation::SwiGLU, true, true, false,
                                       NarrowDown ? Stage1RoutePolicy::PerPeer : Stage1RoutePolicy::PerToken>,
          class Down = MegaMoEMxfp4Kernel<5120, 1152, BM, NarrowDown ? 128 : BN, BK, WM,
                                         NarrowDown ? 32 : WN, 48, NarrowDown ? 3 : Stages, 8,
                                         MegaMoEPhaseKind::Linear2>>
__global__ __launch_bounds__((BM / WM) * (BN / WN) * 32, 1)
void sm89_fp4_mega_moe_decode(
        typename Up::Kernel::MainloopArguments up, typename Up::Kernel::EpilogueParams quant,
        sched::MegaMoESchedulerArguments scheduler, typename Down::Kernel::MainloopArguments down,
        typename Down::Kernel::EpilogueParams scatter, layout::MegaMoESignals* signals,
        layout::SymBuffer<8> peers, MegaMoEReduceParams reduce) {
    using Tile = typename Down::Kernel::TileShape;
    static_assert(BM >= 32 && BN == 256 && BK == 64);
    static_assert(Up::Kernel::SharedStorageSize <= Smem && Down::Kernel::SharedStorageSize <= Smem);
    extern __shared__ char scratch[];
    const auto generation = comm::next_dispatch_generation(scheduler.sym_buffer);
    typename Up::Kernel{}(up, quant, scheduler, signals, scratch, {}, generation);

    const int tid = threadIdx.x;
    const uint32_t blocks = scheduler.copy_grouped_layout[0];
    static_assert(Up::Kernel::MaxThreadsPerBlock == Down::Kernel::MaxThreadsPerBlock);
    constexpr uint32_t down_bn = cute::size<1>(Tile{});
    constexpr uint32_t cols = 5120 / down_bn;
    const sched::MegaMoEWorkQueue queue{reinterpret_cast<uint32_t*>(scheduler.copy_grouped_layout + 3),
                                       reinterpret_cast<uint32_t*>(scratch)};
    #pragma clang loop licm(disable)
    while (true) {
        __syncthreads();
        queue.prime(tid);
        const uint32_t work = queue.current();
        const uint32_t block = work / cols;
        if (block >= blocks) break;
        const auto entry = (reinterpret_cast<const uint4*>(scheduler.copy_grouped_layout) + 1)[block];
        const int expert = entry.x, rows = entry.y;
        typename Down::Mainloop::Params tile = down;
        tile.problem_shape = {rows, 5120, 1152};
        tile.ptr_A += int64_t(entry.w) * 1152;
        tile.ptr_scale_A += entry.w;
        tile.ptr_B += int64_t(expert) * 5120 * 1152;
        tile.ptr_scale_B += int64_t(expert) * 5120 * 36;
        get<0>(tile.dA) = 1152;
        get<0>(tile.dB) = 1152;
        get<1>(tile.dSFB) = 5120;

        // Every producer ticket for this block has already been issued. The
        // CTA barrier also protects scratch reuse after all warps read the ticket.
        if (tid == 0) {
            auto* done = reinterpret_cast<uint32_t*>(scheduler.grouped_layout) - 1 - block;
            while (tix::ld_acq(done) != 4608 / BN) {}
        }
        __syncthreads();
        typename Down::Mma mma;
        auto acc = partition_fragment_C(mma, take<0, 2>(Tile{}));
        auto coord = make_coord(block - entry.z, work % cols, _, 0);
        auto shape = make_shape(rows, 5120, 1152, 1);
        auto residue = Down::Mainloop::compute_tile(tile, shape, coord, acc, tid, scratch);
        typename Down::Epilogue ep{scatter, *reinterpret_cast<typename Down::Epilogue::SharedStorage*>(scratch)};
        ep(shape, Tile{}, coord, acc, mma, residue, tid, scratch, expert, entry.w, peers);
    }
    comm::scatter_release<8>(*signals, peers, gridDim.x, blockIdx.x, tid, generation, down_bn == 256);
    comm::rank_barrier<8, true>(signals->scatter_arrivals, generation, reinterpret_cast<uint32_t*>(scratch));
    mega_moe_reduce<typename Down::Kernel, 8, 6, 5120, 48, Parts, Reducers, true>(
        peers, scheduler.shape_m / 8, reduce, *reinterpret_cast<const uint64_t*>(scratch));
}

}  // namespace deep_gemm
