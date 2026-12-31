#pragma once

#include <deep_gemm/gemm_comm/reduce_scatter.cuh>
#include <deep_gemm/impls/ppu0015_bf16_gemm_cute_free.cuh>

namespace deep_gemm::gemm_comm {

// M is the number of rows on one rank. Peers exchange complete 16x16
// accumulator packets and discard the padded rows when unpacking them.
template <int M, int N, int K, int BM, int BN, int BK, int WM, int WN, int WK, int Stages, int World, int Rank>
struct Bf16GemmNTAllGather {
    using Params = Bf16GemmRSParams;
    using Element = cutlass::bfloat16_t;
    static constexpr int Slot = ((M + 15) / 16) * 16 * N;

    static constexpr int SharedPackets = DG_GEMM_RS_SHARED_PACKETS;
    using Native = BF16GemmCuteFreeKernel<BM, BN, BK, WM, WN, WK, Stages, true, true, N % BN == 0, true,
        cutlass::platform::integral_constant<GemmType, GemmType::Normal>>;
    static constexpr int MaxThreadsPerBlock = Native::MaxThreadsPerBlock;
    using Sync = Bf16RSBlockSync<(SharedPackets > 0)>;
    using Mainloop = mainloop::Mainloop<Element, typename Native::G2SAtomA, typename Native::G2SAtomB,
        typename Native::S2RAtomA, typename Native::S2RAtomB, typename Native::MmaAtom,
        BM, BN, BK, WM, WN, WK, Stages, true, true, Sync>;
    using Tile = cute::Shape<cute::Int<BM>, cute::Int<BN>, cute::Int<BK>>;
    using BaseSender = cutlass::platform::conditional_t<(SharedPackets > 0),
        GemmRSSendCopy<Bf16NoSend, Bf16RectangleMma<WM, WN, Native::kWarpsN>, Tile,
                       SharedPackets, N, MaxThreadsPerBlock>, Bf16NoSend>;

    struct Sender : BaseSender {
        __device__ __forceinline__ void progress() const {
            if constexpr (SharedPackets == 0 || World == 2) {
                BaseSender::progress();
            } else {
                // Keep each packet live until all peers have received it.
                constexpr int Count = SharedPackets * (World - 1), Steps = (K + BK - 1) / BK;
                constexpr int Burst = (Count + Steps - 1) / Steps;
                if (!this->has_pending() || this->calls >= Count) return;
                const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
#pragma unroll
                for (int j = 0; j < Burst; ++j) {
                    const int work = this->calls + j;
                    if (work >= Count) break;
                    const int id = work % SharedPackets;
                    const int peer = (Rank + 1 + (work / SharedPackets + warp) % (World - 1)) % World;
                    const auto value = this->staging[this->staging_offset(id, warp, lane)];
                    const int atom = id / (WN / 16) * (N / 16) + id % (WN / 16);
                    auto* dst = reinterpret_cast<Element*>(this->peer(peer)) + this->base_offset;
                    __ppu_remote_store_bulk_ncp_b32x4(dst + atom * 256, value);
                }
                this->calls += Burst;
            }
        }
    };

    static __device__ __forceinline__ void broadcast(
            GemmRSState state, int64_t offset, Element* local, int row, int col, int lane,
            const typename Native::Accumulator& acc) {
#pragma unroll
        for (int i = 0; i < WM / 16; ++i) {
#pragma unroll
            for (int j = 0; j < WN / 16; ++j) {
                const int m = row + i * 16, n = col + j * 16;
                if (m >= M || n >= N) continue;
                const auto fragment = cute::make_tensor(cute::make_rmem_ptr(&acc[i][j][0]),
                                                        cute::make_layout(cute::Int<8>{}));
                const auto packet = pack_accumulator_packet(fragment, 0);
                const int r = m + lane / 4;
                if (r < M) {
                    auto* dst = reinterpret_cast<uint32_t*>(local + r * N + n + lane % 4 * 2);
                    dst[0] = packet.x;
                    dst[4] = packet.z;
                    if (r + 8 < M) {
                        dst[4 * N] = packet.y;
                        dst[4 * N + 4] = packet.w;
                    }
                }
#pragma unroll
                for (int step = 1; step < World; ++step) {
                    auto* peer = reinterpret_cast<Element*>(state.peer((Rank + step) % World));
                    __ppu_remote_store_bulk_ncp_b32x4(peer + offset + m * N + n * 16, packet);
                }
            }
        }
    }

    // Load consecutive 16x16 packets from all sources before writing the
    // row-major segments. Limit live vectors as the number of sources grows.
    static __device__ __noinline__ void receive(const __ppu_bfloat16* slots, Element* out) {
        constexpr int Batch = World == 8 ? 2 : 4, Atoms = Slot / 256;
        const int lane = threadIdx.x % 32, warps = blockDim.x / 32;
        // Write an 8x32 strip when two adjacent packets stay within a row.
        constexpr int Span = World > 2 && N % 32 == 0 ? 2 : 1, Rows = 16 / Span;
        const auto packet = [=](int atom) { return atom / Span * Span + lane % 16 / Rows; };
        const auto row_in_packet = [=](int atom) { return atom % Span * Rows + lane % Rows; };
        const int stride = gridDim.x * warps;
        for (int base = blockIdx.x * warps + threadIdx.x / 32; base < Atoms; base += stride * Batch) {
            uint4 packets[Batch][World - 1];
#pragma unroll
            for (int i = 0; i < Batch; ++i) {
                const int atom = base + i * stride;
                if (atom >= Atoms) continue;
                const int offset = row_in_packet(atom) + lane / 16 * 16;
#pragma unroll
                for (int step = 1; step < World; ++step) {
                    const int src = (Rank + step) % World;
                    const auto* data = slots + src * Slot + packet(atom) * 256;
                    packets[i][step - 1] = __ldcv(reinterpret_cast<const uint4*>(data) + offset);
                }
            }
#pragma unroll
            for (int i = 0; i < Batch; ++i) {
                const int atom = base + i * stride;
                const int row = atom / (N / 16) * 16 + row_in_packet(atom);
                const int col = packet(atom) % (N / 16) * 16 + lane / 16 * 8;
                if (row >= M) continue;
#pragma unroll
                for (int step = 1; step < World; ++step) {
                    const int src = (Rank + step) % World;
                    *reinterpret_cast<uint4*>(out + (src * M + row) * N + col) = packets[i][step - 1];
                }
            }
        }
    }

    __device__ void operator()(const Params& p, char* smem) {
        GemmRSState state{static_cast<const int64_t*>(p.workspace)};
        const int epoch = begin_warp(state);
        const int64_t offset = int64_t((epoch - 1) & 1) * state.phase_elements() + Rank * Slot;
        auto* out = static_cast<Element*>(p.ptr_D);
        auto* local = out + Rank * M * N;
        const int warp = cutlass::canonical_warp_idx_sync(), lane = threadIdx.x % 32;
        const int mn = warp % Native::kWarpsMN, wk = warp / Native::kWarpsMN;
        const int wm = mn / Native::kWarpsN, wn = mn % Native::kWarpsN;
        typename Mainloop::Params ml{static_cast<const Element*>(p.ptr_A), static_cast<const Element*>(p.ptr_B),
                                     M, N, K, K, K};
        Sender sender;
        if constexpr (SharedPackets > 0) {
            static_assert(N % BN == 0 && WK == BK);
            static_assert(World == 2 ? (K + BK - 1) / BK >= Sender::Packets : SharedPackets == Sender::Packets);
            sender.staging = reinterpret_cast<uint4*>(smem + Native::SharedStorageSize);
        }
        const DenseGemmTileSchedulerArguments problem{M, N, K};
        DenseGemmScheduler<BM, BN> scheduler{problem};
        uint32_t mt = 0, nt = 0;
        bool valid = scheduler.fetch_next_work(mt, nt);
        if (valid) Mainloop::issue_prologue_stage0(smem, warp, ml, int(mt) * BM, int(nt) * BN);
        while (valid) {
            const int row = int(mt) * BM, col = int(nt) * BN;
            typename Native::Accumulator acc{};
            Mainloop::run(ml, smem, warp, wm, wn, wk, row, col, acc, sender);
            Native::WarpKReduce::template run<Sync>(acc, reinterpret_cast<float*>(smem), mn, wk, lane);
            valid = scheduler.fetch_next_work(mt, nt);
            if (valid) Mainloop::issue_prologue_stage0(smem, warp, ml, int(mt) * BM, int(nt) * BN);
            if constexpr (SharedPackets > 0) {
                if (valid && (M % BM == 0 || row + BM <= M)) {
                    // The next mainloop drains a full tile. Send tails and the last tile directly.
                    auto fragment = cute::make_tensor(cute::make_rmem_ptr(&acc[0][0][0]),
                        cute::make_layout(cute::make_shape(cute::Int<8>{}, cute::Int<WN / 16>{}, cute::Int<WM / 16>{})));
                    sender.stage_packets(fragment, warp, lane);
                    if constexpr (World == 2) {
                        sender.destination = reinterpret_cast<uint32_t*>(state.peer(1 - Rank)) +
                                             (offset + row * N + col * 16) / 2;
                    } else {
                        sender.destination = state.ptr<uint32_t>(Peers);
                        sender.base_offset = offset + (row + wm * WM) * N + (col + wn * WN) * 16;
                    }
                    sender.calls = 0;
                    Native::Epilogue::store(row, col, wm, wn, lane, local, N, M, N, acc);
                    continue;
                }
            }
            if (wk == 0) broadcast(state, offset, local, row + wm * WM, col + wn * WN, lane, acc);
        }
        finish<M * World, N, World, Rank, BM, BN, true>(state, epoch, nullptr);
        wait_sources<World, Rank>(state, epoch);
        receive(reduction_slots(state, epoch, Rank), out);
    }
};

} // namespace deep_gemm::gemm_comm
