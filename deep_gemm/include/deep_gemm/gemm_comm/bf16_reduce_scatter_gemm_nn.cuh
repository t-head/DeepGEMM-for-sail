#pragma once

#include <deep_gemm/gemm_comm/reduce_scatter.cuh>
#include <deep_gemm/impls/ppu0015_bf16_gemm_cute_free.cuh>

namespace deep_gemm::gemm_comm {

template <int M, int N, int K, int BM, int BN, int BK, int WM, int WN, int WK, int Stages,
          int World, int Rank>
struct Bf16ReduceScatterGemmNN {
    using Params = Bf16GemmRSParams;
    using Element = cutlass::bfloat16_t;
    using Native = BF16GemmCuteFreeKernel<BM, BN, BK, WM, WN, WK, Stages, true, true, N % BN == 0, true,
        cutlass::platform::integral_constant<GemmType, GemmType::Normal>, Element, 1, false, false, false, false, true>;
    static constexpr int MaxThreadsPerBlock = Native::MaxThreadsPerBlock;
    static constexpr int Slot = ((M + 15) / 16) * 16 * K;
    // Share the input across one compute wave. The workspace guarantees
    // at least K/16 flag lines per source, including narrow K.
    static constexpr int Columns = (N + BN - 1) / BN;
    static constexpr int Tiles = ((M + BM - 1) / BM) * Columns;
    static constexpr int CeRows = DG_RS_CE_ROWS;
    static constexpr bool SumInRegisters = DG_RS_SUM_IN_REGISTERS;
    static_assert(!SumInRegisters || (World == 2 && CeRows > 0 && CeRows % BM == 0 && M % 16 == 0 && WK == BK));

    // Keep the peer A stages after the native A and B stages. The copy
    // pipeline issues both sources before the same async group fence.
    static constexpr int PeerOffset = (BM + BN) * BK * Stages;
    struct InputPair {
        const Element *local, *peer;
    };
    struct LoadPair {
        static __device__ __forceinline__ void load(Element* dst, InputPair src, int rows, int ld, int row, int col) {
            Native::G2SAtomA::load(dst, src.local, rows, ld, row, col);
            Native::G2SAtomA::load(dst + PeerOffset, src.peer, rows, ld, row, col);
        }
    };
    struct SumPair : Native::S2RAtomA {
        static __device__ __forceinline__ void load(int base, int step, uint32_t (&a)[4]) {
            uint32_t b[4];
            Native::S2RAtomA::load(base, step, a);
            Native::S2RAtomA::load(base + PeerOffset * sizeof(Element) / 16, step, b);
            const uint4 pair[2] = {make_uint4(a[0], a[1], a[2], a[3]), make_uint4(b[0], b[1], b[2], b[3])};
            sum_rank_packets(pair, a);
        }
    };
    using PairLoop = mainloop::Mainloop<Element, LoadPair, typename Native::G2SAtomB, SumPair,
        typename Native::S2RAtomB, typename Native::MmaAtom, BM, BN, BK, WM, WN, WK, Stages,
        true, true, mainloop::DefaultBlockSync, false, Element, false, InputPair>;
    using Mainloop = cutlass::platform::conditional_t<SumInRegisters, PairLoop, typename Native::Mainloop>;

    // Wide TP2 grids share the reduced rows across all column blocks.
    static constexpr int Reducers = CeRows && World == 2 && !SumInRegisters ? 2 * DG_RS_NUM_SMS / (Columns + 2) : 0;
    static constexpr int Stripes = World == 2 ? 4 : Columns;
    static constexpr bool Striped = CeRows && World > 2;
    // Prime a row when two rows exceed the CU budget or a long grid can hide the startup.
    static constexpr int Lookahead = Striped && (2 * Columns > DG_RS_NUM_SMS || Tiles > Stages * DG_RS_NUM_SMS)
        ? Columns : 0;
    static constexpr int Producers = Tiles < DG_RS_NUM_SMS ? Tiles : DG_RS_NUM_SMS;
    static constexpr int Limit = K / 16 < Producers ? K / 16 : Producers;
    static constexpr int Chunk = SumInRegisters ? int64_t(CeRows) * K :
        CeRows ? int64_t(BM) * K / Stripes : (M * K + Limit * 256 - 1) / (Limit * 256) * 256;
    static constexpr int Chunks = (M * K - 1) / Chunk + 1;

    // A bulk word contains 32 lane pairs. Bound the last packet before
    // reading the next rank's shard, including unaligned contiguous views.
    static __device__ __forceinline__ uint4 load(const uint16_t* src, int count) {
        if (count >= 256 && (reinterpret_cast<uintptr_t>(src) & 511) == 0)
            return __ppu_global_ldca_bulk_b32x4(src);
        uint4 packet{};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = (threadIdx.x % 32 + j * 32) * 2;
            if (i < count)
                reinterpret_cast<uint32_t*>(&packet)[j] = uint32_t(src[i]) | (uint32_t(src[i + 1]) << 16);
        }
        return packet;
    }

    // The local slot holds the reduced rows. CE supplies destination-major
    // slices, while direct producers exchange the same chunk on all ranks.
    template <bool Aligned>
    static __device__ __forceinline__ void reduce(const uint16_t* input, GemmRSState state, int epoch,
                                                   int capacity, int* flags, Element* slots, int chunk) {
        constexpr int Batch = Aligned ? (World == 2 ? 4 : 2) : 1, Stride = MaxThreadsPerBlock * 8;
        const int warp = threadIdx.x / 32;
        auto read = [&](int i, int remaining) {
            if constexpr (Aligned) return __ppu_global_ldca_bulk_b32x4(input + i);
            return load(input + i, remaining);
        };
        // Split each row tile at whole packet boundaries. Adjacent stripes can differ by one packet.
        const auto boundary = [](int i) {
            if constexpr (Striped) return i * (BM * K / 256) / Columns * 256;
            return i * Chunk;
        };
        const int start = boundary(chunk);
        const int end = min(M * K, boundary(chunk + 1));
        if constexpr (CeRows > 0) {
            static_assert(M % 16 == 0 && (Reducers || M % BM == 0) && CeRows % BM == 0 &&
                          Stripes <= BM && (Striped || Chunk % 256 == 0));
            const int ce_chunk = (chunk / Stripes) * BM / CeRows;
            wait_flags<World, Rank>(flags + ce_chunk * GemmRSFlagStride, 1, capacity * GemmRSFlagStride);
        } else {
            const int64_t offset = int64_t((epoch - 1) & 1) * state.phase_elements() + Rank * Slot;
#pragma unroll
            for (int step = 1; step < World; ++step) {
                const int peer = (Rank + step) % World;
                auto* dst = reinterpret_cast<Element*>(state.peer(peer)) + offset;
                for (int base = start + warp * 256; base < end; base += Batch * Stride) {
                    uint4 packets[Batch];
#pragma unroll
                    for (int j = 0; j < Batch; ++j) {
                        const int i = base + j * Stride;
                        if (i < end) packets[j] = read(peer * M * K + i, end - i);
                    }
#pragma unroll
                    for (int j = 0; j < Batch; ++j) {
                        const int i = base + j * Stride;
                        if (i < end) __ppu_remote_store_bulk_ncp_b32x4(dst + i, packets[j]);
                    }
                }
            }
            __ppu_wait_remote_vstcnt(0);
            publish_fence();
            __syncthreads();
            if (threadIdx.x < 32) {
#pragma unroll
                for (int peer = 0; peer < World; ++peer)
                    if (peer != Rank) publish_column<World, Rank>(state, epoch, peer, chunk, capacity);
            }
            wait_flags<World, Rank>(flags + chunk * GemmRSFlagStride, epoch, capacity * GemmRSFlagStride);
        }
        for (int base = start + warp * 256; base < end; base += Batch * Stride) {
            uint4 values[Batch][World];
#pragma unroll
            for (int j = 0; j < Batch; ++j) {
                const int i = base + j * Stride;
                if (i >= end) continue;
#pragma unroll
                for (int src = 0; src < World; ++src)
                    values[j][src] = src == Rank ? read(Rank * M * K + i, end - i)
                                                 : __ppu_global_ldcv_bulk_b32x4(slots + src * Slot + i);
            }
#pragma unroll
            for (int j = 0; j < Batch; ++j) {
                const int i = base + j * Stride;
                if (i >= end) continue;
                uint32_t sum[4];
                sum_rank_packets(values[j], sum);
                __ppu_global_stwt_bulk_b32x4(slots + Rank * Slot + i, make_uint4(sum[0], sum[1], sum[2], sum[3]));
            }
        }
        __ppu_wait_vstcnt(0);
        publish_fence();
        __syncthreads();
        if (threadIdx.x == 0) {
            auto* ready = flags + (Rank * capacity + chunk) * GemmRSFlagStride;
            asm volatile("ppu.st.release.sys.u32 [%0],%1;" :: "l"(ready), "r"(epoch) : "memory");
        }
    }

    __device__ void operator()(const Params& p, char* smem) {
        GemmRSState state{static_cast<const int64_t*>(p.workspace)};
        const auto* input = static_cast<const uint16_t*>(p.ptr_A);
        auto* flags = reinterpret_cast<int*>(state.ptr<int64_t>(FlagPeers)[Rank]);
        auto* slots = reinterpret_cast<Element*>(state.peer(Rank));
        int epoch, capacity;
        if constexpr (CeRows > 0) {
            // GemmAGTransport owns the epoch and the per-source flag stride.
            // Peer CE transfers publish a binary flag, local reducers publish epochs.
            epoch = SumInRegisters ? 1 : int(*state.ptr<unsigned long long>(2));
            capacity = state.word(4);
        } else {
            epoch = begin_warp(state);
            capacity = state.word(ChunkCapacity);
            slots += int64_t((epoch - 1) & 1) * state.phase_elements();
            flags += World * GemmRSFlagStride;
        }
        if constexpr (!CeRows || Reducers) {
            const int producers = Reducers ? Reducers : gridDim.x;
            if (blockIdx.x < producers) {
                for (int chunk = blockIdx.x; chunk < Chunks; chunk += producers) {
                    if ((M * K) % 256 == 0 && (reinterpret_cast<uintptr_t>(input) & 511) == 0)
                        reduce<true>(input, state, epoch, capacity, flags, slots, chunk);
                    else
                        reduce<false>(input, state, epoch, capacity, flags, slots, chunk);
                }
                if constexpr (Reducers) return;
                __ppu_wait_remote_vstcnt(0);
                __syncthreads();
            }
        }
        const auto* ready = flags + (SumInRegisters ? 1 - Rank : Rank) * capacity * GemmRSFlagStride;
        const auto source = [&] {
            if constexpr (SumInRegisters)
                return InputPair{static_cast<const Element*>(p.ptr_A) + Rank * Slot, slots + (1 - Rank) * Slot};
            else
                return slots + Rank * Slot;
        }();
        const int warp = cutlass::canonical_warp_idx_sync(), lane = threadIdx.x % 32;
        const int mn = warp % Native::kWarpsMN, wk = warp / Native::kWarpsMN;
        const int wm = mn / Native::kWarpsN, wn = mn % Native::kWarpsN;
        typename Mainloop::Params ml{source, static_cast<const Element*>(p.ptr_B), M, N, K, K, N};
        if constexpr (Lookahead > 0)
            if (blockIdx.x < Lookahead)
                reduce<false>(input, state, epoch, capacity, flags, slots, blockIdx.x);
        const auto prefetch = [&](int tile) {
            if constexpr (Striped)
                if (tile + Lookahead < Tiles)
                    reduce<false>(input, state, epoch, capacity, flags, slots, tile + Lookahead);
            const int row = tile / Columns * BM, col = tile % Columns * BN;
            if (warp == 0) {
                const int first = Striped ? tile / Columns * Columns : row * K / Chunk;
                const int last = Striped ? first + Columns - 1 : (min(row + BM, M) * K - 1) / Chunk;
                for (int chunk = first + lane; chunk <= last; chunk += 32) {
                    auto* flag = reinterpret_cast<const volatile int*>(ready + chunk * GemmRSFlagStride);
                    while (*flag < epoch) {}
                }
                __syncwarp();
                acquire_fence();
            }
            Mainloop::issue_prologue_stage0(smem, warp, ml, row, col);
        };
        const int first = blockIdx.x - Reducers, stride = gridDim.x - Reducers;
        prefetch(first);
        for (int tile = first; tile < Tiles; tile += stride) {
            const int row = tile / Columns * BM, col = tile % Columns * BN;
            typename Native::Accumulator acc{};
            Mainloop::run(ml, smem, warp, wm, wn, wk, row, col, acc);
            Native::WarpKReduce::run(acc, reinterpret_cast<float*>(smem), mn, wk, lane);
            if (tile + stride < Tiles) prefetch(tile + stride);
            if (wk == 0)
                Native::Epilogue::store(row, col, wm, wn, lane, static_cast<Element*>(p.ptr_D), N, M, N, acc);
        }
        if constexpr (!CeRows) {
            __syncthreads();
            if (threadIdx.x == 0) complete_cta(state, epoch);
        }
    }
};

} // namespace deep_gemm::gemm_comm
