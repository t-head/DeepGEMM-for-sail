#pragma once

#include <deep_gemm/gemm_comm/all_gather.cuh>
#include <deep_gemm/gemm_comm/reduce_scatter.cuh>
#if defined(DG_GEMM_RS_M) && __HGGC_ARCH__ == 150
#define __syncthreads() deep_gemm::gemm_comm::mainloop_sync()
#endif
#include <deep_gemm/impls/ppu0015_int8_densegemm_cutlass3.cuh>
#if defined(DG_GEMM_RS_M) && __HGGC_ARCH__ == 150
#undef __syncthreads
#endif
#include <deep_gemm/impls/ppu0015_fp8_channelwise_mainloop.cuh>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

namespace deep_gemm::gemm_comm {

template <class AG> struct Fp8ChannelwiseAGPolicy : cutlass::gemm::Fp8ChannelwisePolicy {
    static constexpr int M = AG::M, K = AG::K;
    static constexpr int ScaleRowStride = AG::PacketK ? (AG::PacketK + AG::PacketPadding) / sizeof(float) : 0;
    static constexpr bool StaticTiles = AG::CopyEngine;
    static constexpr bool SplitPrologue = AG::CopyEngine && AG::PacketLateWait && AG::World == 8;
    using Promotion = cutlass::gemm::Fp8Promotion<AG::PromoteFp8, AG::Promotion != 0, AG::Promotion == 2>;

    template <class Ready>
    static __device__ __forceinline__ void wait(const Ready& ready, int row, int warp) {
        if constexpr (AG::LateWait) {
            if (warp == 0) ready.wait_producer(row, AG::BM);
        }
    }
};

#if defined(DG_GEMM_RS_M)

struct Fp8ChannelwiseRSPolicy : cutlass::gemm::Fp8ChannelwisePolicy {
    static __device__ __forceinline__ void sync() { GemmRSBlockSync::sync(); }
};

template <class Mainloop, bool Pipeline> struct ChannelwiseRSMainloop {
    using type = Mainloop;
};
template <class Arch, class DP, class Tile, class EA, class SA, class EB, class SB, class Mma, class CA, class SLA,
          class SCA, class TA, class CB, class SLB, class SCB, class TB>
struct ChannelwiseRSMainloop<
    cutlass::gemm::collective::CollectiveMma<Arch, DP, Tile, EA, SA, EB, SB, Mma, CA, SLA, SCA, TA, CB, SLB, SCB, TB>, true> {

    static_assert(DP::Stages >= 3, "GEMM/RS sender requires at least three input stages");
    static constexpr int BlockM = cute::size<0>(Tile{});
    static constexpr bool OwnerRows = can_align_owner_rows(DG_GEMM_RS_M, DG_GEMM_RS_WORLD, BlockM);
    using type = cutlass::gemm::collective::CollectiveMma<Arch, DP, Tile, EA, SA, EB, SB, Mma,
                                                          GemmRSSendCopy<CA, Mma, Tile, DG_GEMM_RS_SHARED_PACKETS, DG_GEMM_RS_N,
                                                              cute::size(Mma{}),
                                                              !OwnerRows && DG_GEMM_RS_M % (DG_GEMM_RS_WORLD * BlockM) != 0
                                                                  ? DG_GEMM_RS_M / DG_GEMM_RS_WORLD : 0,
                                                              DG_GEMM_RS_N % cute::size<1>(Tile{}) != 0,
                                                              (DG_GEMM_RS_WHOLE_OWNER_TILES != 0)>, SLA,
                                                          SCA, TA, CB, SLB, SCB, TB>;
};

// Keep the native input mainloop and parameter ABI for both output paths.
template <class Problem, class Mainloop, class Epilogue, class Scheduler>
class Fp8ChannelwiseGemmRS
    : public cutlass::gemm::kernel::DenseGemmKernel<
          Problem, typename ChannelwiseRSMainloop<Mainloop, (DG_GEMM_RS_SHARED_PACKETS > 0)>::type, Epilogue,
          Scheduler> {
  public:
    static constexpr bool Pipeline = DG_GEMM_RS_SHARED_PACKETS > 0;
    using OriginalBase = cutlass::gemm::kernel::DenseGemmKernel<Problem, Mainloop, Epilogue, Scheduler>;
    using CollectiveMainloop = typename ChannelwiseRSMainloop<Mainloop, Pipeline>::type;
    using Base = cutlass::gemm::kernel::DenseGemmKernel<Problem, CollectiveMainloop, Epilogue, Scheduler>;
    static_assert(sizeof(typename Base::Params) == sizeof(typename OriginalBase::Params));
    static_assert(alignof(typename Base::Params) == alignof(typename OriginalBase::Params));
    static_assert(sizeof(typename CollectiveMainloop::SharedStorage) == sizeof(typename Mainloop::SharedStorage));
    static_assert(Base::WarpOnK == 1, "channelwise GEMM/RS requires complete K accumulators");
    using Params = typename Base::Params;
    using TileShape = typename Base::TileShape;
    using TiledMma = typename Base::TiledMma;
    using ElementCompute = typename Base::ElementCompute;
    using ElementA = typename Base::ElementA;
    using ElementB = typename Base::ElementB;
    static_assert(DG_GEMM_RS_SHARED_BUDGET >= Base::SharedStorageSize);
    static constexpr int SharedStorageSize = DG_GEMM_RS_SHARED_BUDGET;
    static constexpr int M = DG_GEMM_RS_M, N = DG_GEMM_RS_N, World = DG_GEMM_RS_WORLD, Rank = DG_GEMM_RS_RANK;
    static constexpr int BM = cute::size<0>(TileShape{}), BN = cute::size<1>(TileShape{});
    static constexpr int LM = M / World, OwnerTiles = (LM + BM - 1) / BM;
    static constexpr bool OwnerRows = can_align_owner_rows(M, World, BM);

    template <class Acc, class Shape>
    __device__ void store_owned_tile(const Acc& acc, Shape shape, GemmRSState state, int epoch,
                                     int owner, int row_atom, int nt) {
        using namespace cute;
        const auto phase = int64_t((epoch - 1) & 1) * state.phase_elements() / 2 +
                           int64_t(Rank) * GemmRSPackets<LM>::StorageRows * N / 2;
        const int first_atom = row_atom * (N / 16) + nt * (BN / 16);
        auto* destination = reinterpret_cast<uint32_t*>(state.peer(owner)) + phase + first_atom * 128;
        const auto coords = TiledMma{}.get_slice((threadIdx.x / 32) * 32).partition_C(
            make_identity_tensor(take<0, 2>(shape)));
        for_each(make_int_sequence<size(Acc{}) / 8>{}, [&](auto packet) {
            constexpr int first = decltype(packet)::value * 8;
            const int col = get<1>(coords(first));
            if (N % BN == 0 || nt * BN + col < N) {
                const int atom = get<0>(coords(first)) / 16 * (N / 16) + col / 16;
                const auto rounded = pack_accumulator_packet(acc, first);
                if (owner == Rank)
                    __ppu_global_store_bulk_b32x4(destination + atom * 128, rounded);
                else
                    __ppu_remote_store_bulk_ncp_b32x4(destination + atom * 128, rounded);
            }
        });
    }

    template <class Acc, class Shape, class Transport>
    __device__ void stage_remote(const Acc& acc, Shape shape, GemmRSState state, int epoch, int mt, int nt,
                                 Transport& transport) {
        using namespace cute;
        constexpr int M = DG_GEMM_RS_M, N = DG_GEMM_RS_N;
        constexpr int World = DG_GEMM_RS_WORLD, Rank = DG_GEMM_RS_RANK, LM = M / World;
        constexpr int BM = size<0>(Shape{}), BN = size<1>(Shape{});
        constexpr bool SplitOwner = !OwnerRows && M % (World * BM) != 0;
        constexpr bool WholeTileTransport = DG_GEMM_RS_WHOLE_OWNER_TILES != 0;
        int owner = 0;
        int whole_owner = -1;
        if constexpr (WholeTileTransport) {
            const int first_row = mt * BM, tile_owner = first_row / LM;
            if (!SplitOwner || first_row + BM <= (tile_owner + 1) * LM) {
                whole_owner = tile_owner;
                if (tile_owner == Rank) {
                    store_owned_tile(acc, shape, state, epoch, tile_owner, first_row / 16 - tile_owner * LM / 16, nt);
                    return;
                }
            }
        }
        if constexpr (OwnerRows) {
            owner = mt / OwnerTiles;
            mt %= OwnerTiles;
            if (owner == Rank) {
                store_owned_tile(acc, shape, state, epoch, owner, mt * (BM / 16), nt);
                return;
            }
        } else if constexpr (!SplitOwner) {
            if constexpr (WholeTileTransport) {
                owner = whole_owner;
            } else {
                auto coords = TiledMma{}.get_slice((threadIdx.x / 32) * 32).partition_C(
                    make_identity_tensor(take<0, 2>(shape)));
                owner = (mt * BM + get<0>(coords(0))) / LM;
                if (owner == Rank) {
                    store_packets<M, N, World, Rank>(state, epoch, acc, TiledMma{}, shape, mt, nt);
                    return;
                }
            }
        }
        if (SplitOwner || owner != Rank)
            transport.stage_packets(acc, threadIdx.x / 32, threadIdx.x % 32);
        mainloop_sync();
        const auto phase = int64_t((epoch - 1) & 1) * state.word(PhaseElements) / 2;
        if constexpr (SplitOwner) {
            transport.destination = reinterpret_cast<uint32_t*>(state.ptr<int64_t>(Peers));
            transport.base_offset = phase + int64_t(Rank) * GemmRSPackets<LM>::StorageRows * N / 2;
            if constexpr (LM % 16 == 0)
                transport.base_offset += nt * BN / 16 * 128;
            transport.own_rank = Rank;
            if constexpr (Transport::ReuseOwnerAddress) {
                if constexpr (World > 2) {
                    const auto coordinate = TiledMma{}.get_slice((threadIdx.x / 32) * 32).partition_C(
                        make_identity_tensor(take<0, 2>(shape)));
                    const int first_row = mt * BM + get<0>(coordinate(0));
                    const int last_row = mt * BM + get<0>(coordinate(size(Acc{}) - 8)) + 15;
                    const int first_owner = first_row / LM;
                    if (last_row < M && first_owner != Rank && last_row / LM == first_owner)
                        whole_owner = first_owner;
                }
                if (whole_owner >= 0) {
                    const int row_atom = mt * (BM / 16) - whole_owner * LM / 16;
                    const int atom = row_atom * (N / 16) + nt * (BN / 16);
                    transport.destination = reinterpret_cast<uint32_t*>(state.peer(whole_owner)) + phase +
                                            int64_t(Rank) * GemmRSPackets<LM>::StorageRows * N / 2 + atom * 128;
                    transport.own_rank = -1;
                }
            }
        } else {
            const int first = (OwnerRows ? mt * BM : (mt * BM) % LM) / 16 * (N / 16) + nt * BN / 16;
            transport.destination = owner == Rank ? nullptr :
                reinterpret_cast<uint32_t*>(state.ptr<int64_t>(Peers)[owner]) + phase +
                int64_t(Rank) * GemmRSPackets<LM>::StorageRows * N / 2 + first * 128;
        }
        transport.m_offset = mt * BM;
        transport.n_remaining = N - nt * BN;
        transport.calls = 0;
    }

    template <class Index>
    __device__ __forceinline__ auto compute_tile(const Params& params, CollectiveMainloop& mainloop, TiledMma mma,
                                                Index mt, Index nt, char* smem_buf) {
        using namespace cute;
        constexpr int M = DG_GEMM_RS_M, N = DG_GEMM_RS_N, K = DG_GEMM_RS_K;
        constexpr int BN = size<1>(TileShape{});
        auto shape = TileShape{};
        const int offset_m = OwnerRows ? mt / OwnerTiles * LM : 0;
        const auto tile_m = OwnerRows ? mt % OwnerTiles : mt;
        // Padding rows are discarded by the owner reduction. Read a full input
        // tile wherever those rows remain inside the original activation.
        const int rows = OwnerRows ? min(OwnerTiles * BM, M - offset_m) : M;
        auto inputs = mainloop.load_init(Problem{rows, N, K, 1}, make_coord(tile_m, nt, _, 0),
                                         params.mainloop, rows, offset_m, 0,
                                         reinterpret_cast<const ElementA*>(params.mainloop.ptr_A) + int64_t(offset_m) * K,
                                         reinterpret_cast<const ElementB*>(params.mainloop.ptr_B));
        Tensor gA = get<0>(inputs);
        Tensor gB = get<1>(inputs);
        const auto residue_n = [&] {
            if constexpr (!Pipeline && N % BN == 0)
                return BN;
            else
                return N - size<0>(gB) * nt;
        }();
        auto residue = make_tuple(rows - size<0>(gA) * tile_m, residue_n, K - size<1>(gA) * size<2>(gA));
        Tensor acc = make_fragment_like<ElementCompute>(partition_fragment_C(mma, take<0, 2>(shape)));
        clear(acc);
        auto k_iter = make_coord_iterator(cute::shape<2>(gA));
        int k_count = size<2>(gA);
        mainloop(acc, inputs, acc, k_iter, k_count, residue, int(threadIdx.x), smem_buf);
        return acc;
    }

    CUTLASS_DEVICE void operator()(Params const& params, char* smem_buf) {
        using namespace cute;
        constexpr int M = DG_GEMM_RS_M, N = DG_GEMM_RS_N, K = DG_GEMM_RS_K;
        constexpr int World = DG_GEMM_RS_WORLD, Rank = DG_GEMM_RS_RANK, LM = M / World;
        constexpr int BM = size<0>(TileShape{}), BN = size<1>(TileShape{});
        GemmRSState state{static_cast<const int64_t*>(params.workspace)};
        const int epoch = Pipeline ? begin(state, smem_buf) : begin_warp(state);
        auto output = reinterpret_cast<__ppu_bfloat16*>(params.epilogue.ptr_D);
        CollectiveMainloop mainloop{params.mainloop, make_shape(OwnerRows ? LM : M, N, K)};
        TiledMma mma;
        auto shape = TileShape{};
        if constexpr (Pipeline) {
            static_assert(M >= BM && LM >= 16);
            auto& transport = mainloop.gmem_tiled_copy_A;
            using Transport = std::remove_reference_t<decltype(transport)>;
            transport.staging = reinterpret_cast<const uint4*>(smem_buf + OriginalBase::SharedStorageSize);
            static_assert(OriginalBase::SharedStorageSize + Transport::SharedPacketCount * size(TiledMma{}) * 16 <=
                          DG_GEMM_RS_SHARED_BUDGET);
        }
        auto scheduler_params = params.scheduler;
        scheduler_params.shape_m = M;
        scheduler_params.shape_n = N;
        scheduler_params.shape_k = K;
        Scheduler scheduler{scheduler_params};
        uint32_t mt, nt;
        while (scheduler.fetch_next_work(mt, nt)) {
            mt = owner_balanced_m_tile<M, World, Rank, BM>(mt);
            auto acc = compute_tile(params, mainloop, mma, mt, nt, smem_buf);
            if constexpr (Pipeline) {
                auto& transport = mainloop.gmem_tiled_copy_A;
                transport.flush();
                transport.clear_pending();
                stage_remote(acc, shape, state, epoch, int(mt), int(nt), transport);
            } else if constexpr (OwnerRows) {
                store_owned_tile(acc, shape, state, epoch, int(mt) / OwnerTiles, int(mt) % OwnerTiles * (BM / 16), int(nt));
            } else {
#if __HGGC_ARCH__ == 150
                constexpr int OutputOffset = DG_GEMM_RS_SHARED_BUDGET - BM * BN * 2;
                if constexpr (M <= BM && is_single_owner_packet(World, LM, BN) &&
                              OutputOffset >= OriginalBase::SharedStorageSize) {
                    // This storage was never read by the input pipeline.
                    auto scratch = smem_buf + OutputOffset;
                    compact_stage<M, N, BM, BN>(scratch, acc, mma, shape, int(mt), int(nt));
                    compact_emit<M, N, World, Rank, BM, BN>(state, epoch, scratch, int(mt), int(nt));
                } else
#endif
                store_packets<M, N, World, Rank>(state, epoch, acc, mma, shape, int(mt), int(nt), smem_buf);
            }
        }
        if constexpr (Pipeline)
            mainloop.gmem_tiled_copy_A.flush();
#if __HGGC_ARCH__ == 150
        if constexpr (!Pipeline && single_packet_scratch<M, N, World, BM, BN>()) {
            constexpr int OutputOffset = DG_GEMM_RS_SHARED_BUDGET - BM * BN * 2;
            auto scratch = smem_buf + (OutputOffset >= OriginalBase::SharedStorageSize ? OutputOffset : 0);
            finish_column_tail<M, N, World, Rank, BM, BN, true>(state, epoch, output, scratch);
            return;
        }
#endif
        if constexpr (OwnerRows)
            finish<M, N, World, Rank, BM, BN, false, true>(state, epoch, output);
        else
            finish_tiles<M, N, World, Rank, BM, BN>(state, epoch, output);
    }
};

#endif

template <class AG, class ProblemShape_, class CollectiveMainloop_, class CollectiveEpilogue_, class TileScheduler_>
class Fp8ChannelwiseAGGemm : public cutlass::gemm::kernel::DenseGemmKernel<ProblemShape_, CollectiveMainloop_,
                                                                           CollectiveEpilogue_, TileScheduler_> {
    using Base =
        cutlass::gemm::kernel::DenseGemmKernel<ProblemShape_, CollectiveMainloop_, CollectiveEpilogue_, TileScheduler_>;

  public:
    using ProblemShape = ProblemShape_;
    static_assert(cute::rank(ProblemShape{}) == 3 or cute::rank(ProblemShape{}) == 4,
                  "ProblemShape{} should be <M,N,K> or <M,N,K,L>");

    // Mainloop derived types
    using CollectiveMainloop = CollectiveMainloop_;
    using TileShape = typename CollectiveMainloop::TileShape;
    using TiledMma = typename CollectiveMainloop::TiledMma;
    using ArchTag = typename CollectiveMainloop::ArchTag;
    using ElementA = typename CollectiveMainloop::ElementA;
    using StrideA = typename CollectiveMainloop::StrideA;
    using ElementB = typename CollectiveMainloop::ElementB;
    using StrideB = typename CollectiveMainloop::StrideB;
    using DispatchPolicy = typename CollectiveMainloop::DispatchPolicy;
    using ElementAccumulator = typename CollectiveMainloop::ElementAccumulator;
    using ClusterShape = typename DispatchPolicy::ClusterShape;
    using MainloopArguments = typename CollectiveMainloop::Arguments;
    using MainloopParams = typename CollectiveMainloop::Params;

    // Epilogue derived types
    using CollectiveEpilogue = CollectiveEpilogue_;
    using ElementC = typename CollectiveEpilogue::ElementC;
    using StrideC = typename CollectiveEpilogue::StrideC;
    using ElementD = typename CollectiveEpilogue::ElementD;
    using StrideD = typename CollectiveEpilogue::StrideD;
    using ElementCompute = typename CollectiveEpilogue::ElementCompute;
    using EpilogueArguments = typename CollectiveEpilogue::Arguments;
    using EpilogueParams = typename CollectiveEpilogue::Params;

    static constexpr int WarpOnM = CUTE_STATIC_V(size<1>(typename TiledMma::ThrLayoutVMNK{}));
    static constexpr int WarpOnN = CUTE_STATIC_V(size<2>(typename TiledMma::ThrLayoutVMNK{}));
    static constexpr int WarpOnK = CUTE_STATIC_V(size<3>(typename TiledMma::ThrLayoutVMNK{}));

    static constexpr uint32_t MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMma{}));
    static constexpr uint32_t MinBlocksPerMultiprocessor = 1;
    static constexpr uint32_t NumMmaWarpGroups = 1;

    using TileScheduler = TileScheduler_;
    using TileSchedulerArguments = typename TileScheduler::Arguments;
    using TileSchedulerParams = typename TileScheduler::Params;

    using typename Base::SharedStorage;

    static constexpr int SharedStorageSize = sizeof(SharedStorage);

    using typename Base::Arguments;

    using typename Base::Params;

    // Convert to underlying arguments

    using Base::to_underlying_arguments;

    using Base::can_implement;

    using Base::get_workspace_size;

    using Base::initialize_workspace;

    using Base::get_grid_shape;

    using Base::get_block_shape;

    CUTLASS_DEVICE
    void operator()(Params const &params_in, char *smem_buf) {

        auto params = params_in;
        deep_gemm::fp8_ag::ContextFor<AG, MaxThreadsPerBlock> ag(params.workspace, smem_buf);
        const auto original_input_A = params.mainloop.ptr_A;
        const auto original_scale_A = params.mainloop.ptr_scale_A;
        ag.stage(params.mainloop.ptr_A, params.mainloop.ptr_scale_A);
        if constexpr (AG::Dedicated) {
            if (ag.communication_only())
                return;
        }
        if constexpr (AG::SourceFanout) {
            ag.wait_all_inputs();
        }

        params.mainloop.ptr_A = reinterpret_cast<const ElementA *>(ag.data());
        params.mainloop.ptr_scale_A = ag.scales();
        using X = Underscore;
        CUTE_STATIC_ASSERT(is_static<TileShape>::value);

        constexpr uint32_t N = AG::N, K = AG::K;

        // Kernel level shared memory storage
        SharedStorage &shared_storage = *reinterpret_cast<SharedStorage *>(smem_buf);

        // Preconditions
        static_assert(cute::rank(StrideA{}) == 3, "StrideA must be rank-3: [M, K, L].");
        static_assert(cute::rank(StrideB{}) == 3, "StrideB must be rank-3: [N, K, L].");
        static_assert(cute::rank(StrideC{}) == 3, "StrideC must be rank-3: [M, N, L].");
        static_assert(cute::rank(StrideD{}) == 3, "StrideD must be rank-3: [M, N, L].");

        int thread_idx = int(threadIdx.x);
        auto blk_shape = TileShape{};

        constexpr bool ReuseWeights = AG::Enabled && AG::ChannelwisePacket && AG::CopyEngine && AG::World >= 4 &&
                                      AG::K >= 6144 && !AG::LocalWave && AG::M >= 8 * AG::World * AG::BM &&
                                      AG::N > (AG::World - 1) * AG::BN &&
                                      4 * ((AG::N + AG::BN - 1) / AG::BN) <= AG::NumSms;
        using Scheduler =
            std::conditional_t<ReuseWeights,
                               deep_gemm::DenseGemmScheduler<TileScheduler::BLOCK_M, TileScheduler::BLOCK_N, 4>,
                               TileScheduler>;
        Scheduler deep_scheduler(params.scheduler);

        uint32_t m_block_idx, n_block_idx;
        constexpr uint32_t L = 1;
        auto fixed_mma = [&] {
            if constexpr (AG::SingleMTile)
                return CollectiveMainloop(params.mainloop, make_shape(Int<AG::M>{}, Int<N>{}, Int<K>{}));
            else
                return deep_gemm::gemm_comm::GemmAGNoReadiness{};
        }();
        deep_gemm::fp8_ag::TileTraversal<AG, Scheduler, decltype(ag)> traversal(deep_scheduler, ag);
        while (traversal.fetch(m_block_idx, n_block_idx)) {
            if constexpr (AG::LocalFirst && !AG::SingleMTile) {
                // Keep the native L2 tile swizzle; rotate its M coordinates to local rows.
                if constexpr ((AG::M / AG::World) % AG::BM == 0) {
                    constexpr int LT = (AG::M / AG::World) / AG::BM;
                    {
                        constexpr int CeWaveRows = AG::ChunkRows;
                        constexpr int RequestedCT = CeWaveRows / AG::BM > 0 ? CeWaveRows / AG::BM : 1;
                        constexpr int CT = LT > 0 ? (RequestedCT < LT ? RequestedCT : LT) : 1;
                        if constexpr (AG::CopyEngine && LT % CT == 0) {
                            if (m_block_idx < LT)
                                m_block_idx += AG::Rank * LT;
                            else {
                                const int u = m_block_idx - LT, chunk = u / ((AG::World - 1) * CT),
                                          within = u % ((AG::World - 1) * CT);
                                m_block_idx =
                                    ((AG::Rank + 1 + within / CT) % AG::World) * LT + chunk * CT + within % CT;
                            }
                        } else {
                            m_block_idx = (m_block_idx + AG::Rank * LT) % ((AG::M + AG::BM - 1) / AG::BM);
                        }
                    }
                } else {
                    // A native BM192 tile can straddle a power-of-two rank boundary.
                    // Rotate to the first fully local tile (or the containing tile when
                    // none fits), preserving a permutation of the complete native grid.
                    constexpr int LM = AG::M / AG::World;
                    constexpr int First = (AG::Rank * LM + AG::BM - 1) / AG::BM;
                    constexpr int End = ((AG::Rank + 1) * LM) / AG::BM;
                    constexpr int Start = End > First ? First : AG::Rank * LM / AG::BM;
                    m_block_idx = (m_block_idx + Start) % ((AG::M + AG::BM - 1) / AG::BM);
                }
            }
            if constexpr (!AG::LateWait) {
                ag.wait_rows(int(m_block_idx) * AG::BM, AG::BM);
            }

            auto m_coord = m_block_idx;
            auto n_coord = n_block_idx;
            auto l_coord = 0;

            const uint32_t M = AG::SingleMTile ? AG::M : deep_scheduler.curr_problem_m();
            const uint32_t tile_k = K;
            auto problem_shape_MNKL = ProblemShape{M, N, tile_k, L};

            auto offset_m = deep_scheduler.curr_offset_m();
            auto offset_a = deep_scheduler.curr_offset_a();
            auto offset_b = deep_scheduler.curr_offset_b(m_block_idx);

            const ElementA *ptr_A = reinterpret_cast<const ElementA *>(params.mainloop.ptr_A) + offset_a;
            const ElementB *ptr_B = reinterpret_cast<const ElementB *>(params.mainloop.ptr_B) + offset_b;

            auto blk_coord_mnkl = make_coord(m_coord, n_coord, _, l_coord);
            auto input_blk_coord = blk_coord_mnkl;
            auto input_mainloop_params = params.mainloop;
            if constexpr (AG::ChannelwisePacket) {
                constexpr int PacketRows = AG::ChannelwisePacket;
                constexpr int BlockRows = size<0>(TileShape{});
                static_assert(PacketRows % BlockRows == 0);
                const int packet_index = int(m_block_idx) / (PacketRows / BlockRows);
                const int64_t packet_bytes = int64_t(PacketRows) * (K + sizeof(float));
                const auto *packet = static_cast<const char *>(static_cast<const void *>(params.mainloop.ptr_A)) +
                                     packet_index * packet_bytes;
                ptr_A = reinterpret_cast<const ElementA *>(packet);
                input_mainloop_params.ptr_A = ptr_A;
                input_mainloop_params.ptr_scale_A = reinterpret_cast<const float *>(packet + int64_t(PacketRows) * K);
                get<0>(input_blk_coord) = int(m_block_idx) % (PacketRows / BlockRows);
            }
            const auto input_shape = [&] {
                if constexpr (AG::ChannelwisePacket)
                    return ProblemShape{AG::ChannelwisePacket, N, tile_k, L};
                else
                    return problem_shape_MNKL;
            }();
            const int input_m = AG::ChannelwisePacket ? AG::ChannelwisePacket : M;
            if constexpr (AG::LocalBypass) {
                if constexpr ((AG::M / AG::World) % AG::BM == 0) {
                    constexpr int local_begin = AG::Rank * (AG::M / AG::World);
                    if (reinterpret_cast<const int64_t *>(params.workspace)[deep_gemm::fp8_ag::LocalScaleRowStride] ==
                            1 &&
                        int(m_block_idx) * AG::BM >= local_begin &&
                        (int(m_block_idx) + 1) * AG::BM <= local_begin + AG::M / AG::World) {
                        ptr_A = reinterpret_cast<const ElementA *>(original_input_A);
                        input_mainloop_params.ptr_A = original_input_A;
                        input_mainloop_params.ptr_scale_A = original_scale_A;
                        get<0>(input_blk_coord) -= local_begin / AG::BM;
                    }
                }
            }

            if constexpr (AG::Enabled && !AG::PacketK && !AG::ChannelwisePacket && (AG::CopyEngine)) {
                if constexpr ((AG::M / AG::World) % AG::BM == 0) {
                    const int local_begin = AG::Rank * (AG::M / AG::World);
                    if (int(m_block_idx) * AG::BM >= local_begin &&
                        int(m_block_idx) * AG::BM < local_begin + AG::M / AG::World) {
                        ptr_A = reinterpret_cast<const ElementA *>(original_input_A);
                        input_mainloop_params.ptr_A = original_input_A;
                        input_mainloop_params.ptr_scale_A += local_begin;
                        get<0>(input_blk_coord) -= local_begin / AG::BM;
                    }
                }
            }

            if constexpr (AG::Enabled && AG::SourceFanout) {
                ptr_A = reinterpret_cast<const ElementA *>(
                    deep_gemm::fp8_ag::warp_uniform_u64(reinterpret_cast<uint64_t>(ptr_A)));
                input_mainloop_params.ptr_A = reinterpret_cast<const ElementA *>(
                    deep_gemm::fp8_ag::warp_uniform_u64(reinterpret_cast<uint64_t>(input_mainloop_params.ptr_A)));
                input_mainloop_params.ptr_scale_A = reinterpret_cast<decltype(input_mainloop_params.ptr_scale_A)>(
                    deep_gemm::fp8_ag::warp_uniform_u64(reinterpret_cast<uint64_t>(input_mainloop_params.ptr_scale_A)));
                get<0>(input_blk_coord) = __ppu_read_firstlane(uint32_t(get<0>(input_blk_coord)));
            }
            decltype(auto) collective_mma = [&]() -> decltype(auto) {
                if constexpr (AG::SingleMTile)
                    return (fixed_mma);
                else
                    return CollectiveMainloop(input_mainloop_params, take<0, 3>(input_shape));
            }();

            auto load_inputs = collective_mma.load_init(input_shape, input_blk_coord, input_mainloop_params, input_m,
                                                        offset_m, offset_b, ptr_A, ptr_B);
            // Extract out partitioned A and B.
            Tensor gA = get<0>(load_inputs);
            Tensor gB = get<1>(load_inputs);

            // Compute tile residues for predication
            auto m_max_coord = M - size<0>(gA) * get<0>(blk_coord_mnkl);
            auto n_max_coord = N - size<0>(gB) * get<1>(blk_coord_mnkl);
            auto k_residue = tile_k - size<1>(gA) * size<2>(gA);
            auto residue_mnk = make_tuple(m_max_coord, n_max_coord, k_residue);

            // Allocate the tiled_mma and accumulators
            TiledMma tiled_mma;
            Tensor accumulators =
                make_fragment_like<ElementCompute>(partition_fragment_C(tiled_mma, take<0, 2>(blk_shape)));
            clear(accumulators);

            auto k_tile_iter = cute::make_coord_iterator(shape<2>(gA));
            const int k_tile_count =
                AG::PacketK ? (AG::PacketK + size<2>(TileShape{}) - 1) / size<2>(TileShape{}) : size<2>(gA);

            // Perform the collective scoped MMA
            collective_mma(accumulators, load_inputs, accumulators, k_tile_iter, k_tile_count, residue_mnk, thread_idx,
                           smem_buf, ag, int(m_block_idx) * AG::BM);

            int warp_idx = cutlass::canonical_warp_idx_sync();
            constexpr int WarpsPerK = WarpOnM * WarpOnN;
            const int warp_k_idx = (WarpOnK > 1) ? (warp_idx / WarpsPerK) : 0;
            if constexpr (WarpOnK > 1) {
                using ReductionPolicy_ = cutlass::gemm::kernel::WarpOnKReductionPolicy<
                    CUTE_STATIC_V(get<0>(TileShape{})), CUTE_STATIC_V(get<1>(TileShape{})),
                    CUTE_STATIC_V(get<2>(TileShape{})), CUTE_STATIC_V(get<0>(TileShape{})) / WarpOnM,
                    CUTE_STATIC_V(get<1>(TileShape{})) / WarpOnN, CUTE_STATIC_V(get<2>(TileShape{})) / WarpOnK,
                    DispatchPolicy::Stages, int(sizeof(ElementA))>;
                int lane_idx = threadIdx.x % 32;
                cutlass::gemm::kernel::warp_on_k_reduce<ReductionPolicy_>(
                    accumulators, reinterpret_cast<float *>(smem_buf), warp_idx, lane_idx);
            }

            if (warp_k_idx == 0) {
                // update params.epilogue for ptrC and ptrD
                auto params_epilogue_local = params.epilogue;
                params_epilogue_local.ptr_C += deep_scheduler.curr_offset_c();
                params_epilogue_local.ptr_D += deep_scheduler.curr_offset_c();

                // Epilogue and write to gD
                CollectiveEpilogue epilogue{params_epilogue_local, shared_storage.tensors.epilogue};
                epilogue(problem_shape_MNKL, blk_shape, blk_coord_mnkl, accumulators, tiled_mma, residue_mnk,
                         thread_idx, (char *)&shared_storage.tensors.epilogue);
            }
        } // Scheduler work fetch loop
        ag.finish();
    }
};

} // namespace deep_gemm::gemm_comm

#pragma clang diagnostic pop
