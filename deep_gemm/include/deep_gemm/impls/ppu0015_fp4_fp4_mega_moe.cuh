#pragma once

#ifndef DG_MEGAMOE_L2_WAIT_BY_RANK
#define DG_MEGAMOE_L2_WAIT_BY_RANK -1
#endif
#ifndef DG_MEGAMOE_L2_SCATTER_SWIZZLE
#define DG_MEGAMOE_L2_SCATTER_SWIZZLE 0
#endif
#ifndef DG_MEGAMOE_L2_SCATTER_WAIT_KIB
#define DG_MEGAMOE_L2_SCATTER_WAIT_KIB 0
#endif

// Include this first to select the Actlize epilogue parameter layout.
#include <accutlass.hpp>
#include <cstdint>
#include <hggc.h>
#include <hggc_bf16.h>
#include <hggc_runtime.h>

#include <deep_gemm/common/types.cuh>
#include <deep_gemm/layout/ppu0010_dispatch_layout.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/scheduler/ppu0015_mega_moe.cuh>

#include <cutlass/gemm/config/gemm_configs.hpp>
#include <cutlass/gemm/config/gemm_operands.hpp>
#include <deep_gemm/mma/ppu0015_fp4_mma.cuh>
#include <deep_gemm/epilogue/ppu0015_fp4_epilogue_silu_and_mul_post_quant.cuh>
#include <deep_gemm/epilogue/ppu0010_mega_moe_l2_epilogue.cuh>
#include <deep_gemm/impls/ppu0015_fp4_mega_moe_dispatch.cuh>
#include <deep_gemm/impls/mega_moe_dispatch.cuh>
#include <deep_gemm/comm/barrier.cuh>

namespace deep_gemm {
using namespace cute;

// Each 192-column job owns three scale bytes. Adjacent jobs share a uint16 word.
struct MegaMoEScales192 {
    CUTLASS_DEVICE static int word_index(int tile) { return (tile * 3) >> 1; }

    template <class Step, class Scales>
    CUTLASS_DEVICE static void store(uint16_t* row, int stride, int parity, Step step, const Scales& scales) {
        reinterpret_cast<uint8_t*>(row + step * stride)[parity] = scales[0];
        if constexpr (Step::value == 0)
            reinterpret_cast<uint8_t*>(row + parity * stride)[1 - parity] = scales[1];
    }
};

template <int N, int K, int BM, int BN, int BK, int WM, int WN,
          int Groups, int Stages, int Ranks, MegaMoEPhaseKind Stage,
          int CopyBlocks = 0, int KTilesPerFlag = 0,
          int TopK = 1,
          bool ApplyClamp = false, bool WideScatterOffset = false,
          bool WarpPipeline = false,
          GatedActivation Activation = GatedActivation::SwiGLU,
          bool kHasLinearBeta = true, bool FastMath = true, bool HasReplicas = false,
          Stage1RoutePolicy Routes = Stage1RoutePolicy::PerToken, bool AdaptiveRows = false,
          int CopyLoadBudget = 16, int CopyWorkers = 1, int WeightGroupM = 1>
struct MegaMoEMxfp4Kernel {
    static_assert(Stage == MegaMoEPhaseKind::Linear1 || Stage == MegaMoEPhaseKind::Linear2,
                  "unsupported MegaMoE stage");
    static constexpr bool kIsLinear1 = Stage == MegaMoEPhaseKind::Linear1;
    static_assert(CopyWorkers > 0 && CopyWorkers <= 32 && CopyBlocks % CopyWorkers == 0);
    static_assert(!WarpPipeline || (!kIsLinear1 && BM == 128 && BN == 256 &&
                  BK == 128 && WM == 64 && WN == 64 && Stages == 3 && N % BN == 0),
                  "unsupported scatter warp pipeline geometry");
    using WarpOnM = Int<BM / WM>;
    using WarpOnN = Int<BN / WN>;
    using Arch = cutlass::arch::PPU0015;
    using StrideCD = cutlass::detail::TagToStrideC_t<cutlass::layout::RowMajor>;
    using ElementD = std::conditional_t<kIsLinear1, uint8_t, cutlass::bfloat16_t>;
    static constexpr auto kGemmType = GemmType::MegaMoE;
    static constexpr auto kEpilogue = kIsLinear1 ? EpilogueType::SiluAndMulPostQuantFp4 : EpilogueType::Default;

    template <int Rows>
    using OperandA = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, cutlass::float4_t, false, Int<Rows>, Int<BK>, false>;
    using OperandB = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, cutlass::float4_t, false, Int<BN>, Int<BK>, true>;
    // The three-stage tile can use an extra prefetch stage on 32-row tails.
    static constexpr bool kDeepTail = kIsLinear1 && CopyWorkers > 1 && BM == 96 && Stages == 3;
    static constexpr int kCopyTeams = CopyBlocks / CopyWorkers;
    static constexpr bool kCanUse192 = BN == 256 && N % 192 == 0 && CopyWorkers == 4 && Groups <= 32;
    static constexpr bool kFillTwoWaves = kDeepTail && kCanUse192 && kCopyTeams < Groups;
    static constexpr int kTailRows = kDeepTail ? 16 * WarpOnM::value : WM;

    static constexpr int kScaleCols = BK / 32;
    template <int Rows>
    using PanelScale = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, uint16_t, true, Int<cute::max(Rows, 16)>, Int<kScaleCols>, true, 0, false>;

    template <int Rows>
    struct LinearScale {
        using Load = PPU0015_AIU_LOAD<Int<Rows * kScaleCols * 16>, uint16_t, true, kScaleCols, Rows, false>;
        using SmemLayoutAtom = Layout<Shape<Int<Rows>, Int<kScaleCols>>>;
        using GmemTiledCopy = decltype(make_tiled_copy(
            Copy_Atom<Load, uint16_t>{}, Layout<Shape<_1, _1>, cute::Stride<_1, _1>>{}, SmemLayoutAtom{}));
    };

    using Atom = MMA_Atom<PPU0015_16x16x64_F32F4F4F32_TN>;
    using WarpLayout = Layout<Shape<WarpOnM, WarpOnN, _1>>;
#if DG_MEGAMOE_L1_REGISTER_QUANT
    // Each warp owns 64 consecutive gate/up columns (32 activated values).
    using ContiguousN = Layout<Shape<_16, WarpOnN, _4>, Stride<_1, _64, _16>>;
    // A single warp along N already owns contiguous columns.
    using Mma = std::conditional_t<WarpOnN::value == 1, TiledMMA<Atom, WarpLayout>,
        TiledMMA<Atom, WarpLayout, Tile<Int<16 * WarpOnM::value>, ContiguousN, _32>>>;
#else
    using Mma = TiledMMA<Atom, WarpLayout>;
#endif
    // Keep the default FP4 producer policy for specialized L2 paths.
    static constexpr bool kSplitL2Loads = (WarpPipeline || HasReplicas || DG_MEGAMOE_SPLIT_SYNC)
        ? cutlass::gemm::collective::default_fp4_split_loads(BM, BN) : true;
    // Direct scatter defers store waits until scatter_release, including replica and split-sync runs.
    static constexpr bool kDirectScatter = !kIsLinear1 && !WarpPipeline;

    // With 48-row warps, budget one padded SFA panel per warp row for dispatch.
    // The MMA reads SFA in one linear load, including on split tiles.
    template <int Rows>
    struct WarpPanels : LinearScale<WM> {
        static constexpr int InstNum = Rows / WM;
    };
    template <int Rows>
    using PanelSFA = std::conditional_t<kIsLinear1 && WM == 48 && Rows >= WM, WarpPanels<Rows>, PanelScale<Rows>>;

    // Merge when the busier scale warp saves at least one AIU load per MMA K step.
    template <int Rows>
    static constexpr bool kUseLinearScales = kIsLinear1 &&
        cute::max(PanelSFA<Rows>::InstNum, PanelScale<BN>::InstNum) > kScaleCols;

    template <int Rows,
              class OperandSFA = std::conditional_t<kUseLinearScales<Rows> || (kIsLinear1 && WM == 48),
                                                    LinearScale<Rows>, PanelScale<Rows>>,
              class OperandSFB = std::conditional_t<kUseLinearScales<Rows>, LinearScale<BN>, PanelScale<BN>>>
    using MainloopFor = cutlass::gemm::collective::CollectiveMmaScaleFp4<
        cutlass::gemm::MainloopWithScalePPU0015Aiu<Stages + (kDeepTail && Rows == kTailRows)>,
        Shape<Int<Rows>, Int<BN>, Int<BK>>,
        cutlass::float4_t, cutlass::detail::TagToStrideA_t<cutlass::layout::RowMajor>,
        cutlass::float4_t, cutlass::detail::TagToStrideB_t<cutlass::layout::ColumnMajor>, Mma,
        typename OperandA<Rows>::GmemTiledCopy, typename OperandA<Rows>::SmemLayoutAtom,
        typename OperandA<Rows>::SmemCopyAtom, identity,
        typename OperandB::GmemTiledCopy, typename OperandB::SmemLayoutAtom,
        typename OperandB::SmemCopyAtom, identity,
        uint16_t, cutlass::detail::TagToStrideA_t<cutlass::layout::ColumnMajor>,
        typename OperandSFA::GmemTiledCopy, typename OperandSFA::SmemLayoutAtom,
        uint16_t, cutlass::detail::TagToStrideB_t<cutlass::layout::RowMajor>,
        typename OperandSFB::GmemTiledCopy, typename OperandSFB::SmemLayoutAtom,
        FP4DynamicTileId::Disabled,
        kIsLinear1 ? math::ceil_div(K * 2, 64) : 0,
        WarpPipeline, AdaptiveRows, kIsLinear1 || kSplitL2Loads, kDirectScatter,
        CopyWorkers>;
    static constexpr bool kPrefetchL1 = DG_MEGAMOE_L1_PREFETCH_ONE;
    using Mainloop = MainloopFor<BM>;
    static constexpr bool kFourStageTail = CopyWorkers > 1 && kUseLinearScales<BM> && Stages == 4 &&
        BM == 128 && BN == 256 && BK == 64;
    static constexpr int kWeightGroupM = WeightGroupM;
    static constexpr bool kCanShorten = (kDeepTail || kFourStageTail) &&
        BM > kTailRows && kTailRows % (16 * WarpOnM::value) == 0;
    static constexpr bool kCanSplit = kDeepTail && BN == 256 && WeightGroupM > 1;
    using ActivationEpilogue = cutlass::epilogue::collective::EpilogueSiluAndMulPostQuant<
        StrideCD, StrideCD,
        cutlass::epilogue::thread::LinearCombination<
            ElementD, 2, float, float, cutlass::epilogue::thread::ScaleType::Nothing,
            cutlass::FloatRoundStyle::round_to_nearest, float>,
        cutlass::gemm::EpilogueDefault, N % BN == 0, ApplyClamp, kEpilogue,
        GatedActivationOp<Activation, ApplyClamp, kHasLinearBeta, FastMath>, N>;
    // Reserve one BF16 scatter slab in each operand's unused pipeline suffix.
    using MainStorage = typename Mainloop::SharedStorage;
    static constexpr int kSlabBytes = (BM / WM) * 16 * BN * sizeof(ElementD);
    static constexpr int kABytes = sizeof(MainStorage::smem_a) / Stages;
    static constexpr int kBBytes = sizeof(MainStorage::smem_b) / Stages;
    static constexpr int kFreeStages = Stages - math::ceil_div(kSlabBytes, cute::min(kABytes, kBBytes));
    static constexpr int kPrefetchStages =
        kDirectScatter && !HasReplicas && !DG_MEGAMOE_SPLIT_SYNC && BN == 256 && kFreeStages > 0 && K > Stages * BK
            ? cute::min(2, kFreeStages) : 0;
    static constexpr int kSlabA = offsetof(MainStorage, smem_a) + kPrefetchStages * kABytes;
    static constexpr int kSlabB = offsetof(MainStorage, smem_b) + kPrefetchStages * kBBytes;
    static_assert(!kPrefetchStages || (kSlabA + kSlabBytes <= offsetof(MainStorage, smem_b) &&
                                      kSlabB + kSlabBytes <= offsetof(MainStorage, smem_sfa)));
    // The same warp must load the route and later scatter its row.
    static constexpr bool kEarlyRoute = kDirectScatter && BM <= CUTE_STATIC_V(size(Mma{}));
    using ScatterTile = Layout<Shape<Int<(BM / WM) * 16>, Int<BN>>, cute::Stride<Int<BN>, _1>>;
    // The 32-byte swizzle preserves each lane's contiguous eight BF16 elements.
    static constexpr bool kUseScatterSwizzle =
        (kPrefetchStages > 0) &&
        (DG_MEGAMOE_L2_SCATTER_SWIZZLE ? (BM >= 128 && BN == 256) : (BM == 256));
    using ScatterLayout = std::conditional_t<kUseScatterSwizzle,
        decltype(composition(Swizzle<3, 4, 4>{}, ScatterTile{})), ScatterTile>;
    using ScatterEpilogue = epilogue::MegaMoEScatterEpilogue<
        StrideCD, StrideCD, ScatterLayout,
        Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, float>, float, ElementD,
        cutlass::epilogue::thread::LinearCombination<ElementD, 16, float, float>,
        Ranks, WideScatterOffset, WarpPipeline, DG_MEGAMOE_L2_SCATTER_WAIT_KIB, epilogue::kTokenPanelMask<N>,
        kPrefetchStages ? kSlabB - kSlabA : 0, kEarlyRoute, TopK, kDirectScatter>;
    using Epilogue = std::conditional_t<kIsLinear1, ActivationEpilogue, ScatterEpilogue>;
    using Scheduler = sched::PPU0015_MegaMoEScheduler<
        N, K, BM, BN, Groups, Stage,
        Ranks, CopyBlocks, KTilesPerFlag, TopK>;

    // Keep four warps along N when changing the tile width.
    template <int Cols, int Rows = BM, int WarpRows = WM, int Depth = Stages>
    using Resized = MegaMoEMxfp4Kernel<N, K, Rows, Cols, BK, WarpRows, Cols / 4, Groups, Depth, Ranks,
        Stage, CopyBlocks, KTilesPerFlag, TopK, ApplyClamp, WideScatterOffset,
        WarpPipeline, Activation, kHasLinearBeta, FastMath, HasReplicas, Routes, AdaptiveRows, CopyLoadBudget, CopyWorkers>;

    template <int Cols>
    using Short = Resized<Cols, 64, 32, 4>;

    struct Kernel {
        static constexpr bool kWaitByRank =
            (DG_MEGAMOE_L2_WAIT_BY_RANK == 0) ? false : (Ranks <= 32 && !HasReplicas);
        using ProblemShape = Shape<int, int, int, int>;
        using TileShape = typename Mainloop::TileShape;
        using MainloopArguments = typename Mainloop::ArgumentsBase;
        using EpilogueParams = typename Epilogue::Params;
        using SchedulerParams = typename Scheduler::Params;
        static constexpr uint32_t MaxThreadsPerBlock =
            WarpPipeline ? scatter_pipeline::kCtaThreads : CUTE_STATIC_V(size(Mma{}));
        static constexpr uint32_t MinBlocksPerMultiprocessor = kDeepTail ? 3 : 1;

        using TwoWave = std::conditional_t<kFillTwoWaves, Short<BN>, MegaMoEMxfp4Kernel>;
        static constexpr int kDispatchRows = kDeepTail ? kTailRows : BM;
        union OverlaidStorage {
            typename TwoWave::Mainloop::SharedStorage two_wave;
            typename Mainloop::SharedStorage mainloop;
            typename Epilogue::SharedStorage epilogue;
            // Fused dispatch uses the host's padded budget, including the deeper tail.
            typename MainloopFor<kDispatchRows, PanelSFA<kDispatchRows>, PanelScale<BN>>::SharedStorage dispatch;
        };
        struct PipelineStorage {
            typename Mainloop::SharedStorage mainloop;
            typename Epilogue::SharedStorage epilogue;
        };
        using SharedStorage = std::conditional_t<WarpPipeline, PipelineStorage, OverlaidStorage>;
        static constexpr int SharedStorageSize = cute::max(static_cast<int>(sizeof(SharedStorage)),
            kIsLinear1 ? expert_metadata_smem_bytes(Groups, Ranks) : 0);

        CUTLASS_DEVICE void operator()(MainloopArguments mainloop, const EpilogueParams& epilogue_params,
                                      const SchedulerParams& scheduler_params, layout::MegaMoESignals* signals,
                                      char* smem_buf, const MegaMoEReplicaWeights& replicas, uint32_t generation,
                                      const layout::SymBuffer<Ranks>* scatter_buffer = nullptr) {
            if constexpr (kIsLinear1) {
                static_assert(expert_metadata_smem_bytes(Groups, Ranks) <= SharedStorageSize,
                              "dispatch preprocess must fit the GEMM shared allocation");
                static_assert(sizeof(CopyRankMetadataShared<BM, Ranks>) <= SharedStorageSize,
                              "copy rank metadata must fit the GEMM shared allocation");
                const uint32_t capacity = scheduler_params.shape_m / Ranks;
                if constexpr (!DG_MEGAMOE_SPLIT_SYNC)
                    publish_stage1_routes<Scheduler, MaxThreadsPerBlock, SharedStorageSize, Routes, true>(
                        scheduler_params, smem_buf, generation, capacity);
                prepare_expert_layout_and_reshape_sfa<Scheduler, BM, MaxThreadsPerBlock,
                                                      (CopyWorkers > 1), kFillTwoWaves ? 64 : 0>(
                    scheduler_params, signals, smem_buf, generation, capacity);

                // Keep the SFA assignments. Only solo producers can borrow individual
                // compute CTAs after SFA. Cooperative copies need complete teams.
                if (blockIdx.x < CopyBlocks + (CopyWorkers == 1 ? 2 : 0)) {
                    const uint32_t blocks = scheduler_params.copy_grouped_layout[0];
                    uint32_t extra = 0;
                    if (CopyWorkers == 1 && blocks > CopyBlocks &&
                        uint64_t((blocks - 1) / CopyBlocks) * gridDim.x >= uint64_t(blocks) * Scheduler::kNumNBlocks) {
                        // The second helper must remove another pass.
                        extra = 1 + (gridDim.x > CopyBlocks + 1 &&
                            (blocks - 1) / (CopyBlocks + 2) < (blocks - 1) / (CopyBlocks + 1));
                    }
                    if (blockIdx.x < CopyBlocks + extra) {
                        mega_moe_common::run_copy_block<BM, Ranks, BK, KTilesPerFlag, K,
                                                        MaxThreadsPerBlock, TopK, CopyLoadBudget, CopyWorkers>(
                            scheduler_params, blocks, smem_buf, generation, capacity,
                            [](uint32_t, bool) {}, extra);
                    }
                }
                __ppu_prefetch_KSD((void*)scheduler_params.copy_grouped_layout);
            } else {
                int warp = cutlass::canonical_warp_idx_sync();
                if (warp < cute::ceil_div(Groups, 32))
                    __ppu_prefetch_KSD((void*)(scheduler_params.grouped_layout + (warp << 5)));
            }

            auto& shared = *reinterpret_cast<SharedStorage*>(smem_buf);
            auto* epilogue_smem = reinterpret_cast<char*>(&shared.epilogue);
            const int n = kIsLinear1 ? get<1>(mainloop.problem_shape) : N;
            const int k = kIsLinear1 ? get<2>(mainloop.problem_shape) : K;
            Scheduler scheduler{scheduler_params};
            const int tid = threadIdx.x;
            uint32_t sequence = 0, m_block, n_block;

            typename Mainloop::PipelineState pipeline{};
            bool more = true;
            // Both tickets must survive the next prologue, outside operand storage.
            __shared__ uint32_t tickets[2];
            uint32_t turn = 0;
            using Schedule = sched::FP4Stage1Schedule<MegaMoEMxfp4Kernel, DG_MEGAMOE_SPLIT_SYNC>;
            using Kind = typename Schedule::Kind;
            Schedule schedule{scheduler};
            auto next_l1 = [&]() __attribute__((always_inline)) {
                if constexpr (kPrefetchL1) {
                    const uint32_t work = __ppu_read_firstlane(tickets[turn]);
                    if (!scheduler.select_fused_work(work, m_block, n_block))
                        return false;
                    // All warps decode the same tile. Keep the AIU descriptors scalar.
                    scheduler.curr_group_idx = __ppu_read_firstlane(scheduler.curr_group_idx);
                    scheduler.curr_group_m = __ppu_read_firstlane(scheduler.curr_group_m);
                    scheduler.curr_cumsum_m = __ppu_read_firstlane(scheduler.curr_cumsum_m);
                    m_block = __ppu_read_firstlane(m_block);
                    n_block = __ppu_read_firstlane(n_block);
                    schedule.group_weights(m_block, n_block);
                    // GEMM1 barriers publish the next ticket before it is consumed.
                    turn ^= 1;
                    auto* counter = reinterpret_cast<uint32_t*>(scheduler_params.copy_grouped_layout + 1);
                    sched::MegaMoEWorkQueue{counter, tickets + turn}.claim(tid);
                    return true;
                }
                return false;
            };
            if constexpr (kPrefetchL1) {
                auto* counter = reinterpret_cast<uint32_t*>(scheduler_params.copy_grouped_layout + 1);
                sched::MegaMoEWorkQueue{counter, tickets}.prime(tid);
                more = next_l1();
            } else if constexpr (kPrefetchStages > 0) {
                epilogue_smem = smem_buf + kSlabA;
                more = scheduler.fetch_next_work(m_block, n_block);
            }

            // Hoist L1 staging pointers out of the LICM-disabled tile loop.
            const uint8_t* fp4 = nullptr;
            const uint16_t* sfa = nullptr;
            volatile uint32_t* ready = nullptr;
            if constexpr (kIsLinear1) {
                fp4 = scheduler_params.local_data_buf;
                sfa = scheduler_params.local_sfa_buf;
                ready = scheduler_params.copy_ready_flags;
            }
            if constexpr (!kIsLinear1) {
                get<0>(mainloop.dA) = K;
                get<0>(mainloop.dB) = K;
                get<1>(mainloop.dSFB) = N;
            }

            auto set_l1_inputs = [&](auto& tile, uint32_t rows) {
                if constexpr (kIsLinear1) {
                    const uint64_t base_m = scheduler.curr_cumsum_m;
                    tile.ptr_A = reinterpret_cast<const typename Mainloop::ElementA*>(fp4 + base_m * K);
                    const auto sfa_base_m = FusedSfaPartitionLayout::row_offset(base_m, scheduler.problem_index());
                    tile.ptr_scale_A = sfa + sfa_base_m * ((K + 31u) / 32u);
                    get<1>(tile.dSFA) = FusedSfaPartitionLayout::align_rows(rows);
                    tile.copy_ready_flags = ready + scheduler.curr_global_block_m_idx * CopyWorkers;
                    tile.generation = generation;
                    tile.copy_k_tiles_per_flag = KTilesPerFlag;
                    tile.sfa_ready_flags = signals->preprocess_ready + 1 +
                        static_cast<uint32_t>(scheduler.problem_index()) * FusedSfaPartitionLayout::kNumPartitions;
                }
            };

            if (WarpPipeline && tid >= scatter_pipeline::kComputeThreads) {
                if constexpr (WarpPipeline) {
                    static_assert(CUTE_STATIC_V(size(Mma{})) == scatter_pipeline::kComputeThreads);
                    CUTLASS_PRAGMA_UNROLL
                    for (int slot = 0; slot < Epilogue::kPipelineSlots; ++slot)
                        __ppu_barrier_arrive(Epilogue::kFreeBarrier + slot, scatter_pipeline::kCtaThreads, 0);

                    Epilogue consumer{epilogue_params, shared.epilogue};
                    while (scheduler.fetch_next_work(m_block, n_block)) {
                        auto shape = ProblemShape{scheduler.curr_problem_m(), n, k, 1};
                        consumer.consume(shape, TileShape{}, make_coord(m_block, n_block, _, 0),
                            tid - scatter_pipeline::kComputeThreads, epilogue_smem,
                            static_cast<uint32_t>(scheduler.curr_offset_m()), *scatter_buffer, sequence);
                    }
                }
            } else {
                auto init_tile = [&](auto& tile, uint32_t m) {
                    tile.problem_shape = {m, n, k};
                    tile.dA = mainloop.dA;
                    tile.dB = mainloop.dB;
                    tile.dSFA = mainloop.dSFA;
                    tile.dSFB = mainloop.dSFB;
                    if constexpr (kIsLinear1) {
                        set_l1_inputs(tile, m);
                    } else {
                        tile.ptr_A = mainloop.ptr_A + scheduler.curr_offset_a();
                        tile.ptr_scale_A = mainloop.ptr_scale_A + scheduler.curr_offset_mxfp4_scalea();
                    }
                    if constexpr (HasReplicas) {
                        int expert = scheduler.problem_index();
                        const bool is_replica = expert >= replicas.num_master_experts;
                        if (is_replica) expert -= replicas.num_master_experts;
                        const auto* weights = is_replica
                            ? reinterpret_cast<const typename Mainloop::ElementB*>(replicas.weights) : mainloop.ptr_B;
                        const auto* scales = is_replica ? replicas.scales : mainloop.ptr_scale_B;
                        tile.ptr_B = weights + static_cast<int64_t>(expert) * N * K;
                        tile.ptr_scale_B = scales + static_cast<int64_t>(expert) * N * math::ceil_div(K, 32);
                    } else {
                        tile.ptr_B = mainloop.ptr_B + scheduler.curr_offset_b(m_block);
                        tile.ptr_scale_B = mainloop.ptr_scale_B + scheduler.curr_offset_mxfp4_scaleb(m_block);
                    }
                };
                // Warm slot zero once before the loop, then before each register epilogue.
                auto prefetch_l1 = [&](int previous_expert) {
                    if constexpr (kPrefetchL1) {
                        const uint32_t rows = scheduler.curr_problem_m();
                        typename Mainloop::Params ahead{};
                        init_tile(ahead, rows);
                        // The same expert keeps its SFA for this generation. A is per M block.
                        if (tid / 32 == 0)
                            Mainloop::wait_copy(ahead, tid % 32, 1);
                        if (scheduler.problem_index() != previous_expert)
                            Mainloop::wait_sfa(ahead, tid / 32, tid % 32);
                        Tensor unused = partition_fragment_C(Mma{}, take<0,2>(TileShape{}));
                        Mainloop::template compute_tile<1>(ahead, ProblemShape{rows, n, k, 1},
                            make_coord(m_block, n_block, _, 0), unused, tid, smem_buf);
                    }
                };
                if constexpr (kPrefetchL1) {
                    if (more) prefetch_l1(-1);
                    pipeline.preloaded_stages = 1;
                }
                auto compute = [&](auto height, auto width) {
                    const uint32_t m = scheduler.curr_problem_m();
                    constexpr int rows = decltype(height)::value;
                    constexpr int cols = decltype(width)::value;
                    using Tile = std::conditional_t<kFillTwoWaves && rows == 64, Short<cols>,
                                 std::conditional_t<cols == BN, MegaMoEMxfp4Kernel, Resized<cols>>>;
                    using Loop = typename Tile::template MainloopFor<rows>;
                    if constexpr (cols != BN) {
                        static_assert(CUTE_STATIC_V(size(typename Tile::Mma{})) == MaxThreadsPerBlock);
                        static_assert(ActivationEpilogue::get_shared_storage_size(rows, cols) <= SharedStorageSize);
                    }
                    const auto shape = ProblemShape{m, n, k, 1};
                    using ComputeShape = typename Loop::TileShape;
                    static_assert(sizeof(typename Loop::SharedStorage) <= SharedStorageSize);
                    const auto coord = make_coord(m_block * (BM / rows), n_block, _, 0);
                    typename Loop::Params tile{};
                    init_tile(tile, m);
                    layout::TokenSrcMetadata route{};
                    if constexpr (kEarlyRoute) {
                        // Each warp scatters rows warp_id, warp_id + num_warps, ...
                        const unsigned row = tid / 32 + (tid % 32) * (MaxThreadsPerBlock / 32);
                        const unsigned mr = m_block * BM + row;
                        if (row < BM && mr < m)
                            route = epilogue_params.src_info[scheduler.curr_offset_m() + mr];
                    }
                    typename Tile::Mma tiled_mma;
                    Tensor accum = partition_fragment_C(tiled_mma, take<0,2>(ComputeShape{}));
                    auto residue = Loop::template compute_tile<0, kPrefetchL1 ? KTilesPerFlag : 0>(
                        tile, shape, coord, accum, tid, smem_buf, {pipeline.preloaded_stages});
                    auto output = epilogue_params;
                    if constexpr (kIsLinear1) {
                        output.ptr_D += scheduler.curr_offset_c();
                        output.ptr_SFD += scheduler.curr_offset_c_scales();
                        if constexpr (kPrefetchL1) {
                            // The current coordinates and output offsets are already captured.
                            const int previous_expert = scheduler.problem_index();
                            more = next_l1();
                            if (more) prefetch_l1(previous_expert);
                        }
                    }
                    Epilogue epilogue{output, shared.epilogue};
                    if constexpr (kIsLinear1) {
                        if constexpr (cols == 192) {
                            static_assert(N % cols == 0);
                            epilogue.template apply<false, MegaMoEScales192>(
                                shape, ComputeShape{}, coord, accum, tiled_mma, residue, tid, epilogue_smem);
                        } else {
                            epilogue(shape, ComputeShape{}, coord, accum, tiled_mma, residue, tid, epilogue_smem);
                        }
                    } else if constexpr (WarpPipeline) {
                        epilogue.produce(ComputeShape{}, m_block, accum, tiled_mma, tid, epilogue_smem, m, sequence);
                    } else {
                        const uint32_t expert = scheduler.problem_index();
                        const uint32_t offset = scheduler.curr_offset_m();
                        if constexpr (kPrefetchStages > 0) {
                            more = scheduler.fetch_next_work(m_block, n_block);
                            if (more) {
                                const uint32_t rows = scheduler.curr_problem_m();
                                tile.problem_shape = {rows, n, k};
                                tile.ptr_A = mainloop.ptr_A + scheduler.curr_offset_a();
                                tile.ptr_scale_A = mainloop.ptr_scale_A + scheduler.curr_offset_mxfp4_scalea();
                                tile.ptr_B = mainloop.ptr_B + scheduler.curr_offset_b(m_block);
                                tile.ptr_scale_B = mainloop.ptr_scale_B + scheduler.curr_offset_mxfp4_scaleb(m_block);
                                Mainloop::template compute_tile<kPrefetchStages>(tile, ProblemShape{rows, n, k, 1},
                                    make_coord(m_block, n_block, _, 0), accum, tid, smem_buf);
                                pipeline.preloaded_stages = kPrefetchStages;
                            }
                        }
                        epilogue(shape, ComputeShape{}, coord, accum, tiled_mma, residue, tid, epilogue_smem,
                            expert, offset, *scatter_buffer, route);
                    }
                };

                if constexpr (kIsLinear1 && !kPrefetchL1)
                    schedule.init();
                #pragma clang loop licm(disable)
                while (true) {
                    if constexpr (kPrefetchL1 || kPrefetchStages > 0) {
                        if (!more) break;
                    } else if constexpr (kIsLinear1) {
                        const auto kind = schedule.next(reinterpret_cast<uint32_t*>(smem_buf), m_block, n_block);
                        if (kind == Kind::End) break;
                        if constexpr (kFillTwoWaves) {
                            if (kind == Kind::Short192) { compute(Int<64>{}, Int<192>{}); continue; }
                            if (kind == Kind::Short) { compute(Int<64>{}, Int<BN>{}); continue; }
                        }
                        if constexpr (kCanSplit) {
                            if (kind == Kind::Split) { compute(Int<kTailRows>{}, Int<BN / 2>{}); continue; }
                        }
                        if constexpr (kCanShorten) {
                            if (kind == Kind::Tail) { compute(Int<kTailRows>{}, Int<BN>{}); continue; }
                        }
                    } else if (!scheduler.fetch_next_work(m_block, n_block)) {
                        break;
                    }
                    compute(Int<BM>{}, Int<BN>{});
                }
                // Only producers drain, including initially-free slots on CTAs without work.
                if constexpr (WarpPipeline) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int slot = 0; slot < Epilogue::kPipelineSlots; ++slot)
                        __ppu_barrier_sync(Epilogue::kFreeBarrier + slot, scatter_pipeline::kCtaThreads);
                }
            }

            if constexpr (WarpPipeline) __syncthreads();
            if constexpr (!kIsLinear1) {
                comm::scatter_release<Ranks>(*signals, *scatter_buffer,
                    gridDim.x, blockIdx.x, threadIdx.x, generation, BN == 256);
            }
        }
    };

    static_assert(is_supported_megamoe_rank_count(Ranks), "unsupported MegaMoE rank count");
    static_assert(BM == 16 || BM == 32 || BM == 64 || BM == 128 || BM == 256 ||
                  (kIsLinear1 && BM == 96 && WM == 48 && (BN == 128 || BN == 256) && WN == BN / 4 &&
                   N % BN == 0 && BK == 64),
                  "unsupported MegaMoE block M");
    static_assert(!kIsLinear1 ||
                  (K > 0 && N > 0 && Groups > 0 && N % 64 == 0 &&
                   Kernel::MaxThreadsPerBlock >= 64 &&
                   CopyBlocks > 0 && KTilesPerFlag > 0 && TopK > 0 &&
                   math::ceil_div(K / BK, KTilesPerFlag) <= 7 &&
                   ActivationEpilogue::get_shared_storage_size(BM, BN) <= Kernel::SharedStorageSize),
                  "invalid fused dispatch resources");
};

template <typename Kernel>
__global__ __launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor)
void ppu0015_fp4_fp4_mega_moe_l1(typename Kernel::MainloopArguments mainloop, typename Kernel::EpilogueParams epilogue,
                              typename Kernel::SchedulerParams scheduler, layout::MegaMoESignals* signals,
                              MegaMoEReplicaWeights replicas) {
    extern __shared__ char smem[];
    Kernel op;
    op(mainloop, epilogue, scheduler, signals, smem, replicas, comm::next_dispatch_generation(scheduler.sym_buffer));
}

template <typename Kernel, int Ranks, int TopK, int Hidden, int Groups,
          int kColumnSplits, int kReduceGroupThreads, bool kOutputAligned>
__device__ __forceinline__ void mega_moe_reduce(
        const layout::SymBuffer<Ranks>& scatter_buffer, uint32_t token_capacity,
        const MegaMoEReduceParams& reduce, uint64_t writer_mask) {
    moe_reduce_dispatch<kOutputAligned, TopK, Hidden, Ranks, Kernel::MaxThreadsPerBlock,
                        kColumnSplits, kReduceGroupThreads, epilogue::kTokenPanelMask<Hidden>>(
        scatter_buffer.template get_base_ptr<const __ppu_bfloat16*>(),
        reduce.ids, reduce.weights, static_cast<__ppu_bfloat16*>(reduce.output),
        static_cast<int>(token_capacity), Groups, reduce.tokens, writer_mask);
}

template <typename Kernel, int Ranks, int TopK, int Hidden, int Groups,
          int kColumnSplits, int kReduceGroupThreads, bool kOutputAligned>
__global__ __launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor)
void ppu0015_fp4_fp4_mega_moe_l2(typename Kernel::MainloopArguments mainloop, typename Kernel::EpilogueParams epilogue,
                              typename Kernel::SchedulerParams scheduler, layout::MegaMoESignals* signals,
                              layout::SymBuffer<Ranks> scatter_buffer, MegaMoEReduceParams reduce,
                              MegaMoEReplicaWeights replicas) {
    extern __shared__ char smem[];
    const uint32_t generation = __ldbl(signals->preprocess_ready) & ~kPreprocessMetadataReadyBit;
    Kernel op;
    op(mainloop, epilogue, scheduler, signals, smem, replicas, generation, &scatter_buffer);
    if constexpr (!DG_MEGAMOE_SPLIT_SYNC) {
        if constexpr (Kernel::kWaitByRank) {
            moe_reduce_dispatch<kOutputAligned, TopK, Hidden, Ranks, Kernel::MaxThreadsPerBlock,
                                kColumnSplits, kReduceGroupThreads, epilogue::kTokenPanelMask<Hidden>, true>(
                scatter_buffer.template get_base_ptr<const __ppu_bfloat16*>(), reduce.ids, reduce.weights,
                static_cast<__ppu_bfloat16*>(reduce.output), epilogue.token_capacity, Groups, reduce.tokens,
                0, signals->scatter_arrivals, generation);
        }
        // Drain even unused ranks before the next forward reuses the workspace.
        comm::rank_barrier<Ranks, true>(signals->scatter_arrivals, generation,
                                        reinterpret_cast<uint32_t*>(smem));
        if constexpr (!Kernel::kWaitByRank) {
            mega_moe_reduce<Kernel, Ranks, TopK, Hidden, Groups, kColumnSplits, kReduceGroupThreads, kOutputAligned>(
                scatter_buffer, epilogue.token_capacity, reduce, *reinterpret_cast<const uint64_t*>(smem));
        }
    }
}

template <typename Kernel, int Ranks, int TopK, int Hidden, int Groups,
          int kColumnSplits, int kReduceGroupThreads, bool kOutputAligned>
__global__ __launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor)
void ppu0015_fp4_fp4_mega_moe_reduce(layout::SymBuffer<Ranks> scatter_buffer, uint32_t token_capacity,
                                  const layout::MegaMoESignals* signals, MegaMoEReduceParams reduce) {
    mega_moe_reduce<Kernel, Ranks, TopK, Hidden, Groups, kColumnSplits, kReduceGroupThreads, kOutputAligned>(
        scatter_buffer, token_capacity, reduce, signals->scatter_writer_mask);
}

}  // namespace deep_gemm
