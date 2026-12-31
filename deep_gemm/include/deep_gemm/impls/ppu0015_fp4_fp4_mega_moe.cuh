#pragma once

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
          int Groups, int Stages, int Ranks, MegaMoEPhaseKind Stage, bool RegisterQuant,
          int CopyBlocks = 0, int KTilesPerFlag = 0,
          int TopK = 1,
          bool ApplyClamp = false, bool WideScatterOffset = false,
          bool WarpPipeline = false,
          GatedActivation Activation = GatedActivation::SwiGLU,
          bool kHasLinearBeta = true, bool FastMath = true, bool HasReplicas = false,
          Stage1RoutePolicy Routes = Stage1RoutePolicy::PerToken, int CopyWorkers = 1, int WeightGroupM = 1,
          bool AllowMerge = false, bool AdaptiveRows = false, int CopyLoadBudget = 16>
struct MegaMoEMxfp4Kernel {
    static_assert(Stage == MegaMoEPhaseKind::Linear1 || Stage == MegaMoEPhaseKind::Linear2,
                  "unsupported MegaMoE stage");
    static constexpr bool kIsLinear1 = Stage == MegaMoEPhaseKind::Linear1;
    static_assert(!RegisterQuant || kIsLinear1, "register quantization requires Linear1");
    static_assert(CopyWorkers > 0 && CopyWorkers <= 32 && CopyBlocks % CopyWorkers == 0);
    static_assert(!WarpPipeline || (!kIsLinear1 && BM == 128 && BN == 256 &&
                  WM == 64 && WN == 64 && N % BN == 0 &&
                  ((BK == 128 && Stages == 3) || (BK == 64 && Stages == 4))),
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

    using Atom = MMA_Atom<PPU0015_16x16x64_F32F4F4F32_TN>;
    using WarpLayout = Layout<Shape<WarpOnM, WarpOnN, _1>>;
    // Register quantization needs 64 consecutive gate/up columns per warp.
    // A single warp along N already owns contiguous columns.
    using ContiguousN = Layout<Shape<_16, WarpOnN, _4>, Stride<_1, _64, _16>>;
    using Mma = std::conditional_t<!RegisterQuant || WarpOnN::value == 1, TiledMMA<Atom, WarpLayout>,
        TiledMMA<Atom, WarpLayout, Tile<Int<16 * WarpOnM::value>, ContiguousN, _32>>>;
    // Keep the default FP4 producer policy for specialized L2 paths.
    static constexpr bool kSplitL2Loads = (WarpPipeline || HasReplicas || DG_MEGAMOE_SPLIT_SYNC)
        ? cutlass::gemm::collective::default_fp4_split_loads(BM, BN) : true;
    // The epilogue may defer stores even when the mainloop cannot reserve a scatter slab.
    static constexpr bool kDeferScatterStores = !kIsLinear1 && !WarpPipeline;
#if defined(DG_MEGAMOE_FP4_DECODE)
    // The fused consumer reuses the full operand storage for shortened panels.
    static constexpr bool kDirectScatter = false;
#else
    static constexpr bool kDirectScatter = kDeferScatterStores;
#endif
#if DG_MEGAMOE_DECODE_GROUP_M > 1
    static constexpr int kDecodeGroupM = DG_MEGAMOE_DECODE_GROUP_M;
#else
    static constexpr int kDecodeGroupM = 1;
#endif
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
#if defined(DG_MEGAMOE_DECODE_DOWN_OVERLAP)
        WarpPipeline, AdaptiveRows, kIsLinear1 || kSplitL2Loads, kDeferScatterStores,
#else
        WarpPipeline, AdaptiveRows, kIsLinear1 || kSplitL2Loads, kDirectScatter || (kDecodeGroupM > 1 && kDeferScatterStores),
#endif
        // Each merged tile consumes two adjacent sets of copy-ready flags per stripe.
        (Rows > BM ? 2 : 1) * CopyWorkers, RegisterQuant>;
    using Mainloop = MainloopFor<BM>;
    static constexpr bool kFourStageTail = CopyWorkers > 1 && kUseLinearScales<BM> && Stages == 4 &&
        (BM == 128 || BM == 144) && BN == 256 && BK == 64;

    // The fused projections share a panel index. Only shorten it to a
    // divisor of BM so its origin is still representable in tile units.
    template <class Run>
    CUTLASS_DEVICE static void decode_panel(uint32_t live, const Run& run) {
        constexpr int atom_rows = 16 * WarpOnM::value;
        if constexpr (BM > atom_rows && BM % atom_rows == 0) {
            if (live <= atom_rows) return run(Int<atom_rows>{});
        }
        if constexpr (BM > 2 * atom_rows && BM % (2 * atom_rows) == 0) {
            if (live <= 2 * atom_rows) return run(Int<2 * atom_rows>{});
        }
        run(Int<BM>{});
    }

    static constexpr bool kWideTail = BM == 144 && kFourStageTail;
    static constexpr bool kSplitLast = kWideTail && WeightGroupM == 1;
    static constexpr bool kCanSplit = kSplitLast || (kDeepTail && BN == 256 && WeightGroupM > 1);
    static constexpr int kSplitRows = kSplitLast ? 2 * kTailRows : kTailRows;
    static constexpr bool kMergeSuffix = kWideTail && kCanUse192 && AllowMerge && !DG_MEGAMOE_SPLIT_SYNC;
#if defined(DG_MEGAMOE_FP4_DECODE)
    // Prime the next up tile during register quantization. Each copy
    // worker must publish the first stripe before the corresponding A load.
    static constexpr bool kPrefetchL1 = RegisterQuant &&
        WeightGroupM == 1 && KTilesPerFlag > 0 && K > BK &&
        ((Stages == 4 && CopyWorkers == 2 && BM >= 128) ||
         (Stages == 3 && CopyWorkers == 1 && BM == 64));
    // Cooperative copy workers benefit from a single completion signal beyond
    // the first down wave, even when panels are consumed in their original order.
    static constexpr bool kJoinAfterUp = kPrefetchL1 && CopyWorkers > 1;
#if defined(DG_MEGAMOE_DECODE_PAIR)
    CUTLASS_DEVICE static bool pair_up(uint32_t block, uint32_t rows) {
#if defined(DG_MEGAMOE_DECODE_PAIR_ALL)
        // Pair any two-panel expert so both panels reuse one 256x128 weight load.
        return rows - (block & ~1u) * BM > BM;
#else
        // Trade at most one 32-row MMA group for weight reuse across both panels.
        return rows - (block & ~1u) * BM > BM + BM / 2;
#endif
    }
#endif
    // Only preload K tiles covered by the first published stripe.
    static constexpr int kPrefetchUpStages =
        TopK >= Ranks && kDecodeGroupM == 1 && Stages == 4 && KTilesPerFlag >= 3 && K >= 3 * BK ? 3 :
        KTilesPerFlag >= 2 && K >= 2 * BK ? 2 : 1;
#else
    static constexpr bool kPrefetchL1 = DG_MEGAMOE_L1_PREFETCH_ONE;
    static constexpr int kPrefetchUpStages = 1;
    static constexpr bool kJoinAfterUp = false;
#endif

    // Publish a down wave individually. Up K counts packed bytes, so down N is 2*K.
    CUTLASS_DEVICE static bool publish_panel(uint32_t panel) {
        if constexpr (kJoinAfterUp) {
            constexpr uint32_t columns = 2 * K / BN;
            return panel < (gridDim.x + columns - 1) / columns;
        }
        return true;
    }

    using ActivationEpilogue = cutlass::epilogue::collective::EpilogueSiluAndMulPostQuant<
        StrideCD, StrideCD,
        cutlass::epilogue::thread::LinearCombination<
            ElementD, 2, float, float, cutlass::epilogue::thread::ScaleType::Nothing,
            cutlass::FloatRoundStyle::round_to_nearest, float>,
        cutlass::gemm::EpilogueDefault, N % BN == 0, ApplyClamp, kEpilogue,
        GatedActivationOp<Activation, ApplyClamp, kHasLinearBeta, FastMath>, N, RegisterQuant>;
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
    static constexpr bool kEarlyRoute = !kIsLinear1 && !WarpPipeline && BM <= CUTE_STATIC_V(size(Mma{}));

    CUTLASS_DEVICE static layout::TokenSrcMetadata load_scatter_route(
            const layout::TokenSrcMetadata* src, int64_t offset, uint32_t block, uint32_t rows, int tid) {
        // Warp w scatters rows w, w + num_warps, ... . The final expert has no padding.
        constexpr int warps = CUTE_STATIC_V(size(Mma{})) / 32;
        const unsigned lane_row = tid / 32 + (tid % 32) * warps;
        const unsigned row = block * BM + lane_row;
        if (lane_row < BM && row < rows)
            return src[offset + row];
        return {};
    }

    using ScatterTile = Layout<Shape<Int<(BM / WM) * 16>, Int<BN>>, cute::Stride<Int<BN>, _1>>;
    // The 32-byte swizzle preserves each lane's contiguous eight BF16 elements.
    using ScatterLayout = std::conditional_t<(kPrefetchStages > 0) && BM == 256,
        decltype(composition(Swizzle<3, 4, 4>{}, ScatterTile{})), ScatterTile>;
    using ScatterEpilogue = epilogue::MegaMoEScatterEpilogue<
        StrideCD, StrideCD, ScatterLayout,
        Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, float>, float, ElementD,
        cutlass::epilogue::thread::LinearCombination<ElementD, 16, float, float>,
        Ranks, WideScatterOffset, WarpPipeline, 0, epilogue::kTokenPanelMask<N>,
        kPrefetchStages ? kSlabB - kSlabA : 0, kEarlyRoute, TopK, kDeferScatterStores>;
    using Epilogue = std::conditional_t<kIsLinear1, ActivationEpilogue, ScatterEpilogue>;
    using Scheduler = sched::PPU0015_MegaMoEScheduler<
        N, K, BM, BN, Groups, Stage,
        Ranks, CopyBlocks, KTilesPerFlag, TopK>;
    template <int Cols, int Rows = BM, int WarpRows = WM, int Depth = Stages, int WarpCols = Cols / 4>
    using Resized = MegaMoEMxfp4Kernel<N, K, Rows, Cols, BK, WarpRows, WarpCols, Groups, Depth, Ranks,
        Stage, RegisterQuant, CopyBlocks, KTilesPerFlag, TopK, ApplyClamp, WideScatterOffset,
        WarpPipeline, Activation, kHasLinearBeta, FastMath, HasReplicas, Routes, CopyWorkers, 1, false, AdaptiveRows>;

    template <int Cols>
    using Short = Resized<Cols, 64, 32, 4>;

#if defined(DG_MEGAMOE_DECODE_PAIR)
    // Keep BM for dispatch. MainloopFor<2 * BM> spans both ready-flag sets.
    template <int Rows>
    using DecodeTile = std::conditional_t<(Rows > BM), Resized<BN / 2, BM, WM / 2, Stages, WN>,
                                          MegaMoEMxfp4Kernel>;

    template <class Run>
    CUTLASS_DEVICE static void decode_up_panel(uint32_t block, uint32_t rows, const Run& run) {
        if (pair_up(block, rows)) return run(Int<2 * BM>{});
        decode_panel(rows - block * BM, run);
    }
    template <int Rows, class Params>
    CUTLASS_DEVICE static auto decode_coord(Params& tile, uint32_t m, uint32_t n) {
        if constexpr (Rows > BM) {
            tile.copy_ready_flags -= (m & 1u) * CopyWorkers;
            return make_coord(m / 2, 2 * n + (m & 1u), _, 0);
        } else {
            return make_coord(m * (BM / Rows), n, _, 0);
        }
    }
#endif

    struct Kernel {
        static constexpr bool kWaitByRank = Ranks <= 32 && !HasReplicas;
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

        // Visit all M blocks sharing the same weight panel before advancing N.
        CUTLASS_DEVICE static void group_tiles(Scheduler& scheduler, uint32_t& m_block, uint32_t& n_block,
                                                uint32_t first, uint32_t width) {
            const uint32_t local = (m_block - first) * Scheduler::kNumNBlocks + n_block;
            m_block = first + local % width;
            n_block = local / width;
            scheduler.curr_global_block_m_idx = scheduler.curr_cumsum + m_block;
        }

        // Both halves must fit in the last wave. A shorter tile preserves the row
        // origin only for experts that fit in one M block.
        CUTLASS_DEVICE static uint32_t split_wave_begin(const Scheduler& scheduler) {
            const uint32_t tail = scheduler.num_blocks % gridDim.x;
            if (scheduler.num_blocks <= gridDim.x || !tail || 2 * tail > gridDim.x)
                return UINT32_MAX;
            constexpr uint32_t cols = Scheduler::kNumNBlocks;
            const uint32_t end = scheduler.num_aligned_m_blocks;
            const auto* entries = reinterpret_cast<const int4*>(scheduler.params.copy_grouped_layout + MegaMoEBlockTable::kHeaderWords);
            if constexpr (kSplitLast) {
                if (tail > cols) return UINT32_MAX;
                const uint32_t rows = entries[end - 1].y;
                if (rows <= kTailRows || rows > kSplitRows) return UINT32_MAX;
            } else {
                const uint32_t blocks = math::ceil_div(tail, cols);
                if (end <= Groups || tail <= cols || blocks > 32) return UINT32_MAX;
                const uint32_t lane = threadIdx.x % 32;
                const bool tall = lane < blocks && __ldbl(entries + end - 1 - lane).y > kTailRows;
                if (__ballot_sync(0xffffffffu, tall)) return UINT32_MAX;
            }
            return scheduler.num_blocks - tail;
        }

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
                    kFillTwoWaves ? 64 : 0, kMergeSuffix ? 192 : 0>(
                    scheduler_params, signals, smem_buf, generation, capacity);

                // Keep the SFA assignments. Only solo producers can borrow individual
                // compute CTAs after SFA. Cooperative copies need complete teams.
                if (blockIdx.x < CopyBlocks + (CopyWorkers == 1 ? 2 : 0)) {
                    const uint32_t blocks = scheduler_params.copy_grouped_layout[MegaMoEBlockTable::kBlockCount];
                    uint32_t active = scheduler_params.num_copy_blocks;
                    if constexpr (CopyWorkers == 1) {
                        if (blocks > CopyBlocks &&
                            uint64_t((blocks - 1) / CopyBlocks) * gridDim.x >= uint64_t(blocks) * Scheduler::kNumNBlocks) {
                            // The second helper must remove another pass.
                            active += 1 + (gridDim.x > CopyBlocks + 1 &&
                                (blocks - 1) / (CopyBlocks + 2) < (blocks - 1) / (CopyBlocks + 1));
                        }
                    } else if constexpr (BN < 2 * BM && CopyWorkers == 4 && kCopyTeams >= Groups) {
                        // If the last wave needs returning producers, keep just enough
                        // teams to feed the first wave while those teams are copying.
                        constexpr uint32_t columns = Scheduler::kNumNBlocks;
                        const uint32_t tasks = blocks * columns;
                        if (scheduler_params.num_source_tokens * TopK > Groups * BM &&
                            tasks > gridDim.x && tasks % gridDim.x > gridDim.x - CopyBlocks)
                            active = min(active, math::ceil_div(gridDim.x, columns + CopyWorkers) * CopyWorkers);
                    }
                    if (blockIdx.x < active) {
                        mega_moe_common::run_copy_block<BM, Ranks, BK, KTilesPerFlag, K,
                                                        MaxThreadsPerBlock, TopK, CopyWorkers, CopyLoadBudget>(
                            scheduler_params, blocks, smem_buf, generation, capacity,
                            [](uint32_t, bool) {}, active);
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
            // A pipelined scatter has separate storage for both operand and output tiles.
            constexpr int lookahead = WarpPipeline && !HasReplicas && Ranks == 32 && N % 512 == 0 &&
                BK == 128 && Stages == 3 && K >= Stages * BK && K % BK == 0 ? Stages - 1 : 0;
            bool more = true;
            // Both tickets must survive the next prologue, outside operand storage.
            __shared__ uint32_t tickets[2];
            uint32_t turn = 0;
            auto next_l1 = [&]() __attribute__((always_inline)) {
                if constexpr (kPrefetchL1) {
                    const uint32_t work = __ppu_read_firstlane(tickets[turn]);
                    sched::IndexedMegaMoEBlocks blocks{scheduler_params.copy_grouped_layout,
                                                       scheduler.num_aligned_m_blocks};
                    if (!scheduler.template select_work<BM, Scheduler::kNumNBlocks, kDecodeGroupM>(work, m_block, n_block, blocks))
                        return false;
                    // All warps decode the same tile. Keep the AIU descriptors scalar.
                    scheduler.curr_group_idx = __ppu_read_firstlane(scheduler.curr_group_idx);
                    scheduler.curr_group_m = __ppu_read_firstlane(scheduler.curr_group_m);
                    scheduler.curr_cumsum_m = __ppu_read_firstlane(scheduler.curr_cumsum_m);
                    m_block = __ppu_read_firstlane(m_block);
                    n_block = __ppu_read_firstlane(n_block);
                    // GEMM1 barriers publish the next ticket before it is consumed.
                    turn ^= 1;
                    auto* counter = reinterpret_cast<uint32_t*>(scheduler_params.copy_grouped_layout + MegaMoEBlockTable::kUpQueue);
                    // Let the last non-producer warp claim while warp 0 waits for A.
                    constexpr int claimant = kPrefetchUpStages > 1 && MaxThreadsPerBlock > 4 * 32
                        ? MaxThreadsPerBlock - 32 : 0;
                    if (tid == claimant) {
                        sched::MegaMoEWorkQueue{counter, tickets + turn}.claim(0);
                        if constexpr (kPrefetchUpStages > 1 || kJoinAfterUp) {
                            const uint32_t panel = __ppu_read_firstlane(tickets[turn]) / Scheduler::kNumNBlocks;
                            if (panel < scheduler.num_aligned_m_blocks)
                                __ppu_prefetch_KSD(scheduler_params.copy_grouped_layout +
                                    MegaMoEBlockTable::kHeaderWords + panel * MegaMoEBlockTable::kEntryWords);
                        }
                    }
                    return true;
                }
                return false;
            };
            if constexpr (kPrefetchL1) {
                auto* counter = reinterpret_cast<uint32_t*>(scheduler_params.copy_grouped_layout + MegaMoEBlockTable::kUpQueue);
#if defined(DG_MEGAMOE_FP4_DECODE)
                // Compute CTAs own their first ticket. Returning copy CTAs join the queue.
                if (blockIdx.x >= CopyBlocks) {
                    if (tid == 0) tickets[0] = blockIdx.x - CopyBlocks;
                } else {
                    sched::MegaMoEWorkQueue{counter, tickets}.claim(tid);
                }
                __syncthreads();
#else
                sched::MegaMoEWorkQueue{counter, tickets}.prime(tid);
#endif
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
                // Scatter warps fetch their first tile in the consumer loop above.
                if constexpr (lookahead > 0)
                    more = scheduler.fetch_next_work(m_block, n_block);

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
                auto prefetch_l1 = [&](int previous_expert) {
                    if constexpr (kPrefetchL1) {
                        const uint32_t rows = scheduler.curr_problem_m();
#if defined(DG_MEGAMOE_FP4_DECODE)
#if defined(DG_MEGAMOE_DECODE_PAIR)
                        decode_up_panel(m_block, rows, [&](auto height) {
                            constexpr int h = decltype(height)::value;
                            using Tile = DecodeTile<h>;
                            using Ahead = typename Tile::template MainloopFor<h>;
                            typename Ahead::Params data{};
                            init_tile(data, rows);
                            const auto coord = decode_coord<h>(data, m_block, n_block);
#else
                        decode_panel(rows - m_block * BM, [&](auto height) {
                            constexpr int h = decltype(height)::value;
                            using Ahead = MainloopFor<h>;
                            typename Ahead::Params data{};
                            init_tile(data, rows);
#endif
                            if (tid / 32 == 0) {
                                if (tid % 32 < (h > BM ? 2 : 1) * CopyWorkers)
                                    comm::wait_copy_stripe(data.copy_ready_flags + tid % 32, generation, 1);
                                __syncwarp();
                            }
                            if (scheduler.problem_index() != previous_expert)
                                Ahead::wait_sfa(data, tid / 32, tid % 32);
#if defined(DG_MEGAMOE_DECODE_PAIR)
                            auto unused = partition_fragment_C(typename Tile::Mma{}, take<0,2>(typename Ahead::TileShape{}));
                            Ahead::template compute_tile<kPrefetchUpStages>(data, ProblemShape{rows, n, k, 1},
                                coord, unused, tid, smem_buf);
#else
                            auto unused = partition_fragment_C(Mma{}, take<0,2>(typename Ahead::TileShape{}));
                            Ahead::template compute_tile<kPrefetchUpStages>(data, ProblemShape{rows, n, k, 1},
                                make_coord(m_block * (BM / h), n_block, _, 0), unused, tid, smem_buf);
#endif
                        });
#else
                        typename Mainloop::Params ahead{};
                        init_tile(ahead, rows);
                        // The same expert keeps its SFA for this generation. A is per M block.
                        if (tid / 32 == 0)
                            comm::wait_copy_stripe(ahead.copy_ready_flags, generation, 1);
                        if (scheduler.problem_index() != previous_expert)
                            Mainloop::wait_sfa(ahead, tid / 32, tid % 32);
                        Tensor unused = partition_fragment_C(Mma{}, take<0,2>(TileShape{}));
                        Mainloop::template compute_tile<1>(ahead, ProblemShape{rows, n, k, 1},
                            make_coord(m_block, n_block, _, 0), unused, tid, smem_buf);
#endif
                    }
                };
                if constexpr (kPrefetchL1) {
                    if (more) prefetch_l1(-1);
                    pipeline.preloaded_stages = kPrefetchUpStages;
                }
                auto compute = [&](auto height, auto width) {
                    const uint32_t m = scheduler.curr_problem_m();
                    constexpr int rows = decltype(height)::value;
                    constexpr int cols = decltype(width)::value;
#if defined(DG_MEGAMOE_DECODE_PAIR)
                    using Tile = DecodeTile<rows>;
                    static_assert(std::is_same_v<typename Tile::Epilogue, Epilogue>);
#else
                    using Tile = std::conditional_t<kFillTwoWaves && rows == 64, Short<cols>,
                                 std::conditional_t<cols == BN, MegaMoEMxfp4Kernel, Resized<cols>>>;
                    if constexpr (cols != BN) {
                        static_assert(std::is_same_v<typename Tile::Mma, Mma>);
                        static_assert(ActivationEpilogue::get_shared_storage_size(rows, cols) <= SharedStorageSize);
                    }
#endif
                    using Loop = typename Tile::template MainloopFor<rows>;
                    const auto shape = ProblemShape{m, n, k, 1};
                    using ComputeShape = typename Loop::TileShape;
                    static_assert(size<1>(ComputeShape{}) == cols);
                    static_assert(sizeof(typename Loop::SharedStorage) <= SharedStorageSize);
#if defined(DG_MEGAMOE_DECODE_PAIR)
                    typename Loop::Params tile{};
                    init_tile(tile, m);
                    static_assert(Loop::kMmaWarps * 32 == MaxThreadsPerBlock);
                    const auto coord = decode_coord<rows>(tile, m_block, n_block);
#else
                    const auto coord = make_coord(m_block * (BM / rows), n_block, _, 0);
                    typename Loop::Params tile{};
                    init_tile(tile, m);
#endif
                    layout::TokenSrcMetadata route{};
                    if constexpr (kEarlyRoute)
                        route = load_scatter_route(epilogue_params.src_info, scheduler.curr_offset_m(), m_block, m, tid);
                    typename Tile::Mma tiled_mma;
                    Tensor accum = partition_fragment_C(tiled_mma, take<0,2>(ComputeShape{}));
                    constexpr bool whole_row = kDecodeGroupM > 1 && KTilesPerFlag * BK >= K;
                    constexpr int stripe = kPrefetchL1 && (CopyWorkers == 1 || whole_row) ? KTilesPerFlag : 0;
                    auto residue = Loop::template compute_tile<0, stripe>(
                        tile, shape, coord, accum, tid, smem_buf, typename Loop::PipelineState{pipeline.preloaded_stages});
                    auto output = epilogue_params;
#if defined(DG_MEGAMOE_FP4_DECODE)
                    // The next ticket can advance the scheduler before this panel is published.
                    const auto completed_panel = scheduler.curr_global_block_m_idx;
#endif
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
#if defined(DG_MEGAMOE_FP4_DECODE)
                        if (publish_panel(completed_panel)) {
                            __syncthreads();
                            if (tid == 0) {
                                auto* done = scheduler_params.decode_completion(completed_panel);
                                tix::atomic_add_rel(done, 1);
                            }
                        }
#endif
                    } else if constexpr (WarpPipeline) {
                        const auto current = m_block;
                        if constexpr (lookahead > 0) {
                            more = scheduler.fetch_next_work(m_block, n_block);
                            if (more) {
                                const uint32_t next_m = scheduler.curr_problem_m();
                                init_tile(tile, next_m);
                                Loop::template compute_tile<lookahead>(tile, ProblemShape{next_m, n, k, 1},
                                    make_coord(m_block, n_block, _, 0), accum, tid, smem_buf);
                                pipeline.preloaded_stages = lookahead;
                            }
                        }
                        epilogue.produce(ComputeShape{}, current, accum, tiled_mma, tid, epilogue_smem, m, sequence);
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
                        epilogue(shape, TileShape{}, coord, accum, tiled_mma, residue, tid, epilogue_smem,
                            expert, offset, *scatter_buffer, route);
                    }
                };

                constexpr uint32_t n_tiles = Scheduler::kNumNBlocks;
                constexpr uint32_t n_tiles_192 = N / 192;
                // Fill the second wave by splitting a prefix of short experts into narrower jobs.
                // The first CTAs finish copying or reshaping scales before they can start GEMM.
                if constexpr (kFillTwoWaves) {
                    constexpr uint32_t extra = n_tiles_192 - n_tiles;
                    if (scheduler.num_blocks <= 2 * gridDim.x) {
                        bool fits;
                        if constexpr (DG_MEGAMOE_SPLIT_SYNC) {
                            const uint32_t lane = threadIdx.x % 32;
                            const bool large = lane < Groups && __ldbl(scheduler_params.grouped_layout + lane) > 64;
                            fits = !__ballot_sync(0xffffffffu, large);
                        } else {
                            fits = scheduler_params.copy_grouped_layout[MegaMoEBlockTable::kTailPlan];
                        }
                        if (fits) {
                            // Keep all narrow jobs in the first wave without adding another wave.
                            const uint32_t slots = scheduler.num_blocks <= gridDim.x ? gridDim.x : 2 * gridDim.x;
                            const uint32_t split = min(min((slots - scheduler.num_blocks) / extra,
                                                           gridDim.x / n_tiles_192), scheduler.num_aligned_m_blocks);
                            const uint32_t prefix = split * n_tiles_192;
                            const uint32_t gap = split * extra;
                            for (uint32_t job = blockIdx.x; job < scheduler.num_blocks + gap; job += gridDim.x) {
                                if (job >= gridDim.x) __syncthreads();
                                if (job < prefix) {
                                    if (scheduler.template select_fused_work<n_tiles_192>(job, m_block, n_block))
                                        compute(Int<64>{}, Int<192>{});
                                } else if (scheduler.select_fused_work(job - gap, m_block, n_block)) {
                                    compute(Int<64>{}, Int<BN>{});
                                }
                            }
                            return;
                        }
                    }
                }

                // Merge a suffix of two-block experts only if sharing their weights saves a wave.
                constexpr uint32_t pair = 2 * n_tiles;
                // Direct assignment leaves each returning copy CTA at most one late job.
                const bool one_wave = kDeepTail && scheduler.num_blocks <= gridDim.x;
                const bool two_waves = kSplitLast && scheduler.num_blocks > gridDim.x + n_tiles &&
                                       scheduler.num_blocks + CopyBlocks <= 2 * gridDim.x;
                const bool direct = one_wave || two_waves;
                // Give returning copy CTAs the last tickets in the wave.
                uint32_t ticket = blockIdx.x + (blockIdx.x < CopyBlocks ? gridDim.x : 0) - CopyBlocks;
                uint32_t merge_begin = UINT32_MAX;
                if constexpr (kMergeSuffix)
                    merge_begin = scheduler_params.copy_grouped_layout[MegaMoEBlockTable::kTailPlan] * n_tiles;
                uint32_t split_begin = UINT32_MAX;
                if constexpr (kCanSplit)
                    split_begin = split_wave_begin(scheduler);

                #pragma clang loop licm(disable)
                while (true) {
                    if constexpr (kPrefetchL1 || kPrefetchStages > 0 || lookahead > 0) {
                        if (!more) break;
                    } else if constexpr (kIsLinear1) {
                        if (two_waves)
                            __syncthreads();
                        const uint32_t index = direct ? ticket :
                            scheduler.claim_work(reinterpret_cast<uint32_t*>(smem_buf));
                        if (direct)
                            ticket += gridDim.x;
                        const bool narrow = kCanSplit && index >= split_begin;
                        uint32_t work = index;
                        if (narrow) {
                            work = split_begin + (index - split_begin) / 2;
                        } else if (two_waves) {
                            // Rotate the half-grid before the last M block so both final blocks
                            // use matching N columns on CTAs half a grid apart.
                            const uint32_t half = gridDim.x / 2;
                            const uint32_t last = scheduler.num_blocks - n_tiles;
                            if (last >= gridDim.x + half && index >= last - half && index < last)
                                work = index < last - half + n_tiles ? index + half - n_tiles : index - n_tiles;
                        }
                        // Decode a merged job through its first physical block to preserve the row origin.
                        if constexpr (kMergeSuffix) {
                            if (index >= merge_begin)
                                work = merge_begin + (index - merge_begin) / n_tiles_192 * pair;
                        }
                        if (!scheduler.select_fused_work(work, m_block, n_block))
                            break;
                        if constexpr (kMergeSuffix) {
                            if (index >= merge_begin) {
                                n_block = (index - merge_begin) % n_tiles_192;
                                compute(Int<192>{}, Int<192>{});
                                continue;
                            }
                        }
                        if constexpr (kCanSplit) {
                            if (narrow) {
                                n_block = 2 * n_block + ((index - split_begin) & 1u);
                                compute(Int<kSplitRows>{}, Int<BN / 2>{});
                                continue;
                            }
                        }
                    } else if (!scheduler.fetch_next_work(m_block, n_block)) {
                        break;
                    }
                    const uint32_t m = scheduler.curr_problem_m();
                    // Reuse one weight panel across complete groups of M blocks.
                    // For larger A tiles, keep the first block in copy order and
                    // avoid mixing long and short tickets at the end of the queue.
                    if constexpr (kIsLinear1 && WeightGroupM > 1) {
                        constexpr uint32_t span = WeightGroupM;
                        if constexpr (BN < 2 * BM) {
                            const uint32_t last = m_block + ((m - 1) / BM - m_block) % span;
                            if (last >= span && scheduler.curr_cumsum + last + 1 < scheduler.num_aligned_m_blocks)
                                group_tiles(scheduler, m_block, n_block, last + 1 - span, span);
                        } else {
                            // Extend the first group only when two full groups share a pipeline depth.
                            constexpr bool expand = !kDeepTail && kCopyTeams >= 2 * span;
                            const uint32_t first = expand ? 0 : m_block / span * span;
                            const uint32_t last = first + span - 1;
                            if (last * BM < m && scheduler.curr_cumsum + last < kCopyTeams) {
                                const uint32_t width = expand
                                    ? min((m - 1) / BM + 1, kCopyTeams - scheduler.curr_cumsum) : span;
                                if (!expand || m_block < width)
                                    group_tiles(scheduler, m_block, n_block, first, width);
                            }
                        }
                    }
                    if constexpr (kSplitLast && kCopyTeams >= 2) {
                        // Interleave the first two full M blocks to reuse the same weights.
                        if (two_waves && scheduler.curr_global_block_m_idx < 2 &&
                            m >= 2 * BM && scheduler.curr_cumsum == 0) {
                            group_tiles(scheduler, m_block, n_block, 0, 2);
                        }
                    }
#if defined(DG_MEGAMOE_DECODE_PAIR)
                    decode_up_panel(m_block, m, [&](auto height) {
                        compute(height, Int<(decltype(height)::value > BM ? BN / 2 : BN)>{});
                    });
#elif defined(DG_MEGAMOE_FP4_DECODE)
                    decode_panel(m - m_block * BM, [&](auto height) { compute(height, Int<BN>{}); });
#else
                    // A short final block can keep every warp busy with a smaller A tile.
                    // Preserve the original block index for copy flags and the next ticket.
                    if constexpr ((kDeepTail || kFourStageTail) &&
                                  BM > kTailRows && kTailRows % (16 * WarpOnM::value) == 0) {
                        // On the three-stage path, deepen only when split experts add M blocks.
                        if (m - m_block * BM <= kTailRows && (!kDeepTail || scheduler.num_aligned_m_blocks > Groups)) {
                            compute(Int<kTailRows>{}, Int<BN>{});
                            continue;
                        }
                    }
                    compute(Int<BM>{}, Int<BN>{});
#endif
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
                  (kIsLinear1 && (BM == 96 || BM == 144) && WM == 48 &&
                   (BN == 128 || BN == 256 || (BM == 144 && BN == 192)) && WN == BN / 4 &&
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
          int kColumnSplits, int kReduceGroupThreads, bool kOutputAligned, bool kBatchReduce = false>
__device__ __forceinline__ void mega_moe_reduce(
        const layout::SymBuffer<Ranks>& scatter_buffer, uint32_t token_capacity,
        const MegaMoEReduceParams& reduce, uint64_t writer_mask) {
    moe_reduce_dispatch<kOutputAligned, TopK, Hidden, Ranks, Kernel::MaxThreadsPerBlock,
                        kColumnSplits, kReduceGroupThreads, epilogue::kTokenPanelMask<Hidden>, false, kBatchReduce>(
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
