#pragma once

// Include this first to select the Actlize epilogue parameter layout.
#include <accutlass.hpp>
#include <cstdint>
#include <hggc.h>
#include <hggc_bf16.h>
#include <hggc_runtime.h>

#include <deep_gemm/common/types.cuh>
#include <deep_gemm/layout/dispatch_layout.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/scheduler/sm89_mega_moe.cuh>

#include <cutlass/gemm/config/gemm_configs.hpp>
#include <cutlass/gemm/config/gemm_operands.hpp>
#include <deep_gemm/mma/fp4_mma.cuh>
#include <deep_gemm/epilogue/fp4_epilogue_silu_and_mul_post_quant.cuh>
#include <deep_gemm/epilogue/mega_moe_l2_epilogue.cuh>
#include <deep_gemm/impls/fp4_mega_moe_dispatch.cuh>
#include <deep_gemm/comm/barrier.cuh>

#if DG_MEGAMOE_HAS_SHARED
#include <deep_gemm/impls/mega_moe_shared_fp8.cuh>
#endif

namespace deep_gemm {
using namespace cute;

template <int N, int K, int BM, int BN, int BK, int WM, int WN,
          int Groups, int Stages, int Ranks, MegaMoEPhaseKind Stage,
          int CopyBlocks = 0, int KTilesPerFlag = 0,
          int SourceCapacity = 1, int TopK = 1,
          bool ApplyClamp = false, bool WideScatterOffset = false,
          bool WarpPipeline = false,
          GatedActivation Activation = GatedActivation::SwiGLU,
          bool kHasLinearBeta = true, bool FastMath = true, bool HasReplicas = false>
struct MegaMoEMxfp4Kernel {
    static_assert(Stage == MegaMoEPhaseKind::Linear1 || Stage == MegaMoEPhaseKind::Linear2,
                  "unsupported MegaMoE stage");
    static constexpr bool kIsLinear1 = Stage == MegaMoEPhaseKind::Linear1;
    static_assert(!WarpPipeline || (!kIsLinear1 && BM == 128 && BN == 256 &&
                  BK == 128 && WM == 64 && WN == 64 && Stages == 3 && N % BN == 0),
                  "unsupported scatter warp pipeline geometry");
    // Limit the extra ordinary-scatter specializations to the profiled EP8 Flash geometry.
    static constexpr bool kFlashPrefill = !kIsLinear1 && !WarpPipeline && !HasReplicas &&
        Ranks == 8 && Groups == 48 && N == 5120 && K == 1152 &&
        BN == 256 && WM == 64 && WN == 64;
    // Only retire whole 64-row MMA bands. Dispatch, stripe waits and scale
    // publication still cover the original tile, including partially valid bands.
#if DG_MEGAMOE_PREFILL_L1_TRIM_M
    static constexpr bool kTrimFlashTail = kFlashPrefill || kIsLinear1;
#else
    static constexpr bool kTrimFlashTail = kFlashPrefill;
#endif
    using WarpOnM = Int<BM / WM>;
    using WarpOnN = Int<BN / WN>;
    using Arch = cutlass::arch::PPU0015;
    using StrideCD = cutlass::detail::TagToStrideC_t<cutlass::layout::RowMajor>;
    using ElementD = std::conditional_t<kIsLinear1, uint8_t, cutlass::bfloat16_t>;
    static constexpr auto kGemmType = GemmType::MegaMoE;
    static constexpr auto kEpilogue = kIsLinear1 ? EpilogueType::SiluAndMulPostQuantFp4 : EpilogueType::Default;

    using OperandA = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, cutlass::float4_t, false, Int<BM>, Int<BK>, false>;
    using OperandB = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, cutlass::float4_t, false, Int<BN>, Int<BK>, true>;
    using OperandSFA = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, uint16_t, true, Int<(BM < 16 ? 16 : BM)>, Int<BK / 32>, true, 0, false>;
    using OperandSFB = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, uint16_t, true, Int<(BN < 16 ? 16 : BN)>, Int<BK / 32>, true, 0, false>;
    using Atom = MMA_Atom<PPU0015_16x16x64_F32F4F4F32_TN>;
    using WarpLayout = Layout<Shape<WarpOnM, WarpOnN, _1>>;
#if DG_MEGAMOE_PREFILL_L1_WARP_QUANT
    // Each warp owns 64 consecutive gate/up columns (32 activated values).
    // M stays interleaved so skipping inactive 64-row bands still works.
    using ContiguousN = Layout<Shape<_16, _4, _4>, Stride<_1, _64, _16>>;
    using Mma = TiledMMA<Atom, WarpLayout, Tile<_64, ContiguousN, _32>>;
#else
    using Mma = TiledMMA<Atom, WarpLayout>;
#endif
    using Mainloop = cutlass::gemm::collective::CollectiveMmaScaleFp4<
        cutlass::gemm::MainloopWithScalePPU0015Aiu<Stages>, Shape<Int<BM>, Int<BN>, Int<BK>>,
        cutlass::float4_t, cutlass::detail::TagToStrideA_t<cutlass::layout::RowMajor>,
        cutlass::float4_t, cutlass::detail::TagToStrideB_t<cutlass::layout::ColumnMajor>, Mma,
        typename OperandA::GmemTiledCopy, typename OperandA::SmemLayoutAtom,
        typename OperandA::SmemCopyAtom, identity,
        typename OperandB::GmemTiledCopy, typename OperandB::SmemLayoutAtom,
        typename OperandB::SmemCopyAtom, identity,
        uint16_t, cutlass::detail::TagToStrideA_t<cutlass::layout::ColumnMajor>,
        typename OperandSFA::GmemTiledCopy, typename OperandSFA::SmemLayoutAtom,
        uint16_t, cutlass::detail::TagToStrideB_t<cutlass::layout::RowMajor>,
        typename OperandSFB::GmemTiledCopy, typename OperandSFB::SmemLayoutAtom,
        FP4DynamicTileId::Disabled,
        kIsLinear1 ? math::ceil_div(K * 2, 64) : 0,
        WarpPipeline, !kIsLinear1 && !WarpPipeline && (BM == 256 || (BM == 128 && kFlashPrefill)) && BN == 256>;
    using ActivationEpilogue = cutlass::epilogue::collective::EpilogueSiluAndMulPostQuant<
        StrideCD, StrideCD,
        cutlass::epilogue::thread::LinearCombination<
            ElementD, 2, float, float, cutlass::epilogue::thread::ScaleType::Nothing,
            cutlass::FloatRoundStyle::round_to_nearest, float>,
        cutlass::gemm::EpilogueDefault, N % BN == 0, ApplyClamp, kEpilogue,
        GatedActivationOp<Activation, ApplyClamp, kHasLinearBeta, FastMath>>;
    using ScatterEpilogue = epilogue::MegaMoEScatterEpilogue<
        StrideCD, StrideCD, Layout<Shape<Int<(BM / WM) * 16>, Int<BN>>, cute::Stride<Int<BN>, _1>>,
        Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, float>, float, ElementD,
        cutlass::epilogue::thread::LinearCombination<ElementD, 16, float, float>,
        Ranks, WideScatterOffset, WarpPipeline, false, true, (!DG_MEGAMOE_SPLIT_SYNC && !kIsLinear1 && !WarpPipeline && !HasReplicas && Ranks==8 && Groups==14 && N==5120 && K==1152 && BM==256 && BN==256 && BK==128 && WM==64 && WN==64 && Stages==3), (kFlashPrefill && BM == 128)>;
    using Epilogue = std::conditional_t<kIsLinear1, ActivationEpilogue, ScatterEpilogue>;
    using Scheduler = sched::SM89MegaMoEScheduler<
        N, K, BM, BN, Groups, Stage,
        Ranks, CopyBlocks, KTilesPerFlag, SourceCapacity, TopK>;
    struct Kernel {
        static constexpr bool LocalBulkRows=(!DG_MEGAMOE_SPLIT_SYNC && !kIsLinear1 && !WarpPipeline && !HasReplicas && Ranks==8 && Groups==14 && N==5120 && K==1152 && BM==256 && BN==256 && BK==128 && WM==64 && WN==64 && Stages==3);
        using ProblemShape = Shape<int, int, int, int>;
        using TileShape = typename Mainloop::TileShape;
        using MainloopArguments = typename Mainloop::ArgumentsBase;
        using EpilogueParams = typename Epilogue::Params;
        using SchedulerParams = typename Scheduler::Params;
        static constexpr uint32_t MaxThreadsPerBlock =
            WarpPipeline ? scatter_pipeline::kCtaThreads : CUTE_STATIC_V(size(Mma{}));
        static constexpr uint32_t MinBlocksPerMultiprocessor = 1;

        union OverlaidStorage {
            typename Mainloop::SharedStorage mainloop;
            typename Epilogue::SharedStorage epilogue;
        };
        struct PipelineStorage {
            typename Mainloop::SharedStorage mainloop;
            typename Epilogue::SharedStorage epilogue;
        };
        using SharedStorage = std::conditional_t<WarpPipeline, PipelineStorage, OverlaidStorage>;
        static constexpr int SharedStorageSize = cute::max(static_cast<int>(sizeof(SharedStorage)),
            kIsLinear1 ? Groups * (Ranks + kExpertMetadataAuxFields) * static_cast<int>(sizeof(uint32_t)) : 0);

        template <class Dense = void, class DenseParams = decltype(nullptr)>
        CUTLASS_DEVICE void operator()(MainloopArguments mainloop, const EpilogueParams& epilogue_params,
                                      const SchedulerParams& scheduler_params, layout::MegaMoESignals* signals,
                                      char* smem_buf, const MegaMoEReplicaWeights& replicas, uint32_t generation,
                                      const layout::SymBuffer<Ranks>* scatter_buffer = nullptr, int route_slots=1,
                                      const DenseParams& dense = nullptr, uint32_t rows = 0) {
            if constexpr (kIsLinear1) {
                static_assert(Groups * (Ranks + kExpertMetadataAuxFields) * sizeof(uint32_t) <= SharedStorageSize,
                              "dispatch preprocess must fit the GEMM shared allocation");
                static_assert(sizeof(CopyRankMetadataShared<BM, Ranks>) <= SharedStorageSize,
                              "copy rank metadata must fit the GEMM shared allocation");
                prepare_expert_layout_and_reshape_sfa<Scheduler, BM, MaxThreadsPerBlock>(
                    scheduler_params, signals, smem_buf, generation);

                // Copy CTAs join the GEMM1 queue after finishing their own blocks.
                if (blockIdx.x < CopyBlocks) {
                    mega_moe_common::run_copy_block<BM, Ranks, BK, KTilesPerFlag, K, MaxThreadsPerBlock, SourceCapacity, TopK>(
                        scheduler_params, scheduler_params.copy_grouped_layout[0], smem_buf, generation,
                        [](uint32_t, bool) {});
                }
                __ppu_prefetch_KSD((void*)scheduler_params.copy_grouped_layout);
                if constexpr (!std::is_void_v<Dense>) {
                    if (blockIdx.x >= CopyBlocks)
                        Dense::template run<CopyBlocks>(dense, rows, smem_buf);
                }
            } else {
                int warp = cutlass::canonical_warp_idx_sync();
                if (warp < cute::ceil_div(Groups, 32))
                    __ppu_prefetch_KSD((void*)(scheduler_params.grouped_layout + (warp << 5)));
            }

            auto& shared = *reinterpret_cast<SharedStorage*>(smem_buf);
            auto* epilogue_smem = reinterpret_cast<char*>(&shared.epilogue);
            const int n = kIsLinear1 && std::is_void_v<Dense> ? get<1>(mainloop.problem_shape) : N;
            const int k = kIsLinear1 && std::is_void_v<Dense> ? get<2>(mainloop.problem_shape) : K;
            Scheduler scheduler{scheduler_params};
            const int tid = threadIdx.x;
            uint32_t sequence = 0, m_block, n_block;
            constexpr bool Handoff = !kIsLinear1 && !WarpPipeline && !HasReplicas && (BM==256 || (BM==128 && kFlashPrefill)) && BN==256 && WM==64 && WN==64 && ((BK==128 && Stages==3) || (BM==128 && BK==64 && Stages==4 && Groups==48)) && K >= 2*BK;
            using MS=typename Mainloop::SharedStorage;
            if constexpr (Handoff) {
                static_assert(offsetof(MS,smem_b)==BM*BK*Stages && offsetof(MS,smem_sfa)>=(BM+BN)*BK*Stages);
                static_assert(cute::cosize_v<typename Mainloop::SmemLayoutA> == BM*BK*Stages && cute::cosize_v<typename Mainloop::SmemLayoutB> == BN*BK*Stages);
                static_assert(sizeof(typename Epilogue::SharedStorage)/2 <= (Stages-2)*BM*BK && sizeof(typename Epilogue::SharedStorage)/2 <= (Stages-2)*BN*BK);
#if defined(DG_MEGAMOE_PREFILL_L2_MERGE_TAIL16)
                static_assert(kFlashPrefill && Handoff && BM == 256 && BK == 128 && Stages == 3);
                static_assert(DG_MEGAMOE_PREFILL_L2_PACK_COLUMNS == 2 && MaxThreadsPerBlock == 512);
                static_assert(offsetof(MS, tail_a) >= (BM + BN) * BK * Stages);
                static_assert(offsetof(MS, tail_pairs) % 16 == 0 && sizeof(MS) + 8 <= 256 * 1024);
#endif
                epilogue_smem=smem_buf+2*BM*BK;
            }
            bool more=false; int warmed=0;
#if DG_MEGAMOE_PREFILL_L1_LOOKAHEAD
            // The dense FP8 tile has retired. Keep both queue tickets outside
            // the routed MMA slots so an early producer never clobbers a reader.
            static_assert(DG_MEGAMOE_PREFILL_L1_WARP_QUANT && kIsLinear1 && N % BN == 0);
            static_assert(sizeof(MS) + 2 * sizeof(uint32_t) <= Dense::SharedStorageSize);
            auto* tickets = reinterpret_cast<uint32_t*>(smem_buf + sizeof(MS));
            auto* counter = reinterpret_cast<uint32_t*>(scheduler_params.copy_grouped_layout + 1);
#if defined(DG_MEGAMOE_PREFILL_L1_COMPACT_QUEUE)
            // The workspace reserves one uint4 per BM16 block per expert.
            // Both BM256 tables fit even if a token routed all slots to one expert.
            constexpr uint64_t owner_rows = uint64_t(Ranks) * SourceCapacity;
            static_assert(2 * ((owner_rows * TopK + BM - 1) / BM) <= (owner_rows + 15) / 16);
            static_assert(Groups == 48 && !sched::IndexedMegaMoEBlocks::kCacheLastExpert);
            sched::IndexedMegaMoEBlocks blocks{
                scheduler_params.copy_grouped_layout + 4 * scheduler.num_aligned_m_blocks,
                static_cast<uint32_t>(scheduler_params.copy_grouped_layout[3])};
#else
            sched::IndexedMegaMoEBlocks blocks{scheduler_params.copy_grouped_layout, scheduler.num_aligned_m_blocks};
#endif
            uint32_t turn = 0;
            __syncthreads();
            sched::MegaMoEWorkQueue{counter, tickets}.prime(tid);
            auto next_l1 = [&]() {
#if defined(DG_MEGAMOE_PREFILL_L1_MERGE_TAIL16)
                static_assert(kIsLinear1 && kTrimFlashTail && !HasReplicas && K == 2560 &&
                              Mainloop::SfaScaleBlocks == 80 && DG_MEGAMOE_PREFILL_L1_LOOKAHEAD == 3);
                static_assert(BM == 256 && BN == 256 && BK == 128 && WM == 64 && WN == 64 && Stages == 3);
#endif
#if defined(DG_MEGAMOE_PREFILL_L1_MERGE_TAIL16) && !defined(DG_MEGAMOE_PREFILL_L1_COMPACT_QUEUE)
                // Dispatch keeps the original copy blocks. Skip a compute ticket
                // only when the preceding full tiles can cover its entire tail.
                while (true) {
                    const auto work = reinterpret_cast<volatile uint32_t*>(tickets)[turn];
                    if (!scheduler.template select_work<BM, N / BN>(work, m_block, n_block, blocks))
                        return false;
                    const unsigned capacity = Mainloop::split_tail && m_block > 1 ? 32u : 16u;
                    if (!m_block || scheduler.curr_problem_m() - m_block * BM > capacity)
                        break;
                    turn ^= 1;
                    // Skipping a ticket also skips compute_tile's CTA barrier.
                    sched::MegaMoEWorkQueue{counter, tickets + turn}.prime(tid);
                }
#else
                const uint32_t work = reinterpret_cast<volatile uint32_t*>(tickets)[turn];
                if (!scheduler.template select_work<BM, N / BN>(work, m_block, n_block, blocks))
                    return false;
#if defined(DG_MEGAMOE_PREFILL_L1_COMPACT_QUEUE)
                // select_work decoded local M/N using the compact prefix. Both
                // copy-ready waits still address the original physical table.
                const uint32_t prior = scheduler.curr_group_idx >> 8;
                scheduler.curr_group_idx &= 0xffu;
                scheduler.curr_global_block_m_idx += prior;
                scheduler.curr_cumsum += prior;
#endif
#endif
                // compute_tile joins the entire CTA before anyone consumes
                // this ticket. Only the first one needs an explicit barrier.
                turn ^= 1;
                sched::MegaMoEWorkQueue{counter, tickets + turn}.claim(tid);
                return true;
            };
#if DG_MEGAMOE_PREFILL_L1_LOOKAHEAD >= 2
            static_assert(DG_MEGAMOE_PREFILL_L1_LOOKAHEAD != 3 || KTilesPerFlag == Mainloop::SfaTotalKTiles);
            more = next_l1();
#endif
#endif
            unsigned row_count=0, prefix_rows=0, prefix_blocks=0, count_blocks=0;
            if constexpr(Handoff && Groups<=32){
                unsigned lane=tid%32;row_count=lane<Groups?__ldg(scheduler_params.grouped_layout+lane):0;
                prefix_rows=row_count;prefix_blocks=count_blocks=math::ceil_div(row_count,uint32_t(BM));
                #pragma unroll
                for(int j=1;j<32;j*=2){auto r=__shfl_up_sync(0xffffffffu,prefix_rows,j);auto k=__shfl_up_sync(0xffffffffu,prefix_blocks,j);if(lane>=j){prefix_rows+=r;prefix_blocks+=k;}}
            }
            uint32_t i_ticket=0, first_ticket=0;
            auto next_l2=[&](){
                if constexpr(Handoff && N==5120 && K==1152 && Ranks==8 && Groups==14){
                    constexpr int W=6, B=1;
                    uint32_t seq=i_ticket++, id=seq*gridDim.x+blockIdx.x;
                    if(seq>=W){
                        uint32_t part=(seq-W)%B;
                        if(part==0){
                            __shared__ uint32_t claim;
                            if(tid==0)claim=atomicAdd(&signals->l2_ticket,uint32_t(B));
                            __ppu_barrier_sync_nocnt(0,1);
                            first_ticket=*reinterpret_cast<volatile uint32_t*>(&claim);
                        }
                        id=W*gridDim.x+first_ticket+part;
                    }
                    constexpr unsigned cols=N/BN;unsigned global=id/cols;
                    unsigned valid=__ballot_sync(0xffffffffu,(tid%32)<Groups && global<prefix_blocks);
                    if(!valid)return false;
                    unsigned expert=__ffs(valid)-1, blocks=__shfl_sync(0xffffffffu,count_blocks,expert);
                    unsigned first=__shfl_sync(0xffffffffu,prefix_blocks-count_blocks,expert);
                    scheduler.curr_group_idx=expert;scheduler.curr_group_m=__shfl_sync(0xffffffffu,row_count,expert);
                    scheduler.curr_cumsum_m=__shfl_sync(0xffffffffu,prefix_rows-row_count,expert);
                    if(blocks==1){m_block=0;n_block=id%cols;}
                    else sched::MegaMoETileOrder<cols,Ranks,2>::get_block_idx(blocks,id-first*cols,m_block,n_block);
                    return true;
#if defined(DG_MEGAMOE_PREFILL_L2_DYNAMIC_TAIL)
                } else if constexpr (Handoff && Groups == 48 && Ranks == 8 && N == 5120 && K == 1152) {
                    // These Flash shapes usually take about 36 or 61 waves.
                    // Keep the static prefix for W2 locality and balance the
                    // last few waves across CTAs with different short tails.
                    static_assert(DG_MEGAMOE_PREFILL_L2_PACK_COLUMNS == 2 && sizeof(MS) + 8 <= 256 * 1024);
#if defined(DG_MEGAMOE_PREFILL_L2_MERGE_TAIL16)
                    // Merging takes Flash down to about 28 or 51 waves.
                    // Advance the handoff so the last waves still share tickets.
                    constexpr bool merge_short_rows = true;
#else
                    constexpr bool merge_short_rows = false;
#endif
#if defined(DG_MEGAMOE_PREFILL_L2_GROUP_THREE)
                    constexpr uint32_t fixed_waves = merge_short_rows ? 42 : 55;
#else
                    constexpr uint32_t fixed_waves = merge_short_rows ? 21 : 29;
#endif
                    auto* slots = reinterpret_cast<uint32_t*>(smem_buf + sizeof(MS));
                    const uint32_t wave = i_ticket++;
                    uint32_t id = wave * gridDim.x + blockIdx.x;
                    if (wave >= fixed_waves)
                        id = fixed_waves * gridDim.x + reinterpret_cast<volatile uint32_t*>(slots)[wave & 1];
                    if (!sched::fetch_scatter_work<2>(scheduler, id, m_block, n_block))
                        return false;

                    // Dense FP8 has retired. Alternate two tickets past the MMA
                    // slots so a fast warp cannot overwrite the current ticket.
                    // The mainloop barrier publishes the next one before use.
                    if (wave + 1 >= fixed_waves)
                        sched::MegaMoEWorkQueue{&signals->l2_ticket, slots + ((wave + 1) & 1)}.claim(tid);
                    return true;
#endif
                } else return scheduler.fetch_next_work(m_block,n_block);
            };
            constexpr bool preload_routes=Handoff && Groups==48 && Ranks==8 && K==1152 && N==5120;
            constexpr bool absolute=preload_routes && BM==128 && BN==256 && BK==64 && Stages==4;
#if DG_MEGAMOE_PREFILL_L2_PACK_COLUMNS
            static_assert(preload_routes && !absolute && BM == 256 && BK == 128 && Stages == 3);
#endif
            uint64_t future_route=0;
            auto stage_route=[&](){
                if constexpr(preload_routes){
                    constexpr int warps=MaxThreadsPerBlock/32;
                    uint32_t row=tid/32+(tid%32)*warps;
#if defined(DG_MEGAMOE_PREFILL_L2_MERGE_TAIL16)
                    // Lanes 0..15 carry the regular 256 rows. Lane 16 holds
                    // this warp's extra row, possibly two M blocks ahead.
                    const unsigned rows = scheduler.curr_problem_m();
                    const unsigned tail = Mainloop::tail_offset(rows, rows - m_block * BM);
                    if (tid % 32 == 16) row = tail + tid / 32;
                    const bool needed = tid % 32 < BM / warps || (tid % 32 == 16 && tail);
                    if (needed && m_block * BM + row < rows) {
#else
                    if (tid % 32 < BM / warps && m_block * BM + row < scheduler.curr_problem_m()) {
#endif
                        future_route=__ldg(reinterpret_cast<const uint64_t*>(epilogue_params.src_info)+scheduler.curr_offset_m()+m_block*BM+row);
                        if constexpr(absolute){
                            const auto* base=scatter_buffer->template get_base_ptr<__ppu_bfloat16*>();
                            future_route+=reinterpret_cast<uint64_t>(base+uint64_t(n_block)*BN*route_slots);
                        }
                    }
                }
            };
            if constexpr(Handoff)more=next_l2();
            if(more)stage_route();

            // Hoist L1 staging pointers out of the LICM-disabled tile loop.
            const uint8_t* fp4 = nullptr;
            const uint16_t* sfa = nullptr;
            volatile uint32_t* ready = nullptr;
            if constexpr (kIsLinear1) {
                fp4 = scheduler_params.local_data_buf;
                sfa = scheduler_params.local_sfa_buf;
                ready = scheduler_params.copy_ready_flags;
            }
            if constexpr (!kIsLinear1 || !std::is_void_v<Dense>) {
                get<0>(mainloop.dA) = K;
                get<0>(mainloop.dB) = K;
                get<1>(mainloop.dSFB) = N;
            }

            auto set_l1_inputs = [&](typename Mainloop::Params& tile, uint32_t m) {
                if constexpr (kIsLinear1) {
                    const uint64_t base_m = scheduler.curr_cumsum_m;
                    tile.ptr_A = reinterpret_cast<const typename Mainloop::ElementA*>(fp4 + base_m * K);
                    const auto sfa_base_m = FusedSfaPartitionLayout::row_offset(base_m, scheduler.problem_index());
                    tile.ptr_scale_A = sfa + sfa_base_m * ((K + 31u) / 32u);
                    get<1>(tile.dSFA) = FusedSfaPartitionLayout::align_rows(m);
                    tile.copy_ready_flags = ready + scheduler.curr_global_block_m_idx;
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

                    Epilogue consumer{epilogue_params, shared.epilogue};consumer.route_slots=route_slots;
                    while (scheduler.fetch_next_work(m_block, n_block)) {
                        auto shape = ProblemShape{scheduler.curr_problem_m(), n, k, 1};
                        consumer.consume(shape, TileShape{}, make_coord(m_block, n_block, _, 0),
                            tid - scatter_pipeline::kComputeThreads, epilogue_smem,
                            static_cast<uint32_t>(scheduler.curr_offset_m()), *scatter_buffer, sequence);
                    }
                }
            } else {
                #pragma clang loop licm(disable)
                while (true) {
                    if constexpr (kIsLinear1) {
#if DG_MEGAMOE_PREFILL_L1_LOOKAHEAD >= 2
                        if (!more) break;
#elif DG_MEGAMOE_PREFILL_L1_LOOKAHEAD == 1
                        if (!next_l1()) break;
#else
                        if (!scheduler.fetch_next_work(m_block, n_block, reinterpret_cast<uint32_t*>(smem_buf)))
                            break;
#endif
                    } else if constexpr (Handoff) { if (!more) break; } else if (!scheduler.fetch_next_work(m_block, n_block)) {
                        break;
                    }
                    const uint32_t m = scheduler.curr_problem_m();
                    const auto shape = ProblemShape{m, n, k, 1};
                    const auto coord = make_coord(m_block, n_block, _, 0);
                    typename Mainloop::Params tile{};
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

                    uint64_t warp_routes=future_route;
                    Mma tiled_mma;
                    Tensor accum = partition_fragment_C(tiled_mma, take<0,2>(TileShape{}));
                    auto residue = Mainloop::template compute_tile<kTrimFlashTail>(tile, shape, coord, accum, tid, smem_buf, warmed);
                    const uint32_t this_expert=scheduler.problem_index(), this_offset=scheduler.curr_offset_m();
                    if constexpr (Handoff) {
                        more=next_l2();
                        if(more) {
                            stage_route();
                            auto ahead=tile;
                            const uint32_t rows=scheduler.curr_problem_m();
                            auto problem=ProblemShape{rows,n,k,1}; ahead.problem_shape={rows,n,k};
                            ahead.ptr_A=mainloop.ptr_A+scheduler.curr_offset_a();
                            ahead.ptr_B=mainloop.ptr_B+scheduler.curr_offset_b(m_block);
                            ahead.ptr_scale_A=mainloop.ptr_scale_A+scheduler.curr_offset_mxfp4_scalea();
                            ahead.ptr_scale_B=mainloop.ptr_scale_B+scheduler.curr_offset_mxfp4_scaleb(m_block);
                            Mainloop::template prefetch_start<2>(ahead,problem,make_coord(m_block,n_block,_,0),tid,smem_buf);
                            warmed=2;
                        }
                    }
                    auto output = epilogue_params;
                    if constexpr (kIsLinear1) {
                        output.ptr_D += scheduler.curr_offset_c();
                        output.ptr_SFD += scheduler.curr_offset_c_scales();
#if DG_MEGAMOE_PREFILL_L1_LOOKAHEAD >= 2
                        // Save the current output offsets before advancing the scheduler.
                        // The register epilogue leaves all three MMA slots untouched.
                        static_assert(Stages == 3 && KTilesPerFlag >= Stages && Mainloop::SfaPartition1KTile >= Stages);
                        more = next_l1();
                        if (more) {
                            auto ahead = tile;
                            const uint32_t rows = scheduler.curr_problem_m();
                            ahead.problem_shape = {rows, n, k};
                            set_l1_inputs(ahead, rows);
                            ahead.ptr_B = mainloop.ptr_B + scheduler.curr_offset_b(m_block);
                            ahead.ptr_scale_B = mainloop.ptr_scale_B + scheduler.curr_offset_mxfp4_scaleb(m_block);
                            // Only the A and SFA producers depend on dispatch. The
                            // first stripe and first scale partition cover all slots.
                            if (tid / 32 == 0)
                                comm::wait_copy_stripe(ahead.copy_ready_flags, generation, 1u);
                            if (tid / 32 == Mainloop::AIU_SFA_WARP) {
                                if (tid % 32 == 0)
                                    while (tix::ld_ready_flag_uncached(ahead.sfa_ready_flags) != generation) {}
                                __syncwarp();
                            }
                            Mainloop::template prefetch_start<Stages>(ahead, ProblemShape{rows, n, k, 1},
                                make_coord(m_block, n_block, _, 0), tid, smem_buf);
                            warmed = Stages;
                        }
#endif
                    }
                    Epilogue epilogue{output, shared.epilogue}; if constexpr (!kIsLinear1) epilogue.route_slots=route_slots; if constexpr(preload_routes){epilogue.absolute_routes=absolute;epilogue.cached=true;epilogue.warp_routes=warp_routes;}
                    if constexpr (kIsLinear1) {
                        epilogue(shape, TileShape{}, coord, accum, tiled_mma, residue, tid, epilogue_smem);
#if defined(DG_MEGAMOE_PREFILL_L1_MERGE_TAIL16)
                        const unsigned left = get<0>(residue);
                        const auto tail = Mainloop::tail_offset(m, left);
                        const auto delta = Mainloop::split_tail ? tail : unsigned(BM);
                        if (tail && tid / 32 < left - delta) {
                            // All warps have published their 16x16 gate/up fragments.
                            // Each warp now owns one valid row of four scale groups.
                            using Act = GatedActivationOp<Activation, ApplyClamp, kHasLinearBeta, FastMath>;
                            const unsigned lane = tid % 32;
                            const unsigned row = get<0>(coord) * BM + delta + tid / 32;
                            const unsigned n_tile = get<1>(coord);
                            auto* dst = output.ptr_D + int64_t(row) * (N / 4) + n_tile * 64;
                            auto* scales = output.ptr_SFD + row + int64_t(n_tile) * 2 * output.shape_m;
                            #pragma unroll
                            for (int group = 0; group < 4; ++group) {
                                const auto pair = shared.mainloop.tail_pairs[(tid / 32) * 128 + group * 32 + lane];
                                const float v = Act::apply(pair.x, pair.y, output.activation);
                                const uint32_t peak = __reduce_max_sync(0xffffffffu, __float_as_uint(fabsf(v)));
                                const uint32_t bits = deep_gemm::epilogue::quant::mxfp4_scale_bits(peak);
                                const float q = v * deep_gemm::epilogue::quant::mxfp4_inverse(bits);
                                const float hi = __shfl_xor_sync(0xffffffffu, q, 1);
                                if (!(lane & 1))
                                    dst[group * 16 + lane / 2] = deep_gemm::epilogue::quant::fp4_pair(hi, q);
                                if (!lane)
                                    reinterpret_cast<uint8_t*>(scales + (group / 2) * output.shape_m)[group & 1] =
                                        static_cast<uint8_t>(bits >> 23);
                            }
                        }
#endif
                    } else if constexpr (WarpPipeline) {
                        epilogue.produce(TileShape{}, m_block, accum, tiled_mma, tid, epilogue_smem, m, sequence);
                    } else {
#if defined(DG_MEGAMOE_PREFILL_L2_MERGE_TAIL16)
                        const unsigned left = get<0>(residue);
                        const unsigned tail = Mainloop::tail_offset(m, left);
                        if (tail && tail + unsigned(tid / 32) < left) {
                            // The next tile's route may already be cached in future_route.
                            // Use this tile's saved offset, coordinates and packed output.
                            const uint4 data = reinterpret_cast<const uint4*>(shared.mainloop.tail_pairs)[tid];
                            auto* base = scatter_buffer->template get_base_ptr<__ppu_bfloat16*>() +
                                uint64_t(get<1>(coord)) * BN * route_slots;
                            const uint64_t peer = warp_routes + reinterpret_cast<uint64_t>(base);
                            const uint32_t lo = __shfl_sync(0xffffffffu, uint32_t(peer), 16);
                            const uint32_t hi = __shfl_sync(0xffffffffu, uint32_t(peer >> 32), 16);
                            const uint64_t address = (uint64_t(__ppu_read_firstlane(hi)) << 32) |
                                                     __ppu_read_firstlane(lo);
                            auto* dst = reinterpret_cast<__ppu_bfloat16*>(address & ~uint64_t(1));
                            if (address & 1u) __ppu_remote_store_bulk_ncp_b32x4(dst, data);
                            else __ppu_global_stbl_bulk_b32x4(dst, data);
                        }
#endif
                        epilogue(shape, TileShape{}, coord, accum, tiled_mma, residue, tid, epilogue_smem,
                            this_expert, this_offset, *scatter_buffer, Handoff ? int((Stages-2)*BM*BK+2*BN*BK-sizeof(typename ScatterEpilogue::SharedStorage)/2) : 0);
                    }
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
                comm::scatter_release<Ranks, !WarpPipeline && BN == 256 && (BM == 256 || (Ranks==8 && Groups==48 && N==5120 && K==1152 && BM==128 && BK==64 && WM==64 && WN==64 && Stages==4))>(*signals, *scatter_buffer,
                    // Publish the scratch layout expected by the reader.
                    gridDim.x, blockIdx.x, threadIdx.x, generation, BN == 256 && !DG_MEGAMOE_PREFILL_L2_PACK_COLUMNS);
            }
        }
    };

    static_assert(is_supported_megamoe_rank_count(Ranks), "unsupported MegaMoE rank count");
    static_assert(BM == 16 || BM == 32 || BM == 64 || BM == 128 || BM == 256,
                  "unsupported MegaMoE block M");
    static_assert(!kIsLinear1 ||
                  (K > 0 && N > 0 && Groups > 0 && N % 64 == 0 &&
                   Kernel::MaxThreadsPerBlock >= 64 &&
                   CopyBlocks > 0 && KTilesPerFlag > 0 && SourceCapacity > 0 && TopK > 0 &&
                   math::ceil_div(K / BK, KTilesPerFlag) <= 7 &&
                   ActivationEpilogue::get_shared_storage_size(BM, BN) <= Kernel::SharedStorageSize),
                  "invalid fused dispatch resources");
};

template <typename Kernel, typename Shared = void>
__global__ __launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor)
void sm89_fp4_fp4_mega_moe_l1(typename Kernel::MainloopArguments mainloop, typename Kernel::EpilogueParams epilogue,
                              typename Kernel::SchedulerParams scheduler, layout::MegaMoESignals* signals,
                              MegaMoEReplicaWeights replicas
#if DG_MEGAMOE_HAS_SHARED
    , const typename Shared::Params shared_params, const int32_t* shared_control
#endif
) {
    extern __shared__ char smem[];
    Kernel op;
    if(blockIdx.x==0 && threadIdx.x==0)signals->l2_ticket=0;
#if DG_MEGAMOE_HAS_SHARED
    const uint32_t rows = min(shared_params.rows, static_cast<uint32_t>(*shared_control));
    op.template operator()<Shared>(mainloop, epilogue, scheduler, signals, smem, replicas,
        resolve_fused_round_generation(*signals), nullptr, 1, shared_params, rows);
    Shared::finish_linear1(shared_params, rows, signals, smem);
#else
    op(mainloop, epilogue, scheduler, signals, smem, replicas, resolve_fused_round_generation(*signals));
#endif
}

template <typename Kernel, int Ranks, int TopK, int Hidden, int Groups,
          int kColumnSplits, int kReduceGroupThreads, bool kOutputAligned, typename Shared = void>
__device__ __forceinline__ void mega_moe_reduce(
        const layout::SymBuffer<Ranks>& scatter_buffer, uint32_t token_capacity,
        const MegaMoEReduceParams& reduce, uint64_t writer_mask,
        const __ppu_bfloat16* shared_output = nullptr, uint32_t shared_rows = 0) {
    moe_reduce_dispatch<kOutputAligned, TopK, Hidden, Kernel::MaxThreadsPerBlock,
                        kColumnSplits, kReduceGroupThreads, true, Kernel::LocalBulkRows, !std::is_void_v<Shared>>(
        scatter_buffer.template get_base_ptr<const __ppu_bfloat16*>(),
        reduce.ids, reduce.weights, static_cast<__ppu_bfloat16*>(reduce.output),
        static_cast<int>(token_capacity), Groups, scatter_buffer.rank_idx, reduce.tokens, writer_mask,
        shared_output, shared_rows);
}

template <typename Kernel, int Ranks, int TopK, int Hidden, int Groups,
          int kColumnSplits, int kReduceGroupThreads, bool kOutputAligned, typename Shared = void>
__global__ __launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor)
void sm89_fp4_fp4_mega_moe_l2(typename Kernel::MainloopArguments mainloop, typename Kernel::EpilogueParams epilogue,
                              typename Kernel::SchedulerParams scheduler, layout::MegaMoESignals* signals,
                              layout::SymBuffer<Ranks> scatter_buffer, MegaMoEReduceParams reduce,
                              MegaMoEReplicaWeights replicas
#if DG_MEGAMOE_HAS_SHARED
    , const typename Shared::Params shared_params, const int32_t* shared_control
#endif
) {
    extern __shared__ char smem[];
    const uint32_t generation = __ldbl(signals->preprocess_ready) & ~kPreprocessMetadataReadyBit;
    Kernel op;
#if DG_MEGAMOE_HAS_SHARED
    const uint32_t shared_m = min(shared_params.rows, static_cast<uint32_t>(*shared_control));
    Shared::run(shared_params, shared_m, smem);
    __syncthreads();
#endif
    op(mainloop, epilogue, scheduler, signals, smem, replicas, generation, &scatter_buffer, TopK);
    if constexpr (!DG_MEGAMOE_SPLIT_SYNC) {
        comm::rank_barrier<Ranks, true>(signals->scatter_arrivals, generation,
                                        reinterpret_cast<uint32_t*>(smem));
        mega_moe_reduce<Kernel, Ranks, TopK, Hidden, Groups, kColumnSplits, kReduceGroupThreads, kOutputAligned, Shared>(
            scatter_buffer, epilogue.token_capacity, reduce, *reinterpret_cast<const uint64_t*>(smem)
#if DG_MEGAMOE_HAS_SHARED
            , reinterpret_cast<const __ppu_bfloat16*>(shared_params.output), shared_m
#endif
        );
    }
}

template <typename Kernel, int Ranks, int TopK, int Hidden, int Groups,
          int kColumnSplits, int kReduceGroupThreads, bool kOutputAligned, typename Shared = void>
__global__ __launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor)
void sm89_fp4_fp4_mega_moe_reduce(layout::SymBuffer<Ranks> scatter_buffer, uint32_t token_capacity,
                                  const layout::MegaMoESignals* signals, MegaMoEReduceParams reduce
#if DG_MEGAMOE_HAS_SHARED
    , const typename Shared::Params shared_params, const int32_t* shared_control
#endif
) {
    mega_moe_reduce<Kernel, Ranks, TopK, Hidden, Groups, kColumnSplits, kReduceGroupThreads, kOutputAligned, Shared>(
        scatter_buffer, token_capacity, reduce, signals->scatter_writer_mask
#if DG_MEGAMOE_HAS_SHARED
        , reinterpret_cast<const __ppu_bfloat16*>(shared_params.output),
        min(shared_params.rows, static_cast<uint32_t>(*shared_control))
#endif
    );
}

}  // namespace deep_gemm
