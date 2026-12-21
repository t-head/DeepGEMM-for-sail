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
#if DG_MEGAMOE_HAS_SHARED
#include <deep_gemm/impls/ppu0015_mega_moe_shared_fp8.cuh>
#endif

namespace deep_gemm {
using namespace cute;

template <int N, int K, int BM, int BN, int BK, int WM, int WN,
          int Groups, int Stages, int Ranks, MegaMoEPhaseKind Stage,
          int CopyBlocks = 0, int KTilesPerFlag = 0,
          int TopK = 1,
          bool ApplyClamp = false, bool WideScatterOffset = false,
          bool WarpPipeline = false,
          GatedActivation Activation = GatedActivation::SwiGLU,
          bool kHasLinearBeta = true, bool FastMath = true, bool HasReplicas = false,
          Stage1RoutePolicy Routes = Stage1RoutePolicy::PerToken>
struct MegaMoEMxfp4Kernel {
    static_assert(Stage == MegaMoEPhaseKind::Linear1 || Stage == MegaMoEPhaseKind::Linear2,
                  "unsupported MegaMoE stage");
    static constexpr bool kIsLinear1 = Stage == MegaMoEPhaseKind::Linear1;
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

    using OperandA = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, cutlass::float4_t, false, Int<BM>, Int<BK>, false>;
    using OperandB = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, cutlass::float4_t, false, Int<BN>, Int<BK>, true>;
    using OperandSFA = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, uint16_t, true, Int<(BM < 16 ? 16 : BM)>, Int<BK / 32>, true, 0, false>;
    using OperandSFB = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, uint16_t, true, Int<(BN < 16 ? 16 : BN)>, Int<BK / 32>, true, 0, false>;
    static constexpr bool kFastUp = kIsLinear1 && Ranks == 32 && BM == 256 && BN == 256 &&
        BK == 128 && WM == 64 && WN == 64 && Stages == 3 && N % BN == 0 && K % BK == 0;
    // The short decode kernel shares the 64-column warp epilogue but
    // keeps its own queue, completion counter and scale publication.
#if defined(DG_MEGAMOE_FP4_DECODE)
    static constexpr bool kRegisterQuant = kIsLinear1 && BM == 128 && BN == 256 &&
        WM == 64 && WN == 64 && N % BN == 0 && N > 2 * K;
#else
    static constexpr bool kRegisterQuant = kFastUp;
#endif
    using ContiguousN = Layout<Shape<_16, _4, _4>, Stride<_1, _64, _16>>;
    using Atom = MMA_Atom<PPU0015_16x16x64_F32F4F4F32_TN>;
    using WarpLayout = Layout<Shape<WarpOnM, WarpOnN, _1>>;
    using Mma = std::conditional_t<kRegisterQuant,
        TiledMMA<Atom, WarpLayout, Tile<Int<16 * (BM / WM)>, ContiguousN, _32>>,
        TiledMMA<Atom, WarpLayout>>;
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
        WarpPipeline, kFastUp, kRegisterQuant, kFastUp && KTilesPerFlag * BK >= K>;
    using ActivationEpilogue = cutlass::epilogue::collective::EpilogueSiluAndMulPostQuant<
        StrideCD, StrideCD,
        cutlass::epilogue::thread::LinearCombination<
            ElementD, 2, float, float, cutlass::epilogue::thread::ScaleType::Nothing,
            cutlass::FloatRoundStyle::round_to_nearest, float>,
        cutlass::gemm::EpilogueDefault, N % BN == 0, ApplyClamp, kEpilogue,
        GatedActivationOp<Activation, ApplyClamp, kHasLinearBeta, FastMath>, kRegisterQuant>;
    // This is a wire layout. All ranks must agree even when local M, tile
    // width, decode fusion or the reduce launch strategy differ.
    static constexpr bool kTokenMajor = !kIsLinear1 && Ranks == 32 && N % 512 == 0;
    using ScatterEpilogue = epilogue::MegaMoEScatterEpilogue<
        StrideCD, StrideCD, Layout<Shape<Int<(BM / WM) * 16>, Int<BN>>, cute::Stride<Int<BN>, _1>>,
        Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, float>, float, ElementD,
        cutlass::epilogue::thread::LinearCombination<ElementD, 16, float, float>,
        Ranks, WideScatterOffset, WarpPipeline, 0, kTokenMajor ? TopK : 0>;
    using Epilogue = std::conditional_t<kIsLinear1, ActivationEpilogue, ScatterEpilogue>;
    using Scheduler = sched::PPU0015_MegaMoEScheduler<
        N, K, BM, BN, Groups, Stage,
        Ranks, CopyBlocks, KTilesPerFlag, TopK>;
    struct Kernel {
        static constexpr bool kTokenMajorScatter = kTokenMajor;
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
            kIsLinear1 ? expert_metadata_smem_bytes(Groups, Ranks) : 0);

        template <class Shared = void>
        CUTLASS_DEVICE void operator()(MainloopArguments mainloop, const EpilogueParams& epilogue_params,
                                      const SchedulerParams& scheduler_params, layout::MegaMoESignals* signals,
                                      char* smem_buf, const MegaMoEReplicaWeights& replicas, uint32_t generation,
                                      const layout::SymBuffer<Ranks>* scatter_buffer = nullptr
#if DG_MEGAMOE_HAS_SHARED
                                      , const SharedFP8Params* local = nullptr, uint32_t rows = 0
#endif
                                      ) {
            if constexpr (kIsLinear1) {
                static_assert(expert_metadata_smem_bytes(Groups, Ranks) <= SharedStorageSize,
                              "dispatch preprocess must fit the GEMM shared allocation");
                static_assert(sizeof(CopyRankMetadataShared<BM, Ranks>) <= SharedStorageSize,
                              "copy rank metadata must fit the GEMM shared allocation");
                const uint32_t capacity = scheduler_params.shape_m / Ranks;
                if constexpr (!DG_MEGAMOE_SPLIT_SYNC)
                    publish_stage1_routes<Scheduler, MaxThreadsPerBlock, SharedStorageSize, Routes, true>(
                        scheduler_params, smem_buf, generation, capacity);
#if DG_MEGAMOE_HAS_SHARED
                // Local FP8 inputs are ready. After publishing its own routes a compute
                // CTA can run short W1 while CTA 0 builds the expert layout.
                if constexpr (Shared::kOverlapDispatch)
                    Shared::template run<CopyBlocks>(*local, rows, smem_buf);
#endif
                prepare_expert_layout_and_reshape_sfa<Scheduler, BM, MaxThreadsPerBlock>(
                    scheduler_params, signals, smem_buf, generation, capacity);

                // Copy CTAs join the GEMM1 queue after finishing their own blocks.
                if (blockIdx.x < CopyBlocks) {
                    // A whole-panel copy can keep more remote reads in flight.
                    // Cap live int4 payloads at 96 registers per lane.
                    constexpr int loads = kFastUp && KTilesPerFlag * BK >= K ? 24 : 16;
                    mega_moe_common::run_copy_block<BM, Ranks, BK, KTilesPerFlag, K, MaxThreadsPerBlock, TopK, loads>(
                        scheduler_params, scheduler_params.copy_grouped_layout[MegaMoEBlockTable::kBlockCount], smem_buf, generation, capacity,
                        [](uint32_t, bool) {});
                }
#if DG_MEGAMOE_HAS_SHARED
                // Copy CTAs publish routed inputs while compute CTAs run the local projection.
                if constexpr (!Shared::kOverlapDispatch)
                    Shared::template run<CopyBlocks>(*local, rows, smem_buf);
#endif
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
                // PipelineStorage keeps scatter scratch disjoint from the MMA ring.
                // A prefetched ticket belongs to the next iteration. Only the
                // producer advances here. The consumer follows its own scheduler.
                // A single prefetched K stage overlaps the register-only epilogue.
                // The monolithic publication lets it acquire both A and scales once.
                constexpr int look = kFastUp && KTilesPerFlag * BK >= K && !HasReplicas ? 1 : 0;
                constexpr int ahead = WarpPipeline && !HasReplicas && kTokenMajor &&
                    BK == 128 && Stages == 3 && K >= Stages * BK && K % BK == 0 ? Stages - 1 : look;
                bool warmed = false;
                #pragma clang loop licm(disable)
                while (true) {
                    if constexpr (kIsLinear1) {
                        if (!warmed && !scheduler.fetch_next_work(m_block, n_block, reinterpret_cast<uint32_t*>(smem_buf)))
                            break;
                    } else if (!warmed && !scheduler.fetch_next_work(m_block, n_block)) {
                        break;
                    }
                    const uint32_t m = scheduler.curr_problem_m();
                    const auto shape = ProblemShape{m, n, k, 1};
                    const auto coord = make_coord(m_block, n_block, _, 0);
                    auto operands = [&](uint32_t rows) {
                        typename Mainloop::Params tile{};
                        tile.problem_shape = {rows, n, k};
                        tile.dA = mainloop.dA;
                        tile.dB = mainloop.dB;
                        tile.dSFA = mainloop.dSFA;
                        tile.dSFB = mainloop.dSFB;
                        if constexpr (kIsLinear1) {
                            const uint64_t base_m = scheduler.curr_cumsum_m;
                            tile.ptr_A = reinterpret_cast<const typename Mainloop::ElementA*>(fp4 + base_m * K);
                            const auto sfa_base_m = FusedSfaPartitionLayout::row_offset(base_m, scheduler.problem_index());
                            tile.ptr_scale_A = sfa + sfa_base_m * ((K + 31u) / 32u);
                            get<1>(tile.dSFA) = FusedSfaPartitionLayout::align_rows(rows);
                            tile.copy_ready_flags = ready + scheduler.curr_global_block_m_idx;
                            tile.generation = generation;
                            tile.copy_k_tiles_per_flag = KTilesPerFlag;
                            tile.sfa_ready_flags = signals->preprocess_ready + 1 +
                                static_cast<uint32_t>(scheduler.problem_index()) * FusedSfaPartitionLayout::kNumPartitions;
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
                        return tile;
                    };
                    auto tile = operands(m);
                    Mma tiled_mma;
                    Tensor accum = partition_fragment_C(tiled_mma, take<0,2>(TileShape{}));
                    auto residue = Mainloop::compute_tile(tile, shape, coord, accum, tid, smem_buf, warmed ? ahead : 0);
                    auto output = epilogue_params;
                    if constexpr (kIsLinear1) {
                        output.ptr_D += scheduler.curr_offset_c();
                        output.ptr_SFD += scheduler.curr_offset_c_scales();
                    }
                    Epilogue epilogue{output, shared.epilogue};
                    if constexpr (kIsLinear1) {
                        if constexpr (look > 0) {
                            warmed = scheduler.fetch_next_work(m_block, n_block, reinterpret_cast<uint32_t*>(smem_buf));
                            if (warmed) {
                                const uint32_t rows = scheduler.curr_problem_m();
                                auto next = operands(rows);
                                Mainloop::template compute_tile<look>(next, ProblemShape{rows, n, k, 1},
                                    make_coord(m_block, n_block, _, 0), accum, tid, smem_buf);
                            }
                        }
                        epilogue(shape, TileShape{}, coord, accum, tiled_mma, residue, tid, epilogue_smem);
                        if constexpr (look > 0) {
                            if (!warmed) break;
                        }
#if defined(DG_MEGAMOE_FP4_DECODE)
                        // Join all data and scale writers before the leader's GPU-scope
                        // release. The consumer acquires the final count before its CTA barrier.
                        __syncthreads();
                        if (tid == 0) {
                            auto* done = scheduler_params.decode_completion(scheduler.curr_global_block_m_idx);
                            tix::atomic_add_rel(done, 1);
                        }
#endif
                    } else if constexpr (WarpPipeline) {
                        const auto current = m_block;
                        if constexpr (ahead > 0) {
                            warmed = scheduler.fetch_next_work(m_block, n_block);
                            if (warmed) {
                                auto next = mainloop;
                                next.problem_shape = {scheduler.curr_problem_m(), n, k};
                                next.ptr_A += scheduler.curr_offset_a();
                                next.ptr_scale_A += scheduler.curr_offset_mxfp4_scalea();
                                next.ptr_B += scheduler.curr_offset_b();
                                next.ptr_scale_B += scheduler.curr_offset_mxfp4_scaleb();
                                Mainloop::template compute_tile<ahead>(next, ProblemShape{scheduler.curr_problem_m(), n, k, 1},
                                    make_coord(m_block, n_block, _, 0), accum, tid, smem_buf);
                            }
                        }
                        epilogue.produce(TileShape{}, current, accum, tiled_mma, tid, epilogue_smem, m, sequence);
                        if constexpr (ahead > 0) {
                            if (!warmed) break;
                        }
                    } else {
                        epilogue(shape, TileShape{}, coord, accum, tiled_mma, residue, tid, epilogue_smem,
                            static_cast<uint32_t>(scheduler.problem_index()),
                            static_cast<uint32_t>(scheduler.curr_offset_m()), *scatter_buffer);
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
                comm::scatter_release<Ranks>(*signals, *scatter_buffer,
                    gridDim.x, blockIdx.x, threadIdx.x, generation, BN == 256);
            }
        }
    };

    static_assert(is_supported_megamoe_rank_count(Ranks), "unsupported MegaMoE rank count");
    static_assert(BM == 16 || BM == 32 || BM == 64 || BM == 128 || BM == 256,
                  "unsupported MegaMoE block M");
    static_assert(!kIsLinear1 ||
                  (K > 0 && N > 0 && Groups > 0 && N % 64 == 0 &&
                   Kernel::MaxThreadsPerBlock >= 64 &&
                   CopyBlocks > 0 && KTilesPerFlag > 0 && TopK > 0 &&
                   math::ceil_div(K / BK, KTilesPerFlag) <= 7 &&
                   ActivationEpilogue::get_shared_storage_size(BM, BN) <= Kernel::SharedStorageSize),
                  "invalid fused dispatch resources");
};

template <typename Kernel, class Shared = void>
__global__ __launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor)
void ppu0015_fp4_fp4_mega_moe_l1(typename Kernel::MainloopArguments mainloop, typename Kernel::EpilogueParams epilogue,
                              typename Kernel::SchedulerParams scheduler, layout::MegaMoESignals* signals,
                              MegaMoEReplicaWeights replicas
#if DG_MEGAMOE_HAS_SHARED
                              , SharedFP8Params local
#endif
                              ) {
    extern __shared__ char smem[];
    Kernel op;
    const auto generation = comm::next_dispatch_generation(scheduler.sym_buffer);
#if DG_MEGAMOE_HAS_SHARED
    const auto rows = min(local.rows, local.control->rows);
    op.template operator()<Shared>(mainloop, epilogue, scheduler, signals, smem, replicas, generation, nullptr, &local, rows);
    Shared::finish_linear1(local, rows, signals);
#else
    op(mainloop, epilogue, scheduler, signals, smem, replicas, generation);
#endif
}

template <typename Kernel, int Ranks, int TopK, int Hidden, int Groups,
          int kColumnSplits, int kReduceGroupThreads, bool kOutputAligned>
__device__ __forceinline__ void mega_moe_reduce(
        const layout::SymBuffer<Ranks>& scatter_buffer, uint32_t token_capacity,
        const MegaMoEReduceParams& reduce, uint64_t writer_mask,
        const __ppu_bfloat16* shared_output = nullptr, uint32_t shared_rows = 0) {
    moe_reduce_dispatch<kOutputAligned, TopK, Hidden, Ranks, Kernel::MaxThreadsPerBlock,
                        kColumnSplits, kReduceGroupThreads, Kernel::kTokenMajorScatter>(
        scatter_buffer.template get_base_ptr<const __ppu_bfloat16*>(),
        reduce.ids, reduce.weights, static_cast<__ppu_bfloat16*>(reduce.output),
        static_cast<int>(token_capacity), Groups, reduce.tokens, writer_mask, shared_output, shared_rows);
}

template <typename Kernel, int Ranks, int TopK, int Hidden, int Groups,
          int kColumnSplits, int kReduceGroupThreads, bool kOutputAligned, class Shared = void>
__global__ __launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor)
void ppu0015_fp4_fp4_mega_moe_l2(typename Kernel::MainloopArguments mainloop, typename Kernel::EpilogueParams epilogue,
                              typename Kernel::SchedulerParams scheduler, layout::MegaMoESignals* signals,
                              layout::SymBuffer<Ranks> scatter_buffer, MegaMoEReduceParams reduce,
                              MegaMoEReplicaWeights replicas
#if DG_MEGAMOE_HAS_SHARED
                              , SharedFP8Params local
#endif
                              ) {
    extern __shared__ char smem[];
    const uint32_t generation = __ldbl(signals->preprocess_ready) & ~kPreprocessMetadataReadyBit;
    Kernel op;
#if DG_MEGAMOE_HAS_SHARED
    const auto rows = min(local.rows, local.control->rows);
    // L1 has retired all quantizers. Compute may reuse a staged input.
    if (blockIdx.x == 0 && threadIdx.x == 0) local.control->up_ready = 0;
    Shared::run(local, rows, smem);
#endif
    op(mainloop, epilogue, scheduler, signals, smem, replicas, generation, &scatter_buffer);
    if constexpr (!DG_MEGAMOE_SPLIT_SYNC) {
        comm::rank_barrier<Ranks, true>(signals->scatter_arrivals, generation,
                                        reinterpret_cast<uint32_t*>(smem));
        mega_moe_reduce<Kernel, Ranks, TopK, Hidden, Groups, kColumnSplits, kReduceGroupThreads, kOutputAligned>(
            scatter_buffer, epilogue.token_capacity, reduce, *reinterpret_cast<const uint64_t*>(smem)
#if DG_MEGAMOE_HAS_SHARED
            , static_cast<const __ppu_bfloat16*>(local.output), rows
#endif
            );
    }
}

template <typename Kernel, int Ranks, int TopK, int Hidden, int Groups,
          int kColumnSplits, int kReduceGroupThreads, bool kOutputAligned, class Shared = void>
__global__ __launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor)
void ppu0015_fp4_fp4_mega_moe_reduce(layout::SymBuffer<Ranks> scatter_buffer, uint32_t token_capacity,
                                  const layout::MegaMoESignals* signals, MegaMoEReduceParams reduce
#if DG_MEGAMOE_HAS_SHARED
                                  , SharedFP8Params local
#endif
                                  ) {
    mega_moe_reduce<Kernel, Ranks, TopK, Hidden, Groups, kColumnSplits, kReduceGroupThreads, kOutputAligned>(
        scatter_buffer, token_capacity, reduce, signals->scatter_writer_mask
#if DG_MEGAMOE_HAS_SHARED
        , static_cast<const __ppu_bfloat16*>(local.output), min(local.rows, local.control->rows)
#endif
        );
}

}  // namespace deep_gemm
