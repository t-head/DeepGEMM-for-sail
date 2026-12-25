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
#include <deep_gemm/impls/ppu0015_fp4_mega_moe_pair.cuh>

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
          Stage1RoutePolicy Routes = Stage1RoutePolicy::PerToken, bool PairTail = false>
struct MegaMoEMxfp4Kernel {
    static_assert(Stage == MegaMoEPhaseKind::Linear1 || Stage == MegaMoEPhaseKind::Linear2,
                  "unsupported MegaMoE stage");
    static constexpr bool kIsLinear1 = Stage == MegaMoEPhaseKind::Linear1;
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

    using OperandA = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, cutlass::float4_t, false, Int<BM>, Int<BK>, false>;
    using OperandB = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, cutlass::float4_t, false, Int<BN>, Int<BK>, true>;

    static constexpr int kScaleCols = BK / 32;
    template <int Rows>
    using PanelScale = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, uint16_t, true, Int<cute::max(Rows, 16)>, Int<kScaleCols>, true, 0, false>;

    // Merge when the busier scale warp saves at least one AIU load per MMA K step.
    static constexpr int kMaxPanelLoads = cute::max(PanelScale<BM>::InstNum, PanelScale<BN>::InstNum);
    static constexpr bool kUseLinearScales = kIsLinear1 && kMaxPanelLoads > kScaleCols;

    template <int Rows>
    struct LinearScale {
        using Load = PPU0015_AIU_LOAD<Int<Rows * kScaleCols * 16>, uint16_t, true, kScaleCols, Rows, false>;
        using SmemLayoutAtom = Layout<Shape<Int<Rows>, Int<kScaleCols>>>;
        using GmemTiledCopy = decltype(make_tiled_copy(
            Copy_Atom<Load, uint16_t>{}, Layout<Shape<_1, _1>, cute::Stride<_1, _1>>{}, SmemLayoutAtom{}));
    };

    using Mma = TiledMMA<MMA_Atom<PPU0015_16x16x64_F32F4F4F32_TN>,
                         Layout<Shape<WarpOnM, WarpOnN, _1>>>;
    template <class OperandSFA, class OperandSFB>
    using MainloopFor = cutlass::gemm::collective::CollectiveMmaScaleFp4<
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
        WarpPipeline>;

    template <int Rows>
    using ScaleOperand = std::conditional_t<kUseLinearScales, LinearScale<Rows>, PanelScale<Rows>>;
    using Mainloop = MainloopFor<ScaleOperand<BM>, ScaleOperand<BN>>;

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
        Ranks, WideScatterOffset, WarpPipeline>;
    using Epilogue = std::conditional_t<kIsLinear1, ActivationEpilogue, ScatterEpilogue>;
    using Scheduler = sched::PPU0015_MegaMoEScheduler<
        N, K, BM, BN, Groups, Stage,
        Ranks, CopyBlocks, KTilesPerFlag, TopK>;
    using Rows = sched::Fp4L1Rows;
    static_assert(!PairTail || (kIsLinear1 && BM == Rows::kCompact && BN == 256 && BK == 64 &&
                  WM == 64 && WN == 64 && Stages == 4 && !HasReplicas && K / BK <= KTilesPerFlag &&
                  N % BN == 0 && K % BK == 0), "invalid paired L1 geometry");

    struct Kernel {
        using ProblemShape = Shape<int, int, int, int>;
        using TileShape = typename Mainloop::TileShape;
        using MainloopArguments = typename Mainloop::ArgumentsBase;
        using EpilogueParams = typename Epilogue::Params;
        using SchedulerParams = typename Scheduler::Params;
        static constexpr uint32_t MaxThreadsPerBlock =
            WarpPipeline ? scatter_pipeline::kCtaThreads : CUTE_STATIC_V(size(Mma{}));
        static constexpr uint32_t MinBlocksPerMultiprocessor = PairTail ? 2 : 1;

        union OverlaidStorage {
            typename Mainloop::SharedStorage mainloop;
            typename Epilogue::SharedStorage epilogue;
            // Fused dispatch still uses the host's padded shared memory budget.
            typename MainloopFor<PanelScale<BM>, PanelScale<BN>>::SharedStorage dispatch;
        };
        struct PipelineStorage {
            typename Mainloop::SharedStorage mainloop;
            typename Epilogue::SharedStorage epilogue;
        };
        using SharedStorage = std::conditional_t<WarpPipeline, PipelineStorage, OverlaidStorage>;
        using Tail = MegaMoEMxfp4Kernel<N, K, Rows::kTail, BN, BK, Rows::kTail / 2, WN,
            Groups, Stages, Ranks, Stage, CopyBlocks, KTilesPerFlag, TopK,
            ApplyClamp, WideScatterOffset, WarpPipeline, Activation, kHasLinearBeta, FastMath>;
        using Pair = Fp4L1PanelPair<MegaMoEMxfp4Kernel, Tail, N, K, BK, Stages>;
        static constexpr int storage_bytes() {
            if constexpr (PairTail) return sizeof(typename Pair::Pages);
            else return sizeof(SharedStorage);
        }
        static constexpr int SharedStorageSize = cute::max(storage_bytes(),
            kIsLinear1 ? expert_metadata_smem_bytes(Groups, Ranks) : 0);

        // Split each row into 32-channel stripes. Spread equal offsets from
        // different stripes over disjoint float4 banks, preserving vector alignment.
        // Each lane owns two gate/up pairs four columns apart. Arrange
        // each group of eight as 0,4,1,5,2,6,3,7, then undo in registers.
        CUTLASS_DEVICE static int permute(int row, int x) {
            constexpr int width = 4;
            const int band = (x >> 5) & 3;
            return x ^ ((band * 8) & 31) ^ ((row & (32 / width - 1)) * width);
        }
        // Body and tail have distinct fragment layouts. Both write gate/up pairs
        // into the same row-major exchange, at disjoint row offsets.
        template <int TileRows, class Shape, class Acc>
        CUTLASS_DEVICE static void stage(const Acc& frag, const EpilogueParams& dst, int live,
                                         float* exchange) {
            using Act = GatedActivationOp<Activation, ApplyClamp, kHasLinearBeta, FastMath>;
            constexpr int wm = Shape::WarpOnM::value, wn = Shape::WarpOnN::value;
            constexpr int pitch = BN / 2;
            static_assert(wm * wn * 32 == MaxThreadsPerBlock);
            static_assert(sizeof(float) * TileRows * pitch <= SharedStorageSize);
            const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
            // The TC02 fragment is interleaved gate/up with 8 rows per lane group.
    #pragma unroll
            for (int i = 0; i < TileRows / (16 * wm); ++i) {
                const int base = (warp % wm + i * wm) * 16;
                if (base >= live)
                    break;
    #pragma unroll
                for (int j = 0; j < BN / (16 * wn); ++j) {
    #pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int row = base + lane / 4 + half * 8;
                        const int x = (warp / wm + j * wn) * 8 + (lane % 4) * 2;
                        const int k = half * 2;
                        float2 values = make_float2(
                            Act::apply(frag(k, i, j), frag(k + 1, i, j), dst.activation),
                            Act::apply(frag(k + 4, i, j), frag(k + 5, i, j), dst.activation));
                        *reinterpret_cast<float2*>(exchange + row * pitch + permute(row, x)) = values;
                    }
                }
            }
        }
        // A warp consumes consecutive channels from the CTA transpose. Each lane
        // stores a 32-channel group. Two lanes publish adjacent scales together.
        CUTLASS_DEVICE static void publish(const EpilogueParams& dst, unsigned row0, unsigned col,
                                           int live, const float* exchange) {
            constexpr int pitch = BN / 2;
            constexpr int channels = 32;
            constexpr int groups_per_row = pitch / channels;
            constexpr int rows_per_warp = 32 / groups_per_row;
            const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
            __syncthreads();
    #pragma unroll 1
            for (int base = warp * rows_per_warp; base < live;
                 base += MaxThreadsPerBlock / 32 * rows_per_warp) {
                const int row = base + lane / groups_per_row;
                const int group = lane % groups_per_row;
                // All lanes participate in the scale exchange, including the last partial row group.
                const int source_row = row < live ? row : 0;
                float values[channels];
    #pragma unroll
                for (int q = 0; q < channels; q += 4) {
                    const int sw = permute(source_row, group * channels + q);
                    const float4 v =
                        *reinterpret_cast<const float4*>(exchange + source_row * pitch + sw);
                    const int lo = (q / 8) * 8 + (q % 8) / 2;
                    values[lo] = v.x;
                    values[lo + 4] = v.y;
                    values[lo + 1] = v.z;
                    values[lo + 5] = v.w;
                }
                unsigned mx = 0;
    #pragma unroll
                for (int q = 0; q < channels; ++q) mx = max(mx, __float_as_uint(fabsf(values[q])));
                const unsigned scale = deep_gemm::epilogue::quant::mxfp4_scale_bits(mx);
                const float inv = deep_gemm::epilogue::quant::mxfp4_inverse(scale);
                const uint32_t high = __shfl_xor_sync(0xffffffffu, scale, 1);
                const auto output_row = int64_t(row0) + row;
                if (row < live && !(group & 1)) {
                    const auto pair = int64_t(col) * (groups_per_row / 2) + group / 2;
                    dst.ptr_SFD[pair * dst.shape_m + output_row] = (scale >> 23) | ((high >> 23) << 8);
                }
                unsigned words[channels / 8] = {};
    #pragma unroll
                for (int q = 0; q < channels; q += 2) {
                    const unsigned b =
                        deep_gemm::epilogue::quant::fp4_pair(values[q + 1] * inv, values[q] * inv);
                    words[q / 8] |= b << (4 * (q % 8));
                }
                if (row >= live)
                    continue;
                auto* dest = dst.ptr_D + output_row * (N / 4) + int64_t(col) * (BN / 4) +
                             group * (channels / 2);
                *reinterpret_cast<uint4*>(dest) = make_uint4(words[0], words[1], words[2], words[3]);
            }
        }
        // Keep full and paired fragments in separate instantiations. For
        // a pair, rebase A and SFA but preserve the full expert scale pitch.
        template <bool WithTail>
        CUTLASS_DEVICE static void run_ticket(Scheduler& q, const MainloopArguments& source,
                EpilogueParams dst, const SchedulerParams& meta, layout::MegaMoESignals* signals,
                uint32_t row, uint32_t col, char* storage, uint32_t gen) {
            const uint32_t count = q.curr_problem_m();
            const uint32_t shift = WithTail ? row : 0;
            const uint32_t height = count - shift;
            const auto pos = make_coord((row - shift) / BM, col, _, 0);
            const int e = q.problem_index();
            const uint64_t first = q.curr_cumsum_m;
            typename Mainloop::Params p{};
            p.problem_shape = {height, N, K};
            p.ptr_A = reinterpret_cast<const typename Mainloop::ElementA*>(meta.local_data_buf) + (first + shift) * K;
            p.ptr_B = source.ptr_B + q.curr_offset_b();
            p.ptr_scale_A = meta.local_sfa_buf + uint64_t(FusedSfaPartitionLayout::row_offset(first, e)) *
                            ((K + 31u) / 32u) + shift;
            p.ptr_scale_B = source.ptr_scale_B + q.curr_offset_mxfp4_scaleb();
            p.dA = source.dA;
            p.dB = source.dB;
            p.dSFA = source.dSFA;
            get<1>(p.dSFA) = FusedSfaPartitionLayout::align_rows(count);
            p.dSFB = source.dSFB;
            p.generation = gen;
            p.copy_ready_flags = meta.copy_ready_flags + q.curr_global_block_m_idx;
            p.copy_k_tiles_per_flag = KTilesPerFlag;
            p.sfa_ready_flags = signals->preprocess_ready + 1 + e * FusedSfaPartitionLayout::kNumPartitions;
            dst.ptr_D += q.curr_offset_c();
            dst.ptr_SFD += q.curr_offset_c_scales();
            const int live = min(uint32_t(BM + (WithTail ? Rows::kTail : 0)), count - row);
            Mma mma;
            auto head = partition_fragment_C(mma, take<0, 2>(TileShape{}));
            const ProblemShape problem{height, N, K, 1};
            static_assert(sizeof(float) * (BM + (WithTail ? Rows::kTail : 0)) * (BN / 2) <= SharedStorageSize);
            auto* exchange = reinterpret_cast<float*>(storage);
            if constexpr (WithTail) {
                auto tail = partition_fragment_C(typename Tail::Mma{}, take<0, 2>(typename Tail::Mainloop::TileShape{}));
                Pair::multiply(p, problem, pos, head, tail, storage);
                stage<BM, MegaMoEMxfp4Kernel>(head, dst, BM, exchange);
                stage<Rows::kTail, Tail>(tail, dst, live - BM, exchange + BM * BN / 2);
            } else {
                Mainloop::compute_tile(p, problem, pos, head, threadIdx.x, storage);
                stage<BM, MegaMoEMxfp4Kernel>(head, dst, live, exchange);
            }
            publish(dst, row, col, live, exchange);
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
                prepare_expert_layout_and_reshape_sfa<Scheduler, BM, MaxThreadsPerBlock>(
                    scheduler_params, signals, smem_buf, generation, capacity);

                // Keep the original SFA assignments. Borrow compute CTAs after SFA
                // when the copy passes outnumber the ideal GEMM waves.
                if (blockIdx.x < CopyBlocks + 2) {
                    const uint32_t blocks = scheduler_params.copy_grouped_layout[0];
                    uint32_t extra = 0;
                    if (blocks > CopyBlocks &&
                        uint64_t((blocks - 1) / CopyBlocks) * gridDim.x >= uint64_t(blocks) * Scheduler::kNumNBlocks) {
                        // The second helper must remove another pass.
                        extra = 1 + (gridDim.x > CopyBlocks + 1 &&
                            (blocks - 1) / (CopyBlocks + 2) < (blocks - 1) / (CopyBlocks + 1));
                    }
                    if (blockIdx.x < CopyBlocks + extra) {
                        mega_moe_common::run_copy_block<BM, Ranks, BK, KTilesPerFlag, K, MaxThreadsPerBlock, TopK>(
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

            if constexpr (PairTail) {
                // Claim the next ticket during the current MMA. The copy
                // queue still owns one entry for each 128-row panel.
                Scheduler q(scheduler_params);
                __shared__ uint32_t next;
                sched::MegaMoEWorkQueue queue{reinterpret_cast<uint32_t*>(scheduler_params.copy_grouped_layout + 1), &next};
                sched::IndexedMegaMoEBlocks index{scheduler_params.copy_grouped_layout, q.num_aligned_m_blocks};
                queue.prime(threadIdx.x);
                while (true) {
                    const uint32_t ticket = queue.current();
                    __syncthreads();
                    uint32_t i, j;
                    if (!q.template select_work<BM, N / BN, 2>(ticket, i, j, index)) break;
                    queue.claim(threadIdx.x);
                    const auto work = Rows::work(i, q.curr_problem_m());
                    if (work == Rows::Work::Pair)
                        run_ticket<true>(q, mainloop, epilogue_params, scheduler_params,
                                         signals, i * BM, j, smem_buf, generation);
                    if (work == Rows::Work::Independent)
                        run_ticket<false>(q, mainloop, epilogue_params, scheduler_params,
                                             signals, i * BM, j, smem_buf, generation);
                    __syncthreads();
                }
                return;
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
                #pragma clang loop licm(disable)
                while (true) {
                    if constexpr (kIsLinear1) {
                        if (!scheduler.fetch_next_work(m_block, n_block, reinterpret_cast<uint32_t*>(smem_buf)))
                            break;
                    } else if (!scheduler.fetch_next_work(m_block, n_block)) {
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

                    Mma tiled_mma;
                    Tensor accum = partition_fragment_C(tiled_mma, take<0,2>(TileShape{}));
                    auto residue = Mainloop::compute_tile(tile, shape, coord, accum, tid, smem_buf);
                    auto output = epilogue_params;
                    if constexpr (kIsLinear1) {
                        output.ptr_D += scheduler.curr_offset_c();
                        output.ptr_SFD += scheduler.curr_offset_c_scales();
                    }
                    Epilogue epilogue{output, shared.epilogue};
                    if constexpr (kIsLinear1) {
                        epilogue(shape, TileShape{}, coord, accum, tiled_mma, residue, tid, epilogue_smem);
                    } else if constexpr (WarpPipeline) {
                        epilogue.produce(TileShape{}, m_block, accum, tiled_mma, tid, epilogue_smem, m, sequence);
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
                        kColumnSplits, kReduceGroupThreads>(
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
        comm::rank_barrier<Ranks, true>(signals->scatter_arrivals, generation,
                                        reinterpret_cast<uint32_t*>(smem));
        mega_moe_reduce<Kernel, Ranks, TopK, Hidden, Groups, kColumnSplits, kReduceGroupThreads, kOutputAligned>(
            scatter_buffer, epilogue.token_capacity, reduce, *reinterpret_cast<const uint64_t*>(smem));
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
