#pragma once

#include <cstdint>
#include <type_traits>

#include <cutlass/cutlass.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/config/gemm_operands.hpp>
#include <cute/tensor.hpp>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/tix/ld_st.cuh>
#include <hggc.h>
#include <hggc_bf16.h>

#ifndef DG_MEGAMOE_SCATTER_PRECOMPUTE_ADDR
#define DG_MEGAMOE_SCATTER_PRECOMPUTE_ADDR 0
#endif

#ifndef DG_MEGAMOE_PREFILL_L2_PACK_COLUMNS
#define DG_MEGAMOE_PREFILL_L2_PACK_COLUMNS 0
#endif

// Linear2 output: scatter expert results, then reduce TopK contributions after rank synchronization.
namespace deep_gemm::epilogue {

#if DG_MEGAMOE_PREFILL_L2_PACK_COLUMNS
// The 16x16 MMA fragment has one BF16 pair in each 64-column band.
// Pack the same four pairs for the routed and dense projection.
template <class Accum>
__device__ __forceinline__ int4 pack_prefill_pairs(const Accum& accum, int im, int mm, int mn) {
    int4 packed;
    auto* pairs = reinterpret_cast<__ppu_bfloat162*>(&packed);
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < 4; ++j) {
        pairs[j] = __floats2bfloat162_rn(
            accum(cute::make_coord(0, mm, mn), im, j),
            accum(cute::make_coord(1, mm, mn), im, j));
    }
    return packed;
}
#endif

// The selected epilogue is the single source of scatter mode and rank count.
template <class Epilogue, class = void>
struct MegaMoEScatterTraits {
    static constexpr bool enabled = false;
    static constexpr bool warp_pipeline = false;
    static constexpr int world_size = 1;
};

template <class Epilogue>
struct MegaMoEScatterTraits<Epilogue, std::void_t<decltype(Epilogue::kWorldSize_)>> {
    static constexpr bool enabled = true;
    static constexpr bool warp_pipeline = Epilogue::kWarpPipeline;
    static constexpr int world_size = Epilogue::kWorldSize_;
};

// GEMM2 epilogue shared by the INT8 and FP4 MegaMoE paths. It converts the
// accumulator tile to BF16 and scatters each valid row directly into the
// source token rank's symmetric scratch buffer.
template <
    class StrideC_, class StrideD_, class SmemLayout_,
    class CopyAtomR2S_, class ElementAccumulator_, class ElementD_,
    class ThreadEpilogueOp_,
    int kWorldSize = 2,
    bool kWideScatterOffset = false,
    bool kWarpPipeline_ = false,
    bool kWaitScatterPair = false, bool kAddress = false, bool LocalBulkRows=false, bool Pack32=false>
class MegaMoEScatterEpilogue {
public:
    using StrideC = StrideC_;
    using StrideD = StrideD_;
    using SmemLayout = SmemLayout_;
    using CopyAtomR2S = CopyAtomR2S_;
    using ElementAccumulator = ElementAccumulator_;
    using ElementC = ElementD_;
    using ElementD = ElementD_;
    using ThreadEpilogueOp = ThreadEpilogueOp_;
    using ElementCompute = typename ThreadEpilogueOp::ElementCompute;
    static constexpr int kWorldSize_ = kWorldSize;
    static constexpr bool kWarpPipeline = kWarpPipeline_;
    static constexpr int kPipelineSlots = 3;
    static constexpr int kReadyBarrier = 4;
    static constexpr int kFreeBarrier = kReadyBarrier + kPipelineSlots;
    static constexpr bool kPacked = kAddress && !kWarpPipeline && (cute::size<0>(SmemLayout{}) == 64 || (Pack32 && cute::size<0>(SmemLayout{}) == 32)) && cute::size<1>(SmemLayout{}) == 256 && std::is_same_v<ElementD, cutlass::bfloat16_t>;
    using SharedElement = std::conditional_t<kWarpPipeline || kPacked, ElementD, ElementAccumulator>;
    static_assert(!kWarpPipeline ||
                  (cute::size<0>(SmemLayout{}) == 32 && cute::size<1>(SmemLayout{}) == 256),
                  "warp pipeline uses complete 32x256 BF16 subtiles");

    struct SharedStorage {
        cute::array_aligned<SharedElement,
                            (kWarpPipeline ? kPipelineSlots : 2) * cute::cosize_v<SmemLayout>> accumulator;
    };

    struct Arguments {
        typename ThreadEpilogueOp::Params thread{};
        layout::TokenSrcMetadata const* src_info = nullptr;
        int32_t const* masked_m = nullptr;
        uint32_t token_capacity = 0;
    };

    using Params = Arguments;
    int route_slots=1; bool cached=false, absolute_routes=false; uint64_t warp_routes=0;

    template <class ProblemShape>
    static constexpr Params to_underlying_arguments(
            ProblemShape const&, Arguments const& args, void*) {
        return args;
    }

    template <class ProblemShape>
    static size_t get_workspace_size(ProblemShape const&, Arguments const&) {
        return 0;
    }

    CUTLASS_HOST_DEVICE explicit MegaMoEScatterEpilogue(Params const& params)
        : params_(params), epilogue_op_(params.thread) {}

    CUTLASS_HOST_DEVICE MegaMoEScatterEpilogue(Params const& params, SharedStorage&)
        : params_(params), epilogue_op_(params.thread) {}

    CUTLASS_DEVICE bool is_source_needed() {
        return epilogue_op_.is_source_needed();
    }

    template <
        class ProblemShapeMNKL, class BlockShapeMNK, class BlockCoordMNKL,
        class FrgEngine, class FrgLayout, class TiledMma, class ResidueMNK>
    CUTLASS_DEVICE void operator()(
            ProblemShapeMNKL problem_shape_mnkl,
            BlockShapeMNK block_shape_mnk,
            BlockCoordMNKL block_coord_mnkl,
            cute::Tensor<FrgEngine, FrgLayout> const& accumulators,
            TiledMma tiled_mma, ResidueMNK, int thread_idx, char* smem,
            uint32_t expert, uint32_t offset_m,
            layout::SymBuffer<kWorldSize> const& scatter_buffer, int gap_bytes=0) {
        static_assert(!kWarpPipeline, "use produce/consume for warp pipeline");
        using namespace cute;

        const auto N = get<1>(problem_shape_mnkl);
        auto [m_coord, n_coord, k_coord, l_coord] = block_coord_mnkl;
        (void)k_coord;
        (void)l_coord;

        SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem);
        constexpr int kSmemStageElements = cute::cosize_v<SmemLayout>;
        Tensor shared_accumulator = make_tensor(
            make_smem_ptr(storage.accumulator.data()), SmemLayout{});

        auto tiled_r2s = make_tiled_copy_C(CopyAtomR2S{}, tiled_mma);
        auto thread_r2s = tiled_r2s.get_thread_slice(thread_idx);
        Tensor register_accumulator = thread_r2s.retile_S(accumulators);

        auto subtile_shape = make_shape(
            size<0>(shared_accumulator), size<1>(shared_accumulator));
        Tensor identity = make_identity_tensor(
            make_shape(get<0>(block_shape_mnk), get<1>(block_shape_mnk)));
        Tensor divided_identity = flat_divide(identity, subtile_shape);

        constexpr int kSmemM = size<0>(shared_accumulator);
        constexpr int kSmemN = size<1>(shared_accumulator);
        constexpr int kNumThreads = CUTE_STATIC_V(size(TiledMma{}));
        const uint32_t tile_row = m_coord * get<0>(block_shape_mnk);
        const uint32_t block_row = offset_m + tile_row;
        const uint32_t valid_rows = get<0>(problem_shape_mnkl);

        auto scatter_rows = [&](auto mask) {
        CUTLASS_PRAGMA_UNROLL
        for (int seq = 0; seq < size<2>(divided_identity); ++seq) {
            const int step_m = seq ^ decltype(mask)::value;
            const uint32_t subtile_m_begin = tile_row + step_m * kSmemM;
            if (subtile_m_begin >= valid_rows) {
                break;
            }

            CUTLASS_PRAGMA_UNROLL
            for (int step_n = 0; step_n < size<3>(divided_identity); ++step_n) {
                const int smem_stage =
                    (seq * int(size<3>(divided_identity)) + step_n) & 1;
                Tensor shared_accumulator_stage = make_tensor(
                    make_smem_ptr(storage.accumulator.data() +
                                  smem_stage * (kSmemStageElements + gap_bytes/sizeof(SharedElement))),
                    SmemLayout{});
#if DG_MEGAMOE_PREFILL_L2_PACK_COLUMNS
                static_assert(kPacked && kNumThreads == 512 && kSmemM == 64 && kSmemN == 256);
                static_assert(size<2>(divided_identity) == 4 && size<3>(divided_identity) == 1);
                auto* slab = &shared_accumulator_stage(0, 0);
                // Slot l holds pairs l + 32*j of the 256-column row for scatter lane l.
                // One vector store replaces four scattered pair stores. Both
                // local and peer bulk stores undo this permutation on the wire.
                const int lane = thread_idx % 32;
                const int warp = thread_idx / 32;
                CUTLASS_PRAGMA_UNROLL
                for (int mm = 0; mm < 2; ++mm) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int mn = 0; mn < 2; ++mn) {
                        const int4 packed = pack_prefill_pairs(accumulators, step_m, mm, mn);
                        const int row = 16 * (warp % 4) + lane / 4 + 8 * mm;
                        const int slot = 8 * (warp / 4) + 4 * mn + lane % 4;
                        reinterpret_cast<int4*>(slab)[row * 32 + slot] = packed;
                    }
                }
#else
                Tensor shared_r2s =
                    thread_r2s.partition_D(shared_accumulator_stage);

                CUTLASS_PRAGMA_UNROLL
                for (int pipe_m = 0; pipe_m < size<1>(shared_r2s); ++pipe_m) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int pipe_n = 0; pipe_n < size<2>(shared_r2s); ++pipe_n) {
                        const int mma_m =
                            step_m * size<1>(shared_r2s) + pipe_m;
                        const int mma_n =
                            step_n * size<2>(shared_r2s) + pipe_n;
                        if constexpr (kPacked) {
auto fragment = register_accumulator(_, mma_m, mma_n);
                        auto converted = make_tensor<ElementD>(shape(fragment));
                        cutlass::NumericConverter<ElementD, ElementAccumulator,
                            cutlass::FloatRoundStyle::round_to_nearest> convert;
                        CUTLASS_PRAGMA_UNROLL
                        for (int i = 0; i < size(fragment); ++i)
                            converted(i) = convert(fragment(i));
                        copy(converted, shared_r2s(_, pipe_m, pipe_n));
                        } else copy(tiled_r2s,
                             register_accumulator(_, mma_m, mma_n),
                             shared_r2s(_, pipe_m, pipe_n));
                    }
                }
#endif
                if constexpr (kAddress && (kSmemM == 64 || (Pack32 && kSmemM == 32)) && kSmemN == 256) __ppu_barrier_sync_nocnt(0, 1); else __syncthreads();

                const uint32_t n_base =
                    n_coord * get<1>(block_shape_mnk) + step_n * kSmemN;
                scatter_subtile<kNumThreads>(shared_accumulator_stage, N,
                    thread_idx, block_row + step_m * kSmemM, subtile_m_begin,
                    valid_rows, n_base, scatter_buffer);

            }
        }
        };
        if constexpr (kAddress && kPacked && size<2>(divided_identity)==4 && size<3>(divided_identity)==1) {
            if (valid_rows - tile_row >= 4*kSmemM && (blockIdx.x & 1)) scatter_rows(Int<2>{});
            else scatter_rows(Int<0>{});
        } else scatter_rows(Int<0>{});
        // Alternating buffers remove subtile read/write hazards, but the next
        // persistent GEMM tile still reuses this storage for its mainloop.
        if constexpr (kAddress && (kSmemM == 64 || (Pack32 && kSmemM == 32)) && kSmemN == 256) __ppu_barrier_sync_nocnt(0, 1); else __syncthreads();
    }

    template <class BlockShape, class FrgEngine, class FrgLayout, class TiledMma>
    CUTLASS_DEVICE void produce(
            BlockShape block_shape_mnk, uint32_t m_coord,
            cute::Tensor<FrgEngine, FrgLayout> const& accumulators,
            TiledMma tiled_mma, int thread_idx, char* smem,
            uint32_t valid_rows, uint32_t& sequence) {
        static_assert(kWarpPipeline);
        using namespace cute;

        SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem);
        constexpr int kSmemStageElements = cute::cosize_v<SmemLayout>;
        Tensor shared_accumulator = make_tensor(
            make_smem_ptr(storage.accumulator.data()), SmemLayout{});

        auto tiled_r2s = make_tiled_copy_C(CopyAtomR2S{}, tiled_mma);
        auto thread_r2s = tiled_r2s.get_thread_slice(thread_idx);
        Tensor register_accumulator = thread_r2s.retile_S(accumulators);

        auto subtile_shape = make_shape(
            size<0>(shared_accumulator), size<1>(shared_accumulator));
        Tensor identity = make_identity_tensor(
            make_shape(get<0>(block_shape_mnk), get<1>(block_shape_mnk)));
        Tensor divided_identity = flat_divide(identity, subtile_shape);

        constexpr int kSmemM = size<0>(shared_accumulator);
        const uint32_t tile_row = m_coord * get<0>(block_shape_mnk);

        CUTLASS_PRAGMA_UNROLL
        for (int step_m = 0; step_m < size<2>(divided_identity); ++step_m) {
            const uint32_t subtile_m_begin = tile_row + step_m * kSmemM;
            if (subtile_m_begin >= valid_rows) {
                break;
            }

            CUTLASS_PRAGMA_UNROLL
            for (int step_n = 0; step_n < size<3>(divided_identity); ++step_n) {
                const int smem_stage = sequence % kPipelineSlots;
                __ppu_barrier_sync(kFreeBarrier + smem_stage, scatter_pipeline::kCtaThreads);
                Tensor shared_accumulator_stage = make_tensor(
                    make_smem_ptr(storage.accumulator.data() +
                                  smem_stage * kSmemStageElements),
                    SmemLayout{});
                Tensor shared_r2s =
                    thread_r2s.partition_D(shared_accumulator_stage);

                CUTLASS_PRAGMA_UNROLL
                for (int pipe_m = 0; pipe_m < size<1>(shared_r2s); ++pipe_m) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int pipe_n = 0; pipe_n < size<2>(shared_r2s); ++pipe_n) {
                        const int mma_m =
                            step_m * size<1>(shared_r2s) + pipe_m;
                        const int mma_n =
                            step_n * size<2>(shared_r2s) + pipe_n;
                        auto fragment = register_accumulator(_, mma_m, mma_n);
                        auto converted = make_tensor<ElementD>(shape(fragment));
                        cutlass::NumericConverter<ElementD, ElementAccumulator,
                            cutlass::FloatRoundStyle::round_to_nearest> convert;
                        CUTLASS_PRAGMA_UNROLL
                        for (int i = 0; i < size(fragment); ++i)
                            converted(i) = convert(fragment(i));
                        copy(converted, shared_r2s(_, pipe_m, pipe_n));
                    }
                }

                __ppu_barrier_arrive(kReadyBarrier + smem_stage, scatter_pipeline::kCtaThreads, 0);
                ++sequence;
            }
        }
    }

    template <class ProblemShape, class BlockShape, class BlockCoord>
    CUTLASS_DEVICE void consume(ProblemShape problem_shape_mnkl,
            BlockShape block_shape_mnk, BlockCoord block_coord_mnkl,
            int thread_idx, char* smem, uint32_t offset_m,
            layout::SymBuffer<kWorldSize> const& scatter_buffer,
            uint32_t& sequence) {
        using namespace cute;
        static_assert(kWarpPipeline);
        constexpr int kSmemM = size<0>(SmemLayout{});
        constexpr int kSmemN = size<1>(SmemLayout{});
        const auto N = get<1>(problem_shape_mnkl);
        auto [m_coord, n_coord, k_coord, l_coord] = block_coord_mnkl;
        const uint32_t tile_row = m_coord * get<0>(block_shape_mnk);
        const uint32_t valid_rows = get<0>(problem_shape_mnkl);
        SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem);
        CUTLASS_PRAGMA_UNROLL
        for (int step_m = 0; step_m < get<0>(BlockShape{}) / kSmemM; ++step_m) {
            const uint32_t subtile_m_begin = tile_row + step_m * kSmemM;
            if (subtile_m_begin >= valid_rows) break;
            CUTLASS_PRAGMA_UNROLL
            for (int step_n = 0; step_n < get<1>(BlockShape{}) / kSmemN; ++step_n) {
                const int smem_stage = sequence % kPipelineSlots;
                __ppu_barrier_sync(kReadyBarrier + smem_stage, scatter_pipeline::kCtaThreads);
                Tensor shared_accumulator_stage = make_tensor(
                    make_smem_ptr(storage.accumulator.data() +
                        smem_stage * cosize_v<SmemLayout>), SmemLayout{});
                const uint32_t n_base = n_coord * get<1>(block_shape_mnk) + step_n * kSmemN;
                scatter_subtile<scatter_pipeline::kScatterThreads>(shared_accumulator_stage, N, thread_idx,
                    offset_m + subtile_m_begin, subtile_m_begin, valid_rows, n_base, scatter_buffer);
                // Free releases only local shared reuse. The final system fence
                // and owner notification still publish remote data to reduce.
                __ppu_barrier_arrive(kFreeBarrier + smem_stage, scatter_pipeline::kCtaThreads, 0);
                ++sequence;
            }
        }
    }

private:

    template <int kNumThreads, bool Full=false, class SharedTensor>
    CUTLASS_DEVICE void scatter_subtile(SharedTensor shared_accumulator_stage,
            int N, int thread_idx, uint32_t global_row, uint32_t subtile_m_begin,
            uint32_t valid_rows, uint32_t n_base,
            layout::SymBuffer<kWorldSize> const& scatter_buffer) {
        using namespace cute;
        constexpr int kSmemM = size<0>(SmemLayout{});
        constexpr int kSmemN = size<1>(SmemLayout{});
        constexpr int kVector = kSmemN / 32;
        constexpr int kRowsPerIteration = kNumThreads / 32;
        constexpr int kRowsPerSubtile = kSmemM / kRowsPerIteration;
        static_assert(kNumThreads % 32 == 0 && kSmemM % kRowsPerIteration == 0);
        static_assert(kRowsPerSubtile % 2 == 0 && (kVector == 4 || kVector == 8));
        if constexpr (!Full && kPacked && Pack32 && !kWarpPipeline &&
                      kSmemM==32 && kSmemN==256 && kNumThreads==256) {
            if (valid_rows >= subtile_m_begin && valid_rows-subtile_m_begin >= kSmemM) {
                scatter_subtile<kNumThreads,true>(shared_accumulator_stage, N, thread_idx,
                    global_row, subtile_m_begin, valid_rows, n_base, scatter_buffer);
                return;
            }
        }
        const int row_lane = thread_idx / 32;
        const int column = (thread_idx % 32) * kVector;
        auto* local_tile_base = scatter_buffer.template get_base_ptr<__ppu_bfloat16*>() + (kAddress ? (uint64_t(n_base/256)*256*route_slots+n_base%256) : n_base);
#if DG_MEGAMOE_PREFILL_L2_PACK_COLUMNS
        static_assert(kPacked && kNumThreads == 512 && kWorldSize == 8 && !kWaitScatterPair);
        // Each warp consumes four complete rows, including initialized padding.
        // Start all local reads before resolving the route or waiting on a store.
        uint4 data[kRowsPerSubtile];
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kRowsPerSubtile; ++i)
            data[i] = *reinterpret_cast<const uint4*>(
                &shared_accumulator_stage(row_lane + i * kRowsPerIteration, column));

        // stage_route cached one row offset per lane. The bulk instruction
        // takes a single row base per warp and supplies the lane displacement.
        const unsigned first = (subtile_m_begin % 256) / kRowsPerIteration;
        const uint64_t peer = warp_routes + reinterpret_cast<uint64_t>(local_tile_base);
        uint64_t address[kRowsPerSubtile];
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kRowsPerSubtile; ++i) {
            const uint32_t lo = __shfl_sync(0xffffffffu, uint32_t(peer), first + i);
            const uint32_t hi = __shfl_sync(0xffffffffu, uint32_t(peer >> 32), first + i);
            address[i] = (uint64_t(__ppu_read_firstlane(hi)) << 32) | __ppu_read_firstlane(lo);
        }
        const unsigned row = __ppu_read_firstlane(row_lane);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kRowsPerSubtile; ++i) {
            if (subtile_m_begin + row + i * kRowsPerIteration >= valid_rows) continue;
            auto* dst = reinterpret_cast<__ppu_bfloat16*>(address[i] & ~uint64_t(1));
            if (address[i] & 1u)
                __ppu_remote_store_bulk_ncp_b32x4(dst, data[i]);
            else
                __ppu_global_stbl_bulk_b32x4(dst, data[i]);
        }
        return;
#endif
        using Route=std::conditional_t<kAddress,uint64_t,layout::TokenSrcMetadata>;
        Route metadata[kRowsPerSubtile];
        constexpr bool kPrecompute = DG_MEGAMOE_SCATTER_PRECOMPUTE_ADDR && kAddress && kRowsPerSubtile <= 32;
        if constexpr (kPrecompute) {
            // Each lane owns one row address. The low bit tags remote writes.
            const unsigned lane = thread_idx % 32;
            const unsigned row = row_lane + lane * kRowsPerIteration;
            uint64_t address = 0;
            unsigned first_lane = 0;
            if (cached && kPacked && (kSmemM == 32 || kSmemM == 64) && kSmemN == 256) {
                address = warp_routes;
                first_lane = (subtile_m_begin % (4 * kSmemM)) / kRowsPerIteration;
            } else if (lane < kRowsPerSubtile && (Full || subtile_m_begin + row < valid_rows)) {
                address = reinterpret_cast<const uint64_t*>(params_.src_info)[global_row + row];
            }
            if (!absolute_routes)
                address += reinterpret_cast<uint64_t>(local_tile_base);
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < kRowsPerSubtile; ++i) {
                const auto lo = __shfl_sync(0xffffffffu, uint32_t(address), first_lane + i);
                const auto hi = __shfl_sync(0xffffffffu, uint32_t(address >> 32), first_lane + i);
                metadata[i] = (uint64_t(hi) << 32) | lo;
            }
        } else {
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < kRowsPerSubtile; ++i) {
                const uint32_t row = row_lane + i * kRowsPerIteration;
                // Compact metadata has no padding after the last expert.
                // Mask the load itself, not only the later scatter store.
                metadata[i] = {};
                if (Full || subtile_m_begin + row < valid_rows) {
                    if constexpr(kAddress && kPacked && (kSmemM==32 || kSmemM==64) && kSmemN==256){
                        if(cached){
                            unsigned lane=((subtile_m_begin % (4*kSmemM))/kRowsPerIteration)+i;
                            metadata[i]=uint64_t(__shfl_sync(0xffffffffu,uint32_t(warp_routes),lane)) |
                                (uint64_t(__shfl_sync(0xffffffffu,uint32_t(warp_routes>>32),lane))<<32);
                        }else metadata[i] = reinterpret_cast<const Route*>(params_.src_info)[global_row+row];
                    }else metadata[i] = reinterpret_cast<const Route*>(params_.src_info)[global_row+row];
                }
            }
        }

        CUTLASS_PRAGMA_UNROLL
        for (int row_base = 0; row_base < kSmemM;
             row_base += 2 * kRowsPerIteration) {
            const int rows[2] = {
                row_lane + row_base,
                row_lane + row_base + kRowsPerIteration};
            const Route infos[2] = {
                metadata[row_base / kRowsPerIteration],
                metadata[(row_base + kRowsPerIteration) /
                         kRowsPerIteration]};

            bool pending_remote = false;
            CUTLASS_PRAGMA_UNROLL
            for (int pair = 0; pair < 2; ++pair) {
                const int row = rows[pair];
                const Route token_info = infos[pair];
                const uint32_t expert_row = subtile_m_begin + row;
                bool local; if constexpr(kAddress) local=(token_info & 1u)==0; else local=token_info.rank_idx==scatter_buffer.rank_idx;
                if (Full || (row < kSmemM && expert_row < valid_rows)) {
                    __ppu_bfloat16* destination;
                    if constexpr(kAddress) {
                      if(kPrecompute || absolute_routes) destination=reinterpret_cast<__ppu_bfloat16*>(token_info & ~uint64_t(1))+column;
                      else destination=reinterpret_cast<__ppu_bfloat16*>(uint64_t(local_tile_base)+(token_info & ~uint64_t(1)))+column;
                    } else {
                    destination=scatter_buffer.map(local_tile_base,token_info.rank_idx);
                    if constexpr (kWideScatterOffset) {
                        destination +=
                            (static_cast<uint64_t>(token_info.topk_idx) *
                                 params_.token_capacity +
                             token_info.token_idx) * N + column;
                    } else {
                        destination +=
                            (token_info.topk_idx *
                                 params_.token_capacity +
                             token_info.token_idx) * N + column;
                    }

                    }
                    const auto* source = &shared_accumulator_stage(row, column);
                    if constexpr (kVector == 8) {
                        union {
                            __ppu_bfloat162 bf16[4];
                            int4 packed;
                        } value;
                        if constexpr (kWarpPipeline || kPacked) {
                            value.packed = *reinterpret_cast<const int4*>(source);
                        } else {
                            const float4 low = reinterpret_cast<const float4*>(source)[0];
                            const float4 high = reinterpret_cast<const float4*>(source)[1];
                            value.bf16[0] = __floats2bfloat162_rn(low.x, low.y);
                            value.bf16[1] = __floats2bfloat162_rn(low.z, low.w);
                            value.bf16[2] = __floats2bfloat162_rn(high.x, high.y);
                            value.bf16[3] = __floats2bfloat162_rn(high.z, high.w);
                        }
                        if(local && LocalBulkRows){
                            __ppu_global_stbl_bulk_b32x4(destination,*reinterpret_cast<uint4*>(&value.packed));
                        }else if (local) {
                            asm volatile(
                                "ppu.st.global.bl.v4.b32 [%0], {%1, %2, %3, %4};"
                                :: "l"(destination), "r"(value.packed.x),
                                   "r"(value.packed.y), "r"(value.packed.z),
                                   "r"(value.packed.w) : "memory");
                        } else {
                            if(cached)__ppu_remote_store_bulk_ncp_b32x4(destination,*reinterpret_cast<uint4*>(&value.packed));else __ppu_remote_store_bulk_volatile_b32x4(
                                reinterpret_cast<volatile void*>(destination),
                                *reinterpret_cast<uint4*>(&value.packed));
                        }
                    } else {
                        const float4 values = *reinterpret_cast<const float4*>(source);
                        const __ppu_bfloat162 low =
                            __floats2bfloat162_rn(values.x, values.y);
                        const __ppu_bfloat162 high =
                            __floats2bfloat162_rn(values.z, values.w);
                        const int2 packed = {
                            *reinterpret_cast<const int32_t*>(&low),
                            *reinterpret_cast<const int32_t*>(&high)};
                        asm volatile(
                            "ppu.st.global.bl.v2.b32 [%0], {%1, %2};"
                            :: "l"(destination), "r"(packed.x),
                               "r"(packed.y) : "memory");
                    }
                    if constexpr (kWaitScatterPair)
                        pending_remote |= !local;
                }
            }
            // Opt-in pacing applies to every remote row pair, independent of EP or tile width.
            if constexpr (kWaitScatterPair) {
                if (pending_remote)
                    __ppu_wait_remote_vstcnt(0);
            }
        }
    }

    Params params_;
    ThreadEpilogueOp epilogue_op_;
};

}  // namespace deep_gemm::epilogue

#ifndef DG_MEGAMOE_OWNER_MODE
#define DG_MEGAMOE_OWNER_MODE 0
#endif

#ifndef DG_MEGAMOE_OWNER_READER_OPT
#define DG_MEGAMOE_OWNER_READER_OPT 1
#endif

namespace deep_gemm {

template <bool kBulkRemote>
__device__ __forceinline__ int4 moe_reduce_load(
        const __ppu_bfloat16* source, bool remote) {
    if constexpr (kBulkRemote) {
        if (remote) {
            const uint4 bulk = __ppu_global_ldbl_bulk_b32x4(source);
            return *reinterpret_cast<const int4*>(&bulk);
        }
    }
    return __ldbl(reinterpret_cast<const int4*>(source));
}

#if DG_MEGAMOE_PREFILL_L2_PACK_COLUMNS == 2
// An all-natural scratch can be read in bulk. Its four words per lane
// match the FP8 projection, which is kept in the original register order.
// Mixed writers and outputs without 512-byte alignment need natural columns.
template <bool Packed>
__device__ __forceinline__ int4 load_prefill_shared(const __ppu_bfloat16* ptr, int lane) {
    if constexpr (Packed)
        return __ldg(reinterpret_cast<const int4*>(ptr));
    const int slot = (lane % 8) * 4 + lane / 8;
    int4 v = __ldg(reinterpret_cast<const int4*>(ptr - lane * 8) + slot);
    auto exchange = [&](int& a, int& b, int bit) {
        const bool hi = lane & bit;
        const int x = __shfl_xor_sync(0xffffffffu, hi ? a : b, bit);
        a = hi ? x : a;
        b = hi ? b : x;
    };
    exchange(v.x, v.y, 8);
    exchange(v.z, v.w, 8);
    exchange(v.x, v.z, 16);
    exchange(v.y, v.w, 16);
    return v;
}
#endif

template <bool kCheckInvalid, bool kOutputAligned, int kTopK, int kHidden, bool kBulkRemote,
          int kThreads, int kColumnSplits = 1, bool Blocked=false, int Active=kTopK, bool CheckLast=false, bool ColumnOpt=false,
          bool HasShared=false, bool PackedColumns=false>
__device__ __forceinline__ void moe_reduce_token(
        const __ppu_bfloat16* __restrict__ input,
        __ppu_bfloat16* __restrict__ output,
        const int64_t (&slots)[kTopK], const float (&weights)[kTopK],
        const bool (&remote_slots)[kTopK], int token, int column_part, unsigned int reduce_thread,
        const __ppu_bfloat16* shared_output = nullptr, uint32_t shared_rows = 0) {
    constexpr int kVector = sizeof(int4) / sizeof(__ppu_bfloat16);
    constexpr int kStride = kThreads * kVector;
    constexpr int kColumns = kHidden / kColumnSplits;
    auto load_shared = [&](int column) {
        const auto* ptr = shared_output + static_cast<int64_t>(token) * kHidden + column;
#if DG_MEGAMOE_PREFILL_L2_PACK_COLUMNS == 2
        static_assert(kColumns % 256 == 0);
        return load_prefill_shared<PackedColumns>(ptr, reduce_thread % 32);
#else
        return __ldg(reinterpret_cast<const int4*>(ptr));
#endif
    };
    auto store_output = [&](int column, int4 value) {
        auto* dst = output + static_cast<int64_t>(token) * kHidden + column;
        if constexpr (PackedColumns) {
            // Restore natural order in the final store, after weighting all slots.
            __ppu_global_store_bulk_b32x4(dst, *reinterpret_cast<uint4*>(&value));
        } else {
            tix::store_bf16x8<kOutputAligned>(dst, value);
        }
    };
    if constexpr(ColumnOpt && Blocked && kThreads==128 && kColumnSplits==1 && kHidden==5120 && !kCheckInvalid) {
        #pragma unroll
        for(int nth=0;nth<5;++nth) {
            const int column=nth*kStride+reduce_thread*kVector;
        int4 inputs[kTopK];
        // The fused GEMM grid has fewer resident warps. Overlap TopK
        // reads before consuming them, preserving the original sum order.
        #pragma unroll
        for (int index = 0; index < Active; ++index) {
            if constexpr (CheckLast) { if (index==kTopK-1 && slots[index]<0) continue; }
            if constexpr (kCheckInvalid) {
                if (slots[index] < 0) continue;
            }
            inputs[index] = moe_reduce_load<kBulkRemote>(
                input + (Blocked ? int64_t(token)*kTopK*kHidden+((column/256)*kTopK+index)*256+column%256 : slots[index]*kHidden+column), remote_slots[index]);
        }
        float accumulator[kVector] = {0.0f};
        if constexpr (HasShared) {
            if (static_cast<uint32_t>(token) < shared_rows) {
                const int4 packed = load_shared(column);
                const auto* values = reinterpret_cast<const __ppu_bfloat16*>(&packed);
                #pragma unroll
                for (int lane = 0; lane < kVector; ++lane)
                    accumulator[lane] = __bfloat162float(values[lane]);
            }
        }
        #pragma unroll
        for (int index = 0; index < Active; ++index) {
            if constexpr (CheckLast) { if (index==kTopK-1 && slots[index]<0) continue; }
            if constexpr (kCheckInvalid) {
                if (slots[index] < 0) continue;
            }
            const int4 packed = inputs[index];
            const auto* values = reinterpret_cast<const __ppu_bfloat16*>(&packed);
            #pragma unroll
            for (int lane = 0; lane < kVector; ++lane) {
                accumulator[lane] += __bfloat162float(values[lane]) * weights[index];
            }
        }
        int4 packed_output;
        auto* pairs = reinterpret_cast<__ppu_bfloat162*>(&packed_output);
        #pragma unroll
        for (int pair = 0; pair < kVector / 2; ++pair) {
            pairs[pair] = __floats2bfloat162_rn(
                accumulator[2 * pair], accumulator[2 * pair + 1]);
        }
        store_output(column, packed_output);
        }
        return;
    }
    for (int column = column_part * kColumns + reduce_thread * kVector;
         column < (column_part + 1) * kColumns; column += kStride) {
        int4 inputs[kTopK];
        // The fused GEMM grid has fewer resident warps. Overlap TopK
        // reads before consuming them, preserving the original sum order.
        #pragma unroll
        for (int index = 0; index < Active; ++index) {
            if constexpr (CheckLast) { if (index==kTopK-1 && slots[index]<0) continue; }
            if constexpr (kCheckInvalid) {
                if (slots[index] < 0) continue;
            }
            inputs[index] = moe_reduce_load<kBulkRemote>(
                input + (Blocked ? int64_t(token)*kTopK*kHidden+((column/256)*kTopK+index)*256+column%256 : slots[index]*kHidden+column), remote_slots[index]);
        }
        float accumulator[kVector] = {0.0f};
        if constexpr (HasShared) {
            if (static_cast<uint32_t>(token) < shared_rows) {
                const int4 packed = load_shared(column);
                const auto* values = reinterpret_cast<const __ppu_bfloat16*>(&packed);
                #pragma unroll
                for (int lane = 0; lane < kVector; ++lane)
                    accumulator[lane] = __bfloat162float(values[lane]);
            }
        }
        #pragma unroll
        for (int index = 0; index < Active; ++index) {
            if constexpr (CheckLast) { if (index==kTopK-1 && slots[index]<0) continue; }
            if constexpr (kCheckInvalid) {
                if (slots[index] < 0) continue;
            }
            const int4 packed = inputs[index];
            const auto* values = reinterpret_cast<const __ppu_bfloat16*>(&packed);
            #pragma unroll
            for (int lane = 0; lane < kVector; ++lane) {
                accumulator[lane] += __bfloat162float(values[lane]) * weights[index];
            }
        }
        int4 packed_output;
        auto* pairs = reinterpret_cast<__ppu_bfloat162*>(&packed_output);
        #pragma unroll
        for (int pair = 0; pair < kVector / 2; ++pair) {
            pairs[pair] = __floats2bfloat162_rn(
                accumulator[2 * pair], accumulator[2 * pair + 1]);
        }
        store_output(column, packed_output);
    }
}

// GEMM2 scatter completes peer synchronization before this weighted reduction.
template <bool kOutputAligned, int kTopK, int kHidden, bool kBulkRemote, int kThreads, int kColumnSplits = 1, bool Blocked=false,bool LocalBulkRows=false,bool AllBulkRows=false, bool HasShared=false>
__device__ __forceinline__ void moe_reduce_impl(
        const __ppu_bfloat16* __restrict__ input,
        const int64_t* __restrict__ topk_indices,
        const float* __restrict__ topk_weights,
        __ppu_bfloat16* __restrict__ output,
        int max_m, int local_experts, int rank_idx, int token, int column_part, uint64_t writer_mask, unsigned int reduce_thread,
        const __ppu_bfloat16* shared_output = nullptr, uint32_t shared_rows = 0) {
    static_assert(kThreads % 32 == 0);
    static_assert(kHidden % kColumnSplits == 0 && (kHidden / kColumnSplits) % 256 == 0,
                  "each column split must contain complete 256-element warp rows");
    int64_t slots[kTopK];
    float weights[kTopK];
    bool remote_slots[kTopK];
    if constexpr(AllBulkRows && Blocked && kTopK==6 && kHidden==5120) {
        // When every writer uses the same encoding, reduction only needs slot validity and weight.
        unsigned lane=threadIdx.x%32;
        int id=-1;
        if(lane<kTopK)id=int(__ldg(topk_indices+int64_t(token)*kTopK+lane));
        const unsigned valid=__ballot_sync(0xffffffffu,id>=0)&63;

        #pragma unroll
        for(int j=0;j<kTopK;++j){
            slots[j]=(valid&(1u<<j)) ? 0 : -1;
            remote_slots[j]=true;
            weights[j]=__ldg(topk_weights+int64_t(token)*6+j);
        }
        constexpr bool packed = DG_MEGAMOE_PREFILL_L2_PACK_COLUMNS == 2;
        if(valid==63){
            moe_reduce_token<false,kOutputAligned,kTopK,kHidden,kBulkRemote,kThreads,kColumnSplits,Blocked,kTopK,false,true,HasShared,packed>(
                input,output,slots,weights,remote_slots,token,column_part,reduce_thread,shared_output,shared_rows);
        }else if(valid==31){
            moe_reduce_token<false,kOutputAligned,kTopK,kHidden,kBulkRemote,kThreads,kColumnSplits,Blocked,5,false,true,HasShared,packed>(
                input,output,slots,weights,remote_slots,token,column_part,reduce_thread,shared_output,shared_rows);
        }else{
            moe_reduce_token<true,kOutputAligned,kTopK,kHidden,kBulkRemote,kThreads,kColumnSplits,Blocked,kTopK,false,false,HasShared,packed>(
                input,output,slots,weights,remote_slots,token,column_part,reduce_thread,shared_output,shared_rows);
        }
        return;
    }
    bool all_valid = true;
    // Expert IDs are contiguous within each rank. Reuse the local interval
    // across TopK instead of dividing every expert ID by local_experts.
    const int local_expert_begin = rank_idx * local_experts;
    const int local_expert_end = local_expert_begin + local_experts;
    // Publication validates each int64 route before storing an in-range ID or -1.
    int32_t expert_ids[kTopK];
    bool metadata_valid = true, prefix_valid = true;
    #pragma unroll
    for (int index = 0; index < kTopK; ++index) {
        expert_ids[index] = static_cast<int32_t>(__ldg(topk_indices + token * kTopK + index));
        metadata_valid &= expert_ids[index] >= 0;
        if(index<kTopK-1) prefix_valid &= expert_ids[index]>=0;
    }
    if (metadata_valid) {
        // The common all-valid path has no per-slot load dependency on
        // validity, allowing route and weight metadata reads to overlap.
        #pragma unroll
        for (int index = 0; index < kTopK; ++index) {
            slots[index] = index * static_cast<int64_t>(max_m) + token;
            weights[index] = __ldg(topk_weights + token * kTopK + index);
            remote_slots[index] = kBulkRemote &&
                (LocalBulkRows || expert_ids[index] < local_expert_begin || expert_ids[index] >= local_expert_end);
#if DG_MEGAMOE_OWNER_MODE
#if DG_MEGAMOE_OWNER_READER_OPT
            // Uniform all-bulk launches need no per-route owner calculation.
            if (writer_mask != UINT64_MAX && remote_slots[index])
#endif
                remote_slots[index] &= ((writer_mask >> (expert_ids[index] / local_experts)) & 1) != 0;
#endif
        }
        if constexpr(AllBulkRows){
            #pragma unroll
            for(int i=0;i<kTopK;++i)remote_slots[i]=true;
        }
        moe_reduce_token<false, kOutputAligned, kTopK, kHidden, kBulkRemote, kThreads, kColumnSplits, Blocked, kTopK, false, false, HasShared>(
            input, output, slots, weights, remote_slots, token, column_part, reduce_thread, shared_output, shared_rows);
        return;
    }
    if constexpr (Blocked && kTopK==6 && kHidden==5120) {
    if (prefix_valid) {
        // The common all-valid path has no per-slot load dependency on
        // validity, allowing route and weight metadata reads to overlap.
        #pragma unroll
        for (int index = 0; index < kTopK-1; ++index) {
            slots[index] = index * static_cast<int64_t>(max_m) + token;
            weights[index] = __ldg(topk_weights + token * kTopK + index);
            remote_slots[index] = kBulkRemote &&
                (LocalBulkRows || expert_ids[index] < local_expert_begin || expert_ids[index] >= local_expert_end);
#if DG_MEGAMOE_OWNER_MODE
#if DG_MEGAMOE_OWNER_READER_OPT
            // Uniform all-bulk launches need no per-route owner calculation.
            if (writer_mask != UINT64_MAX && remote_slots[index])
#endif
                remote_slots[index] &= ((writer_mask >> (expert_ids[index] / local_experts)) & 1) != 0;
#endif
        }
        if constexpr(AllBulkRows){
            #pragma unroll
            for(int i=0;i<kTopK;++i)remote_slots[i]=true;
        }
        moe_reduce_token<false, kOutputAligned, kTopK, kHidden, kBulkRemote, kThreads, kColumnSplits, Blocked, kTopK-1, false, false, HasShared>(
            input, output, slots, weights, remote_slots, token, column_part, reduce_thread, shared_output, shared_rows);
        return;
    }
    }
    #pragma unroll
    for (int index = 0; index < kTopK; ++index) {
        const int32_t expert = static_cast<int32_t>(
            __ldg(topk_indices + token * kTopK + index));
        const bool valid = expert >= 0;
        all_valid &= valid;
        if constexpr (kBulkRemote) {
            remote_slots[index] = valid &&
                (LocalBulkRows || expert < local_expert_begin || expert >= local_expert_end);
        } else {
            remote_slots[index] = false;
        }
#if DG_MEGAMOE_OWNER_MODE
#if DG_MEGAMOE_OWNER_READER_OPT
        if (writer_mask != UINT64_MAX && remote_slots[index])
#else
        if (valid)
#endif
            remote_slots[index] &= ((writer_mask >> (expert / local_experts)) & 1) != 0;
#endif
        slots[index] = valid
            ? index * static_cast<int64_t>(max_m) + token
            : -1;
        weights[index] = valid
            ? __ldg(topk_weights + token * kTopK + index)
            : 0.0f;
    }

    // Skip invalid slots before loading scatter data, even when their weight is zero.
    if (all_valid) {
        if constexpr(AllBulkRows){
            #pragma unroll
            for(int i=0;i<kTopK;++i)remote_slots[i]=true;
        }
        moe_reduce_token<false, kOutputAligned, kTopK, kHidden, kBulkRemote, kThreads, kColumnSplits, Blocked, kTopK, false, false, HasShared>(
            input, output, slots, weights, remote_slots, token, column_part, reduce_thread, shared_output, shared_rows);
    } else {
        if constexpr(AllBulkRows){
            #pragma unroll
            for(int i=0;i<kTopK;++i)remote_slots[i]=true;
        }
        moe_reduce_token<true, kOutputAligned, kTopK, kHidden, kBulkRemote, kThreads, kColumnSplits, Blocked, kTopK, false, false, HasShared>(
            input, output, slots, weights, remote_slots, token, column_part, reduce_thread, shared_output, shared_rows);
    }
}

// Distribute token/column tasks across warp-aligned groups for every operand type.
template <bool kOutputAligned, int kTopK, int kHidden, int kCtaThreads,
          int kColumnSplits = 1, int kReduceGroupThreads = 0, bool Blocked=false,bool LocalBulkRows=false, bool HasShared=false>
__device__ __forceinline__ void moe_reduce_dispatch(
        const __ppu_bfloat16* input, const int64_t* ids, const float* weights,
        __ppu_bfloat16* output, int token_capacity, int local_experts, int rank_idx,
        int tokens, uint64_t writer_mask,
        const __ppu_bfloat16* shared_output = nullptr, uint32_t shared_rows = 0) {
    constexpr int kReduceThreads = kReduceGroupThreads > 0 ? kReduceGroupThreads : kCtaThreads;
    static_assert(kReduceThreads % 32 == 0 && kCtaThreads % kReduceThreads == 0);
    constexpr int kTokenGroups = kCtaThreads / kReduceThreads;
    unsigned int reduce_thread = threadIdx.x;
    int token_group = 0;
    if constexpr (kReduceGroupThreads > 0) {
        reduce_thread = threadIdx.x % kReduceThreads;
        // Group boundaries are warp-aligned; keep token metadata and owner decisions scalar.
        token_group = __ppu_read_firstlane(threadIdx.x / kReduceThreads);
    }
    if (kColumnSplits == 1 || reduce_thread * 8 < kHidden / kColumnSplits) {
        for (int work = blockIdx.x * kTokenGroups + token_group;
             work < tokens * kColumnSplits; work += gridDim.x * kTokenGroups) {
#if DG_MEGAMOE_PREFILL_L2_PACK_COLUMNS
            // Only the low eight bits represent peers. Mixed launches must
            // retain the existing per-slot selection of bulk vs. normal reads.
            constexpr bool packed = DG_MEGAMOE_PREFILL_L2_PACK_COLUMNS == 2;
            const bool aligned = (reinterpret_cast<uint64_t>(output) & 511u) == 0;
            if ((writer_mask & 0xffu) == 0 && (!packed || aligned)) {
                moe_reduce_impl<kOutputAligned, kTopK, kHidden, packed, kReduceThreads,
                                kColumnSplits, Blocked, false, true, HasShared>(
                    input, ids, weights, output, token_capacity, local_experts, rank_idx,
                    work / kColumnSplits, work % kColumnSplits, writer_mask, reduce_thread,
                    shared_output, shared_rows);
                continue;
            }
#endif
            if constexpr(LocalBulkRows) if(writer_mask==UINT64_MAX) {
            moe_reduce_impl<kOutputAligned, kTopK, kHidden, true, kReduceThreads, kColumnSplits, Blocked,true,true,HasShared>(
                input,
                ids, weights, output,
                token_capacity, local_experts,
                rank_idx, work / kColumnSplits, work % kColumnSplits, writer_mask, reduce_thread,
                shared_output, shared_rows);
                continue;
            }
            moe_reduce_impl<kOutputAligned, kTopK, kHidden, true, kReduceThreads, kColumnSplits, Blocked,LocalBulkRows,false,HasShared>(
                input,
                ids, weights, output,
                token_capacity, local_experts,
                rank_idx, work / kColumnSplits, work % kColumnSplits, writer_mask, reduce_thread,
                shared_output, shared_rows);
        }
    }
}

}  // namespace deep_gemm
