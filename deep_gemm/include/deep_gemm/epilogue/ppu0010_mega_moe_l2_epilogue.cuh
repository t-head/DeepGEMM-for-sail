#pragma once

#include <cstdint>
#include <type_traits>

#include <cutlass/cutlass.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/config/gemm_operands.hpp>
#include <cute/tensor.hpp>
#include <deep_gemm/common/api_builtin.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/tix/ld_st.cuh>
#include <hggc.h>
#include <hggc_bf16.h>

// Linear2 output: scatter expert results, then reduce TopK contributions after rank synchronization.
namespace deep_gemm::epilogue {

// Permute whole 256-column BF16 panels within a token/slot. All ranks
// must use the same mask, including mixed BN128 and BN256 writers.
inline constexpr unsigned kTokenPanelCols = 256;
// XOR only within complete groups of four or two panels. An unpaired
// panel requires identity mapping. Never select by rank-local tile or M.
template <int Hidden>
inline constexpr unsigned kTokenPanelMask =
    Hidden % (4 * kTokenPanelCols) == 0 ? 3u :
    Hidden % (2 * kTokenPanelCols) == 0 ? 1u : 0u;

// Scatter and Reduce address the same 256-column BF16 panels.
// Only permute complete 64-token groups. Capacity can exceed live tokens.
template <int TopK, unsigned Mask, class Offset>
CUTLASS_HOST_DEVICE constexpr Offset scatter_offset(
        uint32_t token, Offset slot_token, uint32_t column, uint32_t capacity, uint32_t hidden) {
    if constexpr (Mask == 0) {
        return slot_token * hidden + column;
    } else {
        static_assert(TopK > 0);
        const uint32_t row_xor = token < (capacity & ~63u) ? (token >> 6) & 63u : 0u;
        const Offset row = slot_token - token + (token ^ row_xor);
        // Use logical token bits to permute panels, independent of expert and writer.
        const uint32_t mix = (token * 0x9e3779b9u) >> (Mask == 1 ? 31 : 30);
        const uint32_t panel = (column / kTokenPanelCols) ^ mix;
        // Interleave panels in groups of Mask+1 at the row, keeping vector lanes contiguous.
        const Offset index = Offset(panel & ~Mask) * TopK * capacity + row * (Mask + 1) + (panel & Mask);
        return index * kTokenPanelCols + column % kTokenPanelCols;
    }
}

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
    int kScatterWaitKiB = 0, unsigned kPanelMask = 0, int kSlabStrideBytes = 0,
    bool kEarlyRoute = false, int kScatterTopK = 0, bool kDeferScatterStores = false>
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
    static_assert(!kWarpPipeline ||
                  (cute::size<0>(SmemLayout{}) == 32 && cute::size<1>(SmemLayout{}) == 256),
                  "warp pipeline uses complete 32x256 BF16 subtiles");

    struct SharedStorage {
        cute::array_aligned<ElementD,
                            (kWarpPipeline ? kPipelineSlots : 2) * cute::cosize_v<SmemLayout>> accumulator;
    };

    struct Arguments {
        typename ThreadEpilogueOp::Params thread{};
        layout::TokenSrcMetadata const* src_info = nullptr;
        int32_t const* masked_m = nullptr;
        uint32_t token_capacity = 0;
    };

    using Params = Arguments;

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
            layout::SymBuffer<kWorldSize> const& scatter_buffer, layout::TokenSrcMetadata route = {},
            char* smem_slab1 = nullptr) {
        static_assert(!kWarpPipeline, "use produce/consume for warp pipeline");
        using namespace cute;

        const auto N = get<1>(problem_shape_mnkl);
        auto [m_coord, n_coord, k_coord, l_coord] = block_coord_mnkl;
        (void)k_coord;
        (void)l_coord;

        constexpr int kSlabBytes = cute::cosize_v<SmemLayout> * sizeof(ElementD);
        constexpr int stride = kSlabStrideBytes ? kSlabStrideBytes : kSlabBytes;
        static_assert(stride >= kSlabBytes && stride % 16 == 0);
        auto slab = [&](int stage) {
            char* ptr = (stage && smem_slab1 != nullptr) ? smem_slab1 : (smem + stage * stride);
            return make_tensor(make_smem_ptr(reinterpret_cast<ElementD*>(ptr)), SmemLayout{});
        };
        Tensor shared_accumulator = slab(0);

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
        // Protect local slab reuse. scatter_release drains the stores before notifying peers.
        auto sync_slab = [] {
            if constexpr (kDeferScatterStores)
                __ppu_barrier_sync(0, kNumThreads, 1);
            else
                __syncthreads();
        };
        const uint32_t tile_row = m_coord * get<0>(block_shape_mnk);
        const uint32_t block_row = offset_m + tile_row;
        const uint32_t valid_rows = get<0>(problem_shape_mnkl);

        CUTLASS_PRAGMA_UNROLL
        for (int step_m = 0; step_m < size<2>(divided_identity); ++step_m) {
            const uint32_t subtile_m_begin = tile_row + step_m * kSmemM;
            if (subtile_m_begin >= valid_rows) {
                break;
            }

            CUTLASS_PRAGMA_UNROLL
            for (int step_n = 0; step_n < size<3>(divided_identity); ++step_n) {
                const int smem_stage =
                    (step_m * int(size<3>(divided_identity)) + step_n) & 1;
                Tensor shared_accumulator_stage = slab(smem_stage);
                Tensor shared_r2s =
                    thread_r2s.partition_D(shared_accumulator_stage);
                const uint32_t n_base =
                    n_coord * get<1>(block_shape_mnk) + step_n * kSmemN;

                stage_subtile(register_accumulator, shared_r2s, step_m, step_n);
                sync_slab();

                scatter_subtile<kNumThreads>(shared_accumulator_stage, N,
                    thread_idx, block_row + step_m * kSmemM, subtile_m_begin,
                    valid_rows, n_base, scatter_buffer, route, step_m * kSmemM / (kNumThreads / 32));

            }
        }
        // Alternating buffers remove subtile read/write hazards, but the next
        // persistent GEMM tile still reuses this storage for its mainloop.
        sync_slab();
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

                stage_subtile(register_accumulator, shared_r2s, step_m, step_n);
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
    // Both FP4 and INT8 supply scaled FP32 fragments. Round once before staging.
    template <class Fragment, class SharedTensor>
    CUTLASS_DEVICE static void stage_subtile(const Fragment& register_accumulator,
                                            SharedTensor& shared_r2s, int step_m, int step_n) {
        using namespace cute;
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
    }

    template <int kNumThreads, class SharedTensor>
    CUTLASS_DEVICE void scatter_subtile(SharedTensor shared_accumulator_stage,
            int N, int thread_idx, uint32_t global_row, uint32_t subtile_m_begin,
            uint32_t valid_rows, uint32_t n_base,
            layout::SymBuffer<kWorldSize> const& scatter_buffer,
            layout::TokenSrcMetadata route = {}, int first_lane = 0) {
        using namespace cute;
        constexpr int kSmemM = size<0>(SmemLayout{});
        constexpr int kSmemN = size<1>(SmemLayout{});
        constexpr int kVector = kSmemN / 32;
        constexpr int kRowsPerIteration = kNumThreads / 32;
        constexpr int kRowsPerSubtile = kSmemM / kRowsPerIteration;
        static_assert(kNumThreads % 32 == 0 && kSmemM % kRowsPerIteration == 0);
        static_assert(kRowsPerSubtile % 2 == 0 && (kVector == 4 || kVector == 8));
        static_assert(kPanelMask == 0 || kTokenPanelCols % kSmemN == 0,
                      "scatter subtiles must not straddle XOR panels");
        const int row_lane = thread_idx / 32;
        const int column = (thread_idx % 32) * kVector;
        auto* local_base = scatter_buffer.template get_base_ptr<__ppu_bfloat16*>();
#if defined(DG_MEGAMOE_FP4_DECODE)
        // Each lane already owns the route for one row. Resolve its full
        // destination once, then broadcast it when that row is scattered.
        constexpr bool tagged = kEarlyRoute && !kWideScatterOffset && kSmemN == kTokenPanelCols;
#else
        constexpr bool tagged = false;
#endif
        uint64_t address = 0;
        if constexpr (tagged) {
            const uint32_t slot = route.topk_idx * params_.token_capacity + route.token_idx;
            const uint32_t index = scatter_offset<kScatterTopK, kPanelMask>(
                route.token_idx, slot, n_base, params_.token_capacity, N);
            // Both local and remote bases are aligned. Carry the store kind in bit 0.
            address = reinterpret_cast<uint64_t>(scatter_buffer.map(local_base, route.rank_idx) + index)
                    | (route.rank_idx != scatter_buffer.rank_idx);
        }
        uint64_t pointers[kRowsPerSubtile];
        layout::TokenSrcMetadata metadata[kRowsPerSubtile];
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kRowsPerSubtile; ++i) {
            const uint32_t row = row_lane + i * kRowsPerIteration;
            // Compact metadata has no padding after the last expert.
            // Mask the load itself, not only the later scatter store.
            metadata[i] = {};
            if constexpr (tagged) {
                const uint32_t lo = __shfl_sync(0xffffffffu, uint32_t(address), first_lane + i);
                const uint32_t hi = __shfl_sync(0xffffffffu, uint32_t(address >> 32), first_lane + i);
                pointers[i] = (uint64_t(hi) << 32) | lo;
            } else if constexpr (kEarlyRoute) {
                const int lane = first_lane + i;
                metadata[i].rank_idx = __shfl_sync(0xffffffffu, route.rank_idx, lane);
                metadata[i].token_idx = __shfl_sync(0xffffffffu, route.token_idx, lane);
                metadata[i].topk_idx = __shfl_sync(0xffffffffu, route.topk_idx, lane);
            } else if (subtile_m_begin + row < valid_rows) {
                metadata[i] = params_.src_info[global_row + row];
            }
        }

        // Bound each warp's scatter payload and drain partial groups at the subtile boundary.
        constexpr int kRowsPerKiB = 1024 / (kSmemN * sizeof(ElementD));
        constexpr int kRowsPerGroup = kScatterWaitKiB > 0 && kScatterWaitKiB <= kRowsPerSubtile / kRowsPerKiB
            ? kScatterWaitKiB * kRowsPerKiB : kRowsPerSubtile;
        CUTLASS_PRAGMA_UNROLL
        for (int base = 0; base < kRowsPerSubtile; base += kRowsPerGroup) {
            bool pending_remote = false;
            CUTLASS_PRAGMA_UNROLL
            for (int i = base; i < base + kRowsPerGroup && i < kRowsPerSubtile; ++i) {
                const int row = row_lane + i * kRowsPerIteration;
                const layout::TokenSrcMetadata token_info = metadata[i];
                const uint32_t expert_row = subtile_m_begin + row;
                const uint32_t destination_rank = token_info.rank_idx;
                if (row < kSmemM && expert_row < valid_rows) {
                    __ppu_bfloat16* destination;
                    bool local;
                    if constexpr (tagged) {
                        destination = reinterpret_cast<__ppu_bfloat16*>(pointers[i] & ~uint64_t(1));
                        local = !(pointers[i] & 1);
                    } else {
                        destination = scatter_buffer.map(local_base, destination_rank);
                        local = destination_rank == scatter_buffer.rank_idx;
                        using Offset = std::conditional_t<kWideScatterOffset, uint64_t, uint32_t>;
                        const Offset slot_token =
                            Offset(token_info.topk_idx) * params_.token_capacity + token_info.token_idx;
                        destination += scatter_offset<kScatterTopK, kPanelMask>(
                            token_info.token_idx, slot_token, n_base, params_.token_capacity, N);
                    }

                    const auto* source = &shared_accumulator_stage(row, column);
                    if constexpr (kVector == 8) {
                        const auto packed = *reinterpret_cast<const uint4*>(source);
                        if (local)
                            __ppu_global_stbl_bulk_b32x4(destination, packed);
                        else
                            __ppu_remote_store_bulk_volatile_b32x4(destination, packed);
                    } else {
                        const auto packed = *reinterpret_cast<const uint2*>(source);
                        if (local)
                            __ppu_global_stbl_bulk_b32x2(destination, packed);
                        else
                            __ppu_remote_store_bulk_volatile_b32x2(destination, packed);
                    }
                    if constexpr (kScatterWaitKiB > 0)
                        pending_remote |= !local;
                }
            }
            if constexpr (kScatterWaitKiB > 0) {
                if (pending_remote)
                    __ppu_wait_remote_vstcnt(0);
            }
        }
    }

    Params params_;
    ThreadEpilogueOp epilogue_op_;
};

}  // namespace deep_gemm::epilogue

namespace deep_gemm {

template <bool kPaired128>
__device__ __forceinline__ int4 moe_reduce_load(
        const __ppu_bfloat16* source, bool wide_writer) {
    const int lane = threadIdx.x % 32;
    const auto* base = source - lane * 8;
    if constexpr (!kPaired128) {
        const uint4 bulk = __ppu_global_ldbl_bulk_b32x4(base);
        return *reinterpret_cast<const int4*>(&bulk);
    }
    if (!wide_writer) {
        // Each lane owns four BF16 values in each of two adjacent 128-column tiles.
        const uint2 low = __ppu_global_ldbl_bulk_b32x2(base);
        const uint2 high = __ppu_global_ldbl_bulk_b32x2(base + 128);
        return int4{int(low.x), int(low.y), int(high.x), int(high.y)};
    }
    // Mixed widths: remap a BN256 writer's eight contiguous values to the paired layout.
    const uint4 v = __ppu_global_ldbl_bulk_b32x4(base);
    int4 result;
    auto* pairs = reinterpret_cast<int2*>(&result);
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int src = half * 16 + lane / 2;
        const int a = __shfl_sync(0xffffffffu, v.x, src);
        const int b = __shfl_sync(0xffffffffu, v.y, src);
        const int c = __shfl_sync(0xffffffffu, v.z, src);
        const int d = __shfl_sync(0xffffffffu, v.w, src);
        pairs[half] = lane & 1 ? int2{c, d} : int2{a, b};
    }
    return result;
}

template <bool kOutputAligned, int kTopK, int kHidden, int kThreads, int kColumnSplits, unsigned kPanelMask,
          bool kBatchReduce = false>
struct MegaMoEReduce {
    static constexpr int kBatch = (kBatchReduce && kTopK > 6) ? 4 : kTopK;
    static_assert(kThreads % 32 == 0);
    static_assert(kHidden % kColumnSplits == 0 && (kHidden / kColumnSplits) % 256 == 0,
                  "each column split must contain complete 256-element warp rows");

    template <bool kCheckInvalid, bool kPaired128>
    static __device__ __forceinline__ void reduce_token(
            const __ppu_bfloat16* __restrict__ input,
            __ppu_bfloat16* __restrict__ output,
            const int64_t (&slots)[kTopK], const float (&weights)[kTopK],
            const bool (&wide_slots)[kTopK], int token, int column_part, unsigned int reduce_thread, int capacity) {
        constexpr int kVector = sizeof(int4) / sizeof(__ppu_bfloat16);
        constexpr int kStride = kThreads * kVector;
        constexpr int kColumns = kHidden / kColumnSplits;
        for (int column = column_part * kColumns + reduce_thread * kVector;
             column < (column_part + 1) * kColumns; column += kStride) {
            int4 inputs[kTopK];
            // The fused GEMM grid has fewer resident warps. Overlap TopK
            // reads before consuming them, preserving the original sum order.
#if defined(DG_MEGAMOE_FP4_DECODE)
            if constexpr (!kCheckInvalid && !kPaired128) {
                // For a fixed token and column the permutation is constant across slots.
                constexpr int slot_cols = kPanelMask ? (kPanelMask + 1) * epilogue::kTokenPanelCols : kHidden;
                const int64_t stride = int64_t(capacity) * slot_cols;
                const auto* first = input + epilogue::scatter_offset<kTopK, kPanelMask>(
                    token, int64_t(token), column, capacity, kHidden);
                #pragma unroll
                for (int index = 0; index < kTopK; ++index)
                    inputs[index] = moe_reduce_load<false>(first + index * stride, true);
            } else
#endif
            {
                #pragma unroll
                for (int index = 0; index < kTopK; ++index) {
                    if constexpr (kCheckInvalid) {
                        if (slots[index] < 0) continue;
                    }
                    inputs[index] = moe_reduce_load<kPaired128>(
                        input + epilogue::scatter_offset<kTopK, kPanelMask>(
                            token, slots[index], column, capacity, kHidden), wide_slots[index]);
                }
            }
            float accumulator[kVector] = {0.0f};
            #pragma unroll
            for (int index = 0; index < kTopK; ++index) {
                if constexpr (kCheckInvalid) {
                    if (slots[index] < 0) continue;
                }
                const int4 packed = inputs[index];
                const auto* values = reinterpret_cast<const __ppu_bfloat16*>(&packed);
                #pragma unroll
                for (int lane = 0; lane < kVector; ++lane) {
                    accumulator[lane] += DG_BF162FLOAT(values[lane]) * weights[index];
                }
            }
            int4 packed_output;
            auto* pairs = reinterpret_cast<__ppu_bfloat162*>(&packed_output);
            #pragma unroll
            for (int pair = 0; pair < kVector / 2; ++pair) {
                pairs[pair] = DG_FLOATS2BF162_RN(
                    accumulator[2 * pair], accumulator[2 * pair + 1]);
            }
            auto* dst = output + static_cast<int64_t>(token) * kHidden + column;
            if constexpr (!kPaired128) {
                tix::store_bf16x8<kOutputAligned>(dst, packed_output);
            } else {
                dst -= (threadIdx.x % 32) * 4;
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    if constexpr (kOutputAligned)
                        *reinterpret_cast<int2*>(dst + half * 128) = reinterpret_cast<const int2*>(&packed_output)[half];
                    else
                        for (int i = 0; i < 4; ++i)
                            dst[half * 128 + i] = reinterpret_cast<const __ppu_bfloat16*>(&packed_output)[half * 4 + i];
                }
            }
        }
    }

    template <bool kCheckInvalid, bool kPaired128>
    static __device__ __forceinline__ void reduce_token_streamed(
            const __ppu_bfloat16* __restrict__ input,
            const int64_t* __restrict__ topk_indices,
            const float* __restrict__ topk_weights,
            __ppu_bfloat16* __restrict__ output,
            int token, int column_part, unsigned int reduce_thread, int capacity,
            int local_experts, int num_experts, uint64_t writer_mask) {
        constexpr int kVector = sizeof(int4) / sizeof(__ppu_bfloat16);
        constexpr int kStride = kThreads * kVector;
        constexpr int kColumns = kHidden / kColumnSplits;
        constexpr int slot_cols = kPanelMask ? (kPanelMask + 1) * epilogue::kTokenPanelCols : kHidden;
        const int64_t slot_stride = int64_t(capacity) * slot_cols;
        const int64_t* id_ptr = topk_indices + token * kTopK;
        const float* w_ptr = topk_weights + token * kTopK;
        for (int column = column_part * kColumns + reduce_thread * kVector;
             column < (column_part + 1) * kColumns; column += kStride) {
            float accumulator[kVector] = {0.0f};
            const auto* first = !kCheckInvalid
                ? input + epilogue::scatter_offset<kTopK, kPanelMask>(
                      token, int64_t(token), column, capacity, kHidden)
                : nullptr;
            #pragma unroll 1
            for (int base = 0; base < kTopK; base += kBatch) {
                int4 inputs[kBatch];
                float w[kBatch];
                bool active[kBatch];
                #pragma unroll
                for (int i = 0; i < kBatch && base + i < kTopK; ++i) {
                    const int index = base + i;
                    if constexpr (!kCheckInvalid && !kPaired128) {
                        inputs[i] = moe_reduce_load<false>(first + index * slot_stride, true);
                        w[i] = __ldg(w_ptr + index);
                        active[i] = true;
                    } else if constexpr (!kCheckInvalid && kPaired128) {
                        const bool wide = writer_mask &&
                            ((writer_mask >> (normalize_expert_id(__ldg(id_ptr + index), num_experts) / local_experts)) & 1);
                        inputs[i] = moe_reduce_load<true>(first + index * slot_stride, wide);
                        w[i] = __ldg(w_ptr + index);
                        active[i] = true;
                    } else {
                        const int32_t expert = normalize_expert_id(__ldg(id_ptr + index), num_experts);
                        const bool valid = expert >= 0;
                        active[i] = valid;
                        if (valid) {
                            const bool wide = !kPaired128 || (writer_mask && ((writer_mask >> (expert / local_experts)) & 1));
                            const int64_t slot = int64_t(index) * capacity + token;
                            inputs[i] = moe_reduce_load<kPaired128>(
                                input + epilogue::scatter_offset<kTopK, kPanelMask>(
                                    token, slot, column, capacity, kHidden), wide);
                            w[i] = __ldg(w_ptr + index);
                        }
                    }
                }
                #pragma unroll
                for (int i = 0; i < kBatch && base + i < kTopK; ++i) {
                    if constexpr (kCheckInvalid) {
                        if (!active[i]) continue;
                    }
                    const auto* values = reinterpret_cast<const __ppu_bfloat16*>(&inputs[i]);
                    #pragma unroll
                    for (int lane = 0; lane < kVector; ++lane) {
                        accumulator[lane] += DG_BF162FLOAT(values[lane]) * w[i];
                    }
                }
            }
            int4 packed_output;
            auto* pairs = reinterpret_cast<__ppu_bfloat162*>(&packed_output);
            #pragma unroll
            for (int pair = 0; pair < kVector / 2; ++pair) {
                pairs[pair] = DG_FLOATS2BF162_RN(
                    accumulator[2 * pair], accumulator[2 * pair + 1]);
            }
            auto* dst = output + static_cast<int64_t>(token) * kHidden + column;
            if constexpr (!kPaired128) {
                tix::store_bf16x8<kOutputAligned>(dst, packed_output);
            } else {
                dst -= (threadIdx.x % 32) * 4;
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    if constexpr (kOutputAligned)
                        *reinterpret_cast<int2*>(dst + half * 128) = reinterpret_cast<const int2*>(&packed_output)[half];
                    else
                        for (int i = 0; i < 4; ++i)
                            dst[half * 128 + i] = reinterpret_cast<const __ppu_bfloat16*>(&packed_output)[half * 4 + i];
                }
            }
        }
    }

    template <bool kPaired128>
    static __device__ __forceinline__ void reduce_impl(
            const __ppu_bfloat16* __restrict__ input,
            const int64_t* __restrict__ topk_indices,
            const float* __restrict__ topk_weights,
            __ppu_bfloat16* __restrict__ output,
            int max_m, int local_experts, int num_experts, int token, int column_part,
            uint64_t writer_mask, unsigned int reduce_thread) {
        if constexpr (kBatchReduce && kTopK > 6) {
            bool metadata_valid = true;
            #pragma unroll
            for (int index = 0; index < kTopK; ++index)
                metadata_valid &= normalize_expert_id(__ldg(topk_indices + token * kTopK + index), num_experts) >= 0;
            if (metadata_valid) {
                reduce_token_streamed<false, kPaired128>(
                    input, topk_indices, topk_weights, output, token, column_part, reduce_thread,
                    max_m, local_experts, num_experts, writer_mask);
            } else {
                reduce_token_streamed<true, kPaired128>(
                    input, topk_indices, topk_weights, output, token, column_part, reduce_thread,
                    max_m, local_experts, num_experts, writer_mask);
            }
            return;
        }
        int64_t slots[kTopK];
        float weights[kTopK];
        bool wide_slots[kTopK];
        // Only mixed widths require a per-route lookup of the expert's rank.
        auto is_wide = [&](int expert) {
            return !kPaired128 || (writer_mask && ((writer_mask >> (expert / local_experts)) & 1));
        };
        int32_t expert_ids[kTopK];
        bool metadata_valid = true;
        #pragma unroll
        for (int index = 0; index < kTopK; ++index) {
            expert_ids[index] = normalize_expert_id(__ldg(topk_indices + token * kTopK + index), num_experts);
            metadata_valid &= expert_ids[index] >= 0;
        }
        if (metadata_valid) {
            // The common all-valid path has no per-slot load dependency on
            // validity, allowing route and weight metadata reads to overlap.
            #pragma unroll
            for (int index = 0; index < kTopK; ++index) {
                slots[index] = index * static_cast<int64_t>(max_m) + token;
                weights[index] = __ldg(topk_weights + token * kTopK + index);
                wide_slots[index] = is_wide(expert_ids[index]);
            }
            reduce_token<false, kPaired128>(
                input, output, slots, weights, wide_slots, token, column_part, reduce_thread, max_m);
            return;
        }
        #pragma unroll
        for (int index = 0; index < kTopK; ++index) {
            const int32_t expert = expert_ids[index];
            const bool valid = expert >= 0;
            wide_slots[index] = valid && is_wide(expert);
            slots[index] = valid
                ? index * static_cast<int64_t>(max_m) + token
                : -1;
            weights[index] = valid
                ? __ldg(topk_weights + token * kTopK + index)
                : 0.0f;
        }

        // Skip invalid slots before loading scatter data, even when their weight is zero.
        reduce_token<true, kPaired128>(
            input, output, slots, weights, wide_slots, token, column_part, reduce_thread, max_m);
    }
};

// Distribute token/column tasks across warp-aligned groups for every operand type.
template <bool kOutputAligned, int kTopK, int kHidden, int kRanks, int kCtaThreads,
          int kColumnSplits = 1, int kReduceGroupThreads = 0, unsigned kPanelMask = 0,
          bool kWaitByRank = false, bool kBatchReduce = false>
__device__ __forceinline__ void moe_reduce_dispatch(
        const __ppu_bfloat16* input, const int64_t* ids, const float* weights,
        __ppu_bfloat16* output, int token_capacity, int local_experts, int tokens, uint64_t writer_mask,
        const volatile uint32_t* arrivals = nullptr, uint32_t generation = 0) {
    constexpr int kReduceThreads = kReduceGroupThreads > 0 ? kReduceGroupThreads : kCtaThreads;
    static_assert(kReduceThreads % 32 == 0 && kCtaThreads % kReduceThreads == 0);
    using Reduce = MegaMoEReduce<kOutputAligned, kTopK, kHidden, kReduceThreads, kColumnSplits, kPanelMask, kBatchReduce>;
    constexpr int kTokenGroups = kCtaThreads / kReduceThreads;
    const int num_experts = kRanks * local_experts;
    unsigned int reduce_thread = threadIdx.x;
    int token_group = 0;
    if constexpr (kReduceGroupThreads > 0) {
        reduce_thread = threadIdx.x % kReduceThreads;
        // Group boundaries are warp-aligned; keep token metadata and owner decisions scalar.
        token_group = __ppu_read_firstlane(threadIdx.x / kReduceThreads);
    }
    if (kColumnSplits != 1 && reduce_thread * 8 >= kHidden / kColumnSplits)
        return;
    if constexpr (kWaitByRank) {
        // Each lane tracks one candidate. The entire warp reduces a ready
        // candidate together, preserving the original per-column TopK order.
        static_assert(kRanks > 0 && kRanks <= 32);
        constexpr unsigned full = UINT32_MAX >> (32 - kRanks);
        const unsigned lane = threadIdx.x % 32;
        const int stride = gridDim.x * kTokenGroups;
        unsigned ready = 0, wide = 0;
        for (int base = blockIdx.x * kTokenGroups + token_group;
             base < tokens * kColumnSplits; base += 32 * stride) {
            const int candidate = (base + lane * stride) / kColumnSplits;
            unsigned pending = __ballot_sync(0xffffffffu, candidate < tokens);
            unsigned need = 0;
            bool valid = true;
            if (candidate < tokens) {
                #pragma unroll
                for (int slot = 0; slot < kTopK; ++slot) {
                    const int id = normalize_expert_id(__ldg(ids + candidate * kTopK + slot), num_experts);
                    if (id >= 0) need |= 1u << (id / local_experts);
                    else valid = false;
                }
            }
            const unsigned all_valid = __ballot_sync(0xffffffffu, valid);
            unsigned available = 0;
            while (pending) {
                while (!available) {
                    if (ready != full) {
                        const uint32_t v = lane < kRanks ? tix::ld_ready_flag_uncached(arrivals + lane) : 0;
                        ready = __ballot_sync(0xffffffffu, lane < kRanks && (v >> 1) == generation);
                        wide = __ballot_sync(0xffffffffu, lane < kRanks && (v & 1));
                    }
                    available = pending & __ballot_sync(0xffffffffu, !(need & ~ready));
                }
                const int work = base + (__ffs(available) - 1) * stride;
                const int token = work / kColumnSplits;
                const int part = work % kColumnSplits;
                const unsigned selected = available & -available;
                pending ^= selected;
                available ^= selected;
                if ((wide & ready) != ready) {
                    Reduce::template reduce_impl<true>(
                        input, ids, weights, output, token_capacity, local_experts, num_experts,
                        token, part, wide & ready, reduce_thread);
                } else if (all_valid & selected) {
                    if constexpr (kBatchReduce && kTopK > 6) {
                        Reduce::template reduce_token_streamed<false, false>(
                            input, ids, weights, output, token, part, reduce_thread,
                            token_capacity, local_experts, num_experts, 0);
                    } else {
                        int64_t slots[kTopK];
                        float coeffs[kTopK];
                        bool flags[kTopK];
                        #pragma unroll
                        for (int i = 0; i < kTopK; ++i) {
                            slots[i] = i * int64_t(token_capacity) + token;
                            flags[i] = true;
                            coeffs[i] = __ldg(weights + token * kTopK + i);
                        }
                        Reduce::template reduce_token<false, false>(
                            input, output, slots, coeffs, flags, token, part, reduce_thread, token_capacity);
                    }
                } else {
                    Reduce::template reduce_impl<false>(
                        input, ids, weights, output, token_capacity, local_experts, num_experts,
                        token, part, wide & ready, reduce_thread);
                }
            }
        }
        return;
    }
    auto reduce = [&](auto paired, uint64_t wide_writers) {
        for (int work = blockIdx.x * kTokenGroups + token_group;
             work < tokens * kColumnSplits; work += gridDim.x * kTokenGroups) {
            Reduce::template reduce_impl<decltype(paired)::value>(
                input, ids, weights, output, token_capacity, local_experts, num_experts,
                work / kColumnSplits, work % kColumnSplits, wide_writers, reduce_thread);
        }
    };
    // The barrier sets unused bits to one. Mask them out so all-BN128 groups get zero.
    constexpr uint64_t kActiveRanks = UINT64_MAX >> (64 - kRanks);
    if (writer_mask == UINT64_MAX)
        reduce(std::false_type{}, writer_mask);
    else
        reduce(std::true_type{}, writer_mask & kActiveRanks);
}

}  // namespace deep_gemm
