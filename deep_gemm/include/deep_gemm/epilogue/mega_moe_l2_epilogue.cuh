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

// Linear2 output: scatter expert results, then reduce TopK contributions after rank synchronization.
namespace deep_gemm::epilogue {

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
    int kScatterWaitKiB = 0, bool kRowMajorRemoteBulk = false, bool kRouteAddress = false>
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
    static constexpr bool kStageRowMajorBF16 = kRowMajorRemoteBulk && cute::size<1>(SmemLayout{}) == 256;
    using SharedElement = std::conditional_t<kWarpPipeline || kStageRowMajorBF16, ElementD, ElementAccumulator>;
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

    CUTLASS_DEVICE void use_warp_routes(uint64_t route, uint32_t first) {
        warp_route_=route; first_row_=first; use_cached_routes_=true;
    }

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
            layout::SymBuffer<kWorldSize> const& scatter_buffer) {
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
                Tensor shared_accumulator_stage = make_tensor(
                    make_smem_ptr(storage.accumulator.data() +
                                  smem_stage * kSmemStageElements),
                    SmemLayout{});
                Tensor shared_r2s =
                    thread_r2s.partition_D(shared_accumulator_stage);
                const uint32_t n_base =
                    n_coord * get<1>(block_shape_mnk) + step_n * kSmemN;

                CUTLASS_PRAGMA_UNROLL
                for (int pipe_m = 0; pipe_m < size<1>(shared_r2s); ++pipe_m) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int pipe_n = 0; pipe_n < size<2>(shared_r2s); ++pipe_n) {
                        const int mma_m =
                            step_m * size<1>(shared_r2s) + pipe_m;
                        const int mma_n =
                            step_n * size<2>(shared_r2s) + pipe_n;
                        auto fragment = register_accumulator(_, mma_m, mma_n);
                        if constexpr (kStageRowMajorBF16) {
                            auto converted = make_tensor<ElementD>(shape(fragment));
                            cutlass::NumericConverter<ElementD, ElementAccumulator,
                                cutlass::FloatRoundStyle::round_to_nearest> convert;
                            CUTLASS_PRAGMA_UNROLL
                            for (int i = 0; i < size(fragment); ++i)
                                converted(i) = convert(fragment(i));
                            copy(converted, shared_r2s(_, pipe_m, pipe_n));
                        } else {
                            copy(tiled_r2s, fragment, shared_r2s(_, pipe_m, pipe_n));
                        }
                    }
                }
                if constexpr (kStageRowMajorBF16)
                    __ppu_barrier_sync_nocnt(0, 1);
                else
                    __syncthreads();

                scatter_subtile<kNumThreads>(shared_accumulator_stage, N,
                    thread_idx, block_row + step_m * kSmemM, subtile_m_begin,
                    valid_rows, n_base, scatter_buffer);

            }
        }
        // Alternating buffers remove subtile read/write hazards, but the next
        // persistent GEMM tile still reuses this storage for its mainloop.
        if constexpr (kStageRowMajorBF16)
            __ppu_barrier_sync_nocnt(0, 1);
        else
            __syncthreads();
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

    template <int kNumThreads, class SharedTensor>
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
        const int row_lane = thread_idx / 32;
        const int column = (thread_idx % 32) * kVector;
        auto* local_tile_base = scatter_buffer.template get_base_ptr<__ppu_bfloat16*>() + n_base;
        using Route = std::conditional_t<kRouteAddress, uint64_t, layout::TokenSrcMetadata>;
        Route metadata[kRowsPerSubtile];
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kRowsPerSubtile; ++i) {
            const uint32_t row = row_lane + i * kRowsPerIteration;
            // Compact metadata has no padding after the last expert.
            // Mask the load itself, not only the later scatter store.
            if constexpr (kRouteAddress) {
                if (use_cached_routes_) {
                    const uint32_t src=(global_row-first_row_)/kRowsPerIteration+i;
                    const uint32_t lo=__shfl_sync(0xffffffffu,uint32_t(warp_route_),src);
                    const uint32_t hi=__shfl_sync(0xffffffffu,uint32_t(warp_route_>>32),src);
                    metadata[i]=(uint64_t(hi)<<32)|lo;
                    continue;
                }
            }
            metadata[i] = {};
            if (subtile_m_begin + row < valid_rows) {
                metadata[i] = reinterpret_cast<const Route*>(params_.src_info)[
                    global_row + row];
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
                const Route token_info = metadata[i];
                const uint32_t expert_row = subtile_m_begin + row;
                if (row < kSmemM && expert_row < valid_rows) {
                    bool remote;
                    __ppu_bfloat16* destination;
                    if constexpr (kRouteAddress) {
                        remote = (token_info & 1u) != 0;
                        destination = reinterpret_cast<__ppu_bfloat16*>(
                            uintptr_t(local_tile_base) + (token_info & ~uint64_t(1))) + column;
                    } else {
                        const uint32_t destination_rank = token_info.rank_idx;
                        remote = destination_rank != scatter_buffer.rank_idx;
                        destination = scatter_buffer.map(local_tile_base, destination_rank);
                        using Offset = std::conditional_t<kWideScatterOffset, uint64_t, uint32_t>;
                        destination += (Offset(token_info.topk_idx) * params_.token_capacity +
                                        token_info.token_idx) * N;
                    }
                    const auto* source = &shared_accumulator_stage(row, column);
                    if constexpr (kVector == 8) {
                        union {
                            __ppu_bfloat162 bf16[4];
                            int4 packed;
                        } value;
                        if constexpr (kWarpPipeline) {
                            value.packed = *reinterpret_cast<const int4*>(source);
                        } else if constexpr (kStageRowMajorBF16) {
                            if (remote) {
                                const uint4 packed = __ppu_shared_load_bulk_b32x4(source);
                                value.packed = {static_cast<int>(packed.x), static_cast<int>(packed.y),
                                                static_cast<int>(packed.z), static_cast<int>(packed.w)};
                            } else {
                                value.packed = *reinterpret_cast<const int4*>(source);
                            }
                        } else {
                            const float4 low = reinterpret_cast<const float4*>(source)[0];
                            const float4 high = reinterpret_cast<const float4*>(source)[1];
                            value.bf16[0] = __floats2bfloat162_rn(low.x, low.y);
                            value.bf16[1] = __floats2bfloat162_rn(low.z, low.w);
                            value.bf16[2] = __floats2bfloat162_rn(high.x, high.y);
                            value.bf16[3] = __floats2bfloat162_rn(high.z, high.w);
                        }
                        const auto packed = *reinterpret_cast<const uint4*>(&value.packed);
                        if (remote) {
                            __ppu_remote_store_bulk_volatile_b32x4(destination, packed);
                        } else if constexpr (kRouteAddress) {
                            // The encoded path already includes the per-lane column.
                            asm volatile("ppu.st.global.bl.v4.b32 [%0], {%1, %2, %3, %4};"
                                         :: "l"(destination), "r"(packed.x), "r"(packed.y),
                                            "r"(packed.z), "r"(packed.w) : "memory");
                        } else {
                            __ppu_global_stbl_bulk_b32x4(destination, packed);
                        }
                    } else if (kRouteAddress && kNumThreads==64 && remote) {
                        const unsigned lane=thread_idx%32;
                        const float2 low=*reinterpret_cast<const float2*>(&shared_accumulator_stage(row,2*lane));
                        const float2 high=*reinterpret_cast<const float2*>(&shared_accumulator_stage(row,64+2*lane));
                        const auto a=__floats2bfloat162_rn(low.x,low.y);
                        const auto b=__floats2bfloat162_rn(high.x,high.y);
                        __ppu_remote_store_bulk_volatile_b32x2(destination,make_uint2(*reinterpret_cast<const uint32_t*>(&a),*reinterpret_cast<const uint32_t*>(&b)));
                    } else {
                        const float4 values = *reinterpret_cast<const float4*>(source);
                        const __ppu_bfloat162 low =
                            __floats2bfloat162_rn(values.x, values.y);
                        const __ppu_bfloat162 high =
                            __floats2bfloat162_rn(values.z, values.w);
                        const uint2 packed = {
                            *reinterpret_cast<const uint32_t*>(&low),
                            *reinterpret_cast<const uint32_t*>(&high)};
                        if constexpr (kRouteAddress)
                            asm volatile("ppu.st.global.bl.v2.b32 [%0], {%1, %2};"
                                         :: "l"(destination), "r"(packed.x), "r"(packed.y) : "memory");
                        else if (!remote)
                            __ppu_global_stbl_bulk_b32x2(destination, packed);
                        else
                            __ppu_remote_store_bulk_volatile_b32x2(destination, packed);
                    }
                    if constexpr (kScatterWaitKiB > 0)
                        pending_remote |= remote;
                }
            }
            if constexpr (kScatterWaitKiB > 0) {
                if (pending_remote)
                    __ppu_wait_remote_vstcnt(0);
            }
        }
    }

    uint64_t warp_route_=0;
    uint32_t first_row_=0;
    bool use_cached_routes_=false;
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

template <bool kCheckInvalid, bool kOutputAligned, int kTopK, int kHidden, bool kPaired128,
          int kThreads, int kColumnSplits = 1>
__device__ __forceinline__ void moe_reduce_token(
        const __ppu_bfloat16* __restrict__ input,
        __ppu_bfloat16* __restrict__ output,
        const int64_t (&slots)[kTopK], const float (&weights)[kTopK],
        const bool (&wide_slots)[kTopK], int token, int column_part, unsigned int reduce_thread) {
    constexpr int kVector = sizeof(int4) / sizeof(__ppu_bfloat16);
    constexpr int kStride = kThreads * kVector;
    constexpr int kColumns = kHidden / kColumnSplits;
    for (int column = column_part * kColumns + reduce_thread * kVector;
         column < (column_part + 1) * kColumns; column += kStride) {
        int4 inputs[kTopK];
        // The fused GEMM grid has fewer resident warps. Overlap TopK
        // reads before consuming them, preserving the original sum order.
        #pragma unroll
        for (int index = 0; index < kTopK; ++index) {
            if constexpr (kCheckInvalid) {
                if (slots[index] < 0) continue;
            }
            inputs[index] = moe_reduce_load<kPaired128>(
                input + slots[index] * kHidden + column, wide_slots[index]);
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

// GEMM2 scatter completes peer synchronization before this weighted reduction.
template <bool kOutputAligned, int kTopK, int kHidden, bool kPaired128,
          int kThreads, int kColumnSplits = 1>
__device__ __forceinline__ void moe_reduce_impl(
        const __ppu_bfloat16* __restrict__ input,
        const int64_t* __restrict__ topk_indices,
        const float* __restrict__ topk_weights,
        __ppu_bfloat16* __restrict__ output,
        int max_m, int local_experts, int token, int column_part, uint64_t writer_mask, unsigned int reduce_thread) {
    static_assert(kThreads % 32 == 0);
    static_assert(kHidden % kColumnSplits == 0 && (kHidden / kColumnSplits) % 256 == 0,
                  "each column split must contain complete 256-element warp rows");
    int64_t slots[kTopK];
    float weights[kTopK];
    bool wide_slots[kTopK];
    bool all_valid = true;
    // Only mixed widths require a per-route lookup of the expert's rank.
    auto is_wide = [&](int expert) {
        return !kPaired128 || (writer_mask && ((writer_mask >> (expert / local_experts)) & 1));
    };
    // Publication validates each int64 route before storing an in-range ID or -1.
    int32_t expert_ids[kTopK];
    bool metadata_valid = true;
    #pragma unroll
    for (int index = 0; index < kTopK; ++index) {
        expert_ids[index] = static_cast<int32_t>(__ldg(topk_indices + token * kTopK + index));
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
        moe_reduce_token<false, kOutputAligned, kTopK, kHidden, kPaired128, kThreads, kColumnSplits>(
            input, output, slots, weights, wide_slots, token, column_part, reduce_thread);
        return;
    }
    #pragma unroll
    for (int index = 0; index < kTopK; ++index) {
        const int32_t expert = static_cast<int32_t>(
            __ldg(topk_indices + token * kTopK + index));
        const bool valid = expert >= 0;
        all_valid &= valid;
        wide_slots[index] = valid && is_wide(expert);
        slots[index] = valid
            ? index * static_cast<int64_t>(max_m) + token
            : -1;
        weights[index] = valid
            ? __ldg(topk_weights + token * kTopK + index)
            : 0.0f;
    }

    // Skip invalid slots before loading scatter data, even when their weight is zero.
    if (all_valid) {
        moe_reduce_token<false, kOutputAligned, kTopK, kHidden, kPaired128, kThreads, kColumnSplits>(
            input, output, slots, weights, wide_slots, token, column_part, reduce_thread);
    } else {
        moe_reduce_token<true, kOutputAligned, kTopK, kHidden, kPaired128, kThreads, kColumnSplits>(
            input, output, slots, weights, wide_slots, token, column_part, reduce_thread);
    }
}

// Distribute token/column tasks across warp-aligned groups for every operand type.
template <bool kOutputAligned, int kTopK, int kHidden, int kRanks, int kCtaThreads,
          int kColumnSplits = 1, int kReduceGroupThreads = 0>
__device__ __forceinline__ void moe_reduce_dispatch(
        const __ppu_bfloat16* input, const int64_t* ids, const float* weights,
        __ppu_bfloat16* output, int token_capacity, int local_experts, int tokens, uint64_t writer_mask) {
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
    if (kColumnSplits != 1 && reduce_thread * 8 >= kHidden / kColumnSplits)
        return;
    auto reduce = [&](auto paired, uint64_t wide_writers) {
        for (int work = blockIdx.x * kTokenGroups + token_group;
             work < tokens * kColumnSplits; work += gridDim.x * kTokenGroups) {
            moe_reduce_impl<kOutputAligned, kTopK, kHidden, decltype(paired)::value, kReduceThreads, kColumnSplits>(
                input, ids, weights, output, token_capacity, local_experts,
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
