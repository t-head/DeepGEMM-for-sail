#pragma once
#include <deep_gemm/impls/w4a16_gemm_cutlass3.cuh>
#include <deep_gemm/impls/int8_mega_moe_dispatch.cuh>
#include <deep_gemm/scheduler/sm80_mega_moe.cuh>
#include <deep_gemm/epilogue/mega_moe_l2_epilogue.cuh>
#include <deep_gemm/epilogue/gated_activation.cuh>

namespace deep_gemm::sm80 {
template <typename ElementScale, bool First, int N, int BM, int BN, int WM, int Ranks, int Capacity, int TopK,
          int TilesPerFlag, GatedActivation Activation, bool FastMath>
struct W4Output {
    static constexpr bool kIsGemm1 = First;
    const layout::SymBuffer<Ranks>& scatter;
    layout::TokenSrcMetadata* sources;
    cutlass::bfloat16_t* activated;
    const int* replica;
    const ElementScale* replica_scale;
    int masters;
    float limit, alpha, beta, linear_beta;

    CUTLASS_DEVICE void select_bank(int& expert, const int*& w, const ElementScale*& sf) const {
        if (expert >= masters) {
            expert -= masters;
            w = replica;
            sf = replica_scale;
        }
    }
    template <class Scheduler>
    CUTLASS_DEVICE void wait_for_input(const Scheduler& sched, int k) const {
        if constexpr (First)
            if (k % TilesPerFlag == 0)
                comm::wait_copy_stripe(sched.params.copy_ready_flags + sched.curr_global_block_m_idx,
                                       sched.round_generation, k / TilesPerFlag + 1);
    }
    // The K-warp owner receives a four-value group in the original MMA order.
    template <class Coord>
    CUTLASS_DEVICE void store_fragment(Coord coord, int base, int mb, int nb, int rows,
                                      float v0, float v1, float v2, float v3) const {
        const int row = cute::get<0>(coord), col = cute::get<1>(coord);
        const int global_row = base + mb * BM + row;
        if constexpr (First) {
            // Each group contains two gates followed by their two up values.
            const float x = routed_gated_activation<Activation, FastMath>(v0, v2, limit, alpha, beta, linear_beta);
            const float y = routed_gated_activation<Activation, FastMath>(v1, v3, limit, alpha, beta, linear_beta);
            const uint32_t two = deep_gemm::tix::cvt_rte_bf16x2_f32(y, x);
            const uint32_t peer = __shfl_xor_sync(0xffffffffu, two, 1);
            const unsigned odd = threadIdx.x & 1;
            const uint32_t pair = odd ? ((peer >> 16) | (two & 0xffff0000u)) : ((two & 0xffffu) | (peer << 16));
            const int out_col = nb * (BN / 2) + (col / 16) * 8 + (col % 8) - odd + 4 * odd;
            if (row < rows) {
                auto* dst = activated + int64_t(global_row) * (N / 2) + out_col;
                *reinterpret_cast<uint32_t*>(dst) = pair;
            }
        } else {
            // BN128 uses ordinary 8-byte writes. Exchange lanes before masking the tail.
            static_assert(BN == 128);
            const int lane_col = threadIdx.x & 3;
            const auto packed = epilogue::pack_bf16_row4_sm80(v0, v1, v2, v3, lane_col);
            if (row < rows) {
                const auto src = sources[global_row];
                auto* dst = scatter.map(scatter.template get_base_ptr<__ppu_bfloat16*>(), src.rank_idx);
                dst += (int64_t(src.topk_idx) * Capacity + src.token_idx) * N + nb * BN + col + 3 * lane_col;
                asm volatile("ppu.st.global.bl.v2.b32 [%0], {%1, %2};"
                             :: "l"(dst), "r"(packed.x), "r"(packed.y) : "memory");
            }
        }
    }

    template <bool Int4Gemm1, class Acc, class Coord, class TiledMma>
    CUTLASS_DEVICE void store(Acc acc, Coord coord, TiledMma mma, int base, int mb, int nb,
                              int rows, char* smem) const {
        using namespace cute;
        if constexpr (Int4Gemm1) {
            // Each lane owns two 8-row halves in each M16 and four N16 fragments.
            // Compute the lane's base once, then store all four pairs for a row together.
            static_assert(decltype(size<0>(acc))::value == 8 && decltype(size<1>(acc))::value == 4 &&
                          decltype(size<2>(acc))::value == 4);
            const int row0 = get<0>(coord(0));
            const unsigned col0 = get<1>(coord(0)), odd = threadIdx.x & 1;
            const unsigned out_col = (col0 >> 4) * 8 + (col0 & 7) + 3 * odd;
            auto* start = activated + int64_t(base + mb * BM) * (N / 2) + nb * (BN / 2) + out_col;
            CUTLASS_PRAGMA_UNROLL
            for (int m = 0; m < 8; ++m) {
                const int row = row0 + m * 8;
                CUTLASS_PRAGMA_UNROLL
                for (int n = 0; n < 4; ++n) {
                    const int i = m * 4 + n * 32;
                    const float x = routed_gated_activation<Activation, FastMath>(acc(i), acc(i+2), limit, alpha, beta, linear_beta);
                    const float y = routed_gated_activation<Activation, FastMath>(acc(i+1), acc(i+3), limit, alpha, beta, linear_beta);
                    const uint32_t two = deep_gemm::tix::cvt_rte_bf16x2_f32(y, x);
                    // All lanes participate even for a partial M tile.
                    const uint32_t peer = __shfl_xor_sync(0xffffffffu, two, 1);
                    if (row < rows) {
                        auto* dst = start + row * (N / 2) + 8 * n;
                        *reinterpret_cast<uint32_t*>(dst) = __byte_perm(two, peer, odd ? 0x3276 : 0x5410);
                    }
                }
            }
        } else if constexpr (First) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < size(acc); i += 4)
                store_fragment(coord(i), base, mb, nb, rows, acc(i), acc(i+1), acc(i+2), acc(i+3));
        } else {
            using Stride = decltype(make_stride(int64_t{}, _1{}, int64_t{}));
            using Op = cutlass::epilogue::thread::LinearCombination<cutlass::bfloat16_t, 8, float, float>;
            using RowMajorTile = Layout<Shape<Int<(BM / WM) * 16>, Int<BN>>, cute::Stride<Int<BN>, _1>>;
            // XOR the low three row bits into 8-element column groups. Each scatter
            // lane still reads a contiguous vector, while adjacent MMA rows start at different offsets.
            constexpr bool swizzle = Ranks == 8 && cute::is_same_v<ElementScale, cutlass::bfloat16_t> &&
                BM == 64 && WM == 64 && BN == 256;
            using SmemLayout = std::conditional_t<swizzle,
                decltype(composition(Swizzle<3, 3, 5>{}, RowMajorTile{})), RowMajorTile>;
            using Scatter = epilogue::MegaMoEScatterEpilogue<Stride, Stride, SmemLayout,
                Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, float>, float,
                cutlass::bfloat16_t, Op, Ranks, (int64_t(TopK) * Capacity * N > UINT32_MAX)>;
            typename Scatter::Params p{{}, sources, nullptr, Capacity};
            Scatter epilogue{p};
            constexpr bool cache_routes = cute::is_same_v<ElementScale, cutlass::bfloat16_t> &&
                BM == 64 && WM == 64 && BN == 256 && int64_t(TopK) * Capacity * N <= UINT32_MAX;
            epilogue.template operator()<1, cache_routes>(
                make_shape(rows + mb * BM, N, 1, 1), make_shape(Int<BM>{}, Int<BN>{}, _1{}),
                make_coord(mb, nb, 0, 0), acc, mma, make_shape(0, 0, 0),
                threadIdx.x, smem, 0, base, scatter);
        }
    }
};

// Both phases use the native grouped W4A16 MMA and offline-packed weights and group-32 scales.
template <typename ElementB, typename ElementScale, bool First, int N, int K, int BM, int BN, int BK, int WM, int WK,
          int Groups, int Stages, int Ranks, int Capacity, int TopK, int TilesPerFlag,
          GatedActivation Activation, bool FastMath, bool OutputAligned,
          int ColumnSplits, int ReduceGroupThreads>
__device__ void w4_mega_gemm(const sched::Int8MegaMoESchedulerArguments& routing,
        const layout::SymBuffer<Ranks>& scatter, const cutlass::bfloat16_t* a,
        const int* w, const ElementScale* sf, const int* replica, const ElementScale* replica_sf,
        int masters, cutlass::bfloat16_t* d, float limit, float alpha, float beta, float linear_beta,
        char* smem, const int64_t* ids, const float* weights, __ppu_bfloat16* output, int tokens) {
    using Dispatch = Int8FusedDispatch<BK, 0, Stage1RoutePolicy::PerToken, true>;
    constexpr bool kAlternateExpertMOrder = !First && BM == 128;
    using Scheduler = sched::SM80MegaMoEScheduler<N, K, BM, BN, Groups,
        First ? MegaMoEPhaseKind::Linear1 : MegaMoEPhaseKind::Linear2,
        Ranks, TilesPerFlag, TopK, Dispatch, kAlternateExpertMOrder>;
    using Kernel = cutlass::gemm::kernel::W4A16GEMM<ElementB, ElementScale, N, K,
        BM, BN, BK, WM, 64, WK, Groups, Stages, GemmType::MGroupedNoPad, 32, 1, Scheduler>;
    typename Kernel::Params p{a, w, sf, d};
    if constexpr (First) {
        Dispatch::template prepare<Scheduler, Kernel::MaxThreadsPerBlock>(routing, smem);
        p.scheduler = routing;
    } else {
        p.scheduler = TileSchedulerArguments(routing.shape_m, routing.grouped_layout);
    }
    Kernel{}(p, smem, W4Output<ElementScale, First, N, BM, BN, WM, Ranks, Capacity, TopK, TilesPerFlag, Activation, FastMath>{
        scatter, routing.src_info, d, replica, replica_sf, masters, limit, alpha, beta, linear_beta});
    if constexpr (!First) {
        auto* signals = routing.sym_buffer.get_base_ptr<layout::MegaMoESignals*>();
        const auto generation = __ldbl(signals->preprocess_ready) & ~kPreprocessMetadataReadyBit;
        comm::scatter_release<Ranks>(*signals, scatter, gridDim.x, blockIdx.x, threadIdx.x, generation, BN == 256);
        // The GEMM has retired its shared tile before it becomes the rank writer mask.
        auto* writer_mask = reinterpret_cast<uint32_t*>(smem);
        comm::rank_barrier<Ranks, true>(signals->scatter_arrivals, generation, writer_mask);
        moe_reduce_dispatch<OutputAligned, TopK, N, Kernel::MaxThreadsPerBlock,
                            ColumnSplits, ReduceGroupThreads, /*kSkipZeroWeight=*/true>(
            scatter.template get_base_ptr<const __ppu_bfloat16*>(), ids, weights, output,
            Capacity, Groups, scatter.rank_idx, tokens, *reinterpret_cast<const uint64_t*>(writer_mask));
    }
}
}  // namespace deep_gemm::sm80
