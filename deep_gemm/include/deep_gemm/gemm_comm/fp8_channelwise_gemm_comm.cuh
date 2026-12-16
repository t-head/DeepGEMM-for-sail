#pragma once

#include <deep_gemm/gemm_comm/all_gather.cuh>
#include <deep_gemm/gemm_comm/reduce_scatter.cuh>
#if defined(DG_GEMM_RS_M) && __HGGC_ARCH__ == 150
#define __syncthreads() deep_gemm::gemm_comm::mainloop_sync()
#endif
#include <deep_gemm/impls/int8_densegemm_cutlass3.cuh>
#if defined(DG_GEMM_RS_M) && __HGGC_ARCH__ == 150
#undef __syncthreads
#endif
#include <cutlass/cutlass.h>
#include <cutlass/arch/arch.h>
#include <cutlass/arch/mma.h>
#include <cutlass/gemm/dispatch_policy.hpp>
#include <cute/algorithm/functional.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/algorithm/gemm.hpp>
#include <cute/tensor_predicate.hpp>
#include <cute/numeric/arithmetic_tuple.hpp>
#include <cutlass/gemm/collective/collective_mma.hpp>
#include <cutlass/detail/layout.hpp>
#include <cute/ppu_util.hpp>
#include <ppu_include.hpp>
#include <deep_gemm/common/utils_cutlass3.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/epilogue/warp_on_k_reduction.cuh>
#include <deep_gemm/scheduler/densegemm_scheduler_cutlass3.cuh>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

// Shared mainloop for ReduceScatter, AllGather and standalone long-K promotion.
namespace cutlass::gemm {
using namespace cute;

template <class AG, int Stages_, typename Schedule_ = KernelAiuMultistage, bool DenseS2Opt_ = false,
          class BlockSync = deep_gemm::gemm_comm::GemmCommBlockSync>
struct GemmCommMainloopPPUAiuA8W8 : MainloopPPUAiuA8W8<Stages_, Schedule_, DenseS2Opt_> {
    constexpr static int Stages = Stages_;
    using ArchTag = arch::PPU0015;
    using Schedule = Schedule_;
    using ClusterShape = Shape<_1, _1, _1>;
    static constexpr bool DenseS2Opt = DenseS2Opt_;
};

} // namespace cutlass::gemm

namespace cutlass::gemm::collective {
using namespace cute;

/////////////////////////////////////////////////////////////////////////////////////////////////

template <class AG, class BlockSync, typename Arch_, int Stages, class KernelSchedule, bool DenseS2Opt,
          class TileShape_, class ElementA_, class StrideA_, class ElementB_, class StrideB_, class TiledMma_,
          class GmemTiledCopyA_, class SmemLayoutAtomA_, class SmemCopyAtomA_, class TransformA_, class GmemTiledCopyB_,
          class SmemLayoutAtomB_, class SmemCopyAtomB_, class TransformB_>
struct CollectiveMma<Arch_, GemmCommMainloopPPUAiuA8W8<AG, Stages, KernelSchedule, DenseS2Opt, BlockSync>, TileShape_,
                     ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_,
                     SmemCopyAtomA_, TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_>
    : public CollectiveMma<Arch_, MainloopPPUAiuA8W8<Stages, KernelSchedule, DenseS2Opt>, TileShape_, ElementA_,
                           StrideA_, ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_,
                           TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_> {
    using Base =
        CollectiveMma<Arch_, MainloopPPUAiuA8W8<Stages, KernelSchedule, DenseS2Opt>, TileShape_, ElementA_, StrideA_,
                      ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_,
                      GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_>;

    //
    // Type Aliases
    //
    using DispatchPolicy = GemmCommMainloopPPUAiuA8W8<AG, Stages, KernelSchedule, DenseS2Opt, BlockSync>;
    using TileShape = TileShape_;
    using ElementA = ElementA_;
    using StrideA = StrideA_;
    using ElementB = ElementB_;
    using StrideB = StrideB_;
    using TiledMma = TiledMma_;
    using ElementAccumulator = typename TiledMma::ValTypeC;
    using GmemTiledCopyA = GmemTiledCopyA_;
    using GmemTiledCopyB = GmemTiledCopyB_;
    using SmemLayoutAtomA = SmemLayoutAtomA_;
    using SmemLayoutAtomB = SmemLayoutAtomB_;
    using SmemCopyAtomA = SmemCopyAtomA_;
    using SmemCopyAtomB = SmemCopyAtomB_;
    using TransformA = TransformA_;
    using TransformB = TransformB_;
    using ArchTag = typename DispatchPolicy::ArchTag;

    using ElementScale = float;

    static_assert(rank(SmemLayoutAtomA{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
    static_assert((size<0>(TileShape{}) % size<0>(SmemLayoutAtomA{})) == 0,
                  "SmemLayoutAtom must evenly divide tile shape.");
    static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomA{})) == 0,
                  "SmemLayoutAtom must evenly divide tile shape.");

    static_assert(rank(SmemLayoutAtomB{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
    static_assert((size<1>(TileShape{}) % size<0>(SmemLayoutAtomB{})) == 0,
                  "SmemLayoutAtom must evenly divide tile shape.");
    static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomB{})) == 0,
                  "SmemLayoutAtom must evenly divide tile shape.");

    using SmemLayoutA = decltype(tile_to_shape(
        SmemLayoutAtomA{}, make_shape(shape<0>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{})));
    using SmemLayoutB = decltype(tile_to_shape(
        SmemLayoutAtomB{}, make_shape(shape<1>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{})));

    // tile256x256 && !NT trans, use sigle warp to issue AIU LOAD
    static constexpr int WARP_NUM = cute::size(TiledMma{}) / 32;
    static constexpr bool SplitAIU = (size<0>(TileShape{}) != 256 || size<1>(TileShape{}) != 256 ||
                                      (is_same_v<StrideA, cutlass::detail::TagToStrideA_t<layout::ColumnMajor>> &&
                                       is_same_v<StrideB, cutlass::detail::TagToStrideB_t<layout::RowMajor>>)) &&
                                     WARP_NUM >= 2;

    constexpr static uint32_t CTA_M = shape<0>(TileShape{});
    constexpr static uint32_t CTA_N = shape<1>(TileShape{});
    constexpr static uint32_t CTA_K = shape<2>(TileShape{});

    // AIU N-consolidation: merge K-direction AIU loads into one instruction
    static constexpr int AIU_CUBE_W = 128;                // 128 int8 elements = 128 bytes per AIU slab
    static constexpr int AIU_CUBE_N = CTA_K / AIU_CUBE_W; // Number of K-slabs to consolidate

    // b32x4 is not avaliable for nopad interface, as the scale is not 16 byte alinged
    // maybe b32x4 has better perf for the other interface
    using ScaleCopyAtomWidth = cute::uint32_t;
    static constexpr uint32_t MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMma{}));
    constexpr static uint32_t ScaleGranularity = sizeof(ScaleCopyAtomWidth) / sizeof(float);
    static constexpr int ScaleMsPerThread =
        cute::ceil_div(size<0>(TileShape{}), Int<MaxThreadsPerBlock * ScaleGranularity>{});
    static constexpr int ScaleNsPerThread =
        cute::ceil_div(size<1>(TileShape{}), Int<MaxThreadsPerBlock * ScaleGranularity>{});

    static constexpr int MmaTileM = TiledMma().template tile_size_mnk<0>();
    static constexpr int MmaTileN = TiledMma().template tile_size_mnk<1>();

    // ScaleA
    using GmemTiledCopyScaleA = decltype(make_tiled_copy(
        Copy_Atom<PPU_CP_ASYNC_CACHEGLOBAL<ScaleCopyAtomWidth>, ElementScale>{},
        Layout<Shape<Int<CTA_M / ScaleMsPerThread>, _1>>{}, Layout<Shape<Int<ScaleMsPerThread>, _1>>{}));

    // ScaleB
    using GmemTiledCopyScaleB = decltype(make_tiled_copy(
        Copy_Atom<PPU_CP_ASYNC_CACHEGLOBAL<ScaleCopyAtomWidth>, ElementScale>{},
        Layout<Shape<Int<CTA_N / ScaleNsPerThread>, _1>>{}, Layout<Shape<Int<ScaleNsPerThread>, _1>>{}));

    using SmemLayoutAtomScale = Layout<Shape<Int<ScaleGranularity>, _1>>;
    using SmemLayoutScaleA = decltype(tile_to_shape(
        SmemLayoutAtomScale{}, make_shape(Int<CTA_M>{}, Int<1>{}, Int<1>{}))); // assert CTA_SCALE_K = 1, gs >= cta_k
    using SmemLayoutScaleB = decltype(tile_to_shape(
        SmemLayoutAtomScale{}, make_shape(Int<CTA_N>{}, Int<1>{}, Int<1>{}))); // assert CTA_SCALE_K = 1, gs >= cta_k

    using StrideScale = cute::Stride<_1, int64_t, int64_t>;

    static_assert(DispatchPolicy::Stages >= 2, "CpAsync mainloop must have at least 2 stages in the pipeline.");

    using typename Base::SharedStorage;

    using typename Base::Arguments;

    // Device side kernel params
    using Params = Arguments;

    // Copy descriptors are initialized on device rather than passed through Params.
    // put gmem_tiled_copy here and copy desc in kernel to simplify rtc usage
    // The inherited constructor initializes these descriptors. Reuse its
    // storage as well; shadowing it would leave the derived copies uninitialized.
    using Base::gmem_tiled_copy_A;
    using Base::gmem_tiled_copy_B;
    using Base::gmem_tiled_copy_scaleA;
    using Base::gmem_tiled_copy_scaleB;
    //
    // Methods
    //

    using Base::CollectiveMma;

    template <class ProblemShape_MNKL, class BlockCoord_MNKL>
    CUTLASS_DEVICE auto load_init(ProblemShape_MNKL const &problem_shape_MNKL, BlockCoord_MNKL const &blk_coord_mnkl,
                                  Params const &params, int M, int offset_m, int64_t offset_b, ElementA const *ptr_A,
                                  ElementB const *ptr_B) {
        auto [_M, N, K, L] = problem_shape_MNKL;
        auto [m_coord, n_coord, _, l_coord] = blk_coord_mnkl;
        // load init A
        Tensor mA_mkl = make_tensor(make_gmem_ptr(ptr_A), make_shape(M, K, L), params.dA);         // (m,k,l)
        Tensor mA_mk = make_mix_tensor_like(mA_mkl(_, _, l_coord));                                // (m,k)
        Tensor gA = local_tile(mA_mk, TileShape{}, take<0, 3>(blk_coord_mnkl), Step<_1, X, _1>{}); // (BLK_M,BLK_K,k)

        // load init B
        Tensor mB_nkl = make_tensor(make_gmem_ptr(ptr_B), make_shape(N, K, L), params.dB);         //(n,k,l)
        Tensor mB_nk = make_mix_tensor_like(mB_nkl(_, _, l_coord));                                // (n,k)
        Tensor gB = local_tile(mB_nk, TileShape{}, take<0, 3>(blk_coord_mnkl), Step<X, _1, _1>{}); // (BLK_N,BLK_K,k)

        // // load init scale A/B
        Tensor mSFA_mk = [&] {
            if constexpr (AG::PacketK) {
                constexpr int ScaleRowStride = (AG::PacketK + AG::PacketPadding) / sizeof(float);
                return make_tensor(make_gmem_ptr(params.ptr_scale_A + offset_m * ScaleRowStride), make_shape(M, 1),
                                   make_stride(Int<ScaleRowStride>{}, _1{}));
            } else {
                return make_tensor(make_gmem_ptr(params.ptr_scale_A + offset_m), make_shape(M, 1));
            }
        }();
        auto sfa_shape = make_shape(Int<CTA_M>{}, Int<1>{});
        Tensor gSFA = local_tile(mSFA_mk, sfa_shape, make_coord(m_coord, _)); // (BLK_N, 1, scale_k)
        Tensor iSFA_mk = make_identity_tensor(sfa_shape);
        Tensor cSFA = local_tile(iSFA_mk, sfa_shape, make_coord(m_coord, _));

        Tensor mSFB_nk =
            make_tensor(make_gmem_ptr(params.ptr_scale_B + offset_b / K), make_shape(N, 1)); // (n,scale_k,l)
        auto sfb_shape = make_shape(Int<CTA_N>{}, Int<1>{});
        Tensor gSFB = local_tile(mSFB_nk, sfb_shape, make_coord(n_coord, _)); // (BLK_N, 1, scale_k)
        Tensor iSFB_nk = make_identity_tensor(sfb_shape);
        Tensor cSFB = local_tile(iSFB_nk, sfb_shape, make_coord(n_coord, _));

        return cute::make_tuple(gA, gB, cute::make_tuple(gSFA, cSFA), cute::make_tuple(gSFB, cSFB));
    }

    using Base::to_underlying_arguments;

    using Base::get_workspace_size;

    using Base::initialize_workspace;

    /// Perform a collective-scoped matrix multiply-accumulate
    template <class... Ts, class FrgTensorD, class FrgTensorC, class KTileIterator, class ResidueMNK,
              class Readiness = deep_gemm::gemm_comm::GemmAGNoReadiness>
    CUTLASS_DEVICE void operator()(FrgTensorD &accum, cute::tuple<Ts...> const &load_inputs,
                                   FrgTensorC const &src_accum, KTileIterator k_tile_iter, int k_tile_count,
                                   ResidueMNK residue_mnk, int thread_idx, char *smem_buf, Readiness const &ag = {},
                                   int ag_row0 = 0) {
        using namespace cute;

        static_assert(is_rmem<FrgTensorD>::value, "D tensor must be rmem resident.");
        static_assert(is_rmem<FrgTensorC>::value, "C tensor must be rmem resident.");
        static_assert(rank(SmemLayoutA{}) == 3, "MainloopPPUCpAsync must have a pipeline mode in the smem layout.");
        static_assert(rank(SmemLayoutB{}) == 3, "MainloopPPUCpAsync must have a pipeline mode in the smem layout.");

        int warp_idx = canonical_warp_idx_sync();

        Tensor gA = get<0>(load_inputs);
        Tensor gB = get<1>(load_inputs);

        // Construct shared memory tiles
        SharedStorage &storage = *reinterpret_cast<SharedStorage *>(smem_buf);
        Tensor sA = make_tensor(make_smem_ptr(storage.smem_a.data()), SmemLayoutA{}); // (BLK_M,BLK_K,PIPE)
        Tensor sB = make_tensor(make_smem_ptr(storage.smem_b.data()), SmemLayoutB{}); // (BLK_N,BLK_K,PIPE)

        CUTE_STATIC_ASSERT_V(size<0>(gA) == size<0>(sA));                   // BLK_M
        CUTE_STATIC_ASSERT_V(size<1>(gA) == size<1>(sA));                   // BLK_K
        CUTE_STATIC_ASSERT_V(size<0>(gB) == size<0>(sB));                   // BLK_N
        CUTE_STATIC_ASSERT_V(size<1>(gB) == size<1>(sB));                   // BLK_K
        CUTE_STATIC_ASSERT_V(size<1>(sA) == size<1>(sB));                   // BLK_K
        CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sA)); // PIPE
        CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sB)); // PIPE

        // Partition the copying of A and B tiles across the threads
        auto gmem_thr_copy_A = gmem_tiled_copy_A.get_slice(thread_idx);
        auto gmem_thr_copy_B = gmem_tiled_copy_B.get_slice(thread_idx);

        Tensor tAgA = gmem_thr_copy_A.partition_S(gA); // (ACPY,ACPY_M,ACPY_K,k)
        Tensor tAsA = gmem_thr_copy_A.partition_D(sA); // (ACPY,ACPY_M,ACPY_K,PIPE)
        Tensor tBgB = gmem_thr_copy_B.partition_S(gB); // (BCPY,BCPY_N,BCPY_K,k)
        Tensor tBsB = gmem_thr_copy_B.partition_D(sB); // (BCPY,BCPY_N,BCPY_K,PIPE)

        Tensor gSFA = get<2, 0>(load_inputs);
        Tensor gSFB = get<3, 0>(load_inputs);
        Tensor cSFA = get<2, 1>(load_inputs);
        Tensor cSFB = get<3, 1>(load_inputs);

        constexpr int FixedKTiles = AG::CopyEngine ? AG::K / CTA_K : 0;
        constexpr bool FullKTiles =
            AG::Enabled && AG::Channelwise && AG::CopyEngine && !DenseS2Opt && AG::K % CTA_K == 0;
        constexpr bool UnrollShortK = FullKTiles && AG::K == 512 && FixedKTiles >= 2 && FixedKTiles <= 8 &&
                                      CTA_M >= 128 && CTA_N >= 128 && CTA_N <= 384;
        constexpr bool FixedRefill =
            FullKTiles && AG::M >= 32 * CTA_M && AG::K > 2048 && AG::K <= 4096 && FixedKTiles > DispatchPolicy::Stages;
        if constexpr (FixedRefill || UnrollShortK)
            k_tile_count = FixedKTiles;
        int last_stage = k_tile_count % DispatchPolicy::Stages;
        ElementScale *scale_a_smem_ptr = reinterpret_cast<ElementScale *>(tAsA(_, _, _, last_stage).data().get());
        ElementScale *scale_b_smem_ptr = reinterpret_cast<ElementScale *>(tBsB(_, _, _, last_stage).data().get());
        Tensor sSA = make_tensor(make_smem_ptr(scale_a_smem_ptr), SmemLayoutScaleA{});
        Tensor sSB = make_tensor(make_smem_ptr(scale_b_smem_ptr), SmemLayoutScaleB{});

        auto gmem_thr_copy_scaleA = gmem_tiled_copy_scaleA.get_slice(thread_idx);
        auto gmem_thr_copy_scaleB = gmem_tiled_copy_scaleB.get_slice(thread_idx);

        Tensor tSgSA = gmem_thr_copy_scaleA.partition_S(gSFA);
        Tensor tSsSA = gmem_thr_copy_scaleA.partition_D(sSA);
        Tensor tSFAcSFA = gmem_thr_copy_scaleA.partition_S(cSFA);

        Tensor tSgSB = gmem_thr_copy_scaleB.partition_S(gSFB);
        Tensor tSsSB = gmem_thr_copy_scaleB.partition_D(sSB);
        Tensor tSFBcSFB = gmem_thr_copy_scaleB.partition_S(cSFB);

        Tensor tSpSA = make_tensor<bool>(shape(tSsSA));
        Tensor tSpSB = make_tensor<bool>(shape(tSsSB));
        for (int i = 0; i < size(tSpSA); ++i) {
            tSpSA(i) = get<0>(tSFAcSFA(i)) < get<0>(residue_mnk);
        }
        for (int i = 0; i < size(tSpSB); ++i) {
            tSpSB(i) = get<0>(tSFBcSFB(i)) < get<1>(residue_mnk);
        }
        bool scaleCopySendDone = false;

        if constexpr (AG::Enabled && AG::LateWait) {
            // B's independent producer can prefetch while A's producer waits. The
            // existing first pipeline CTA barrier also orders subsequent scale reads.
            if (warp_idx == 0) {
                ag.wait_producer(ag_row0, AG::BM);
            }
        }
        // Start async loads for all pipes but the last.
        constexpr bool SplitInitialAIU = SplitAIU || (AG::Enabled && AG::Channelwise && AG::CopyEngine &&
                                                      AG::PacketLateWait && AG::World == 8 && WARP_NUM >= 2);
        CUTLASS_PRAGMA_UNROLL
        for (int k_pipe = 0; k_pipe < DispatchPolicy::Stages; ++k_pipe) {
            if (k_tile_count > 0) {
                {
                    copy_aiu<SplitInitialAIU>(gmem_tiled_copy_A, tAgA(_, _, _, *k_tile_iter), tAsA(_, _, _, k_pipe),
                                              gmem_tiled_copy_B, tBgB(_, _, _, *k_tile_iter), tBsB(_, _, _, k_pipe),
                                              warp_idx);
                }
            }
            cp_async_fence();
            --k_tile_count;
            ++k_tile_iter;
        }

        //
        // MMA Atom partitioning
        //

        // Tile MMA compute thread partitions and allocate accumulators
        TiledMma tiled_mma;
        auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
        Tensor tCrA = thr_mma.partition_fragment_A(sA(_, _, 0)); // (MMA,MMA_M,MMA_K)
        Tensor tCrB = thr_mma.partition_fragment_B(sB(_, _, 0)); // (MMA,MMA_N,MMA_K)

        CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum));     // MMA_M
        CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(src_accum)); // MMA_M
        CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum));     // MMA_N
        CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(src_accum)); // MMA_N
        CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));      // MMA_K

        //
        // Copy Atom retiling
        //

        auto smem_tiled_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
        auto smem_thr_copy_A = smem_tiled_copy_A.get_thread_slice(warp_idx * 32);
        Tensor tCsA = smem_thr_copy_A.partition_S(make_mix_tensor_like(sA)); // (CPY,CPY_M,CPY_K,PIPE)
        Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);              // (CPY,CPY_M,CPY_K)
        CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));      // CPY_M
        CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCrA_copy_view));      // CPY_K

        auto smem_tiled_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
        auto smem_thr_copy_B = smem_tiled_copy_B.get_thread_slice(warp_idx * 32);
        Tensor tCsB = smem_thr_copy_B.partition_S(make_mix_tensor_like(sB)); // (CPY,CPY_N,CPY_K,PIPE)
        Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);              // (CPY,CPY_N,CPY_K)
        CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));      // CPY_N
        CUTE_STATIC_ASSERT_V(size<2>(tCsB) == size<2>(tCrB_copy_view));      // CPY_K

        Tensor mma_acc = make_fragment_like<ElementAccumulator>(accum);
        clear(mma_acc);

        // Keep long FP8 dot products in short MMA segments, then combine their
        // partial sums with FP32 vector additions before applying row scales.
        constexpr bool kPromoteFp8 = AG::PromoteFp8 && cute::is_same_v<ElementA, cutlass::float_e4m3_t>;
        constexpr int kPromotionAtoms = 512 / size<2>(typename TiledMma::AtomShape_MNK{});
        constexpr int kAtomsPerTile = CUTE_STATIC_V(size<2>(tCrA));
        constexpr bool kPromoteByTile = AG::Promotion && kPromoteFp8 && kPromotionAtoms % kAtomsPerTile == 0;
        constexpr bool kPromoteInGroups = AG::Promotion == 2 && kPromoteByTile;
        Tensor promoted_acc = make_fragment_like<ElementAccumulator>(accum);
        if constexpr (kPromoteFp8) {
            clear(promoted_acc);
        }
        int promotion_steps = 0;
        const auto promote = [&] {
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < size(mma_acc); ++i) {
                promoted_acc(i) += mma_acc(i);
                mma_acc(i) = ElementAccumulator(0);
            }
            promotion_steps = 0;
        };

        // scale A/B
        using SmemCopyLayoutScaleB =
            decltype(tile_to_shape(Layout<Shape<_1, Int<ScaleNsPerThread>>>{},
                                   make_shape(Int<1>{}, Int<CTA_N>{}, Int<DispatchPolicy::Stages>{})));
        Tensor sSB_copy = make_tensor(sSB.data(), SmemCopyLayoutScaleB{});
        Tensor tCrSA = make_fragment_like<ElementScale>(thr_mma.partition_fragment_C(sSA(_, _, Int<0>{})));
        Tensor tCrSB = make_fragment_like<ElementScale>(thr_mma.partition_fragment_C(sSB_copy(_, _, Int<0>{})));

        using SmemCopyAtomScale =
            Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<cutlass::sizeof_bits<ElementScale>::value>,
                      ElementScale>;
        auto smem_tiled_copy_ScaleA = make_tiled_copy_C(SmemCopyAtomScale{}, tiled_mma);
        // When WarpOnK > 1, K>0 warps must read the same scale factor positions as K=0 warps
        // because scale factors only have MN dimensions (no K dimension).
        // The tiled_copy_C thread layout includes WarpOnK, causing K>0 threads to map to
        // out-of-range SMEM positions. Remap thread_idx to strip the K-warp contribution.
        constexpr int kThreadsPerMN_scale =
            CUTE_STATIC_V(size(TiledMma{})) / CUTE_STATIC_V(size<3>(typename TiledMma::ThrLayoutVMNK{}));
        int thread_idx_for_scale = thread_idx % kThreadsPerMN_scale;
        auto smem_thr_copy_ScaleA = smem_tiled_copy_ScaleA.get_thread_slice(thread_idx_for_scale);
        Tensor tCsSA = smem_thr_copy_ScaleA.partition_S(sSA);
        Tensor tCrSA_copy_view = smem_thr_copy_ScaleA.retile_D(tCrSA);

        auto smem_tiled_copy_ScaleB = make_tiled_copy_C(SmemCopyAtomScale{}, tiled_mma);
        auto smem_thr_copy_ScaleB = smem_tiled_copy_ScaleB.get_thread_slice(thread_idx_for_scale);
        Tensor tCsSB = smem_thr_copy_ScaleB.partition_S(sSB_copy);
        Tensor tCrSB_copy_view = smem_thr_copy_ScaleB.retile_D(tCrSB);

        //
        // PIPELINED MAIN LOOP
        //

        // Current pipe index in smem to read from
        int smem_pipe_read = 0;
        // Current pipe index in smem to write to
        int smem_pipe_write = 0;

        Tensor tCsA_p = tCsA(_, _, _, smem_pipe_read);
        Tensor tCsB_p = tCsB(_, _, _, smem_pipe_read);
        Tensor tCsSA_p = tCsSA(_, _, _, smem_pipe_read);
        Tensor tCsSB_p = tCsSB(_, _, _, smem_pipe_read);

        // Size of the register pipeline
        auto K_BLOCK_MAX = size<2>(tCrA_copy_view);
        auto K_ATOM_PER_COPY = size<2>(tCrA) / size<2>(tCrA_copy_view);

        // PREFETCH register pipeline
        if (K_BLOCK_MAX > 1) {
            // Wait until our first prefetched tile is loaded in
            cp_async_wait<DispatchPolicy::Stages - 1>();
            BlockSync::sync();

            // Prefetch the first rmem from the first k-tile
            copy(smem_tiled_copy_A, tCsA_p(_, _, Int<0>{}), tCrA_copy_view(_, _, Int<0>{}));
            copy(smem_tiled_copy_B, tCsB_p(_, _, Int<0>{}), tCrB_copy_view(_, _, Int<0>{}));
        }

        enum class PipelineCopy { Native, Operands, Scales, Empty };
        auto process_kblock_iterations = [&](int k_block, auto action) {
            constexpr PipelineCopy Copy = decltype(action)::value;
            if (k_block == K_BLOCK_MAX - 1) {
                if constexpr (DenseS2Opt && DispatchPolicy::Stages == 2) {
                    cp_async_wait<1>();
                    BlockSync::sync();
                }
                // Slice the smem_pipe_read smem
                tCsA_p = tCsA(_, _, _, smem_pipe_read);
                tCsB_p = tCsB(_, _, _, smem_pipe_read);
            }

            // Load A, B shmem->regs for k_block+1
            auto k_block_next = (k_block + Int<1>{}) % K_BLOCK_MAX; // static
            copy(smem_tiled_copy_A, tCsA_p(_, _, k_block_next), tCrA_copy_view(_, _, k_block_next));
            copy(smem_tiled_copy_B, tCsB_p(_, _, k_block_next), tCrB_copy_view(_, _, k_block_next));

            CUTLASS_PRAGMA_UNROLL
            for (int k_loop = 0; k_loop < K_ATOM_PER_COPY; k_loop++) {
                auto atom_idx = k_block * K_ATOM_PER_COPY + k_loop;
                // Transform before compute
                cute::transform(tCrA(_, _, atom_idx), TransformA{});
                cute::transform(tCrB(_, _, atom_idx), TransformB{});
                // gemm for one tiled_mma atom on K
                cute::gemm(tiled_mma, mma_acc, tCrA(_, _, atom_idx), tCrB(_, _, atom_idx), mma_acc);
                if constexpr (kPromoteFp8 && !kPromoteByTile) {
                    if (++promotion_steps == kPromotionAtoms)
                        promote();
                }
            }

            if constexpr (kPromoteByTile && !kPromoteInGroups) {
                // A tile boundary coincides with each 512-element promotion boundary.
                if (k_block == K_BLOCK_MAX - 1 && ++promotion_steps == kPromotionAtoms / kAtomsPerTile)
                    promote();
            }

            // Copy gmem to smem after computing gemm on each k-pipe
            if (k_block == K_BLOCK_MAX - 2) {

                // Commit the smem for smem_pipe_read
                if constexpr (DenseS2Opt) {
                    if constexpr (DispatchPolicy::Stages > 2) {
                        cp_async_wait<DispatchPolicy::Stages - 2>();
                        BlockSync::sync();
                    } else {
                        BlockSync::sync();
                    }
                } else {
                    cp_async_wait<DispatchPolicy::Stages - 2>();
                    BlockSync::sync();
                }

                const bool load_operands =
                    Copy == PipelineCopy::Native ? k_tile_count > 0 : Copy == PipelineCopy::Operands;
                const bool load_scales =
                    Copy == PipelineCopy::Native ? !scaleCopySendDone : Copy == PipelineCopy::Scales;
                if (load_operands) {
                    copy_aiu<SplitAIU>(gmem_tiled_copy_A, tAgA(_, _, _, *k_tile_iter), tAsA(_, _, _, smem_pipe_write),
                                       gmem_tiled_copy_B, tBgB(_, _, _, *k_tile_iter), tBsB(_, _, _, smem_pipe_write),
                                       warp_idx);
                } else if (load_scales) {
                    copy_if(gmem_tiled_copy_scaleA, tSpSA, tSgSA(_, _, _, 0), tSsSA(_, _, _, 0));
                    copy_if(gmem_tiled_copy_scaleB, tSpSB, tSgSB(_, _, _, 0), tSsSB(_, _, _, 0));
                    scaleCopySendDone = true;
                }
                cp_async_fence();

                --k_tile_count;
                ++k_tile_iter;
                // Advance the pipe -- Doing it here accounts for K_BLOCK_MAX = 1 (no rmem pipe)
                ++smem_pipe_read;
                smem_pipe_read = (smem_pipe_read == DispatchPolicy::Stages) ? 0 : smem_pipe_read;
                smem_pipe_write = smem_pipe_read;
            }
        };

        const auto process_tile = [&](auto action) {
            for_each(make_int_sequence<K_BLOCK_MAX>{},
                     [&](auto k_block) { process_kblock_iterations(k_block, action); });
        };
        constexpr auto NativeCopy = std::integral_constant<PipelineCopy, PipelineCopy::Native>{};

        if constexpr (FixedRefill) {
            static_assert(!kPromoteFp8);
            // Issue the remaining operand loads, then use the single unused slot
            // for scales while retiring the prefetched operand tiles.
            constexpr auto Operands = std::integral_constant<PipelineCopy, PipelineCopy::Operands>{};
            constexpr auto Scales = std::integral_constant<PipelineCopy, PipelineCopy::Scales>{};
            constexpr auto Empty = std::integral_constant<PipelineCopy, PipelineCopy::Empty>{};
            CUTLASS_PRAGMA_NO_UNROLL
            for (int tile = 0; tile < FixedKTiles - DispatchPolicy::Stages; ++tile)
                process_tile(Operands);
            process_tile(Scales);
            for_each(make_int_sequence<DispatchPolicy::Stages - 1>{}, [&](auto) { process_tile(Empty); });
        } else if constexpr (kPromoteInGroups) {
            // Keep the same promotion interval and drain schedule. Express each
            // complete segment as a static sequence to avoid a per-tile counter.
            constexpr int TilesPerGroup = kPromotionAtoms / kAtomsPerTile;
            // For a statically complete dot, the epilogue can combine the last
            // segment directly with the preceding FP32 sum.
            constexpr bool KeepLastSegment = AG::K != 0 && AG::K % (CTA_K * TilesPerGroup) == 0;
            const int groups = (k_tile_count + DispatchPolicy::Stages) / TilesPerGroup;
            const auto process_segment = [&] {
                CUTLASS_PRAGMA_UNROLL
                for (int tile = 0; tile < TilesPerGroup; ++tile)
                    process_tile(NativeCopy);
            };
            CUTLASS_PRAGMA_NO_UNROLL
            for (int group = 0; group < groups - int(KeepLastSegment); ++group) {
                process_segment();
                promote();
            }
            if constexpr (KeepLastSegment)
                process_segment();
        } else if constexpr (UnrollShortK) {
            static_assert(!kPromoteFp8);
            for_each(make_int_sequence<FixedKTiles>{}, [&](auto) { process_tile(NativeCopy); });
        } else {
            process_tile(NativeCopy);
        }

        if constexpr (!FixedRefill && !UnrollShortK) {
            CUTLASS_PRAGMA_NO_UNROLL
            while (k_tile_count > -DispatchPolicy::Stages)
                process_tile(NativeCopy);
        }

        // TODO: original cutlass3 miss this sync
        cp_async_wait<0>();
        BlockSync::sync();

        copy(smem_tiled_copy_ScaleA, tCsSA_p(_, _, Int<0>{}), tCrSA_copy_view(_, _, Int<0>{}));
        copy(smem_tiled_copy_ScaleB, tCsSB_p(_, Int<0>{}, _), tCrSB_copy_view(_, Int<0>{}, _));

        if constexpr (kPromoteFp8) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < size(mma_acc); ++i) {
                mma_acc(i) += promoted_acc(i);
            }
        }

        // dequantize
        CUTLASS_PRAGMA_UNROLL
        for (int n = 0; n < cute::size<2>(accum); ++n) {
            CUTLASS_PRAGMA_UNROLL
            for (int m = 0; m < cute::size<1>(accum); ++m) {
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < cute::size<0>(accum); ++i) {
                    accum(i, m, n) = mma_acc(i, m, n) * tCrSA(i, m, Int<0>{}) * tCrSB(i, Int<0>{}, n);
                }
            }
        }

        BlockSync::sync();
    }
};
/////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace cutlass::gemm::collective

////////////////////////////////////////////////////////////////////////////////
// DenseGemm-specific kernel class — reads N, K from scheduler params at runtime
////////////////////////////////////////////////////////////////////////////////

namespace deep_gemm::gemm_comm {
#if defined(DG_GEMM_RS_M)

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
