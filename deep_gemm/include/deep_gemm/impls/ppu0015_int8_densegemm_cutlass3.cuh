#pragma once
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

/// \file int8_densegemm_cutlass3.cuh
/// \brief Standalone INT8 DenseGemm kernel — SHAPE_N/SHAPE_K are runtime arguments.
/// Extracted from int8_gemm_cutlass3.cuh, removing MoeDynamicTile, GroupedMasked,
/// and all non-DenseGemm paths.

// Self-contained INT8 DenseGemm header: the MainloopPPUAiuA8W8 dispatch policy
// and its CollectiveMma specialization are copied verbatim below (from
// int8_gemm_cutlass3.cuh) so this header no longer depends on the group-GEMM
// header. The direct underlying includes below mirror int8_gemm_cutlass3.cuh.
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

using namespace cute;

////////////////////////////////////////////////////////////////////////////////
// MainloopPPUAiuA8W8 dispatch policy + CollectiveMma specialization
// (copied verbatim from int8_gemm_cutlass3.cuh; group GEMM keeps its own copy).
////////////////////////////////////////////////////////////////////////////////

namespace cutlass::gemm {

template<int Stages_, typename Schedule_ = KernelAiuMultistage, bool DenseS2Opt_ = false>
struct MainloopPPUAiuA8W8 {
  constexpr static int Stages = Stages_;
  using ArchTag = arch::PPU0015;
  using Schedule = Schedule_;
  using ClusterShape = Shape<_1,_1,_1>;
  static constexpr bool DenseS2Opt = DenseS2Opt_;
};

} // namespace cutlass::gemm

namespace cutlass::gemm::collective {

/////////////////////////////////////////////////////////////////////////////////////////////////

template <
  typename Arch_,
  int Stages,
  class KernelSchedule,
  bool DenseS2Opt,
  class TileShape_,
  class ElementA_,
  class StrideA_,
  class ElementB_,
  class StrideB_,
  class TiledMma_,
  class GmemTiledCopyA_,
  class SmemLayoutAtomA_,
  class SmemCopyAtomA_,
  class TransformA_,
  class GmemTiledCopyB_,
  class SmemLayoutAtomB_,
  class SmemCopyAtomB_,
  class TransformB_>
struct CollectiveMma<
    Arch_,
    MainloopPPUAiuA8W8<Stages, KernelSchedule, DenseS2Opt>,
    TileShape_,
    ElementA_,
    StrideA_,
    ElementB_,
    StrideB_,
    TiledMma_,
    GmemTiledCopyA_,
    SmemLayoutAtomA_,
    SmemCopyAtomA_,
    TransformA_,
    GmemTiledCopyB_,
    SmemLayoutAtomB_,
    SmemCopyAtomB_,
    TransformB_> {
  //
  // Type Aliases
  //
  using DispatchPolicy = MainloopPPUAiuA8W8<Stages, KernelSchedule, DenseS2Opt>;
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
  static_assert((size<0>(TileShape{}) % size<0>(SmemLayoutAtomA{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");
  static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomA{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");

  static_assert(rank(SmemLayoutAtomB{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
  static_assert((size<1>(TileShape{}) % size<0>(SmemLayoutAtomB{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");
  static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomB{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");

  using SmemLayoutA = decltype(tile_to_shape(
      SmemLayoutAtomA{},
      make_shape(shape<0>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{})));
  using SmemLayoutB = decltype(tile_to_shape(
      SmemLayoutAtomB{},
      make_shape(shape<1>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{})));

  // tile256x256 && !NT trans, use sigle warp to issue AIU LOAD
  static constexpr int WARP_NUM = cute::size(TiledMma{}) / 32;
  static constexpr bool SplitAIU = (size<0>(TileShape{}) != 256 || size<1>(TileShape{}) != 256
              || (is_same_v<StrideA, cutlass::detail::TagToStrideA_t<layout::ColumnMajor>>
                  && is_same_v<StrideB, cutlass::detail::TagToStrideB_t<layout::RowMajor>>)) &&
              WARP_NUM >= 2;

  constexpr static uint32_t CTA_M = shape<0>(TileShape{});
  constexpr static uint32_t CTA_N = shape<1>(TileShape{});
  constexpr static uint32_t CTA_K = shape<2>(TileShape{});

  // AIU N-consolidation: merge K-direction AIU loads into one instruction
  static constexpr int AIU_CUBE_W = 128;           // 128 int8 elements = 128 bytes per AIU slab
  static constexpr int AIU_CUBE_N = CTA_K / AIU_CUBE_W;  // Number of K-slabs to consolidate

  // b32x4 is not avaliable for nopad interface, as the scale is not 16 byte alinged
  // maybe b32x4 has better perf for the other interface
  using ScaleCopyAtomWidth = cute::uint32_t;
  static constexpr uint32_t MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMma{}));
  constexpr static uint32_t ScaleGranularity = sizeof(ScaleCopyAtomWidth) / sizeof(float);
  static constexpr int ScaleMsPerThread = cute::ceil_div(size<0>(TileShape{}), Int<MaxThreadsPerBlock * ScaleGranularity>{});
  static constexpr int ScaleNsPerThread = cute::ceil_div(size<1>(TileShape{}), Int<MaxThreadsPerBlock * ScaleGranularity>{});

  static constexpr int MmaTileM = TiledMma().template tile_size_mnk<0>();
  static constexpr int MmaTileN = TiledMma().template tile_size_mnk<1>();

  // ScaleA
  using GmemTiledCopyScaleA = decltype(
    make_tiled_copy(Copy_Atom<PPU_CP_ASYNC_CACHEGLOBAL<ScaleCopyAtomWidth>, ElementScale>{},
                    Layout<Shape <Int<CTA_M / ScaleMsPerThread>, _1>>{},
                    Layout<Shape <Int<ScaleMsPerThread>,_1>>{}));

  // ScaleB
  using GmemTiledCopyScaleB = decltype(
    make_tiled_copy(Copy_Atom<PPU_CP_ASYNC_CACHEGLOBAL<ScaleCopyAtomWidth>, ElementScale>{},
                    Layout<Shape <Int<CTA_N / ScaleNsPerThread>, _1>>{},
                    Layout<Shape <Int<ScaleNsPerThread>,_1>>{}));

  using SmemLayoutAtomScale = Layout<Shape<Int<ScaleGranularity>, _1>>;
  using SmemLayoutScaleA = decltype(tile_to_shape(
      SmemLayoutAtomScale{},
      make_shape(Int<CTA_M>{}, Int<1>{}, Int<1>{})));   // assert CTA_SCALE_K = 1, gs >= cta_k
  using SmemLayoutScaleB = decltype(tile_to_shape(
      SmemLayoutAtomScale{},
      make_shape(Int<CTA_N>{}, Int<1>{}, Int<1>{})));   // assert CTA_SCALE_K = 1, gs >= cta_k

  using StrideScale = cute::Stride<_1, int64_t, int64_t>;

  static_assert(DispatchPolicy::Stages >= 2, "CpAsync mainloop must have at least 2 stages in the pipeline.");

  struct SharedStorage {
    cute::array_aligned<ElementA, cute::cosize_v<SmemLayoutA>> smem_a;
    cute::array_aligned<ElementB, cute::cosize_v<SmemLayoutB>> smem_b;
  };

  // Host side kernel arguments
  struct Arguments {
    ElementA const* ptr_A;
    StrideA dA;
    ElementB const* ptr_B;
    StrideB dB;
    ElementScale const* ptr_scale_A;
    ElementScale const* ptr_scale_B;
  };

  // Device side kernel params
  using Params = Arguments;

  // Copy descriptors are initialized on device rather than passed through Params.
  // put gmem_tiled_copy here and copy desc in kernel to simplify rtc usage
  GmemTiledCopyA gmem_tiled_copy_A;
  GmemTiledCopyB gmem_tiled_copy_B;

  GmemTiledCopyScaleA gmem_tiled_copy_scaleA;
  GmemTiledCopyScaleB gmem_tiled_copy_scaleB;
  //
  // Methods
  //

  template <class ProblemShape>
  CUTLASS_DEVICE
  CollectiveMma(Params params, ProblemShape problem_shape_MNK) {
    static constexpr bool TransA = is_static<decltype(get<1>(params.dA))>::value ? false : true;
    static constexpr bool TransB = is_static<decltype(get<1>(params.dB))>::value ? false : true;

    auto M = get<0>(problem_shape_MNK);
    auto N = get<1>(problem_shape_MNK);
    auto K = get<2>(problem_shape_MNK);

    using TilerA = typename GmemTiledCopyA::Tiler_MN;
    using TilerB = typename GmemTiledCopyB::Tiler_MN;

    gmem_tiled_copy_A.desc_.template init<ElementA, TransA, get<0>(TilerA{}), get<1>(TilerA{})>(nullptr, M, K, params.dA);
    gmem_tiled_copy_B.desc_.template init<ElementB, TransB, get<0>(TilerB{}), get<1>(TilerB{})>(nullptr, N, K, params.dB);

    gmem_tiled_copy_scaleA = make_tiled_copy(Copy_Atom<PPU_CP_ASYNC_CACHEGLOBAL<ScaleCopyAtomWidth>, ElementScale>{},
                    Layout<Shape <Int<CTA_M / ScaleMsPerThread>, _1>>{},
                    Layout<Shape < Int<ScaleMsPerThread>,_1>>{});

    gmem_tiled_copy_scaleB = make_tiled_copy(Copy_Atom<PPU_CP_ASYNC_CACHEGLOBAL<ScaleCopyAtomWidth>, ElementScale>{},
                    Layout<Shape <Int<CTA_N / ScaleNsPerThread>, _1>>{},
                    Layout<Shape < Int<ScaleNsPerThread>,_1>>{});
  };

  template <class ProblemShape_MNKL, class BlockCoord_MNKL>
  CUTLASS_DEVICE auto
  load_init(ProblemShape_MNKL const& problem_shape_MNKL, BlockCoord_MNKL const& blk_coord_mnkl, Params const& params,
            int M, int offset_m, int64_t offset_b, ElementA const* ptr_A, ElementB const* ptr_B) {
    auto [_M,N,K,L] = problem_shape_MNKL;
    auto [m_coord, n_coord, _, l_coord] = blk_coord_mnkl;
    // load init A
    Tensor mA_mkl = make_tensor(make_gmem_ptr(ptr_A), make_shape(M,K,L), params.dA);   // (m,k,l)
    Tensor mA_mk = make_mix_tensor_like(mA_mkl(_,_,l_coord));                                 // (m,k)
    Tensor gA = local_tile(mA_mk, TileShape{}, take<0,3>(blk_coord_mnkl), Step<_1, X,_1>{});  // (BLK_M,BLK_K,k)

    // load init B
    Tensor mB_nkl = make_tensor(make_gmem_ptr(ptr_B), make_shape(N,K,L), params.dB);   //(n,k,l)
    Tensor mB_nk = make_mix_tensor_like(mB_nkl(_,_,l_coord));                                 // (n,k)
    Tensor gB = local_tile(mB_nk, TileShape{}, take<0,3>(blk_coord_mnkl), Step< X,_1,_1>{});  // (BLK_N,BLK_K,k)

    // // load init scale A/B
    Tensor mSFA_mk = make_tensor(make_gmem_ptr(params.ptr_scale_A + offset_m), make_shape(M,1));      // (n,scale_k,l)
    auto sfa_shape = make_shape(Int<CTA_M>{}, Int<1>{});
    Tensor gSFA = local_tile(mSFA_mk, sfa_shape, make_coord(m_coord, _));    // (BLK_N, 1, scale_k)
    Tensor iSFA_mk = make_identity_tensor(sfa_shape);
    Tensor cSFA = local_tile(iSFA_mk, sfa_shape, make_coord(m_coord, _));

    Tensor mSFB_nk = make_tensor(make_gmem_ptr(params.ptr_scale_B + offset_b / K), make_shape(N,1));           // (n,scale_k,l)
    auto sfb_shape = make_shape(Int<CTA_N>{}, Int<1>{});
    Tensor gSFB = local_tile(mSFB_nk, sfb_shape, make_coord(n_coord, _));    // (BLK_N, 1, scale_k)
    Tensor iSFB_nk = make_identity_tensor(sfb_shape);
    Tensor cSFB = local_tile(iSFB_nk, sfb_shape, make_coord(n_coord, _));

    // if (thread0()) {
    //   int expert_id = offset_b / K / N;
    //   printf("M = %d, m_coord = %d, n_coord = %d, l_coord = %d, offset_m = %d, expert_id = %d, ptr_A = %p, ptr_B = %p, scale_a = %p, scale_b = %p\n",
    //           M, m_coord, n_coord, l_coord, offset_m, expert_id, ptr_A, ptr_B, params.ptr_scale_A + offset_m, params.ptr_scale_B + expert_id * N);
    // }

    return cute::make_tuple(gA, gB, cute::make_tuple(gSFA, cSFA), cute::make_tuple(gSFB, cSFB));
  }

  template <class ProblemShape>
  static constexpr Params
  to_underlying_arguments(ProblemShape const& _, Arguments const& args, void* workspace) {
    (void) workspace;
    return args;
  }

  template <class ProblemShape>
  static size_t
  get_workspace_size(ProblemShape const& problem_shape, Arguments const& args) {
    return 0;
  }

  template <class ProblemShape>
  static cutlass::Status
  initialize_workspace(ProblemShape const& problem_shape, Arguments const& args, void* workspace, hggcStream_t stream, HostAdapter* host_adapter = nullptr) {
    return cutlass::Status::kSuccess;
  }
  /// Perform a collective-scoped matrix multiply-accumulate
  template <
    bool PrimeOnly = false, bool SingleIssuer = false,
    class... Ts,
    class FrgTensorD,
    class FrgTensorC,
    class KTileIterator,
    class ResidueMNK, class Store = decltype(nullptr)
  >
  CUTLASS_DEVICE void
  operator() (
      FrgTensorD &accum,
      cute::tuple<Ts...> const& load_inputs,
      FrgTensorC const &src_accum,
      KTileIterator k_tile_iter, int k_tile_count,
      ResidueMNK residue_mnk,
      int thread_idx,
      char *smem_buf, bool primed = false, Store store = nullptr) {
    using namespace cute;

    static_assert(is_rmem<FrgTensorD>::value, "D tensor must be rmem resident.");
    static_assert(is_rmem<FrgTensorC>::value, "C tensor must be rmem resident.");
    static_assert(rank(SmemLayoutA{}) == 3,
      "MainloopPPUCpAsync must have a pipeline mode in the smem layout.");
    static_assert(rank(SmemLayoutB{}) == 3,
      "MainloopPPUCpAsync must have a pipeline mode in the smem layout.");

    int warp_idx = canonical_warp_idx_sync();

    Tensor gA = get<0>(load_inputs);
    Tensor gB = get<1>(load_inputs);

    // Construct shared memory tiles
    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem_buf);
    Tensor sA = make_tensor(make_smem_ptr(storage.smem_a.data()), SmemLayoutA{}); // (BLK_M,BLK_K,PIPE)
    Tensor sB = make_tensor(make_smem_ptr(storage.smem_b.data()), SmemLayoutB{}); // (BLK_N,BLK_K,PIPE)

    // if (thread0()) {
    //   printf("smem total size = %d, smem_a = %d, smem_b = %d, smem_scale_a = %d, smem_scale_b = %d\n",
    //     sizeof(storage), sizeof(storage.smem_a), sizeof(storage.smem_b), sizeof(storage.smem_scale_a), sizeof(storage.smem_scale_b));
    // }

    CUTE_STATIC_ASSERT_V(size<0>(gA) == size<0>(sA));                          // BLK_M
    CUTE_STATIC_ASSERT_V(size<1>(gA) == size<1>(sA));                          // BLK_K
    CUTE_STATIC_ASSERT_V(size<0>(gB) == size<0>(sB));                          // BLK_N
    CUTE_STATIC_ASSERT_V(size<1>(gB) == size<1>(sB));                          // BLK_K
    CUTE_STATIC_ASSERT_V(size<1>(sA) == size<1>(sB));                          // BLK_K
    CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sA));        // PIPE
    CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sB));        // PIPE

    // Partition the copying of A and B tiles across the threads
    auto gmem_thr_copy_A = gmem_tiled_copy_A.get_slice(thread_idx);
    auto gmem_thr_copy_B = gmem_tiled_copy_B.get_slice(thread_idx);

    Tensor tAgA = gmem_thr_copy_A.partition_S(gA);                             // (ACPY,ACPY_M,ACPY_K,k)
    Tensor tAsA = gmem_thr_copy_A.partition_D(sA);                             // (ACPY,ACPY_M,ACPY_K,PIPE)
    Tensor tBgB = gmem_thr_copy_B.partition_S(gB);                             // (BCPY,BCPY_N,BCPY_K,k)
    Tensor tBsB = gmem_thr_copy_B.partition_D(sB);                             // (BCPY,BCPY_N,BCPY_K,PIPE)

    Tensor gSFA = get<2, 0>(load_inputs);
    Tensor gSFB = get<3, 0>(load_inputs);
    Tensor cSFA = get<2, 1>(load_inputs);
    Tensor cSFB = get<3, 1>(load_inputs);

    int last_stage = k_tile_count % DispatchPolicy::Stages;
    ElementScale * scale_a_smem_ptr = reinterpret_cast<ElementScale*>(tAsA(_,_,_,last_stage).data().get());
    ElementScale * scale_b_smem_ptr = reinterpret_cast<ElementScale*>(tBsB(_,_,_,last_stage).data().get());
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

    // The previous tile can start the AIU loads before its register-only epilogue.
    if (!primed) {
      CUTLASS_PRAGMA_UNROLL
      for (int stage = 0; stage < DispatchPolicy::Stages; ++stage) {
        if (k_tile_count > 0) {
          copy_aiu<SplitAIU && !SingleIssuer>(
            gmem_tiled_copy_A, tAgA(_,_,_,*k_tile_iter), tAsA(_,_,_,stage),
            gmem_tiled_copy_B, tBgB(_,_,_,*k_tile_iter), tBsB(_,_,_,stage), warp_idx);
        }
        cp_async_fence();
        --k_tile_count;
        ++k_tile_iter;
      }
    } else {
      CUTLASS_PRAGMA_UNROLL
      for (int stage = 0; stage < DispatchPolicy::Stages; ++stage) {
        --k_tile_count;
        ++k_tile_iter;
      }
    }
    if constexpr (PrimeOnly) return;

    //
    // MMA Atom partitioning
    //

    // Tile MMA compute thread partitions and allocate accumulators
    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    Tensor tCrA = thr_mma.partition_fragment_A(sA(_,_,0));                     // (MMA,MMA_M,MMA_K)
    Tensor tCrB = thr_mma.partition_fragment_B(sB(_,_,0));                     // (MMA,MMA_N,MMA_K)


    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum));                     // MMA_M
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(src_accum));                 // MMA_M
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum));                     // MMA_N
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(src_accum));                 // MMA_N
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                      // MMA_K

    //
    // Copy Atom retiling
    //

    auto smem_tiled_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
    auto smem_thr_copy_A   = smem_tiled_copy_A.get_thread_slice(warp_idx * 32);
    Tensor tCsA            = smem_thr_copy_A.partition_S(make_mix_tensor_like(sA));                  // (CPY,CPY_M,CPY_K,PIPE)
    Tensor tCrA_copy_view  = smem_thr_copy_A.retile_D(tCrA);                   // (CPY,CPY_M,CPY_K)
    CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));            // CPY_M
    CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCrA_copy_view));            // CPY_K

    auto smem_tiled_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
    auto smem_thr_copy_B   = smem_tiled_copy_B.get_thread_slice(warp_idx * 32);
    Tensor tCsB            = smem_thr_copy_B.partition_S(make_mix_tensor_like(sB));                  // (CPY,CPY_N,CPY_K,PIPE)
    Tensor tCrB_copy_view  = smem_thr_copy_B.retile_D(tCrB);                   // (CPY,CPY_N,CPY_K)
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // CPY_N
    CUTE_STATIC_ASSERT_V(size<2>(tCsB) == size<2>(tCrB_copy_view));            // CPY_K

    Tensor mma_acc = make_fragment_like<ElementAccumulator>(accum);
    clear(mma_acc);

    // scale A/B
    using SmemCopyLayoutScaleB = decltype(tile_to_shape(Layout<Shape<_1, Int<ScaleNsPerThread>>>{},
            make_shape(Int<1>{}, Int<CTA_N>{}, Int<DispatchPolicy::Stages>{})));
    Tensor sSB_copy = make_tensor(sSB.data(), SmemCopyLayoutScaleB{});
    Tensor tCrSA = make_fragment_like<ElementScale>(thr_mma.partition_fragment_C(sSA(_,_,Int<0>{})));
    Tensor tCrSB = make_fragment_like<ElementScale>(thr_mma.partition_fragment_C(sSB_copy(_,_,Int<0>{})));

    using SmemCopyAtomScale = Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<cutlass::sizeof_bits<ElementScale>::value>, ElementScale>;
    auto smem_tiled_copy_ScaleA   = make_tiled_copy_C(SmemCopyAtomScale{}, tiled_mma);
    // When WarpOnK > 1, K>0 warps must read the same scale factor positions as K=0 warps
    // because scale factors only have MN dimensions (no K dimension).
    // The tiled_copy_C thread layout includes WarpOnK, causing K>0 threads to map to
    // out-of-range SMEM positions. Remap thread_idx to strip the K-warp contribution.
    constexpr int kThreadsPerMN_scale = CUTE_STATIC_V(size(TiledMma{})) / CUTE_STATIC_V(size<3>(typename TiledMma::ThrLayoutVMNK{}));
    int thread_idx_for_scale = thread_idx % kThreadsPerMN_scale;
    auto smem_thr_copy_ScaleA     = smem_tiled_copy_ScaleA.get_thread_slice(thread_idx_for_scale);
    Tensor tCsSA                  = smem_thr_copy_ScaleA.partition_S(sSA);
    Tensor tCrSA_copy_view        = smem_thr_copy_ScaleA.retile_D(tCrSA);

    auto smem_tiled_copy_ScaleB   = make_tiled_copy_C(SmemCopyAtomScale{}, tiled_mma);
    auto smem_thr_copy_ScaleB     = smem_tiled_copy_ScaleB.get_thread_slice(thread_idx_for_scale);
    Tensor tCsSB                  = smem_thr_copy_ScaleB.partition_S(sSB_copy);
    Tensor tCrSB_copy_view        = smem_thr_copy_ScaleB.retile_D(tCrSB);

    //
    // PIPELINED MAIN LOOP
    //

    // Current pipe index in smem to read from
    int smem_pipe_read  = 0;
    // Current pipe index in smem to write to
    int smem_pipe_write = 0;

    Tensor tCsA_p = tCsA(_,_,_,smem_pipe_read);
    Tensor tCsB_p = tCsB(_,_,_,smem_pipe_read);
    Tensor tCsSA_p = tCsSA(_,_,_,smem_pipe_read);
    Tensor tCsSB_p = tCsSB(_,_,_,smem_pipe_read);

    // Size of the register pipeline
    auto K_BLOCK_MAX = size<2>(tCrA_copy_view);
    auto K_ATOM_PER_COPY = size<2>(tCrA) / size<2>(tCrA_copy_view);

    // PREFETCH register pipeline
    if (K_BLOCK_MAX > 1) {
      // Wait until our first prefetched tile is loaded in
      cp_async_wait<DispatchPolicy::Stages-1>();
      __syncthreads();

      // Prefetch the first rmem from the first k-tile
      copy(smem_tiled_copy_A, tCsA_p(_,_,Int<0>{}), tCrA_copy_view(_,_,Int<0>{}));
      copy(smem_tiled_copy_B, tCsB_p(_,_,Int<0>{}), tCrB_copy_view(_,_,Int<0>{}));
    }

    auto process_kblock_iterations = [&](int k_block) {
      if (k_block == K_BLOCK_MAX - 1) {
        if constexpr (DenseS2Opt && DispatchPolicy::Stages == 2) {
          cp_async_wait<1>();
          __syncthreads();
        }
        // Slice the smem_pipe_read smem
        tCsA_p = tCsA(_,_,_,smem_pipe_read);
        tCsB_p = tCsB(_,_,_,smem_pipe_read);
      }

      // Load A, B shmem->regs for k_block+1
      auto k_block_next = (k_block + Int<1>{}) % K_BLOCK_MAX;  // static
      copy(smem_tiled_copy_A, tCsA_p(_,_,k_block_next), tCrA_copy_view(_,_,k_block_next));
      copy(smem_tiled_copy_B, tCsB_p(_,_,k_block_next), tCrB_copy_view(_,_,k_block_next));

CUTLASS_PRAGMA_UNROLL
      for (int k_loop = 0; k_loop < K_ATOM_PER_COPY; k_loop++) {
        auto atom_idx = k_block * K_ATOM_PER_COPY + k_loop;
        // Transform before compute
        cute::transform(tCrA(_,_,atom_idx), TransformA{});
        cute::transform(tCrB(_,_,atom_idx), TransformB{});
        // gemm for one tiled_mma atom on K
        cute::gemm(tiled_mma, mma_acc, tCrA(_,_,atom_idx), tCrB(_,_,atom_idx), mma_acc);
      }

      // Copy gmem to smem after computing gemm on each k-pipe
      if (k_block == K_BLOCK_MAX - 2) {

        // Commit the smem for smem_pipe_read
        if constexpr (DenseS2Opt) {
          if constexpr (DispatchPolicy::Stages > 2) {
            cp_async_wait<DispatchPolicy::Stages-2>();
            __syncthreads();
          } else {
            __syncthreads();
          }
        } else {
          cp_async_wait<DispatchPolicy::Stages-2>();
          __syncthreads();
        }

        if (k_tile_count > 0) {
          copy_aiu<SplitAIU && !SingleIssuer>(
            gmem_tiled_copy_A, tAgA(_,_,_,*k_tile_iter), tAsA(_,_,_,smem_pipe_write),
            gmem_tiled_copy_B, tBgB(_,_,_,*k_tile_iter), tBsB(_,_,_,smem_pipe_write),
            warp_idx
          );
        } else if (scaleCopySendDone == false) {
          copy_if(gmem_tiled_copy_scaleA, tSpSA, tSgSA(_,_,_,0), tSsSA(_,_,_,0));
          copy_if(gmem_tiled_copy_scaleB, tSpSB, tSgSB(_,_,_,0), tSsSB(_,_,_,0));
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

    constexpr int blocks = decltype(K_BLOCK_MAX)::value;
    constexpr bool can_trim = cute::is_same_v<ElementA, cutlass::float_e4m3_t> &&
        DispatchPolicy::Stages == 2 && blocks >= 4 && blocks % 2 == 0 &&
        size<3>(typename TiledMma::ThrLayoutVMNK{}) == 1;
    // Keep a full step for a single tile so the scales are still issued.
    const bool half_tail = can_trim && int(get<2>(residue_mnk)) <= -int(CTA_K / 2) &&
                           k_tile_count > 1 - DispatchPolicy::Stages;
    if constexpr (!can_trim) {
      for_each(make_int_sequence<K_BLOCK_MAX>{}, [&] (auto kb) { process_kblock_iterations(kb); });
    }
    CUTLASS_PRAGMA_NO_UNROLL
    while (k_tile_count > int(half_tail) - DispatchPolicy::Stages) {
      for_each(make_int_sequence<K_BLOCK_MAX>{}, [&] (auto kb) { process_kblock_iterations(kb); });
    }
    if constexpr (can_trim) {
      if (half_tail) {
        for_each(make_int_sequence<blocks / 2>{}, [&] (auto kb) { process_kblock_iterations(kb); });
      }
    }

    // TODO: original cutlass3 miss this sync
    cp_async_wait<0>();
    __syncthreads();

    // if (thread0()) {
    //   print("    gSFA="); print(gSFA); print('\n');
    //   print("    tSgSA="); print(tSgSA); print('\n');
    //   print_tensor(tSgSA);
    //   print("    tSsSA="); print(tSsSA); print('\n');
    //   print_tensor(tSsSA);
    // }
    copy(smem_tiled_copy_ScaleA, tCsSA_p(_,_,Int<0>{}), tCrSA_copy_view(_,_,Int<0>{}));
    copy(smem_tiled_copy_ScaleB, tCsSB_p(_,Int<0>{},_), tCrSB_copy_view(_,Int<0>{},_));

    auto dequant = [&](auto i, int m, int n) {
      return mma_acc(i,m,n) * tCrSA(i,m,Int<0>{}) * tCrSB(i,Int<0>{},n);
    };
    if constexpr (!cute::is_same_v<Store, decltype(nullptr)>) {
      // All warps must finish reading scales before the next AIU prologue reuses SMEM.
      __syncthreads();
      store(dequant);
      return;
    }

    CUTLASS_PRAGMA_UNROLL
    for (int n = 0; n < cute::size<2>(accum); ++n) {
      CUTLASS_PRAGMA_UNROLL
      for (int m = 0; m < cute::size<1>(accum); ++m) {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < cute::size<0>(accum); ++i) {
          accum(i,m,n) = dequant(i,m,n);
        }
      }
    }

    __syncthreads();
    // if(thread0()) {
    //   printf("    mainloop with a8w8, mma_acc[0] = %.4f, tCrSA[0] = %.8f, accum[0] = %.8f\n",
    //     (float)mma_acc[0], tCrSA(0,0,0), accum[0]);
    // }

  }
};
/////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace cutlass::gemm::collective

////////////////////////////////////////////////////////////////////////////////
// DenseGemm-specific kernel class — reads N, K from scheduler params at runtime
////////////////////////////////////////////////////////////////////////////////

namespace cutlass::gemm::kernel {

/// Simplified DeepGemmUniversal for DenseGemm only.
/// N and K are read at runtime from TileSchedulerParams (no compile-time SHAPE_N/K).
template <
  class ProblemShape_,
  class CollectiveMainloop_,
  class CollectiveEpilogue_,
  class TileScheduler_, bool VectorStore = false
>
class DenseGemmKernel {
public:
  using ProblemShape = ProblemShape_;
  static_assert(cute::rank(ProblemShape{}) == 3 or cute::rank(ProblemShape{}) == 4,
    "ProblemShape{} should be <M,N,K> or <M,N,K,L>");

  // Mainloop derived types
  using CollectiveMainloop = CollectiveMainloop_;
  using TileShape = typename CollectiveMainloop::TileShape;
  using TiledMma  = typename CollectiveMainloop::TiledMma;
  using ArchTag   = typename CollectiveMainloop::ArchTag;
  using ElementA  = typename CollectiveMainloop::ElementA;
  using StrideA   = typename CollectiveMainloop::StrideA;
  using ElementB  = typename CollectiveMainloop::ElementB;
  using StrideB   = typename CollectiveMainloop::StrideB;
  using DispatchPolicy = typename CollectiveMainloop::DispatchPolicy;
  using ElementAccumulator = typename CollectiveMainloop::ElementAccumulator;
  using ClusterShape = typename DispatchPolicy::ClusterShape;
  using MainloopArguments = typename CollectiveMainloop::Arguments;
  using MainloopParams = typename CollectiveMainloop::Params;

  // Epilogue derived types
  using CollectiveEpilogue = CollectiveEpilogue_;
  using ElementC = typename CollectiveEpilogue::ElementC;
  using StrideC  = typename CollectiveEpilogue::StrideC;
  using ElementD = typename CollectiveEpilogue::ElementD;
  using StrideD  = typename CollectiveEpilogue::StrideD;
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

  // Kernel level shared memory storage
  struct SharedStorage {
    union SharedTensorStorage {
      using MainloopSharedStorage = typename CollectiveMainloop::SharedStorage;
      using EpilogueSharedStorage = typename CollectiveEpilogue::SharedStorage;
      MainloopSharedStorage mainloop;
      EpilogueSharedStorage epilogue;
    } tensors;
  };
  static constexpr int SharedStorageSize = sizeof(SharedStorage);

  // Device side arguments
  struct Arguments {
    GemmUniversalMode mode{};
    ProblemShape problem_shape{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    KernelHardwareInfo hw_info{};
    TileSchedulerArguments scheduler{};
  };

  // Kernel entry point API
  struct Params {
    GemmUniversalMode mode{};
    ProblemShape problem_shape{};
    MainloopParams mainloop{};
    EpilogueParams epilogue{};
    KernelHardwareInfo hw_info{};
    TileSchedulerArguments scheduler{};
    void* workspace{nullptr};
  };

  // Convert to underlying arguments
  static Params
  to_underlying_arguments(Arguments const& args, void* workspace) {
    CUTLASS_TRACE_HOST("to_underlying_arguments():");

    auto problem_shape = args.problem_shape;
    if constexpr (detail::Has_SwapAB_v<CollectiveMainloop>) {
      get<0>(problem_shape) = get<1>(args.problem_shape);
      get<1>(problem_shape) = get<0>(args.problem_shape);
    }
    auto problem_shape_MNKL = append<4>(problem_shape, 1);

    int sm_count = args.hw_info.cu_count;
    if (sm_count <= 0) {
      sm_count = KernelHardwareInfo::query_device_multiprocessor_count(args.hw_info.device_id);
    }
    KernelHardwareInfo hw_info{args.hw_info.device_id, sm_count};

    uint8_t* workspace_ptr = reinterpret_cast<uint8_t*>(workspace);
    size_t workspace_offset = 0;
    void* epilogue_workspace = workspace_ptr + workspace_offset;
    workspace_offset += CollectiveEpilogue::get_workspace_size(args.problem_shape, args.epilogue);
    workspace_offset = round_nearest(workspace_offset, MinWorkspaceAlignment);
    void* mainloop_workspace = nullptr;

    return {
      args.mode,
      problem_shape,
      CollectiveMainloop::to_underlying_arguments(args.problem_shape, args.mainloop, mainloop_workspace),
      CollectiveEpilogue::to_underlying_arguments(args.problem_shape, args.epilogue, epilogue_workspace),
      hw_info,
      args.scheduler,
      workspace
    };
  }

  static bool can_implement(Arguments const& args) {
    return (args.mode == GemmUniversalMode::kGemm);
  }

  static size_t get_workspace_size(Arguments const& args) { return 0; }

  static cutlass::Status
  initialize_workspace(Arguments const& args, void* workspace = nullptr, hggcStream_t stream = nullptr,
    HostAdapter* host_adapter = nullptr) {
    return Status::kSuccess;
  }

  static dim3 get_grid_shape(Params const& params) {
    return dim3(params.hw_info.cu_count, 1, 1);
  }

  static dim3 get_block_shape() {
    return dim3(MaxThreadsPerBlock, 1, 1);
  }

  // A lane owns two BF16 pairs eight columns apart. Adjacent lanes exchange
  // one pair so the even lane stores columns 0..3 and the odd lane 8..11.
  template <class Block = TileShape, class Mma = TiledMma, class Coord, class Residue, class Value>
  CUTLASS_DEVICE static void store_bf16x4(Params const& params, Coord coord, Residue remain,
                                        int thread_idx, Value value) {
    using namespace cute;
    auto d = make_tensor(make_gmem_ptr(params.epilogue.ptr_D),
                         make_shape(params.scheduler.shape_m, params.scheduler.shape_n, 1), params.epilogue.dD);
    auto tiles = local_tile(d, Block{}, make_coord(_,_,_), Step<_1,_1,Underscore>{});
    auto tile = tiles(_,_,get<0>(coord),get<1>(coord),0);
    auto thr = Mma{}.get_thread_slice(thread_idx);
    auto dst = thr.partition_C(tile);
    auto c = thr.partition_C(make_identity_tensor(make_shape(size<0>(tile),size<1>(tile))));
    typename CollectiveEpilogue::ThreadEpilogueOp convert(params.epilogue.thread);
    constexpr auto tv = typename Mma::AtomLayoutC_TV{};
    constexpr int rows = size<0>(typename Mma::AtomShape_MNK{});
    constexpr int delta = (stride<1,2>(tv) - stride<0,0>(tv)) / rows;
    const int odd = thread_idx & 1;
    CUTLASS_PRAGMA_UNROLL
    for (int n = 0; n < size<2>(dst); ++n) {
      CUTLASS_PRAGMA_UNROLL
      for (int m = 0; m < size<1>(dst); ++m) {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size<1,1>(tv); ++i) {
          unsigned p[2];
          CUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < size<1,2>(tv); ++j) {
            typename CollectiveEpilogue::FragmentAccumulator pair;
            pair[0] = value(make_coord(Int<0>{},i,j), m, n);
            pair[1] = value(make_coord(Int<1>{},i,j), m, n);
            auto packed = convert(pair);
            p[j] = *reinterpret_cast<unsigned*>(packed.data());
          }
          // Shuffle with the full warp before predicating the output.
          const unsigned peer = __shfl_xor_sync(0xffffffff, odd ? p[0] : p[1], 1);
          const auto pos = c(make_coord(0,i,0),m,n);
          const int shift = delta * odd;
          if (get<0>(pos) < get<0>(remain) && get<1>(pos) + shift < get<1>(remain)) {
            auto ptr = dst(make_coord(_,i,0),m,n).data().get() + shift;
            *reinterpret_cast<uint2*>(ptr) = make_uint2(odd ? peer : p[0], odd ? p[1] : peer);
          }
        }
      }
    }
  }

  CUTLASS_DEVICE
  void operator()(Params const& params, char* smem_buf) {
    using X = Underscore;
    CUTE_STATIC_ASSERT(is_static<TileShape>::value);

    // Runtime N and K from scheduler params
    const uint32_t N = params.scheduler.shape_n;
    const uint32_t K = params.scheduler.shape_k;

    // Kernel level shared memory storage
    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

    // Preconditions
    static_assert(cute::rank(StrideA{}) == 3, "StrideA must be rank-3: [M, K, L].");
    static_assert(cute::rank(StrideB{}) == 3, "StrideB must be rank-3: [N, K, L].");
    static_assert(cute::rank(StrideC{}) == 3, "StrideC must be rank-3: [M, N, L].");
    static_assert(cute::rank(StrideD{}) == 3, "StrideD must be rank-3: [M, N, L].");

    int thread_idx = int(threadIdx.x);
    auto blk_shape = TileShape{};

    TileScheduler deep_scheduler(params.scheduler);
    constexpr bool fp8 = cute::is_same_v<ElementA, cutlass::float_e4m3_t> && WarpOnK == 1;
    constexpr bool vector_store = VectorStore && fp8 &&
        cute::is_same_v<typename TiledMma::AtomLayoutC_TV, cute::PPU0015_16x16_Row>;
    constexpr bool overlap = fp8 && DispatchPolicy::Stages >= 3 &&
        std::is_empty_v<typename CollectiveEpilogue::SharedStorage>;
    // For wide FP8 tiles a single warp can issue both AIU loads in the three-stage pipeline.
    constexpr int bm_main = TileScheduler::BLOCK_M, bn_main = TileScheduler::BLOCK_N;
    constexpr bool four_by_four = fp8 && WarpOnM == 4 && WarpOnN == 4 && size<2>(TileShape{}) == 128;
    constexpr bool wide = four_by_four && DispatchPolicy::Stages == 3 && bn_main >= 2 * bm_main;
    // Trade one 4-warp strip of rows for columns without increasing the shared storage.
    constexpr int strip = 4 * 16, tail_m = 2 * strip, tail_n = bn_main + strip;
    constexpr bool balance = (wide || (four_by_four && DispatchPolicy::Stages == 4 && bm_main == bn_main)) &&
        bm_main >= tail_m + strip && bn_main % strip == 0 && tail_n <= 4 * 112;
    uint32_t tail = 0;
    if constexpr (balance) {
      const uint32_t m = deep_scheduler.curr_problem_m();
      const uint32_t rows = m % bm_main;
      const uint32_t full = deep_scheduler.num_blocks - deep_scheduler.num_n_blocks;
      const uint32_t cols = cute::ceil_div(N, uint32_t(tail_n));
      // Only reuse a predication-free epilogue for complete columns. Save at least one wave.
      if (rows && rows <= tail_m && (m - rows) % tail_m == 0 &&
          (!CollectiveEpilogue::kIsAlignedN || N % tail_n == 0) &&
          cute::ceil_div(full + cols, gridDim.x) < cute::ceil_div(deep_scheduler.num_blocks, gridDim.x)) {
        tail = cols;
        --deep_scheduler.num_aligned_m_blocks;
        deep_scheduler.num_blocks = full;
      }
    }

    uint32_t m_block_idx, n_block_idx;
    constexpr uint32_t L = 1;
    // For a CTA switching tile shapes, prime the first tail tile during the last main store.
    auto run_tail = [&](auto prime) {
      constexpr bool prime_only = decltype(prime)::value;
      if constexpr (balance) {
        if (!tail) return;
        constexpr int bm = tail_m, bn = tail_n, bk = size<2>(TileShape{});
        using Chip = cutlass::arch::PPU0015;
        using OpA = cutlass::gemm::config::DefaultGemm_AIU_Operand<Chip, ElementA, false, Int<bm>, Int<bk>, false, bm * bk>;
        using OpB = cutlass::gemm::config::DefaultGemm_AIU_Operand<Chip, ElementB, false, Int<bn>, Int<bk>, true, bn * bk>;
        using Inst = typename cutlass::gemm::config::GetAiuMmaInst<Chip, ElementA, ElementB, ElementAccumulator>::type;
        constexpr int wm = 4, wn = 4;
        using TailMma = TiledMMA<MMA_Atom<Inst>, Layout<Shape<Int<wm>, Int<wn>, _1>>,
                                 Tile<Int<wm * 16>, Int<wn * 16>, _32>>;
        using TailTile = Shape<Int<bm>, Int<bn>, Int<bk>>;
        using TailPolicy = cutlass::gemm::MainloopPPUAiuA8W8<DispatchPolicy::Stages, cutlass::gemm::KernelAiuMultistage, false>;
        using Tail = cutlass::gemm::collective::CollectiveMma<Chip, TailPolicy, TailTile,
            ElementA, StrideA, ElementB, StrideB, TailMma,
            typename OpA::GmemTiledCopy, typename OpA::SmemLayoutAtom, typename OpA::SmemCopyAtom, cute::identity,
            typename OpB::GmemTiledCopy, typename OpB::SmemLayoutAtom, typename OpB::SmemCopyAtom, cute::identity>;
        static_assert(size(TailMma{}) == MaxThreadsPerBlock);
        static_assert(sizeof(typename Tail::SharedStorage) <= sizeof(typename CollectiveMainloop::SharedStorage));

        // Continue the linear work queue so CTAs with one fewer main tile take the tail first.
        const int M = params.scheduler.shape_m;
        const uint32_t row = deep_scheduler.num_aligned_m_blocks * bm_main / bm;
        const uint32_t first = (blockIdx.x + gridDim.x - deep_scheduler.num_blocks % gridDim.x) % gridDim.x;
        for (uint32_t col = first; col < tail; col += gridDim.x) {
          if constexpr (!prime_only) __syncthreads();
          auto coord = make_coord(row, col, _, 0);
          auto shape = ProblemShape{M, N, K, L};
          auto const& p = params.mainloop;
          typename Tail::Params sp = {p.ptr_A, p.dA, p.ptr_B, p.dB, p.ptr_scale_A, p.ptr_scale_B};
          Tail mm(sp, take<0,3>(shape));
          auto inputs = mm.load_init(shape, coord, sp, M, 0, 0, p.ptr_A, p.ptr_B);
          auto acc = make_fragment_like<ElementCompute>(partition_fragment_C(TailMma{}, take<0,2>(TailTile{})));
          clear(acc);
          auto iter = cute::make_coord_iterator(cute::shape<2>(get<0>(inputs)));
          auto steps = size<2>(get<0>(inputs));
          auto residue = make_tuple(M - int(row * bm), int(N - col * bn), int(K - bk * steps));
          // CTAs without a main tile and later iterations still need their own prologue.
          const bool primed = !prime_only && wide && overlap && blockIdx.x < deep_scheduler.num_blocks && col == first;
          if constexpr (vector_store && !prime_only &&
                        cute::is_same_v<typename TailMma::AtomLayoutC_TV, cute::PPU0015_16x16_Row>) {
            mm.template operator()<false, wide>(acc, inputs, acc, iter, steps, residue, thread_idx, smem_buf,
                primed, [&](auto value) {
                  store_bf16x4<TailTile, TailMma>(params, coord, residue, thread_idx, value);
                });
          } else {
            mm.template operator()<prime_only, wide>(acc, inputs, acc, iter, steps, residue, thread_idx, smem_buf, primed);
            if constexpr (prime_only) break;
            auto ep = params.epilogue;
            CollectiveEpilogue epi{ep, shared_storage.tensors.epilogue};
            epi(shape, TailTile{}, coord, acc, TailMma{}, residue, thread_idx, (char*)&shared_storage.tensors.epilogue);
          }
        }
      }
    };

    while (deep_scheduler.fetch_next_work(m_block_idx, n_block_idx)) {

      auto m_coord = m_block_idx;
      auto n_coord = n_block_idx;
      auto l_coord = 0;

      uint32_t M = deep_scheduler.curr_problem_m();
      auto problem_shape_MNKL = ProblemShape{M, N, K, L};

      auto offset_m = deep_scheduler.curr_offset_m();
      auto offset_a = deep_scheduler.curr_offset_a();
      auto offset_b = deep_scheduler.curr_offset_b(m_block_idx);

      const ElementA* ptr_A = reinterpret_cast<const ElementA*>(params.mainloop.ptr_A) + offset_a;
      const ElementB* ptr_B = reinterpret_cast<const ElementB*>(params.mainloop.ptr_B) + offset_b;

      auto blk_coord_mnkl = make_coord(m_coord, n_coord, _, l_coord);
      CollectiveMainloop collective_mma(params.mainloop, take<0, 3>(problem_shape_MNKL));

      auto load_inputs = collective_mma.load_init(problem_shape_MNKL, blk_coord_mnkl, params.mainloop,
                                                  M, offset_m, offset_b, ptr_A, ptr_B);
      // Extract out partitioned A and B.
      Tensor gA = get<0>(load_inputs);
      Tensor gB = get<1>(load_inputs);

      // Compute tile residues for predication
      auto m_max_coord = M - size<0>(gA) * get<0>(blk_coord_mnkl);
      auto n_max_coord = N - size<0>(gB) * get<1>(blk_coord_mnkl);
      auto k_residue   = K - size<1>(gA) * size<2>(gA);
      auto residue_mnk = make_tuple(m_max_coord, n_max_coord, k_residue);

      // Allocate the tiled_mma and accumulators
      TiledMma tiled_mma;
      Tensor accumulators = make_fragment_like<ElementCompute>(partition_fragment_C(tiled_mma, take<0,2>(blk_shape)));
      clear(accumulators);

      auto k_tile_iter  = cute::make_coord_iterator(shape<2>(gA));
      int  k_tile_count = size<2>(gA);

      auto prime_next = [&] {
        if constexpr (overlap) {
          auto ahead = deep_scheduler;
          uint32_t next_m, next_n;
          if (ahead.fetch_next_work(next_m, next_n)) {
            auto next = collective_mma.load_init(problem_shape_MNKL, make_coord(next_m, next_n, _, 0),
                params.mainloop, M, offset_m, offset_b, ptr_A, ptr_B);
            collective_mma.template operator()<true, wide>(accumulators, next, accumulators,
                k_tile_iter, k_tile_count, residue_mnk, thread_idx, smem_buf);
          } else if constexpr (wide) {
            run_tail(Int<1>{});
          }
        }
      };
      if constexpr (vector_store) {
        collective_mma.template operator()<false, wide>(
            accumulators, load_inputs, accumulators, k_tile_iter, k_tile_count, residue_mnk,
            thread_idx, smem_buf, overlap && deep_scheduler.current_iter > 1, [&](auto value) {
              prime_next();
              store_bf16x4(params, blk_coord_mnkl, residue_mnk, thread_idx, value);
            });
        continue;
      }

      // Perform the collective scoped MMA
      collective_mma.template operator()<false, wide>(
        accumulators,
        load_inputs,
        accumulators,
        k_tile_iter, k_tile_count,
        residue_mnk,
        thread_idx,
        smem_buf, overlap && deep_scheduler.current_iter > 1
      );
      prime_next();

      int warp_idx = canonical_warp_idx_sync();
      constexpr int WarpsPerK = WarpOnM * WarpOnN;
      const int warp_k_idx = (WarpOnK > 1) ? (warp_idx / WarpsPerK) : 0;
      if constexpr (WarpOnK > 1) {
        using ReductionPolicy_ = cutlass::gemm::kernel::WarpOnKReductionPolicy<
            CUTE_STATIC_V(get<0>(TileShape{})), CUTE_STATIC_V(get<1>(TileShape{})), CUTE_STATIC_V(get<2>(TileShape{})),
            CUTE_STATIC_V(get<0>(TileShape{})) / WarpOnM,
            CUTE_STATIC_V(get<1>(TileShape{})) / WarpOnN,
            CUTE_STATIC_V(get<2>(TileShape{})) / WarpOnK,
            DispatchPolicy::Stages,
            int(sizeof(ElementA))>;
        int lane_idx = threadIdx.x % 32;
        cutlass::gemm::kernel::warp_on_k_reduce<ReductionPolicy_>(
            accumulators, reinterpret_cast<float*>(smem_buf), warp_idx, lane_idx);
      }

      if (warp_k_idx == 0) {
        // update params.epilogue for ptrC and ptrD
        auto params_epilogue_local = params.epilogue;
        params_epilogue_local.ptr_C += deep_scheduler.curr_offset_c();
        params_epilogue_local.ptr_D += deep_scheduler.curr_offset_c();

        // Epilogue and write to gD
        if constexpr (fp8 && WarpOnN == 1 && !CollectiveEpilogue::kIsAlignedN) {
          if (n_max_coord >= TileScheduler::BLOCK_N) {
            using Full = cutlass::epilogue::collective::DefaultEpilogueNoTsm<
                typename CollectiveEpilogue::StrideC, typename CollectiveEpilogue::StrideD,
                typename CollectiveEpilogue::ThreadEpilogueOp, typename CollectiveEpilogue::EpilogueSchedule, true>;
            auto const& p = params_epilogue_local;
            Full ep{typename Full::Params{p.thread, p.ptr_C, p.dC, p.ptr_D, p.dD}};
            ep(problem_shape_MNKL, blk_shape, blk_coord_mnkl, accumulators, tiled_mma,
               residue_mnk, thread_idx, (char*)&shared_storage.tensors.epilogue);
            continue;
          }
        }
        CollectiveEpilogue epilogue{params_epilogue_local, shared_storage.tensors.epilogue};
        epilogue(
          problem_shape_MNKL,
          blk_shape,
          blk_coord_mnkl,
          accumulators,
          tiled_mma,
          residue_mnk,
          thread_idx,
          (char*)&shared_storage.tensors.epilogue
        );
      }
    } // Scheduler work fetch loop

    run_tail(Int<0>{});
  }
};

} // namespace cutlass::gemm::kernel

#pragma clang diagnostic pop
