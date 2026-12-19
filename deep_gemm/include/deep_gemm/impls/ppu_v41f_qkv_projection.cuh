#pragma once

#include <ppu_include.hpp>
#include <cutlass/numeric_conversion.h>
#include <cute/algorithm/functional.hpp>
#include <cute/algorithm/gemm.hpp>
#include <cute/tensor_predicate.hpp>
#include <deep_gemm/cute_free/epilogue/epilogue_traits.cuh>
#include <deep_gemm/layout/v41f_qkv_lora.cuh>
#include <deep_gemm/scheduler/densegemm_scheduler_cutlass3.cuh>

namespace cute {

template <class NumBitsPerTMA, typename Element, bool Trans, int CUBE_H, int CUBE_W, bool Swzl = true>
struct PPU0015_AIU_LOAD_RT_V41F {
  static_assert(sizeof_bits<Element>::value == 8 && Swzl && !Trans,
                "PPU0015_AIU_LOAD_RT_V41F supports 8-bit non-transposed swizzled loads");
  static constexpr int swzl_mode = CUBE_W == 128 ? 0 : 1;

  CUTE_HOST_DEVICE static void copy(void* smem_ptr, const void* gmem_ptr, AiuDesc desc,
                                    int coord_w, int coord_h, int coord_n = 0) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    uint64_t tensor_stride_w = desc.stride_w;
    uint64_t tensor_stride_n = tensor_stride_w * desc.dim_h;
    asm volatile(
      "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.LLC::128B.padz.swzl.b8"
      "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
      :: "r"(smem_ptr), "l"(gmem_ptr),
         "r"(desc.dim_w), "r"(desc.dim_h), "r"(1),
         "r"(CUBE_W), "r"(CUBE_H), "r"(1),
         "l"(tensor_stride_w), "l"(tensor_stride_n),
         "r"(coord_w), "r"(coord_h), "r"(0),
         "r"(swzl_mode));
#else
    CUTE_INVALID_CONTROL_PATH("Support for AIU_LOAD_RT requires PPU0015");
#endif
  }
};

template <class NumBitsPerAIU, typename Element, bool Trans, int CUBE_H, int CUBE_W, bool Swzl>
struct Copy_Traits<PPU0015_AIU_LOAD_RT_V41F<NumBitsPerAIU, Element, Trans, CUBE_H, CUBE_W, Swzl>> {
  using ThrID = Layout<_1>;
  using SrcLayout = Layout<Shape<_1, NumBitsPerAIU>>;
  using DstLayout = Layout<Shape<_1, NumBitsPerAIU>>;
  using RefLayout = SrcLayout;

  AiuDesc desc_;

  template <class Coord, int... Is>
  CUTE_HOST_DEVICE constexpr void copy_unpack_(void* dst_ptr, const void* src_ptr,
                                               Coord const& src_coord, seq<Is...>) const {
    PPU0015_AIU_LOAD_RT_V41F<NumBitsPerAIU, Element, Trans, CUBE_H, CUBE_W, Swzl>::copy(
        dst_ptr, src_ptr, desc_, get<Is>(src_coord)...);
  }

  template <class TS, class SLayout, class TD, class DLayout>
  CUTE_HOST_DEVICE friend constexpr void copy_unpack(Copy_Traits const& traits,
                                                     Tensor<TS, SLayout> const& src,
                                                     Tensor<TD, DLayout>& dst) {
    static_assert(is_smem<TD>::value, "Expected smem dst for AIU_LOAD_RT");
    if constexpr (is_mix_iterator<typename TS::iterator>::value) {
      traits.copy_unpack_(cute::raw_pointer_cast(dst.data()), src.data().ptr_.get(),
                          src.data().coord_, tuple_seq<decltype(src.data().coord_)>{});
    } else {
      traits.copy_unpack_(cute::raw_pointer_cast(dst.data()), traits.desc_.gmem_ptr,
                          src.data().coord_, tuple_seq<decltype(src.data().coord_)>{});
    }
  }
};

} // namespace cute

namespace deep_gemm::experimental {

using namespace cute;

template <class TiledCopy, int Policy>
struct V41fAiuCopyWithPolicy {
  static_assert(Policy == 1, "Policy 3 requires a cute::PPU0015_AIU_LOAD TiledCopy");
  using type = TiledCopy;
};

template <class NumBits, typename Element, bool Trans, int H, int W, bool Swzl,
          class LayoutTV, class TilerMN>
struct V41fAiuCopyWithPolicy<
    cute::TiledCopy<cute::Copy_Atom<cute::PPU0015_AIU_LOAD<NumBits, Element, Trans, H, W, Swzl>, Element>,
                    LayoutTV, TilerMN>, 3> {
  using type = cute::TiledCopy<
      cute::Copy_Atom<cute::PPU0015_AIU_LOAD_RT_V41F<NumBits, Element, Trans, H, W, Swzl>, Element>,
      LayoutTV, TilerMN>;
};

// Both projections use the same NT FP8 pipeline with statically known N/K.
// The scheduler distributes output tiles. The projection owns all stage
// transitions and converts FP32 accumulators to the caller's BF16 output.
template <int FixedN, int FixedK, int BM, int BN, int BK, int WM, int WN,
          int Stages, int MGroup, bool DenseS2Opt, bool PrefetchNextTile,
          bool StoreScaled, bool PackFp32Scale, int BCachePolicy = 1>
class V41fProjection {
  using X = Underscore;
  using ElementA = cutlass::float_e4m3_t;
  using ElementB = ElementA;
  using ElementD = cutlass::bfloat16_t;
  using ElementAccumulator = float;
  using ElementScale = float;
  using StrideA = Stride<int64_t, Int<1>, int64_t>;
  using StrideB = StrideA;
  using StrideD = StrideA;
  using TileShape = Shape<Int<BM>, Int<BN>, Int<BK>>;
  using Scheduler = DenseGemmScheduler<BM, BN, MGroup, FixedN>;
  using ArchTag = cutlass::arch::PPU0015;

  static constexpr int WarpOnM = BM / WM;
  static constexpr int WarpOnN = BN / WN;
  using MmaInst = typename cutlass::gemm::config::GetAiuMmaInst<
      ArchTag, ElementA, ElementB, ElementAccumulator>::type;
  using TiledMma = TiledMMA<MMA_Atom<MmaInst>,
      Layout<Shape<Int<WarpOnM>, Int<WarpOnN>, _1>>,
      Tile<Int<WarpOnM * 16>, Int<WarpOnN * 16>, _32>>;

  using OperandA = cutlass::gemm::config::DefaultGemm_AIU_Operand<
      ArchTag, ElementA, false, Int<BM>, Int<BK>, false, BM * BK>;
  using OperandB = cutlass::gemm::config::DefaultGemm_AIU_Operand<
      ArchTag, ElementB, false, Int<BN>, Int<BK>, true, BN * BK>;
  using SmemLayoutAtomA = typename OperandA::SmemLayoutAtom;
  using SmemLayoutAtomB = typename OperandB::SmemLayoutAtom;
  using SmemCopyAtomA = typename OperandA::SmemCopyAtom;
  using SmemCopyAtomB = typename OperandB::SmemCopyAtom;
  using GmemTiledCopyA = typename OperandA::GmemTiledCopy;
  using GmemTiledCopyB = typename V41fAiuCopyWithPolicy<typename OperandB::GmemTiledCopy, BCachePolicy>::type;

  static_assert(rank(SmemLayoutAtomA{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
  static_assert((size<0>(TileShape{}) % size<0>(SmemLayoutAtomA{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");
  static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomA{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");

  static_assert(rank(SmemLayoutAtomB{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
  static_assert((size<1>(TileShape{}) % size<0>(SmemLayoutAtomB{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");
  static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomB{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");

  using SmemLayoutA = decltype(tile_to_shape(
      SmemLayoutAtomA{},
      make_shape(shape<0>(TileShape{}), shape<2>(TileShape{}), Int<Stages>{})));
  using SmemLayoutB = decltype(tile_to_shape(
      SmemLayoutAtomB{},
      make_shape(shape<1>(TileShape{}), shape<2>(TileShape{}), Int<Stages>{})));

  // A and B share one issuing warp for the square 256 tile.
  static constexpr bool SplitAIU = (BM != 256 || BN != 256) && size(TiledMma{}) >= 64;
  static constexpr int CTA_M = BM, CTA_N = BN, CTA_K = BK;
  using ScaleCopyAtomWidth = uint32_t;
  static constexpr int ScaleGranularity = 1;
  static constexpr int ScaleMsPerThread = cute::ceil_div(CTA_M, size(TiledMma{}));
  static constexpr int ScaleNsPerThread = cute::ceil_div(CTA_N, size(TiledMma{}));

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

  static_assert(Stages >= 2, "CpAsync mainloop must have at least 2 stages in the pipeline.");

  struct SharedStorage {
    cute::array_aligned<ElementA, cute::cosize_v<SmemLayoutA>> smem_a;
    cute::array_aligned<ElementB, cute::cosize_v<SmemLayoutB>> smem_b;
  };

  static constexpr StrideA kStrideA{FixedK, Int<1>{}, 0};
  static constexpr StrideB kStrideB{FixedK, Int<1>{}, 0};
  static constexpr StrideD kStrideD{FixedN, Int<1>{}, 0};

  GmemTiledCopyA gmem_tiled_copy_A;
  GmemTiledCopyB gmem_tiled_copy_B;
  GmemTiledCopyScaleA gmem_tiled_copy_scaleA;
  GmemTiledCopyScaleB gmem_tiled_copy_scaleB;

  CUTLASS_DEVICE explicit V41fProjection(uint32_t m) {
    using TilerA = typename GmemTiledCopyA::Tiler_MN;
    using TilerB = typename GmemTiledCopyB::Tiler_MN;
    gmem_tiled_copy_A.desc_.template init<ElementA, false, get<0>(TilerA{}), get<1>(TilerA{})>(
        nullptr, m, uint32_t(FixedK), kStrideA);
    gmem_tiled_copy_B.desc_.template init<ElementB, false, get<0>(TilerB{}), get<1>(TilerB{})>(
        nullptr, uint32_t(FixedN), uint32_t(FixedK), kStrideB);
  }

  template <class ProblemShape, class BlockCoord>
  CUTLASS_DEVICE static auto load_tile(const V41fProjectionArgs& args, const ProblemShape& shape_mnkl,
                                       const BlockCoord& coord) {
    auto [m, n, k, l] = shape_mnkl;
    auto a = make_tensor(make_gmem_ptr(static_cast<const ElementA*>(args.a)), make_shape(m, k, l), kStrideA);
    auto b = make_tensor(make_gmem_ptr(static_cast<const ElementB*>(args.b)), make_shape(n, k, l), kStrideB);
    auto g_a = local_tile(make_mix_tensor_like(a(_, _, 0u)), TileShape{}, take<0, 3>(coord), Step<_1, X, _1>{});
    auto g_b = local_tile(make_mix_tensor_like(b(_, _, 0u)), TileShape{}, take<0, 3>(coord), Step<X, _1, _1>{});

    const auto scale_a_shape = make_shape(Int<BM>{}, _1{});
    const auto scale_b_shape = make_shape(Int<BN>{}, _1{});
    auto scale_a = make_tensor(make_gmem_ptr(args.a_scale), make_shape(m, 1));
    auto scale_b = make_tensor(make_gmem_ptr(args.b_scale), make_shape(n, 1));
    return cute::make_tuple(
        g_a, g_b,
        cute::make_tuple(local_tile(scale_a, scale_a_shape, make_coord(get<0>(coord), _)),
                         make_identity_tensor(scale_a_shape)),
        cute::make_tuple(local_tile(scale_b, scale_b_shape, make_coord(get<1>(coord), _)),
                         make_identity_tensor(scale_b_shape)));
  }

  // In the preceding tile, all warps have finished reading mainloop shared memory.
  template <class Inputs>
  CUTLASS_DEVICE void prefetch_prologue(const Inputs& inputs, int thread_idx, char* smem_buf) {
    using namespace cute;
    auto g_a = get<0>(inputs);
    auto g_b = get<1>(inputs);
    auto& storage = *reinterpret_cast<SharedStorage*>(smem_buf);
    auto s_a = make_tensor(make_smem_ptr(storage.smem_a.data()), SmemLayoutA{});
    auto s_b = make_tensor(make_smem_ptr(storage.smem_b.data()), SmemLayoutB{});
    auto thr_a = gmem_tiled_copy_A.get_slice(thread_idx);
    auto thr_b = gmem_tiled_copy_B.get_slice(thread_idx);
    auto tga = thr_a.partition_S(g_a);
    auto tgb = thr_b.partition_S(g_b);
    auto tsa = thr_a.partition_D(s_a);
    auto tsb = thr_b.partition_D(s_b);
    auto k_iter = make_coord_iterator(shape<2>(g_a));
    auto k_count = size<2>(g_a);
    int warp_idx = cutlass::canonical_warp_idx_sync();
    CUTLASS_PRAGMA_UNROLL
    for (int pipe = 0; pipe < Stages; ++pipe) {
      if (pipe < k_count)
        copy_aiu<SplitAIU>(
          gmem_tiled_copy_A, tga(_,_,_,*k_iter), tsa(_,_,_,pipe),
          gmem_tiled_copy_B, tgb(_,_,_,*k_iter), tsb(_,_,_,pipe), warp_idx);
      cp_async_fence();
      ++k_iter;
    }
  }

  template <int UnrolledK, class Accum, class Inputs, class KTileIterator,
            class ResidueMNK, class NextPrefetch, class Writeback>
  CUTLASS_DEVICE void run_tile(Accum& accum, const Inputs& load_inputs,
                              KTileIterator k_tile_iter, int k_tile_count,
                              ResidueMNK residue_mnk, int thread_idx, char* smem_buf,
                              bool preloaded, NextPrefetch next_prefetch, Writeback store_scaled) {
    static_assert(rank(SmemLayoutA{}) == 3,
      "MainloopPPUCpAsync must have a pipeline mode in the smem layout.");
    static_assert(rank(SmemLayoutB{}) == 3,
      "MainloopPPUCpAsync must have a pipeline mode in the smem layout.");

    int warp_idx = cutlass::canonical_warp_idx_sync();

    Tensor gA = get<0>(load_inputs);
    Tensor gB = get<1>(load_inputs);

    // Construct shared memory tiles
    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem_buf);
    Tensor sA = make_tensor(make_smem_ptr(storage.smem_a.data()), SmemLayoutA{}); // (BLK_M,BLK_K,PIPE)
    Tensor sB = make_tensor(make_smem_ptr(storage.smem_b.data()), SmemLayoutB{}); // (BLK_N,BLK_K,PIPE)

    CUTE_STATIC_ASSERT_V(size<0>(gA) == size<0>(sA));                          // BLK_M
    CUTE_STATIC_ASSERT_V(size<1>(gA) == size<1>(sA));                          // BLK_K
    CUTE_STATIC_ASSERT_V(size<0>(gB) == size<0>(sB));                          // BLK_N
    CUTE_STATIC_ASSERT_V(size<1>(gB) == size<1>(sB));                          // BLK_K
    CUTE_STATIC_ASSERT_V(size<1>(sA) == size<1>(sB));                          // BLK_K
    CUTE_STATIC_ASSERT_V(Int<Stages>{} == size<2>(sA));        // PIPE
    CUTE_STATIC_ASSERT_V(Int<Stages>{} == size<2>(sB));        // PIPE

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

    int last_stage = k_tile_count % Stages;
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

    // Advance past the prologue even when the preceding tile issued its copies.
    CUTLASS_PRAGMA_UNROLL
    for (int k_pipe = 0; k_pipe < Stages; ++k_pipe) {
      if (!preloaded) {
        if (k_tile_count > 0)
          copy_aiu<SplitAIU>(
            gmem_tiled_copy_A, tAgA(_,_,_,*k_tile_iter), tAsA(_,_,_,k_pipe),
            gmem_tiled_copy_B, tBgB(_,_,_,*k_tile_iter), tBsB(_,_,_,k_pipe), warp_idx);
        cp_async_fence();
      }
      --k_tile_count;
      ++k_tile_iter;
    }

    //
    // MMA Atom partitioning
    //

    // Tile MMA compute thread partitions and allocate accumulators
    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    Tensor tCrA = thr_mma.partition_fragment_A(sA(_,_,0));                     // (MMA,MMA_M,MMA_K)
    Tensor tCrB = thr_mma.partition_fragment_B(sB(_,_,0));                     // (MMA,MMA_N,MMA_K)


    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum));                     // MMA_M
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum));                 // MMA_M
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum));                     // MMA_N
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum));                 // MMA_N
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
            make_shape(Int<1>{}, Int<CTA_N>{}, Int<Stages>{})));
    Tensor sSB_copy = make_tensor(sSB.data(), SmemCopyLayoutScaleB{});
    Tensor tCrSA = make_fragment_like<ElementScale>(thr_mma.partition_fragment_C(sSA(_,_,Int<0>{})));
    Tensor tCrSB = make_fragment_like<ElementScale>(thr_mma.partition_fragment_C(sSB_copy(_,_,Int<0>{})));

    using SmemCopyAtomScale = Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<cutlass::sizeof_bits<ElementScale>::value>, ElementScale>;
    auto smem_tiled_copy_ScaleA   = make_tiled_copy_C(SmemCopyAtomScale{}, tiled_mma);
    auto smem_thr_copy_ScaleA     = smem_tiled_copy_ScaleA.get_thread_slice(thread_idx);
    Tensor tCsSA                  = smem_thr_copy_ScaleA.partition_S(sSA);
    Tensor tCrSA_copy_view        = smem_thr_copy_ScaleA.retile_D(tCrSA);

    auto smem_tiled_copy_ScaleB   = make_tiled_copy_C(SmemCopyAtomScale{}, tiled_mma);
    auto smem_thr_copy_ScaleB     = smem_tiled_copy_ScaleB.get_thread_slice(thread_idx);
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
      cp_async_wait<Stages-1>();
      __syncthreads();

      // Prefetch the first rmem from the first k-tile
      copy(smem_tiled_copy_A, tCsA_p(_,_,Int<0>{}), tCrA_copy_view(_,_,Int<0>{}));
      copy(smem_tiled_copy_B, tCsB_p(_,_,Int<0>{}), tCrB_copy_view(_,_,Int<0>{}));
    }

    auto process_kblock_iterations = [&](int k_block) {
      if (k_block == K_BLOCK_MAX - 1) {
        if constexpr (DenseS2Opt && Stages == 2) {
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
        cute::gemm(tiled_mma, mma_acc, tCrA(_,_,atom_idx), tCrB(_,_,atom_idx), mma_acc);
      }

      // Copy gmem to smem after computing gemm on each k-pipe
      if (k_block == K_BLOCK_MAX - 2) {

        // Commit the smem for smem_pipe_read
        if constexpr (DenseS2Opt) {
          if constexpr (Stages > 2) {
            cp_async_wait<Stages-2>();
            __syncthreads();
          } else {
            __syncthreads();
          }
        } else {
          cp_async_wait<Stages-2>();
          __syncthreads();
        }

        if (k_tile_count > 0) {
          copy_aiu<SplitAIU>(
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
        smem_pipe_read = (smem_pipe_read == Stages) ? 0 : smem_pipe_read;
        smem_pipe_write = smem_pipe_read;
      }
    };

    for_each(make_int_sequence<K_BLOCK_MAX >{}, [&] (auto k_block) {
      process_kblock_iterations(k_block);
    }); // for_each

    if constexpr (UnrolledK > 0) {
      static_assert(UnrolledK % CTA_K == 0);
      // The first tile has already run. Process the fixed reduction in pairs
      // and handle the remaining stage at compile time.
      constexpr int remaining_tiles = UnrolledK / CTA_K - 1;
      auto next_k_tile = [&] {
        for_each(make_int_sequence<K_BLOCK_MAX>{}, [&](auto k_block) {
          process_kblock_iterations(k_block);
        });
      };
      CUTLASS_PRAGMA_NO_UNROLL
      for (int i = 0; i < remaining_tiles / 2; ++i)
        for_each(make_int_sequence<2>{}, [&](auto) { next_k_tile(); });
      if constexpr (remaining_tiles % 2)
        next_k_tile();
    } else {
      CUTLASS_PRAGMA_NO_UNROLL
      while (k_tile_count > -(Stages)) {
        for_each(make_int_sequence<K_BLOCK_MAX>{}, [&](auto k_block) {
          process_kblock_iterations(k_block);
        });
      }
    }

    // Retire the scale copies before consuming them.
    cp_async_wait<0>();
    __syncthreads();

    copy(smem_tiled_copy_ScaleA, tCsSA_p(_,_,Int<0>{}), tCrSA_copy_view(_,_,Int<0>{}));
    copy(smem_tiled_copy_ScaleB, tCsSB_p(_,Int<0>{},_), tCrSB_copy_view(_,Int<0>{},_));

    if constexpr (!cute::is_same_v<NextPrefetch, decltype(nullptr)>) {
      // Wait for every warp to read the scales before reusing that stage.
      __syncthreads();
      next_prefetch();
    }

    if constexpr (!cute::is_same_v<Writeback, decltype(nullptr)>) {
      store_scaled(mma_acc, tCrSA, tCrSB);
    } else {
      // Dequantize into the fragment consumed by the regular epilogue.
      CUTLASS_PRAGMA_UNROLL
      for (int n = 0; n < cute::size<2>(accum); ++n) {
        CUTLASS_PRAGMA_UNROLL
        for (int m = 0; m < cute::size<1>(accum); ++m) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < cute::size<0>(accum); ++i) {
            accum(i,m,n) = mma_acc(i,m,n) * tCrSA(i,m,Int<0>{}) * tCrSB(i,Int<0>{},n);
          }
        }
      }
    }

    if constexpr (cute::is_same_v<NextPrefetch, decltype(nullptr)>)
      __syncthreads();
  }
  static constexpr bool kPaired64x64 = size<1>(TileShape{}) == 256 && WarpOnN == 4 &&
                                ((size<0>(TileShape{}) == 128 && WarpOnM == 2) ||
                                 (size<0>(TileShape{}) == 256 && WarpOnM == 4));
  static constexpr bool kPairedM192 = size<0>(TileShape{}) == 192 && FixedK == 1280 && WarpOnM == 4 &&
      ((size<1>(TileShape{}) == 192 && WarpOnN == 3) ||
       (size<1>(TileShape{}) == 128 && WarpOnN == 4));
  static constexpr bool kPairedQb112 = FixedK == 1280 && size<0>(TileShape{}) == 112 &&
      size<1>(TileShape{}) == 512 && WarpOnM == 1 && WarpOnN == 16;
  static constexpr bool kPairedQb144Or160 = FixedK == 1280 &&
      ((size<0>(TileShape{}) == 144 && WarpOnM == 3 && WarpOnN == 4 &&
        (size<1>(TileShape{}) == 128 || size<1>(TileShape{}) == 256)) ||
       (size<0>(TileShape{}) == 160 && WarpOnM == 2 &&
        (((size<1>(TileShape{}) == 384 || size<1>(TileShape{}) == 512) && WarpOnN == 8) ||
         (size<1>(TileShape{}) == 128 && WarpOnN == 4) ||
         (size<1>(TileShape{}) == 256 && WarpOnN == 4 && FixedN == 32768))));
  // These geometries benefit from wider stores while keeping the original K traversal.
  static constexpr bool kIndexer224x192 = FixedN == 36864 && BM == 224 && BN == 192;
  static constexpr bool kPairedStoreOnly = FixedK == 1280 && WarpOnM == 2 && WarpOnN == 4 &&
      ((BM == 224 && BN == 128) ||
       kIndexer224x192 || (FixedN == 36864 && BM == 160 && BN == 256));
  static constexpr bool kPairedA96 = FixedN == 1792 && FixedK == 5120 && WarpOnM == 2 && WarpOnN == 2 &&
     size<0>(TileShape{}) == 96 && size<1>(TileShape{}) == 64 && size<2>(TileShape{}) == 256;
  static constexpr bool kPairedUnroll = kPairedA96 ||
      (size<2>(TileShape{}) == 128 && (kPaired64x64 || kPairedM192 || kPairedQb112 || kPairedQb144Or160));
  static constexpr bool kPairedStore = kPairedUnroll || (size<2>(TileShape{}) == 128 && kPairedStoreOnly);
  static_assert(!PackFp32Scale || (StoreScaled && kPairedStore));
  static constexpr int kUnrolledK = StoreScaled && kPairedUnroll && (FixedK == 1280 || FixedK == 5120) ? FixedK : 0;

  using PackedBf16 = deep_gemm::epilogue::EpilogueElementTraits<ElementD>;

  CUTLASS_DEVICE static auto output_tile(const V41fProjectionArgs& args, uint32_t m,
                                        uint32_t mt, uint32_t nt) {
    auto out = make_tensor(make_gmem_ptr(static_cast<ElementD*>(args.output)),
                           make_shape(m, uint32_t(FixedN), _1{}), kStrideD);
    return local_tile(out, TileShape{}, make_coord(_, _, _), Step<_1, _1, X>{})(_, _, mt, nt, 0u);
  }

  template <class Accum>
  CUTLASS_DEVICE static void store_output(const V41fProjectionArgs& args, uint32_t m,
      uint32_t mt, uint32_t nt, uint32_t m_valid, uint32_t n_valid, int thread_idx,
      const Accum& accum) {
    const auto output = make_tensor(make_gmem_ptr(static_cast<ElementD*>(args.output)),
                                    make_shape(int(m), FixedN, 1), kStrideD);
    const auto tile = local_tile(output, TileShape{}, make_coord(_, _, _),
                                 Step<_1, _1, X>{})(_, _, mt, nt, 0u);
    TiledMma tiled_mma;
    auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
    auto out = thread_mma.partition_C(tile);
    auto coords = thread_mma.partition_C(make_identity_tensor(
        make_shape(unwrap(shape<0>(tile)), unwrap(shape<1>(tile)))));
    using InputPair = cutlass::Array<float, 2>;
    using OutputPair = cutlass::Array<ElementD, 2>;
    using StoreAtom = Copy_Atom<DefaultCopy, OutputPair>;
    cutlass::NumericArrayConverter<ElementD, float, 2> convert;
    static_assert(FixedN % 2 == 0 && BN % 2 == 0);
    CUTLASS_PRAGMA_UNROLL
    for (int im = 0; im < size<1>(out); ++im) {
      CUTLASS_PRAGMA_UNROLL
      for (int mm = 0; mm < size<1>(shape<0>(out)); ++mm) {
        if constexpr (FixedN % BN == 0) {
          const auto first = make_coord(Int<0>{}, mm, Int<0>{});
          if (!elem_less(coords(first, im, Int<0>{}), make_coord(m_valid, n_valid)))
            continue;
        }
        CUTLASS_PRAGMA_UNROLL
        for (int in = 0; in < size<2>(out); ++in) {
          CUTLASS_PRAGMA_UNROLL
          for (int nn = 0; nn < size<2>(shape<0>(out)); ++nn) {
            if constexpr (FixedN % BN != 0) {
              const auto first = make_coord(Int<0>{}, mm, nn);
              if (!elem_less(coords(first, im, in), make_coord(m_valid, n_valid)))
                continue;
            }
            const auto pair = make_coord(_, mm, nn);
            const auto input = *reinterpret_cast<const InputPair*>(accum(pair, im, in).data());
            auto packed = convert(input);
            auto src = make_tensor(reinterpret_cast<OutputPair*>(packed.data()), make_shape(1));
            auto dst = make_tensor(reinterpret_cast<OutputPair*>(out(pair, im, in).data().get()), make_shape(1));
            copy(StoreAtom{}, src, dst);
          }
        }
      }
    }
  }

  template <class Raw, class ScaleA, class ScaleB>
  CUTLASS_DEVICE static void store_scaled(const V41fProjectionArgs& args, uint32_t m,
      uint32_t m_coord, uint32_t n_coord, uint32_t m_max_coord, int thread_idx,
      const Raw& raw, const ScaleA& scale_a, const ScaleB& scale_b) {
    auto tile = output_tile(args, m, m_coord, n_coord);
    TiledMma tiled_mma;
    auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
    auto out_frag = thread_mma.partition_C(tile);
    auto coords = thread_mma.partition_C(make_identity_tensor(make_shape(size<0>(tile), size<1>(tile))));

    // Each lane holds two adjacent columns for each MMA row and column pair.
    CUTLASS_PRAGMA_UNROLL
    for (int im = 0; im < size<1>(out_frag); ++im) {
      CUTLASS_PRAGMA_UNROLL
      for (int mm = 0; mm < size<1>(shape<0>(out_frag)); ++mm) {
        const auto first = make_coord(Int<0>{}, mm, Int<0>{});
        if (get<0>(coords(first, im, 0)) < m_max_coord) {
          const float gain_a = scale_a(first, im, Int<0>{});
          CUTLASS_PRAGMA_UNROLL
          for (int in = 0; in < size<2>(out_frag); ++in) {
            if constexpr (kPairedStore) {
              static_assert(size<2>(shape<0>(out_frag)) == 2);
              uint32_t packed[2];
              CUTLASS_PRAGMA_UNROLL
              for (int nn = 0; nn < 2; ++nn) {
                const auto lo = make_coord(Int<0>{}, mm, nn);
                const auto hi = make_coord(Int<1>{}, mm, nn);
                const float raw_x = raw(lo, im, in), raw_y = raw(hi, im, in);
                const float gain_x = scale_b(lo, Int<0>{}, in), gain_y = scale_b(hi, Int<0>{}, in);
                float x, y;
                if constexpr (PackFp32Scale || kIndexer224x192) {
                  // Apply each scale in FP32, then round once to BF16.
                  asm("{ .reg .b64 ab, sa, sb, tmp, dst; "
                      "ppu.mov.b64 ab, {%2,%3}; "
                      "ppu.mov.b64 sa, {%4,%4}; "
                      "ppu.mov.b64 sb, {%5,%6}; "
                      "ppu.mul.rtte.f32x2 tmp, ab, sa; "
                      "ppu.mul.rtte.f32x2 dst, tmp, sb; "
                      "ppu.mov.b64 {%0,%1}, dst; }"
                      : "=f"(x), "=f"(y)
                      : "f"(raw_x), "f"(raw_y), "f"(gain_a), "f"(gain_x), "f"(gain_y));
                } else {
                  x = raw_x * gain_a * gain_x;
                  y = raw_y * gain_a * gain_y;
                }
                packed[nn] = PackedBf16::cvt_pack(y, x);
              }
              // Neighboring lanes each own two values from both eight-column halves.
              // Their exchange gives each lane four contiguous BF16 values to store.
              const auto lo = make_coord(Int<0>{}, mm, Int<0>{});
              const bool odd = (get<1>(coords(lo, im, in)) & 2) != 0;
              const uint32_t local = odd ? packed[1] : packed[0];
              const uint32_t remote = __shfl_xor_sync(__activemask(), odd ? packed[0] : packed[1], 1);
              auto* out_pair = reinterpret_cast<uint16_t*>(&out_frag(lo, im, in)) + (odd ? 6 : 0);
              const uint2 values = odd ? make_uint2(remote, local) : make_uint2(local, remote);
              *reinterpret_cast<uint2*>(out_pair) = values;
            } else {
              CUTLASS_PRAGMA_UNROLL
              for (int nn = 0; nn < size<2>(shape<0>(out_frag)); ++nn) {
                const auto lo = make_coord(Int<0>{}, mm, nn);
                const auto hi = make_coord(Int<1>{}, mm, nn);
                const float x = raw(lo, im, in) * gain_a * scale_b(lo, Int<0>{}, in);
                const float y = raw(hi, im, in) * gain_a * scale_b(hi, Int<0>{}, in);
                *reinterpret_cast<uint32_t*>(&out_frag(lo, im, in)) = PackedBf16::cvt_pack(y, x);
              }
            }
          }
        }
      }
    }
  }

public:
  static constexpr int MaxThreadsPerBlock = size(TiledMma{});
  static constexpr int SharedStorageSize = sizeof(SharedStorage);
  static_assert(!StoreScaled || (FixedN % BN == 0 && PrefetchNextTile));

  CUTLASS_DEVICE static void run(const V41fProjectionArgs& args, char* smem) {
    const uint32_t m = args.m;
    const int thread_idx = threadIdx.x;
    const DenseGemmTileSchedulerArguments schedule{m, FixedN, FixedK};
    Scheduler scheduler(schedule);
    uint32_t mt, nt;
    bool has_work = scheduler.fetch_next_work(mt, nt);
    bool preloaded = false;
    while (has_work) {
      const auto m_coord = mt;
      const auto n_coord = nt;
      const auto shape_mnkl = make_shape(m, uint32_t(FixedN), uint32_t(FixedK), _1{});
      const auto coord = make_coord(m_coord, n_coord, _, 0u);
      V41fProjection pipeline(m);
      const auto inputs = load_tile(args, shape_mnkl, coord);
      const auto g_a = get<0>(inputs);
      const auto g_b = get<1>(inputs);
      const auto m_valid = m - size<0>(g_a) * m_coord;
      const auto n_valid = uint32_t(FixedN) - size<0>(g_b) * n_coord;
      const auto k_residue = uint32_t(FixedK) - size<1>(g_a) * size<2>(g_a);
      const auto residue = make_tuple(m_valid, n_valid, k_residue);
      auto accum = make_fragment_like<ElementAccumulator>(
          partition_fragment_C(TiledMma{}, take<0, 2>(TileShape{})));
      clear(accum);

      auto k_iter = make_coord_iterator(shape<2>(g_a));
      const int k_count = kUnrolledK > 0 ? kUnrolledK / BK : size<2>(g_a);
      auto next_prefetch = [&] {
        has_work = scheduler.fetch_next_work(mt, nt);
        if (has_work)
          pipeline.prefetch_prologue(load_tile(args, shape_mnkl, make_coord(mt, nt, _, 0u)), thread_idx, smem);
      };
      auto writeback = [&](const auto& raw, const auto& scale_a, const auto& scale_b) {
        store_scaled(args, m, m_coord, n_coord, m_valid, thread_idx, raw, scale_a, scale_b);
      };
      auto mma = [&](auto prefetch, auto store) {
        pipeline.template run_tile<kUnrolledK>(
            accum, inputs, k_iter, k_count, residue, thread_idx, smem, preloaded, prefetch, store);
      };
      if constexpr (PrefetchNextTile) {
        if constexpr (StoreScaled)
          mma(next_prefetch, writeback);
        else
          mma(next_prefetch, nullptr);
        preloaded = has_work;
      } else {
        mma(nullptr, nullptr);
      }
      if constexpr (!StoreScaled)
        store_output(args, m, m_coord, n_coord, m_valid, n_valid, thread_idx, accum);
      if constexpr (!PrefetchNextTile)
        has_work = scheduler.fetch_next_work(mt, nt);
    }
  }
};

} // namespace deep_gemm::experimental
