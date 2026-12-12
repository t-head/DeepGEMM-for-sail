#pragma once

#if defined(DG_MEGAMOE_PREFILL_L1_MERGE_TAIL16)
#define DG_MEGAMOE_FP4_MERGE_TAIL16 DG_MEGAMOE_PREFILL_L1_MERGE_TAIL16
#elif defined(DG_MEGAMOE_PREFILL_L2_MERGE_TAIL16)
#define DG_MEGAMOE_FP4_MERGE_TAIL16 2
#endif
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

#include <cutlass/cutlass.h>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/common/math.cuh>
#include <iostream>
#include <deep_gemm/common/profiling_interface.cuh>

#include <cutlass/gemm/dispatch_policy.hpp>
#include <cutlass/numeric_types.h>
#include <cutlass/workspace.h>
#include <cutlass/fast_math.h>
#include <cutlass/epilogue/collective/detail.hpp>
#include <cutlass/epilogue/collective/ppu_epilogue_vectorized.hpp>
#include <cute/algorithm/functional.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/algorithm/gemm.hpp>
#include <cute/tensor_predicate.hpp>
#include <cute/numeric/integral_constant.hpp>
#include <cute/numeric/arithmetic_tuple.hpp>
#include <cute/tensor.hpp>
#include <cutlass/pipeline/pipeline.hpp>
#include <cutlass/kernel_hardware_info.hpp>
#include <cutlass/gemm/gemm.h>
#include <ppu_include.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/trace.h>
#include <cutlass/numeric_conversion.h>
#include <tools/util/include/cutlass/util/host_tensor.h>
#include <tools/util/include/cutlass/util/packed_stride.hpp>
#include <deep_gemm/scheduler/scheduler_cutlass3.cuh>
#include <deep_gemm/common/utils_cutlass3.cuh>
#include <deep_gemm/layout/dispatch_layout.cuh>
#include <deep_gemm/tix/ld_st.cuh>
#include <deep_gemm/comm/barrier.cuh>
#include <math.h>

namespace cutlass::gemm::collective {
using namespace cute;

/////////////////////////////////////////////////////////////////////////////////////////////////
template <
  class DispatchPolicy_,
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
  class TransformB_,
  class ElementSFA_,
  class StrideSFA_,
  class GmemTiledCopySFA_,
  class SmemLayoutAtomSFA_,
  class ElementSFB_,
  class StrideSFB_,
  class GmemTiledCopySFB_,
  class SmemLayoutAtomSFB_,
  deep_gemm::FP4DynamicTileId kDynamicTileId = deep_gemm::FP4DynamicTileId::Disabled,
  uint32_t SfaScaleBlocks_ = 0,
  bool WarpSpecialized_ = false, bool SharedSync = false>
struct CollectiveMmaScaleFp4
{
  //
  // Type Aliases
  //
  using DispatchPolicy = DispatchPolicy_;
  using TileShape = TileShape_;
  using ElementA = ElementA_;
  using StrideA = StrideA_;
  using ElementB = ElementB_;
  using StrideB = StrideB_;
  using TiledMma = TiledMma_;
  using ElementAccumulator = typename TiledMma::ValTypeC;

  CUTLASS_DEVICE static void sync_compute_group() {
    if constexpr (WarpSpecialized_) {
      static_assert(CUTE_STATIC_V(size(TiledMma{})) == 256,
                    "scatter pipeline needs eight compute warps");
      __ppu_barrier_sync(3, 256);
    } else if constexpr (SharedSync) {
      __ppu_barrier_sync_nocnt(0, 1);
    } else {
      __syncthreads();
    }
  }
  using GmemTiledCopyA = GmemTiledCopyA_;
  using GmemTiledCopyB = GmemTiledCopyB_;
  using SmemLayoutAtomA = SmemLayoutAtomA_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using SmemCopyAtomA = SmemCopyAtomA_;
  using SmemCopyAtomB = SmemCopyAtomB_;
  using TransformA = TransformA_;
  using TransformB = TransformB_;
  using GmemTiledCopySFA = GmemTiledCopySFA_;
  using SmemLayoutAtomSFA = SmemLayoutAtomSFA_;
  using GmemTiledCopySFB = GmemTiledCopySFB_;
  using SmemLayoutAtomSFB = SmemLayoutAtomSFB_;
  using ElementSFA = ElementSFA_;
  using StrideSFA = StrideSFA_;
  using ElementSFB = ElementSFB_;
  using StrideSFB = StrideSFB_;
  using ThrLayoutVMNK = typename TiledMma::ThrLayoutVMNK;
  static constexpr int warp_on_m = size<1>(ThrLayoutVMNK{});
  static constexpr int warp_on_n = size<2>(ThrLayoutVMNK{});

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
  static constexpr int BlockKSF = size<2>(TileShape{}) / 32;  // must ensure BlockK is divisible by 32
  static_assert(SfaScaleBlocks_ == 0 ||
                size<2>(TileShape{}) % 32 == 0,
                "SFA tiles require BLOCK_K divisible by 32");
  static constexpr uint32_t SfaScaleBlocks = SfaScaleBlocks_;
  static_assert(SfaScaleBlocks == 0 ||
                SfaScaleBlocks %
                    deep_gemm::FusedSfaPartitionLayout::
                        kScaleBlocksPerVector == 0,
                "fused SFA readiness requires whole packed scale vectors");
  static constexpr int SfaPartition0KTile = 0;
  static constexpr int SfaPartition1KTile =
      SfaScaleBlocks == 0 ? 0 : static_cast<int>(
          deep_gemm::FusedSfaPartitionLayout::first_k_tile(
              SfaScaleBlocks, size<2>(TileShape{}), 1));
  static constexpr int SfaPartition2KTile =
      SfaScaleBlocks == 0 ? 0 : static_cast<int>(
          deep_gemm::FusedSfaPartitionLayout::first_k_tile(
              SfaScaleBlocks, size<2>(TileShape{}), 2));
  static constexpr int SfaTotalKTiles =
      SfaScaleBlocks == 0 ? 0 :
          (SfaScaleBlocks + BlockKSF - 1) / BlockKSF;
  // An empty trailing partition starts just past the last K tile.
  static_assert(SfaScaleBlocks == 0 ||
                (SfaPartition0KTile <= SfaPartition1KTile &&
                 SfaPartition1KTile <= SfaPartition2KTile &&
                 SfaPartition2KTile <= SfaTotalKTiles),
                 "fused SFA ready flags require ordered in-range K partitions");
  using SmemLayoutSFA_ = decltype(tile_to_shape(
      SmemLayoutAtomSFA{},
      make_shape(shape<0>(TileShape{}), Int<BlockKSF>{}, Int<DispatchPolicy::Stages>{})));
  using SmemLayoutSFB_ = decltype(tile_to_shape(
      SmemLayoutAtomSFB{},
      make_shape(shape<1>(TileShape{}), Int<BlockKSF>{}, Int<DispatchPolicy::Stages>{})));

  template<int block_mn_sf>
  static constexpr int deduce_smem_swizzle_padding_sf(cute::Int<block_mn_sf>) {
    // element type is uint16_t, when BlockM > 64, need to pad 16 rows in case of bankconflict.
    if constexpr (block_mn_sf > 64) return 16;
    else return 0;
  }

  template<typename SmemLayoutSF, int SwizzlePaddingSF>
  static constexpr auto deduce_smem_layout_sf(SmemLayoutSF smem_layout_sf, cute::Int<SwizzlePaddingSF>) {
    constexpr auto smem_layout_sf_shape = shape(smem_layout_sf);
    constexpr auto smem_layout_sf_stride = stride(smem_layout_sf);

    if constexpr (rank<0>(smem_layout_sf) == 1) {
      constexpr auto shape_m = get<0>(smem_layout_sf_shape);
      constexpr auto shape_k = get<1>(smem_layout_sf_shape);
      constexpr auto shape_stage = get<2>(smem_layout_sf_shape);
      constexpr auto stride_m = get<0>(smem_layout_sf_stride);
      constexpr auto stride_k = get<1>(smem_layout_sf_stride);
      constexpr auto stride_stage = get<2>(smem_layout_sf_stride);

      // if the BlockM is 16, 32, 64, swizzle padding is no need;
      constexpr auto sfa_shape = make_shape(make_shape(shape_m, Int<1>{}), shape_k, shape_stage);
      constexpr auto sfa_stride = make_stride(make_stride(stride_m, Int<0>{}), stride_k, stride_stage);

      return Layout<decltype(sfa_shape), decltype(sfa_stride)>{};
    } else {
      constexpr auto shape_atom_k = get<0, 1>(smem_layout_sf_shape); // must be <0, 1> rather than <1>
      constexpr auto stride_atom_m = get<0, 0>(smem_layout_sf_stride);
      constexpr auto stride_k_block = get<0, 1>(smem_layout_sf_stride) + Int<SwizzlePaddingSF>{};
      constexpr auto stride_outer_m = get<1>(smem_layout_sf_stride);
      constexpr auto stride_stage = get<2>(smem_layout_sf_stride) + Int<SwizzlePaddingSF>{} * Int<shape_atom_k>{};

      constexpr auto sfa_stride = make_stride(make_stride(stride_atom_m, stride_k_block), stride_outer_m, stride_stage);

      return Layout<decltype(smem_layout_sf_shape), decltype(sfa_stride)>{};
    }
  }

  static constexpr int SwizzlePaddingSFA = deduce_smem_swizzle_padding_sf(shape<0>(TileShape{}));
  static constexpr auto smem_layout_sfa = deduce_smem_layout_sf(SmemLayoutSFA_{}, Int<SwizzlePaddingSFA>{});
  using SmemLayoutSFA = decltype(smem_layout_sfa);

  static constexpr int SwizzlePaddingSFB = deduce_smem_swizzle_padding_sf(shape<1>(TileShape{}));
  static constexpr auto smem_layout_sfb = deduce_smem_layout_sf(SmemLayoutSFB_{}, Int<SwizzlePaddingSFB>{});
  using SmemLayoutSFB = decltype(smem_layout_sfb);

  static_assert(DispatchPolicy::Stages >= 2, "CpAsync mainloop must have at least 2 stages in the pipeline.");

  // Fused dispatch waits for remotely produced A/SFA. Keep independent B/SFB
  // loads on their existing producer warps even for a 256x256 tile.
  // Ordinary GEMMs retain their original single-producer 256x256 policy.
  static constexpr bool SplitAIU =
      (warp_on_m * warp_on_n) > 1 &&
      (SharedSync || SfaScaleBlocks > 0 || size<0>(TileShape{}) != 256 ||
       size<1>(TileShape{}) != 256);
  static constexpr int AIU_SFA_WARP = (SplitAIU && (warp_on_m * warp_on_n) > 2) ? 2 : 0;
  static constexpr int AIU_SFB_WARP = (SplitAIU && (warp_on_m * warp_on_n) > 3) ? 3 : 0;

#if defined(DG_MEGAMOE_FP4_MERGE_TAIL16)
  using TailA = cutlass::gemm::config::DefaultGemm_AIU_Operand<
      cutlass::arch::PPU0015, ElementA, false, _16, _128, false>;
  using TailSFA = cutlass::gemm::config::DefaultGemm_AIU_Operand<
      cutlass::arch::PPU0015, uint16_t, true, _16, _4, true, 0, false>;
  using TailLayoutA = decltype(tile_to_shape(typename TailA::SmemLayoutAtom{}, Shape<_16,_128,_3>{}));
  using TailLayoutSFA = decltype(tile_to_shape(typename TailSFA::SmemLayoutAtom{}, Shape<_16,_4,_3>{}));
  using TailMma = TiledMMA<MMA_Atom<PPU0015_16x16x64_F32F4F4F32_TN>, Layout<Shape<_1,_1,_1>>>;
  static constexpr bool split_tail = DG_MEGAMOE_FP4_MERGE_TAIL16 == 2;

  // Relative row of this tile's extra fragment. For a 17..32 row tail,
  // the penultimate full tile owns the first 16 rows. The final full tile
  // owns the rest. Both wait for the same physical copy block.
  static CUTLASS_DEVICE unsigned tail_offset(unsigned rows, unsigned left) {
    if (left > 256 && left <= 272) return 256;
    if constexpr (split_tail) {
      if (left > 528 && left <= 544) return 512;
      if (rows > 512 && left > 272 && left <= 288) return 272;
    }
    return 0;
  }
#endif

  struct SharedStorage
  {
    cute::array_aligned<ElementA, cute::cosize_v<SmemLayoutA>> smem_a;
    cute::array_aligned<ElementB, cute::cosize_v<SmemLayoutB>> smem_b;
    cute::array_aligned<ElementSFA, cute::cosize_v<SmemLayoutSFA>> smem_sfa;
    cute::array_aligned<ElementSFB, cute::cosize_v<SmemLayoutSFB>> smem_sfb;
#if defined(DG_MEGAMOE_FP4_MERGE_TAIL16)
    // Disjoint from both the three operand slots and the double-buffered
    // tickets. The next tile may start loading while the current one quantizes.
    alignas(128) cute::array_aligned<ElementA, cute::cosize_v<TailLayoutA>> tail_a;
    cute::array_aligned<uint16_t, cute::cosize_v<TailLayoutSFA>> tail_sfa;
    // L1 still needs FP32 gate/up pairs. L2 emits packed BF16 directly.
    using TailPair = std::conditional_t<SfaScaleBlocks == 0, __ppu_bfloat162, float2>;
    alignas(128) TailPair tail_pairs[16 * 128];
#endif
  };

  // Host side kernel arguments
  struct ArgumentsBase {
    Shape<int,int,int> problem_shape;
    ElementA const* ptr_A;
    StrideA dA;
    ElementB const* ptr_B;
    StrideB dB;
    ElementSFA const* ptr_scale_A;
    StrideSFA dSFA;
    ElementSFB const* ptr_scale_B;
    StrideSFB dSFB;
  };

  struct FusedDispatchArguments : ArgumentsBase {
    volatile uint32_t* copy_ready_flags = nullptr;
    uint32_t generation = 0;
    uint32_t copy_k_tiles_per_flag = 0;
    volatile uint32_t* sfa_ready_flags = nullptr;
  };

  using Arguments = std::conditional_t<(SfaScaleBlocks > 0),
                                       FusedDispatchArguments, ArgumentsBase>;

  // Device side kernel params
  using Params = Arguments;
  // store params to const scale tensor in mainloop
  // avoid modify kernel file for fp4
  Params params_;

  // Copy descriptors are initialized on device rather than passed through Params.
  // put gmem_tiled_copy here and copy desc in kernel to simplify rtc usage
  GmemTiledCopyA gmem_tiled_copy_A;
  GmemTiledCopyB gmem_tiled_copy_B;
  GmemTiledCopySFA gmem_tiled_copy_SFA;
  GmemTiledCopySFB gmem_tiled_copy_SFB;

  //
  // Methods
  //

  template <class ProblemShape>
  CUTLASS_DEVICE
  CollectiveMmaScaleFp4(Params params, ProblemShape problem_shape_MNK, int batch_idx = 0) {
    params_ = params;

    auto M = get<0>(problem_shape_MNK);
    auto N = get<1>(problem_shape_MNK);
    auto K = get<2>(problem_shape_MNK);
    auto SFK = cute::ceil_div(K, Int<32>{});

    using TilerA = typename GmemTiledCopyA::Tiler_MN;
    using TilerB = typename GmemTiledCopyB::Tiler_MN;

    gmem_tiled_copy_A.desc_.template init<ElementA, false, get<0>(TilerA{}), get<1>(TilerA{})>(nullptr, M, K, params.dA);
    gmem_tiled_copy_B.desc_.template init<ElementB, false, get<0>(TilerB{}), get<1>(TilerB{})>(nullptr, N, K, params.dB);

    // update desc.ptr to current batch, use y_offset as batch will cause smaller bit wide
    gmem_tiled_copy_A.desc_.gmem_ptr += batch_idx * get<2>(params.dA) * sizeof(ElementA);
    gmem_tiled_copy_B.desc_.gmem_ptr += batch_idx * get<2>(params.dB) * sizeof(ElementB);

    using TilerSFA = typename GmemTiledCopySFA::Tiler_MN;
    constexpr bool TransSFA = true;
    gmem_tiled_copy_SFA.desc_.template init<ElementSFA, TransSFA, get<0>(TilerSFA{}), get<1>(TilerSFA{})>(nullptr, M, SFK, params.dSFA);

    using TilerSFB = typename GmemTiledCopySFB::Tiler_MN;
    constexpr bool TransSFB = true;
    gmem_tiled_copy_SFB.desc_.template init<ElementSFB, TransSFB, get<0>(TilerSFB{}), get<1>(TilerSFB{})>(nullptr, N, SFK, params.dSFB);
  };

  template <class ProblemShape_MNKL, class BlockCoord_MNKL>
  CUTLASS_DEVICE auto
  load_init(ProblemShape_MNKL const& problem_shape_MNKL, BlockCoord_MNKL const& blk_coord_mnkl, Params const& params) {
    using X = Underscore;

    auto [M,N,K,L] = problem_shape_MNKL;
    auto [m_coord, n_coord, _, l_coord] = blk_coord_mnkl;

    // load init A
    Tensor mA_mkl = make_tensor(make_gmem_ptr(params.ptr_A), make_shape(M,K,L), params.dA);   // (m,k,l)
    Tensor mA_mk = make_mix_tensor_like(mA_mkl(_,_,l_coord));                                 // (m,k)
    Tensor gA = local_tile(mA_mk, TileShape{}, take<0,3>(blk_coord_mnkl), Step<_1, X,_1>{});  // (BLK_M,BLK_K,k)

    // load init B
    Tensor mB_nkl = make_tensor(make_gmem_ptr(params.ptr_B), make_shape(N,K,L), params.dB);   //(n,k,l)
    Tensor mB_nk = make_mix_tensor_like(mB_nkl(_,_,l_coord));                                 // (n,k)
    Tensor gB = local_tile(mB_nk, TileShape{}, take<0,3>(blk_coord_mnkl), Step< X,_1,_1>{});  // (BLK_N,BLK_K,k)

    // load init scale A/B
    auto mSFA_layout = [&] {
      const auto shape = make_shape(M, cute::ceil_div(K, 16 * 2)); // uint16_t
      if constexpr (SfaScaleBlocks > 0)
        return make_layout(shape, make_stride(_1{}, get<1>(params.dSFA)));
      else
        return make_layout(shape, LayoutLeft{});
    }();
    Tensor mSFA_mk = make_tensor(make_gmem_ptr(params_.ptr_scale_A), mSFA_layout);
    Tensor gSFA = local_tile(make_mix_tensor_like(mSFA_mk), make_shape(shape<0>(TileShape{}), Int<BlockKSF>{}), make_coord(m_coord, _)); // (BLK_M,BLK_K,k)

    auto mSFB_layout = make_layout(make_shape(N, cute::ceil_div(K, 16 * 2)), LayoutLeft{}); // uint16_t
    Tensor mSFB_nk = make_tensor(make_gmem_ptr(params_.ptr_scale_B), mSFB_layout);
    Tensor gSFB = local_tile(make_mix_tensor_like(mSFB_nk), make_shape(shape<1>(TileShape{}), Int<BlockKSF>{}), make_coord(n_coord, _)); // (BLK_N,BLK_K,k)

    return cute::make_tuple(gA, gB, gSFA, gSFB);
  }

  template <class ProblemShape>
  static constexpr Params
  to_underlying_arguments(ProblemShape const& _, Arguments const& args, void* workspace) {
    (void) workspace;
    return args;
  }

  static CUTLASS_DEVICE void ld_mat_m8n8_x1_b16(uint128_t const& smem_src, uint32_t& dst0) {
    uint32_t smem_int_ptr = cast_smem_ptr_to_uint(&smem_src);
#if (defined __HGGC_ARCH__) && (__HGGC_ARCH__ == 100)
    asm volatile ("ppu.tc01.ex.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];\n"
      : "=r"(dst0)
      : "r"(smem_int_ptr));
#elif (defined __HGGC_ARCH__) && (__HGGC_ARCH__ == 150)
    asm volatile ("ppu.tc02.ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];\n"
      : "=r"(dst0)
      : "r"(smem_int_ptr));
#else
    assert(0);
#endif
  }

  template <typename SmemLayoutSF, int warp_iter_num, int warp_iter_stride>
  static CUTLASS_DEVICE void cal_ldmat_offset(int& base_offset, SmemLayoutSF& smem_layout_sf, const int lane_idx, const int warp_mn_idx, cute::Int<warp_iter_num>, cute::Int<warp_iter_stride>) {
    constexpr int inner_shape = size<0, 0>(cute::shape(SmemLayoutSF{}));
    constexpr int inner_stride = size<0, 1>(cute::stride(SmemLayoutSF{}));

    constexpr int valid_lane_id = warp_iter_num * 2;
    if (lane_idx < valid_lane_id) {
      // each 2 lane consist a group.
      int group_idx = lane_idx / 2;
      int is_down = lane_idx % 2;
      int warp_offset = warp_mn_idx * 16;
      int group_offset = group_idx * warp_iter_stride;
      int down_offset = is_down * 8;
      int offset_ = warp_offset + group_offset + down_offset;
      base_offset = (offset_ % inner_shape) + (offset_ / inner_shape) * inner_stride;
    }
  }

  template <typename TensorSF, typename TensortCrSF, int k_block>
  static CUTLASS_DEVICE void sf_s2r(TensorSF& sSF, TensortCrSF& tCrSF, int base_offset, const int lane_idx, cute::Int<k_block>, const int stage) {
    static constexpr int k_block_stride = size<1>(cute::stride(TensorSF{}));
    static constexpr int stage_stride = size<2>(cute::stride(TensorSF{}));

    // for SFA & SFB
    auto& vreg = tCrSF(Int<0>{}, Int<0>{}, k_block);
    auto smem_start_ptr_sf = cute::raw_pointer_cast(sSF.data());

    constexpr int k_block_offset = k_block * k_block_stride;
    auto smem_ptr_lane_sf = smem_start_ptr_sf + base_offset + k_block_offset + stage * stage_stride;
    ld_mat_m8n8_x1_b16(*reinterpret_cast<uint128_t const*>(smem_ptr_lane_sf), vreg);
  }


#if defined(DG_MEGAMOE_FP4_MERGE_TAIL16)
  // Reuse the expert-relative descriptor dimensions and aligned SFA pitch.
  // The AIU zero-fills rows outside the logical expert. Only 1..16 are stored.
  CUTLASS_DEVICE void copy_tail16(SharedStorage& buf, int tid, int warp, int stage, int k_idx, unsigned left) {
    const int rows = get<0>(params_.problem_shape);
    const int k = get<2>(params_.problem_shape);
    const int m16 = split_tail ? (rows - left + tail_offset(rows, left)) / 16 : ((rows - 1) / 256) * 16;
    if (warp == 0) {
      typename TailA::GmemTiledCopy cp;
      cp.desc_.template init<ElementA, false, 16, 128>(nullptr, rows, k, params_.dA);
      auto a = make_tensor(make_gmem_ptr(params_.ptr_A), make_shape(rows, k, 1), params_.dA);
      auto g = local_tile(make_mix_tensor_like(a(_,_,0)), Shape<_16,_128>{}, make_coord(m16, _));
      auto s = make_tensor(make_smem_ptr(buf.tail_a.data()), TailLayoutA{});
      auto thr = cp.get_slice(tid);
      auto src = thr.partition_S(g);
      auto dst = thr.partition_D(s);
      copy(cp, src(_,_,_,k_idx), dst(_,_,_,stage));
    }
    if (warp == AIU_SFA_WARP) {
      typename TailSFA::GmemTiledCopy cp;
      cp.desc_.template init<ElementSFA, true, 16, 4>(nullptr, rows, k / 32, params_.dSFA);
      // L2 tiles use expert rows as logical height. The AIU descriptor
      // above retains the physical workspace pitch from params_.dSFA.
      const int stride = SfaScaleBlocks > 0 ? get<1>(params_.dSFA) : rows;
      auto sf = make_tensor(make_gmem_ptr(params_.ptr_scale_A),
          make_layout(make_shape(rows, k / 32), make_stride(_1{}, stride)));
      auto g = local_tile(make_mix_tensor_like(sf), Shape<_16,_4>{}, make_coord(m16, _));
      auto s = make_tensor(make_smem_ptr(buf.tail_sfa.data()), TailLayoutSFA{});
      auto thr = cp.get_thread_slice(tid);
      auto src = thr.partition_S(g);
      auto dst = thr.partition_D(s);
      copy(cp, src(_,_,_,k_idx), dst(_,_,_,stage));
    }
  }
#endif

  template <int Depth, class ProblemShape, class BlockCoord>
  static CUTLASS_DEVICE void prefetch_start(Params const& p, ProblemShape const& shape, BlockCoord const& coord, int tid, char* base) {
    CollectiveMmaScaleFp4 mma(p,shape);
    auto inputs=mma.load_init(shape,coord,p);
#if defined(DG_MEGAMOE_FP4_MERGE_TAIL16)
    const unsigned left = get<0>(shape) - 256u * get<0>(coord);
    if (tail_offset(get<0>(shape), left)) {
      // Only L1 has a second producer CTA to wait for. Both fragments
      // use the same SFA sequence. L2 reads the completed L1 output.
      if constexpr (SfaScaleBlocks > 0) {
        if (tid / 32 == 0)
          deep_gemm::comm::wait_copy_stripe(p.copy_ready_flags + (split_tail && left > 512 ? 2 : 1),
                                            p.generation, 1u);
      }
      mma.template issue_start<Depth, true>(inputs,tid,base,left);
      return;
    }
#endif
    mma.template issue_start<Depth>(inputs,tid,base);
  }
  template <int Depth, bool Tail = false, class Inputs>
  CUTLASS_DEVICE void issue_start(Inputs const& load_inputs,int thread_idx,char* smem_buf, unsigned left=0) {
    using namespace cute;
    int warp_idx = canonical_warp_idx_sync();
    int lane_idx = threadIdx.x % 32;
    int aiu_warp_group_thread_idx = warp_idx * 32;

    int warp_m_idx = warp_idx % warp_on_m;
    int warp_n_idx = warp_idx / warp_on_m;

    auto M = get<0>(params_.problem_shape);
    auto N = get<1>(params_.problem_shape);
    auto K = get<2>(params_.problem_shape);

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
    CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sA));        // PIPE
    CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sB));        // PIPE

    // Partition the copying of A and B tiles across the threads
    auto gmem_thr_copy_A = gmem_tiled_copy_A.get_slice(thread_idx);
    auto gmem_thr_copy_B = gmem_tiled_copy_B.get_slice(thread_idx);

    Tensor tAgA = gmem_thr_copy_A.partition_S(gA);                             // (ACPY,ACPY_M,ACPY_K,k)
    Tensor tAsA = gmem_thr_copy_A.partition_D(sA);                             // (ACPY,ACPY_M,ACPY_K,PIPE)
    Tensor tBgB = gmem_thr_copy_B.partition_S(gB);                             // (BCPY,BCPY_N,BCPY_K,k)
    Tensor tBsB = gmem_thr_copy_B.partition_D(sB);                             // (BCPY,BCPY_N,BCPY_K,PIPE)

    Tensor gSFA = get<2>(load_inputs);
    Tensor gSFB = get<3>(load_inputs);

    Tensor sSFA = make_tensor(make_smem_ptr(storage.smem_sfa.data()), SmemLayoutSFA{});
    Tensor sSFB = make_tensor(make_smem_ptr(storage.smem_sfb.data()), SmemLayoutSFB{});

    auto gmem_thr_copy_SFA = gmem_tiled_copy_SFA.get_thread_slice(thread_idx);
    auto gmem_thr_copy_SFB = gmem_tiled_copy_SFB.get_thread_slice(thread_idx);

    Tensor tSFAgSFA = gmem_thr_copy_SFA.partition_S(gSFA);
    Tensor tSFAsSFA = gmem_thr_copy_SFA.partition_D(sSFA);

    Tensor tSFBgSFB = gmem_thr_copy_SFB.partition_S(gSFB);
    Tensor tSFBsSFB = gmem_thr_copy_SFB.partition_D(sSFB);

    auto copy_to_tsm = [&](int k_pipe_write, int k_idx, int warp_idx) {
      copy_aiu<SplitAIU>(
        gmem_tiled_copy_A, tAgA(_,_,_,k_idx), tAsA(_,_,_,k_pipe_write),
        gmem_tiled_copy_B, tBgB(_,_,_,k_idx), tBsB(_,_,_,k_pipe_write),
        warp_idx
      );
      if (warp_idx == AIU_SFA_WARP) {
        copy(gmem_tiled_copy_SFA, tSFAgSFA(_,_,_,k_idx), tSFAsSFA(_,_,_,k_pipe_write));
      }
      if (warp_idx == AIU_SFB_WARP) {
        copy(gmem_tiled_copy_SFB, tSFBgSFB(_,_,_,k_idx), tSFBsSFB(_,_,_,k_pipe_write));
      }
#if defined(DG_MEGAMOE_FP4_MERGE_TAIL16)
      if constexpr (Tail)
        copy_tail16(storage, thread_idx, warp_idx, k_pipe_write, k_idx, left);
#endif
    };


    CUTLASS_PRAGMA_UNROLL
    for (int i=0;i<Depth;++i) {copy_to_tsm(i,i,warp_idx);cp_async_fence();}
  }

  // Compute one scheduled FP4 tile. The caller owns traversal and the epilogue.
  template <bool TrimFlashTail=false, class ProblemShape, class BlockCoord, class Fragment>
  static CUTLASS_DEVICE auto compute_tile(Params const& params, ProblemShape const& problem,
      BlockCoord const& coord, Fragment& accumulators, int thread_idx, char* smem, int warmed=0) {
    CollectiveMmaScaleFp4 mma(params, problem);
    auto inputs = mma.load_init(problem, coord, params);
    auto const& a = get<0>(inputs);
    auto const& b = get<1>(inputs);
    auto residue = make_tuple(
        static_cast<uint32_t>(get<0>(problem)) - size<0>(a) * get<0>(coord),
        get<1>(problem) - size<0>(b) * get<1>(coord),
        get<2>(problem) - size<1>(a) * size<2>(a));
    clear(accumulators);
    constexpr bool trim_l1 = SfaScaleBlocks == 80 && size<0>(TileShape{}) == 256 && size<2>(TileShape{}) == 128;
    constexpr bool trim_l2 = SharedSync && SfaScaleBlocks == 0 &&
        (size<2>(TileShape{}) == 128 || size<2>(TileShape{}) == 64) &&
        (size<0>(TileShape{}) == 128 || size<0>(TileShape{}) == 256);
    if constexpr (TrimFlashTail && decltype(size<1>(accumulators))::value == 4 &&
                  size<1>(TileShape{}) == 256 && (trim_l1 || trim_l2)) {
      // The M fragments are interleaved across warps. Whole bands outside the
      // logical expert row count cannot contribute to the scatter output.
      constexpr int band=size<0>(TileShape{})/4;
      unsigned left=get<0>(residue);
#if defined(DG_MEGAMOE_FP4_MERGE_TAIL16)
      // 5 means four complete bands plus one distributed 16-row fringe.
      if (tail_offset(get<0>(problem), left)) mma.template operator()<5>(accumulators, inputs, accumulators,
          cute::make_coord_iterator(shape<2>(a)), size<2>(a), residue, thread_idx, smem, warmed);
      else
#endif
      if(left<=band) mma.template operator()<1>(accumulators, inputs, accumulators, cute::make_coord_iterator(shape<2>(a)),
        size<2>(a), residue, thread_idx, smem, warmed);
      else if(left<=2*band) mma.template operator()<2>(accumulators, inputs, accumulators, cute::make_coord_iterator(shape<2>(a)),
        size<2>(a), residue, thread_idx, smem, warmed);
      else if(left<=3*band) mma.template operator()<3>(accumulators, inputs, accumulators, cute::make_coord_iterator(shape<2>(a)),
        size<2>(a), residue, thread_idx, smem, warmed);
      else mma(accumulators, inputs, accumulators, cute::make_coord_iterator(shape<2>(a)),
        size<2>(a), residue, thread_idx, smem, warmed);
    } else mma(accumulators, inputs, accumulators, cute::make_coord_iterator(shape<2>(a)),
        size<2>(a), residue, thread_idx, smem, warmed);
    return residue;
  }

  /// Perform a collective-scoped matrix multiply-accumulate
  template <int ActiveM=4,
    class... Ts,
    class FrgTensorD,
    class FrgTensorC,
    class KTileIterator,
    class ResidueMNK
  >
  CUTLASS_DEVICE void
  operator() (
      FrgTensorD &accum,
      cute::tuple<Ts...> const& load_inputs,
      FrgTensorC const &src_accum,
      KTileIterator k_tile_iter, int k_tile_count,
      ResidueMNK residue_mnk,
      int thread_idx,
      char *smem_buf, int warmed=0)
  {
    using namespace cute;

    static_assert(is_rmem<FrgTensorD>::value, "D tensor must be rmem resident.");
    static_assert(is_rmem<FrgTensorC>::value, "C tensor must be rmem resident.");
    static_assert(rank(SmemLayoutA{}) == 3,
      "MainloopPPUCpAsync must have a pipeline mode in the smem layout.");
    static_assert(rank(SmemLayoutB{}) == 3,
      "MainloopPPUCpAsync must have a pipeline mode in the smem layout.");

    int warp_idx = canonical_warp_idx_sync();
    int lane_idx = threadIdx.x % 32;
    int aiu_warp_group_thread_idx = warp_idx * 32;

    int warp_m_idx = warp_idx % warp_on_m;
    int warp_n_idx = warp_idx / warp_on_m;

    auto M = get<0>(params_.problem_shape);
    auto N = get<1>(params_.problem_shape);
    auto K = get<2>(params_.problem_shape);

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
    CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sA));        // PIPE
    CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sB));        // PIPE

    // Partition the copying of A and B tiles across the threads
    auto gmem_thr_copy_A = gmem_tiled_copy_A.get_slice(thread_idx);
    auto gmem_thr_copy_B = gmem_tiled_copy_B.get_slice(thread_idx);

    Tensor tAgA = gmem_thr_copy_A.partition_S(gA);                             // (ACPY,ACPY_M,ACPY_K,k)
    Tensor tAsA = gmem_thr_copy_A.partition_D(sA);                             // (ACPY,ACPY_M,ACPY_K,PIPE)
    Tensor tBgB = gmem_thr_copy_B.partition_S(gB);                             // (BCPY,BCPY_N,BCPY_K,k)
    Tensor tBsB = gmem_thr_copy_B.partition_D(sB);                             // (BCPY,BCPY_N,BCPY_K,PIPE)

    Tensor gSFA = get<2>(load_inputs);
    Tensor gSFB = get<3>(load_inputs);

    Tensor sSFA = make_tensor(make_smem_ptr(storage.smem_sfa.data()), SmemLayoutSFA{});
    Tensor sSFB = make_tensor(make_smem_ptr(storage.smem_sfb.data()), SmemLayoutSFB{});

    auto gmem_thr_copy_SFA = gmem_tiled_copy_SFA.get_thread_slice(thread_idx);
    auto gmem_thr_copy_SFB = gmem_tiled_copy_SFB.get_thread_slice(thread_idx);

    Tensor tSFAgSFA = gmem_thr_copy_SFA.partition_S(gSFA);
    Tensor tSFAsSFA = gmem_thr_copy_SFA.partition_D(sSFA);

    Tensor tSFBgSFB = gmem_thr_copy_SFB.partition_S(gSFB);
    Tensor tSFBsSFB = gmem_thr_copy_SFB.partition_D(sSFB);

    auto copy_to_tsm = [&](int k_pipe_write, int k_idx, int warp_idx) {
      copy_aiu<SplitAIU>(
        gmem_tiled_copy_A, tAgA(_,_,_,k_idx), tAsA(_,_,_,k_pipe_write),
        gmem_tiled_copy_B, tBgB(_,_,_,k_idx), tBsB(_,_,_,k_pipe_write),
        warp_idx
      );
      if (warp_idx == AIU_SFA_WARP) {
        copy(gmem_tiled_copy_SFA, tSFAgSFA(_,_,_,k_idx), tSFAsSFA(_,_,_,k_pipe_write));
      }
      if (warp_idx == AIU_SFB_WARP) {
        copy(gmem_tiled_copy_SFB, tSFBgSFB(_,_,_,k_idx), tSFBsSFB(_,_,_,k_pipe_write));
      }
#if defined(DG_MEGAMOE_FP4_MERGE_TAIL16)
      if constexpr (ActiveM == 5)
        copy_tail16(storage, thread_idx, warp_idx, k_pipe_write, k_idx, get<0>(residue_mnk));
#endif
    };

    // Before issuing the async load of K tile t, wait until the copy CTA has
    // published stripe floor(t / KTilesPerFlag) into the local buffer.
    int ks_loaded_k = 0;
    int ks_next_bnd = 0;
    uint32_t ks_cur_stripe = 0;
    int sfa_next_bnd = SfaPartition0KTile;
    uint32_t sfa_cur_partition = 0;
#if DG_MEGAMOE_PREFILL_L1_LOOKAHEAD == 3
    // One publication covers all 20 A tiles. The prefetch producers have
    // already acquired A and partition zero on every tile except the first.
    // Check the remaining SFA generations in parallel, before the K loop.
    constexpr bool ready_once = SfaScaleBlocks > 0;
    if constexpr (ready_once) {
      static_assert(SfaTotalKTiles == 20 && SfaPartition1KTile >= DispatchPolicy::Stages);
      if (!warmed && warp_idx == 0) {
        deep_gemm::comm::wait_copy_stripe(params_.copy_ready_flags, params_.generation, 1u);
#if defined(DG_MEGAMOE_FP4_MERGE_TAIL16)
        if constexpr (ActiveM == 5)
          deep_gemm::comm::wait_copy_stripe(
              params_.copy_ready_flags + (split_tail && get<0>(residue_mnk) > 512 ? 2 : 1),
              params_.generation, 1u);
#endif
      }
      if (warp_idx == AIU_SFA_WARP) {
        if (lane_idx < deep_gemm::FusedSfaPartitionLayout::kNumPartitions && (!warmed || lane_idx != 0)) {
          while (deep_gemm::tix::ld_ready_flag_uncached(
                     params_.sfa_ready_flags + lane_idx) != params_.generation) {}
        }
        __syncwarp();
      }
    }
#else
    constexpr bool ready_once = false;
#endif
    auto wait_stripe = [&]() {
      if constexpr (SfaScaleBlocks > 0 && !ready_once) {
        volatile uint32_t* ks_flags = params_.copy_ready_flags;
        const int ks_ktpf = static_cast<int>(params_.copy_k_tiles_per_flag);
        const uint32_t ks_generation = params_.generation;
        // Only the A producer warp consumes the block-copy buffer. Let the
        // independent B/SFA/SFB producer warps enqueue their first async group
        // while warp 0 is polling the A-stripe ready flag; the later CTA-wide
        // cp_async wait + barrier still joins all four operand producers before
        // the first MMA reads shared memory.
        if (warp_idx == 0 && ks_flags != nullptr &&
            ks_loaded_k >= ks_next_bnd) {
          const uint32_t stripe_ready = ks_cur_stripe + 1;
          deep_gemm::comm::wait_copy_stripe(ks_flags, ks_generation, stripe_ready);
          ++ks_cur_stripe;
          ks_next_bnd += ks_ktpf;
        }
        // The independent SFA producer warp waits at the first K tile that can
        // touch each reshape partition.  These boundaries come from the shared
        // producer/consumer layout contract and BLOCK_K; K_TILES_PER_FLAG only
        // describes the separate FP4-copy stream and must not affect them.
        if (warp_idx == AIU_SFA_WARP &&
            params_.sfa_ready_flags != nullptr &&
            sfa_cur_partition <
                deep_gemm::FusedSfaPartitionLayout::kNumPartitions &&
            ks_loaded_k >= sfa_next_bnd) {
          // A future large BLOCK_K may make adjacent producer partitions
          // begin in the same K tile.  Once the hot-path comparison fires,
          // drain every flag required by this tile before issuing its load.
          do {
            if (lane_idx == 0) {
              while (deep_gemm::tix::ld_ready_flag_uncached(
                         params_.sfa_ready_flags + sfa_cur_partition) !=
                     params_.generation) { }
            }
            __syncwarp();
            ++sfa_cur_partition;
            if (sfa_cur_partition == 1) {
              sfa_next_bnd = SfaPartition1KTile;
            } else if (sfa_cur_partition == 2) {
              sfa_next_bnd = SfaPartition2KTile;
            } else {
              sfa_next_bnd = SfaTotalKTiles;
            }
          } while (sfa_cur_partition <
                       deep_gemm::FusedSfaPartitionLayout::kNumPartitions &&
                   ks_loaded_k >= sfa_next_bnd);
        }
      }
    };

    auto advance_k_tile = [&]() {
      ++k_tile_iter;
      if constexpr (SfaScaleBlocks > 0) {
        ++ks_loaded_k;
      }
    };

    // Start async loads for all pipes but the last
    CUTLASS_PRAGMA_UNROLL
    for (int k_pipe = 0; k_pipe < DispatchPolicy::Stages; ++k_pipe) {
      if (k_tile_count > 0){
        wait_stripe();
        if (k_pipe>=warmed) copy_to_tsm(k_pipe, *k_tile_iter, warp_idx);
        advance_k_tile();
      }
      if (k_pipe>=warmed) cp_async_fence();
      --k_tile_count;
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
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(src_accum));                 // MMA_M
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum));                     // MMA_N
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(src_accum));                 // MMA_N
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                      // MMA_K

    //
    // Copy Atom retiling
    //

    // tsm ld swzl needn't distinguish params inner warp
    // use original smem_tiled_copy to avoid use specific tailed_layout_tv like below, use warp_idx*32 to get scaler layout of current warp
    auto smem_tiled_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
    smem_tiled_copy_A.smem_base_ = storage.smem_a.data();
    auto smem_thr_copy_A   = smem_tiled_copy_A.get_thread_slice(aiu_warp_group_thread_idx);
    Tensor tCsA            = smem_thr_copy_A.partition_S(make_mix_tensor_like(sA));                 // (CPY,CPY_M,CPY_K,PIPE)
    Tensor tCrA_copy_view  = smem_thr_copy_A.retile_D(tCrA);                   // (CPY,CPY_M,CPY_K)
    CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));            // CPY_M
    CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCrA_copy_view));            // CPY_K

    auto smem_tiled_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
    smem_tiled_copy_B.smem_base_ = storage.smem_b.data();
    auto smem_thr_copy_B   = smem_tiled_copy_B.get_thread_slice(aiu_warp_group_thread_idx);
    Tensor tCsB            = smem_thr_copy_B.partition_S(make_mix_tensor_like(sB));                  // (CPY,CPY_N,CPY_K,PIPE)
    Tensor tCrB_copy_view  = smem_thr_copy_B.retile_D(tCrB);                   // (CPY,CPY_N,CPY_K)
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // CPY_N
    CUTE_STATIC_ASSERT_V(size<2>(tCsB) == size<2>(tCrB_copy_view));            // CPY_K

    // create rSFA refer to tCsA/tCrA
    constexpr auto warp_iter_num_sfa = size<1>(tCsA);
    constexpr auto block_iter_num_sfa = size<2>(tCsA);
    constexpr auto warp_iter_stride_sfa = [&]() constexpr {
      if constexpr (cute::is_scaled_basis<decltype(stride<1>(tCsA))>::value) {
        return stride<1>(tCsA).value();
      } else {
        return stride<1>(tCsA);
      }
    }();
    constexpr int ldmat_iter_num_sfa = cute::ceil_div(warp_iter_num_sfa, Int<4>{});
    Tensor tCrSFA = make_tensor<uint32_t>(Shape<Int<1>, Int<ldmat_iter_num_sfa>, Int<block_iter_num_sfa>>{});
    static_assert(warp_iter_num_sfa <= 4, "warp_iter_num_sfa > 4 is not valid now.");
    // create rSFB refer to tCsB/tCrB
    constexpr auto warp_iter_num_sfb = size<1>(tCsB);
    constexpr auto block_iter_num_sfb = size<2>(tCsB);
    constexpr auto warp_iter_stride_sfb = [&]() constexpr {
      if constexpr (cute::is_scaled_basis<decltype(stride<1>(tCsB))>::value) {
        return stride<1>(tCsB).value();
      } else {
        return stride<1>(tCsB);
      }
    }();
    constexpr int ldmat_iter_num_sfb = cute::ceil_div(warp_iter_num_sfb, Int<4>{});
    Tensor tCrSFB = make_tensor<uint32_t>(Shape<Int<1>, Int<ldmat_iter_num_sfb>, Int<block_iter_num_sfb>>{});
    static_assert(warp_iter_num_sfb <= 4, "warp_iter_num_sfb > 4 is not valid now.");

    //
    // PIPELINED MAIN LOOP
    //

    // Current pipe index in smem to read from
    int smem_pipe_read  = 0;
    // Current pipe index in smem to write to
    int smem_pipe_write = 0;

    Tensor tCsA_p = tCsA(_,_,_,smem_pipe_read);
    Tensor tCsB_p = tCsB(_,_,_,smem_pipe_read);

    // Size of the register pipeline
    auto K_BLOCK_MAX = size<2>(tCrA);
    static_assert(K_BLOCK_MAX > 1, "K_BLOCK_MAX should be large than 1.");

    int base_offset_sfa = 0;
    int base_offset_sfb = 0;
    cal_ldmat_offset(base_offset_sfa, SmemLayoutSFA{}, lane_idx, warp_m_idx, Int<warp_iter_num_sfa>{}, Int<warp_iter_stride_sfa>{});
#if DG_MEGAMOE_PREFILL_L1_WARP_QUANT
    // Match the four consecutive 16-column B fragments owned by this warp.
    cal_ldmat_offset(base_offset_sfb, SmemLayoutSFB{}, lane_idx, warp_n_idx * 4, Int<4>{}, Int<16>{});
#else
    cal_ldmat_offset(base_offset_sfb, SmemLayoutSFB{}, lane_idx, warp_n_idx, Int<warp_iter_num_sfb>{}, Int<warp_iter_stride_sfb>{});
#endif
#if defined(DG_MEGAMOE_FP4_MERGE_TAIL16)
    // Each warp reads the same 16 extra rows and a distinct 16-column
    // fragment of the B/SFB panel already in shared memory. This avoids
    // a second global weight load and keeps just eight more FP32 accumulators.
    TailMma tail_mma;
    auto tail_c = partition_fragment_C(tail_mma, Shape<_16,_16>{});
    if constexpr (ActiveM == 5) clear(tail_c);
    auto tail_sa = make_tensor(make_smem_ptr(storage.tail_a.data()), TailLayoutA{});
    auto tail_ra = tail_mma.get_thread_slice(lane_idx).partition_fragment_A(tail_sa(_,_,0));
    auto tail_ca = make_tiled_copy_A(typename TailA::SmemCopyAtom{}, tail_mma);
    tail_ca.smem_base_ = storage.tail_a.data();
    auto tail_thr = tail_ca.get_thread_slice(0);
    auto tail_src = tail_thr.partition_S(make_mix_tensor_like(tail_sa));
    auto tail_dst = tail_thr.retile_D(tail_ra);
    using TailBMma = TiledMMA<MMA_Atom<PPU0015_16x16x64_F32F4F4F32_TN>, Layout<Shape<_1,_16,_1>>>;
    TailBMma bmma;
    auto tail_rb = bmma.get_thread_slice(thread_idx).partition_fragment_B(sB(_,_,0));
    auto tail_cb = make_tiled_copy_B(SmemCopyAtomB{}, bmma);
    tail_cb.smem_base_ = storage.smem_b.data();
    auto tail_bthr = tail_cb.get_thread_slice(aiu_warp_group_thread_idx);
    auto tail_bsrc = tail_bthr.partition_S(make_mix_tensor_like(sB));
    auto tail_bdst = tail_bthr.retile_D(tail_rb);
    int tail_base = 0;
    cal_ldmat_offset(tail_base, SmemLayoutSFB{}, lane_idx, warp_idx, Int<1>{}, Int<16>{});
    auto tail_sfb = make_tensor<uint32_t>(Shape<_1, _1, _4>{});
    uint32_t tail_scales[4];
    auto load_tail_regs = [&](auto kb, int stage) {
      if constexpr (ActiveM == 5) {
        static_assert(decltype(size<2>(tail_ra))::value == 4);
        copy(tail_ca, tail_src(_,_,kb,stage), tail_dst(_,_,kb));
        copy(tail_cb, tail_bsrc(_,_,kb,stage), tail_bdst(_,_,kb));
        sf_s2r(sSFB,tail_sfb,tail_base,lane_idx,kb,stage);
        // Match the BM16 transposed scale load. Lanes 0/1 supply the
        // two eight-row halves selected by the MMA's M scale selector 0.
        auto* sf = storage.tail_sfa.data() + stage * 64 + kb * 16 + (lane_idx == 1 ? 8 : 0);
        ld_mat_m8n8_x1_b16(*reinterpret_cast<uint128_t const*>(sf), tail_scales[kb]);
      }
    };
#endif
    // PREFETCH register pipeline
    if (K_BLOCK_MAX > 1) {
      // Wait until our first prefetched tile is loaded in
      cp_async_wait<DispatchPolicy::Stages-1>();
      sync_compute_group();

      // Prefetch the first rmem from the first k-tile
      copy(smem_tiled_copy_A, tCsA_p(_,_,Int<0>{}), tCrA_copy_view(_,_,Int<0>{}));
      copy(smem_tiled_copy_B, tCsB_p(_,_,Int<0>{}), tCrB_copy_view(_,_,Int<0>{}));
      sf_s2r(sSFA, tCrSFA, base_offset_sfa, lane_idx, Int<0>{}, 0);
      sf_s2r(sSFB, tCrSFB, base_offset_sfb, lane_idx, Int<0>{}, 0);
#if defined(DG_MEGAMOE_FP4_MERGE_TAIL16)
      load_tail_regs(Int<0>{}, 0);
#endif
    }

    auto process_kblock_iterations = [&](auto k_block) {
      if constexpr (k_block == K_BLOCK_MAX - 1)
      {
        // Slice the smem_pipe_read smem
        tCsA_p = tCsA(_,_,_,smem_pipe_read);
        tCsB_p = tCsB(_,_,_,smem_pipe_read);
        copy(smem_tiled_copy_A, tCsA_p(_,_,_0{}), tCrA_copy_view(_,_,_0{}));
        copy(smem_tiled_copy_B, tCsB_p(_,_,_0{}), tCrB_copy_view(_,_,_0{}));
        sf_s2r(sSFA, tCrSFA, base_offset_sfa, lane_idx, Int<0>{}, smem_pipe_read);
        sf_s2r(sSFB, tCrSFB, base_offset_sfb, lane_idx, Int<0>{}, smem_pipe_read);
#if defined(DG_MEGAMOE_FP4_MERGE_TAIL16)
        load_tail_regs(Int<0>{}, smem_pipe_read);
#endif
      } else {
        auto k_block_next = k_block + Int<1>{};  // static
        copy(smem_tiled_copy_A, tCsA_p(_,_,k_block_next), tCrA_copy_view(_,_,k_block_next));
        copy(smem_tiled_copy_B, tCsB_p(_,_,k_block_next), tCrB_copy_view(_,_,k_block_next));
        sf_s2r(sSFA, tCrSFA, base_offset_sfa, lane_idx, k_block_next, smem_pipe_read);
        sf_s2r(sSFB, tCrSFB, base_offset_sfb, lane_idx, k_block_next, smem_pipe_read);
#if defined(DG_MEGAMOE_FP4_MERGE_TAIL16)
        load_tail_regs(k_block_next, smem_pipe_read);
#endif
      }
      // Transform before compute
      cute::transform(tCrA(_,_,k_block), TransformA{});
      cute::transform(tCrB(_,_,k_block), TransformB{});
      if constexpr(ActiveM<4){
        static_assert(decltype(size<1>(tCrA))::value==4 && decltype(size<1>(tCrSFA))::value==1);
        auto scale=make_tensor<uint32_t>(Int<4>{});
        constexpr int sN=decltype(size<1>(tCrB))::value/decltype(size<1>(tCrSFB))::value;
        CUTLASS_PRAGMA_UNROLL
        for (int nn=0;nn<size<1>(tCrB);++nn) {
          CUTLASS_PRAGMA_UNROLL
          for(int mi=0;mi<ActiveM;++mi) {
            int mm=(nn&1)?ActiveM-1-mi:mi;
            auto a=tCrA(_,mm,k_block);auto b=tCrB(_,nn,k_block);
            auto c=src_accum(_,mm,nn);auto result=accum(_,mm,nn);
            scale[0]=tCrSFA(0,0,k_block);scale[1]=tCrSFB(0,nn/sN,k_block);
            scale[2]=mm;scale[3]=nn%sN;
            cute::mma_unpack(tiled_mma,result,a,b,c,scale);
          }
        }
      } else cute::gemm(tiled_mma, accum, tCrA(_,_,k_block), tCrSFA(_,_,k_block), tCrB(_,_,k_block), tCrSFB(_,_,k_block), src_accum);
#if defined(DG_MEGAMOE_FP4_MERGE_TAIL16)
      if constexpr (ActiveM == 5) {
        auto a = tail_ra(_, _0{}, k_block);
        auto b = tail_rb(_, _0{}, k_block);
        auto c = tail_c(_, _0{}, _0{});
        auto scales = make_tensor<uint32_t>(Int<4>{});
        scales[0] = tail_scales[k_block];
        scales[1] = tail_sfb(0,0,k_block);
        scales[2] = 0;
        scales[3] = 0;
        cute::mma_unpack(tiled_mma,c,a,b,c,scales);
      }
#endif
      if constexpr (k_block == K_BLOCK_MAX - 2) {
        // Commit the smem for smem_pipe_read
        cp_async_wait<DispatchPolicy::Stages-2>();
        sync_compute_group();

        if (k_tile_count > 0){
          wait_stripe();
          copy_to_tsm(smem_pipe_write, *k_tile_iter, warp_idx);
          advance_k_tile();
        }
        cp_async_fence();

        // Advance the pipe -- Doing it here accounts for K_BLOCK_MAX = 1 (no rmem pipe)
        ++smem_pipe_read;
        smem_pipe_read = (smem_pipe_read == DispatchPolicy::Stages) ? 0 : smem_pipe_read;

          smem_pipe_write = smem_pipe_read;
        }
  };
    // The extra eight accumulators in the L1 tail spilled when peeling
    // the first K step. The shorter L2 loop stayed spill-free with peeling.
    constexpr bool peel_first = SfaScaleBlocks == 0 || ActiveM != 5;
    if constexpr (peel_first && kDynamicTileId != deep_gemm::FP4DynamicTileId::LargeEM) {
      for_each(make_int_sequence<K_BLOCK_MAX>{}, [&] (auto k_block)
      {
        process_kblock_iterations(k_block);
      });
      --k_tile_count;
    }
    CUTLASS_PRAGMA_NO_UNROLL
    for ( ; k_tile_count > -(DispatchPolicy::Stages); --k_tile_count)
    {
      // Pipeline the outer products with a static for loop.
      // Note, the for_each() function is required here to ensure `k_block` is of type Int<x>.
      for_each(make_int_sequence<K_BLOCK_MAX>{}, [&] (auto k_block)
      {
        process_kblock_iterations(k_block);
      });
    }

    // TODO: original cutlass3 miss this sync
    cp_async_wait<0>();
#if defined(DG_MEGAMOE_FP4_MERGE_TAIL16)
    if constexpr (ActiveM == 5) {
      // Gather the distributed 16x16 fragments by output row. L2 uses
      // the same packed word order as the regular 64-row scatter slab.
      cute::for_each(make_int_sequence<2>{}, [&](auto mi) {
        cute::for_each(make_int_sequence<2>{}, [&](auto ni) {
          auto pair = tail_c(make_coord(_, mi, ni), _0{}, _0{});
          const int row = 8 * mi + lane_idx / 4;
          const int col = 8 * warp_idx + 4 * ni + lane_idx % 4;
          if constexpr (SfaScaleBlocks > 0)
            storage.tail_pairs[row * 128 + col] = make_float2(pair[0], pair[1]);
          else
            storage.tail_pairs[row * 128 + 4 * (col % 32) + col / 32] =
                __floats2bfloat162_rn(pair[0], pair[1]);
        });
      });
    }
#endif
    sync_compute_group();
  }
};
/////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace cutlass::gemm::collective

#undef DG_MEGAMOE_FP4_MERGE_TAIL16
