#pragma once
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
#include <deep_gemm/layout/ppu0010_dispatch_layout.cuh>
#include <deep_gemm/tix/ld_st.cuh>
#include <deep_gemm/comm/barrier.cuh>
#include <math.h>

namespace cutlass::gemm::collective {
using namespace cute;

// Ordinary FP4 GEMMs use a single producer for 256x256 tiles.
constexpr bool default_fp4_split_loads(int block_m, int block_n) {
  return block_m != 256 || block_n != 256;
}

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
  bool WarpSpecialized_ = false,
  bool AdaptiveRows = false,
  bool SplitOperandLoads = default_fp4_split_loads(size<0>(TileShape_{}), size<1>(TileShape_{})),
  bool DeferScatterStores = false,
  uint32_t CopyWorkers = 1,
  bool RegisterQuant = false>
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
    } else if constexpr (DeferScatterStores) {
      // cp_async_wait handles input loads. Keep previous scatter stores in flight.
      __ppu_barrier_sync(0, CUTE_STATIC_V(size(TiledMma{})), 1);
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
  static constexpr int SfaTotalKTiles =
      SfaScaleBlocks == 0 ? 0 :
          (SfaScaleBlocks + BlockKSF - 1) / BlockKSF;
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

#if defined(DG_MEGAMOE_FP4_DECODE)
  // Keep the native [K/32, N] weight scale order in shared memory. The
  // nested 64-column coordinate is also used by cal_ldmat_offset().
  static constexpr int SfbColumns = size<1>(TileShape{});
  static constexpr int SfbPanelColumns = 64;
  static constexpr int SfbPanels = SfbColumns / SfbPanelColumns;
  static_assert(sizeof(ElementSFB) == sizeof(uint16_t));
  static_assert(SfbColumns == 128 || SfbColumns == 256);
  static constexpr auto smem_layout_sfb = make_layout(
      make_shape(make_shape(Int<SfbPanelColumns>{}, Int<SfbPanels>{}), Int<BlockKSF>{}, Int<DispatchPolicy::Stages>{}),
      make_stride(make_stride(Int<1>{}, Int<SfbPanelColumns>{}), Int<SfbColumns>{}, Int<SfbColumns * BlockKSF>{}));
#else
  static constexpr int SwizzlePaddingSFB = deduce_smem_swizzle_padding_sf(shape<1>(TileShape{}));
  static constexpr auto smem_layout_sfb = deduce_smem_layout_sf(SmemLayoutSFB_{}, Int<SwizzlePaddingSFB>{});
#endif
  using SmemLayoutSFB = decltype(smem_layout_sfb);

  static_assert(DispatchPolicy::Stages >= 2, "CpAsync mainloop must have at least 2 stages in the pipeline.");

  static constexpr int kMmaWarps = warp_on_m * warp_on_n;
  static constexpr bool SplitAIU = SplitOperandLoads && kMmaWarps > 1;
  static constexpr int AIU_SFA_WARP = (SplitAIU && kMmaWarps > 2) ? 2 : 0;
  static constexpr int AIU_SFB_WARP = (SplitAIU && kMmaWarps > 3) ? 3 : 0;

  struct SharedStorage
  {
    cute::array_aligned<ElementA, cute::cosize_v<SmemLayoutA>> smem_a;
    cute::array_aligned<ElementB, cute::cosize_v<SmemLayoutB>> smem_b;
    cute::array_aligned<ElementSFA, cute::cosize_v<SmemLayoutSFA>> smem_sfa;
    cute::array_aligned<ElementSFB, cute::cosize_v<SmemLayoutSFB>> smem_sfb;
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
#if defined(DG_MEGAMOE_FP4_DECODE)
  const uint8_t* weight_tile;
  int weight_sf_panel;
#endif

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

  static constexpr int BlockM = size<0>(TileShape{});
  // Each interleaved M group covers one MMA atom per M warp.
  static constexpr int MmaAtomM = size<0>(typename TiledMma::AtomShape_MNK{});
  static constexpr int RowsPerGroup = MmaAtomM * warp_on_m;

  // Try the full tile first to avoid spills on M890P.
  template <int Groups, class Run>
  static CUTLASS_DEVICE void dispatch_mma_rows(unsigned live_rows, Run const& run) {
    if constexpr (Groups == 1) {
      run(Int<RowsPerGroup>{});
    } else if (live_rows > (Groups - 1) * RowsPerGroup) {
      run(Int<Groups * RowsPerGroup>{});
    } else {
      dispatch_mma_rows<Groups - 1>(live_rows, run);
    }
  }

  // Partial prologue keeps a prefix of slots live across the epilogue.
  // The caller reserves those slots and provides the next tile's descriptors.
  struct PipelineState {
    int preloaded_stages = 0;
    int pipe_base = 0;
    int free_slot = 0;
  };

  struct NextTileDesc {
    bool ok = false;
    uint32_t m = 0;
    uint32_t m_coord = 0;
    uint32_t n_coord = 0;
    const void* ptr_A = nullptr;
    const void* ptr_B = nullptr;
    const void* ptr_scale_A = nullptr;
    const void* ptr_scale_B = nullptr;
  };

  static CUTLASS_DEVICE void wait_sfa(Params const& params, int warp_idx, int lane_idx) {
    // One lane acquires each nonempty partition before the first SFA load.
    using Layout = deep_gemm::FusedSfaPartitionLayout;
    static_assert(Layout::kNumPartitions <= 32, "one SFA partition per lane");
    constexpr auto partitions = cute::min(
        Layout::kNumPartitions, SfaScaleBlocks / Layout::kScaleBlocksPerVector);
    if (warp_idx == AIU_SFA_WARP && params.sfa_ready_flags != nullptr) {
      if (lane_idx < partitions) {
        while (deep_gemm::tix::ld_ready_flag_uncached(
                   params.sfa_ready_flags + lane_idx) != params.generation) { }
      }
      __syncwarp();
    }
  }

  // Compute one scheduled FP4 tile. The caller owns traversal and the epilogue.
  template <int PrefetchOnly = 0, int StripeK = 0,
            class ProblemShape, class BlockCoord, class Fragment>
  static CUTLASS_DEVICE auto compute_tile(Params const& params, ProblemShape const& problem,
      BlockCoord const& coord, Fragment& accumulators, int thread_idx, char* smem, PipelineState pipeline = {}) {
    CollectiveMmaScaleFp4 mma(params, problem);
#if defined(DG_MEGAMOE_FP4_DECODE)
    mma.weight_sf_panel = static_cast<int>(get<1>(coord)) * SfbPanels;
    mma.weight_tile = reinterpret_cast<const uint8_t*>(params.ptr_B)
        + int64_t(get<1>(coord)) * size<1>(TileShape{}) * get<2>(problem);
#endif
    auto inputs = mma.load_init(problem, coord, params);
    auto const& a = get<0>(inputs);
    auto const& b = get<1>(inputs);
    auto residue = make_tuple(
        static_cast<uint32_t>(get<0>(problem)) - size<0>(a) * get<0>(coord),
        get<1>(problem) - size<0>(b) * get<1>(coord),
        get<2>(problem) - size<1>(a) * size<2>(a));
    if constexpr (PrefetchOnly > 0) {
      mma.template operator()<BlockM, PrefetchOnly>(accumulators, inputs, accumulators,
          cute::make_coord_iterator(shape<2>(a)), size<2>(a), residue, thread_idx, smem);
      return residue;
    }
    clear(accumulators);
    auto run_math = [&](auto mma_rows) {
      constexpr int Rows = decltype(mma_rows)::value;
      mma.template operator()<Rows, 0, StripeK>(accumulators, inputs, accumulators,
          cute::make_coord_iterator(shape<2>(a)), size<2>(a), residue, thread_idx, smem, pipeline);
    };
    if constexpr (AdaptiveRows) {
      constexpr int NumGroups = decltype(size<1>(accumulators))::value;
      static_assert(NumGroups > 0 && BlockM == NumGroups * RowsPerGroup);
      dispatch_mma_rows<NumGroups>(get<0>(residue), run_math);
    } else {
      run_math(Int<BlockM>{});
    }
    return residue;
  }

#if defined(DG_MEGAMOE_FP4_DECODE)
  // Overlap the final K iterations of the current tile with the prologue of
  // the next tile, leaving Stages - PreloadStages B slots free for scatter.
  template <int PreloadStages, class ProblemShape, class BlockCoord, class Fragment, class NextFn>
  static CUTLASS_DEVICE auto compute_tile_overlap(Params const& params, ProblemShape const& problem,
      BlockCoord const& coord, Fragment& accumulators, int thread_idx, char* smem,
      PipelineState& pipeline, NextFn const& next_fn) {
    static_assert(SfaScaleBlocks == 0);
    CollectiveMmaScaleFp4 mma(params, problem);
    mma.weight_sf_panel = static_cast<int>(get<1>(coord)) * SfbPanels;
    mma.weight_tile = reinterpret_cast<const uint8_t*>(params.ptr_B)
        + int64_t(get<1>(coord)) * size<1>(TileShape{}) * get<2>(problem);
    auto inputs = mma.load_init(problem, coord, params);
    auto const& a = get<0>(inputs);
    auto const& b = get<1>(inputs);
    auto residue = make_tuple(
        static_cast<uint32_t>(get<0>(problem)) - size<0>(a) * get<0>(coord),
        get<1>(problem) - size<0>(b) * get<1>(coord),
        get<2>(problem) - size<1>(a) * size<2>(a));
    clear(accumulators);
    auto run_math = [&](auto mma_rows) {
      constexpr int Rows = decltype(mma_rows)::value;
      mma.template run_overlap<Rows, PreloadStages>(accumulators, inputs, accumulators,
          cute::make_coord_iterator(shape<2>(a)), size<2>(a), residue, thread_idx, smem, pipeline, next_fn);
    };
    if constexpr (AdaptiveRows) {
      constexpr int NumGroups = decltype(size<1>(accumulators))::value;
      static_assert(NumGroups > 0 && BlockM == NumGroups * RowsPerGroup);
      dispatch_mma_rows<NumGroups>(get<0>(residue), run_math);
    } else {
      run_math(Int<BlockM>{});
    }
    return residue;
  }

  template <int Rows, int PreloadStages,
            class... Ts, class FrgTensorD, class FrgTensorC,
            class KTileIterator, class ResidueMNK, class NextFn>
  CUTLASS_DEVICE void
  run_overlap(
      FrgTensorD &accum, cute::tuple<Ts...> const& load_inputs, FrgTensorC const& src_accum,
      KTileIterator k_tile_iter, int k_tile_count, ResidueMNK,
      int thread_idx, char *smem_buf, PipelineState& pipeline, NextFn const& next_fn)
  {
    using namespace cute;
    constexpr int Stages = DispatchPolicy::Stages;
    static_assert(SfaScaleBlocks == 0 && PreloadStages >= 1 && PreloadStages < Stages);
    static_assert(Stages - PreloadStages <= 2);
    const int warp_idx = canonical_warp_idx_sync();
    const int lane_idx = threadIdx.x % 32;
    const int aiu_warp_group_thread_idx = warp_idx * 32;
    const int warp_m_idx = warp_idx % warp_on_m;
    const int warp_n_idx = warp_idx / warp_on_m;

    const auto N = get<1>(params_.problem_shape);
    const auto K = get<2>(params_.problem_shape);

    Tensor gA = get<0>(load_inputs);
    Tensor gSFA = get<2>(load_inputs);
    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem_buf);
    Tensor sA = make_tensor(make_smem_ptr(storage.smem_a.data()), SmemLayoutA{});
    Tensor sB = make_tensor(make_smem_ptr(storage.smem_b.data()), SmemLayoutB{});
    Tensor sSFA = make_tensor(make_smem_ptr(storage.smem_sfa.data()), SmemLayoutSFA{});
    Tensor sSFB = make_tensor(make_smem_ptr(storage.smem_sfb.data()), SmemLayoutSFB{});
    auto gmem_thr_copy_A = gmem_tiled_copy_A.get_slice(thread_idx);
    Tensor tAgA = gmem_thr_copy_A.partition_S(gA);
    Tensor tAsA = gmem_thr_copy_A.partition_D(sA);
    auto gmem_thr_copy_B = gmem_tiled_copy_B.get_slice(thread_idx);
    Tensor tBsB = gmem_thr_copy_B.partition_D(sB);
    auto gmem_thr_copy_SFA = gmem_tiled_copy_SFA.get_thread_slice(thread_idx);
    Tensor tSFAgSFA = gmem_thr_copy_SFA.partition_S(gSFA);
    Tensor tSFAsSFA = gmem_thr_copy_SFA.partition_D(sSFA);

    auto issue_cur = [&](int slot, int k_idx) __attribute__((always_inline)) {
      if (warp_idx == 1) {
        constexpr int bn = size<1>(TileShape{}), bk = size<2>(TileShape{});
        static_assert(bk == 64);
        auto* dst = raw_pointer_cast(tBsB(_,_,_,slot).data());
        asm volatile(
#if DG_MEGAMOE_DECODE_GROUP_M > 1
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b8 "
#else
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.LLC::128B.padz.swzl.b8 "
#endif
            "[%0], [%1], {%2,%3,%4}, {%5,%3,%4}, {%6,%7}, {%8,%9,%9}, %4;"
            :: "r"(dst), "l"(weight_tile), "r"(K), "r"(bn), "r"(1), "r"(bk),
               "l"(uint64_t(K)), "l"(uint64_t(K) * bn), "r"(k_idx * bk), "r"(0) : "memory");
      }
      if (warp_idx == 0)
        copy(gmem_tiled_copy_A, tAgA(_,_,_,k_idx), tAsA(_,_,_,slot));
      if (warp_idx == AIU_SFA_WARP)
        copy(gmem_tiled_copy_SFA, tSFAgSFA(_,_,_,k_idx), tSFAsSFA(_,_,_,slot));
      if (warp_idx == AIU_SFB_WARP) {
        auto* dst = storage.smem_sfb.data() + slot * SfbColumns * BlockKSF;
        asm volatile(
#if DG_MEGAMOE_DECODE_GROUP_M > 1
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b16 "
#else
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.padz.linear.b16 "
#endif
            "[%0], [%1], {%2,%3,%4}, {%2,%5,%6}, {%7,%8}, {%9,%10,%11}, %9;"
            :: "r"(dst), "l"(params_.ptr_scale_B), "r"(SfbPanelColumns), "r"(N / SfbPanelColumns),
               "r"(K / deep_gemm::kFp4PackedBytesPerScale), "r"(SfbPanels), "r"(BlockKSF),
               "l"(uint64_t(SfbPanelColumns) * sizeof(ElementSFB)), "l"(uint64_t(N) * sizeof(ElementSFB)),
               "r"(0), "r"(weight_sf_panel), "r"(k_idx * BlockKSF) : "memory");
      }
    };

    const int pipe_base = pipeline.pipe_base;
    const int preloaded = pipeline.preloaded_stages;
    CUTLASS_PRAGMA_UNROLL
    for (int k_pipe = 0; k_pipe < Stages; ++k_pipe) {
      int slot = pipe_base + k_pipe;
      if (slot >= Stages) slot -= Stages;
      if (k_tile_count > 0) {
        if (k_pipe >= preloaded) issue_cur(slot, *k_tile_iter);
        ++k_tile_iter;
      }
      if (k_pipe >= preloaded) cp_async_fence();
      --k_tile_count;
    }

    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    Tensor tCrA = thr_mma.partition_fragment_A(sA(_,_,0));
    Tensor tCrB = thr_mma.partition_fragment_B(sB(_,_,0));
    auto smem_tiled_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
    smem_tiled_copy_A.smem_base_ = storage.smem_a.data();
    auto smem_thr_copy_A = smem_tiled_copy_A.get_thread_slice(aiu_warp_group_thread_idx);
    Tensor tCsA = smem_thr_copy_A.partition_S(make_mix_tensor_like(sA));
    Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);
    auto smem_tiled_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
    smem_tiled_copy_B.smem_base_ = storage.smem_b.data();
    auto smem_thr_copy_B = smem_tiled_copy_B.get_thread_slice(aiu_warp_group_thread_idx);
    Tensor tCsB = smem_thr_copy_B.partition_S(make_mix_tensor_like(sB));
    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);

    constexpr auto warp_iter_num_sfa = size<1>(tCsA);
    constexpr auto block_iter_num_sfa = size<2>(tCsA);
    constexpr auto warp_iter_stride_sfa = [&]() constexpr {
      if constexpr (cute::is_scaled_basis<decltype(stride<1>(tCsA))>::value) return stride<1>(tCsA).value();
      else return stride<1>(tCsA);
    }();
    constexpr int ldmat_iter_num_sfa = cute::ceil_div(warp_iter_num_sfa, Int<4>{});
    Tensor tCrSFA = make_tensor<uint32_t>(Shape<Int<1>, Int<ldmat_iter_num_sfa>, Int<block_iter_num_sfa>>{});
    constexpr auto warp_iter_num_sfb = size<1>(tCsB);
    constexpr auto block_iter_num_sfb = size<2>(tCsB);
    constexpr auto warp_iter_stride_sfb = [&]() constexpr {
      if constexpr (cute::is_scaled_basis<decltype(stride<1>(tCsB))>::value) return stride<1>(tCsB).value();
      else return stride<1>(tCsB);
    }();
    constexpr int ldmat_iter_num_sfb = cute::ceil_div(warp_iter_num_sfb, Int<4>{});
    Tensor tCrSFB = make_tensor<uint32_t>(Shape<Int<1>, Int<ldmat_iter_num_sfb>, Int<block_iter_num_sfb>>{});

    int smem_pipe_read = pipe_base;
    int smem_pipe_write = pipe_base;
    Tensor tCsA_p = tCsA(_,_,_,smem_pipe_read);
    Tensor tCsB_p = tCsB(_,_,_,smem_pipe_read);
    auto K_BLOCK_MAX = size<2>(tCrA);

    int base_offset_sfa = 0, base_offset_sfb = 0;
    cal_ldmat_offset(base_offset_sfa, SmemLayoutSFA{}, lane_idx, warp_m_idx, Int<warp_iter_num_sfa>{}, Int<warp_iter_stride_sfa>{});
    cal_ldmat_offset(base_offset_sfb, SmemLayoutSFB{}, lane_idx, warp_n_idx, Int<warp_iter_num_sfb>{}, Int<warp_iter_stride_sfb>{});

    cp_async_wait<Stages - 1>();
    sync_compute_group();
    copy(smem_tiled_copy_A, tCsA_p(_,_,Int<0>{}), tCrA_copy_view(_,_,Int<0>{}));
    copy(smem_tiled_copy_B, tCsB_p(_,_,Int<0>{}), tCrB_copy_view(_,_,Int<0>{}));
    sf_s2r(sSFA, tCrSFA, base_offset_sfa, lane_idx, Int<0>{}, smem_pipe_read);
    sf_s2r(sSFB, tCrSFB, base_offset_sfb, lane_idx, Int<0>{}, smem_pipe_read);

    auto do_mma = [&](auto k_block) __attribute__((always_inline)) {
      cute::transform(tCrA(_,_,k_block), TransformA{});
      cute::transform(tCrB(_,_,k_block), TransformB{});
      if constexpr (Rows < BlockM) {
        static_assert(AdaptiveRows && Rows % RowsPerGroup == 0);
        constexpr int ActiveM = Rows / RowsPerGroup;
        auto scale = make_tensor<uint32_t>(Int<4>{});
        constexpr int sN = decltype(size<1>(tCrB))::value / decltype(size<1>(tCrSFB))::value;
        CUTLASS_PRAGMA_UNROLL
        for (int nn = 0; nn < size<1>(tCrB); ++nn) {
          CUTLASS_PRAGMA_UNROLL
          for (int mi = 0; mi < ActiveM; ++mi) {
            const int mm = (nn & 1) ? ActiveM - 1 - mi : mi;
            auto a = tCrA(_, mm, k_block);
            auto b = tCrB(_, nn, k_block);
            auto c = src_accum(_, mm, nn);
            auto result = accum(_, mm, nn);
            scale[0] = tCrSFA(0, 0, k_block);
            scale[1] = tCrSFB(0, nn / sN, k_block);
            scale[2] = mm;
            scale[3] = nn % sN;
            cute::mma_unpack(tiled_mma, result, a, b, c, scale);
          }
        }
      } else {
        cute::gemm(tiled_mma, accum, tCrA(_,_,k_block), tCrSFA(_,_,k_block), tCrB(_,_,k_block), tCrSFB(_,_,k_block), src_accum);
      }
    };

    auto step_iter = [&](auto const& load_fn, auto last_iter) __attribute__((always_inline)) {
      for_each(make_int_sequence<K_BLOCK_MAX>{}, [&](auto k_block) __attribute__((always_inline)) {
        if constexpr (k_block == K_BLOCK_MAX - 1) {
          if constexpr (!decltype(last_iter)::value) {
            tCsA_p = tCsA(_,_,_,smem_pipe_read);
            tCsB_p = tCsB(_,_,_,smem_pipe_read);
            copy(smem_tiled_copy_A, tCsA_p(_,_,_0{}), tCrA_copy_view(_,_,_0{}));
            copy(smem_tiled_copy_B, tCsB_p(_,_,_0{}), tCrB_copy_view(_,_,_0{}));
            sf_s2r(sSFA, tCrSFA, base_offset_sfa, lane_idx, Int<0>{}, smem_pipe_read);
            sf_s2r(sSFB, tCrSFB, base_offset_sfb, lane_idx, Int<0>{}, smem_pipe_read);
          }
        } else {
          auto k_block_next = k_block + Int<1>{};
          copy(smem_tiled_copy_A, tCsA_p(_,_,k_block_next), tCrA_copy_view(_,_,k_block_next));
          copy(smem_tiled_copy_B, tCsB_p(_,_,k_block_next), tCrB_copy_view(_,_,k_block_next));
          sf_s2r(sSFA, tCrSFA, base_offset_sfa, lane_idx, k_block_next, smem_pipe_read);
          sf_s2r(sSFB, tCrSFB, base_offset_sfb, lane_idx, k_block_next, smem_pipe_read);
        }
        do_mma(k_block);
        if constexpr (k_block == K_BLOCK_MAX - 2) {
          if constexpr (!decltype(last_iter)::value) {
            cp_async_wait<Stages - 2>();
          }
          sync_compute_group();
          load_fn(smem_pipe_write);
          ++smem_pipe_read;
          if (smem_pipe_read == Stages) smem_pipe_read = 0;
          smem_pipe_write = smem_pipe_read;
        }
      });
    };

    auto load_cur = [&](int slot) __attribute__((always_inline)) {
      issue_cur(slot, *k_tile_iter);
      ++k_tile_iter;
      cp_async_fence();
    };

    CUTLASS_PRAGMA_NO_UNROLL
    for (; k_tile_count > 0; --k_tile_count) {
      step_iter(load_cur, Int<0>{});
    }

    NextTileDesc nxt = next_fn();
    if (nxt.ok) {
      if (warp_idx == 0) {
        using TilerA = typename GmemTiledCopyA::Tiler_MN;
        gmem_tiled_copy_A.desc_.template init<ElementA, false, get<0>(TilerA{}), get<1>(TilerA{})>(
            nullptr, nxt.m, K, params_.dA);
      }
      if (warp_idx == AIU_SFA_WARP) {
        using TilerSFA = typename GmemTiledCopySFA::Tiler_MN;
        gmem_tiled_copy_SFA.desc_.template init<ElementSFA, true, get<0>(TilerSFA{}), get<1>(TilerSFA{})>(
            nullptr, nxt.m, cute::ceil_div(K, Int<32>{}), params_.dSFA);
      }
      int next_k = 0;
      auto load_nxt = [&](int slot) __attribute__((always_inline)) {
        if (warp_idx == 1) {
          constexpr int bn = size<1>(TileShape{}), bk = size<2>(TileShape{});
          const uint8_t* wtile = reinterpret_cast<const uint8_t*>(nxt.ptr_B)
              + int64_t(nxt.n_coord) * bn * K;
          auto* dst = raw_pointer_cast(tBsB(_,_,_,slot).data());
          asm volatile(
#if DG_MEGAMOE_DECODE_GROUP_M > 1
              "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b8 "
#else
              "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.LLC::128B.padz.swzl.b8 "
#endif
              "[%0], [%1], {%2,%3,%4}, {%5,%3,%4}, {%6,%7}, {%8,%9,%9}, %4;"
              :: "r"(dst), "l"(wtile), "r"(K), "r"(bn), "r"(1), "r"(bk),
                 "l"(uint64_t(K)), "l"(uint64_t(K) * bn), "r"(next_k * bk), "r"(0) : "memory");
        }
        if (warp_idx == 0) {
          Tensor mA_mk = make_mix_tensor_like(make_tensor(
              make_gmem_ptr(reinterpret_cast<const ElementA*>(nxt.ptr_A)),
              make_shape(nxt.m, K), make_stride(int64_t(K), _1{})));
          Tensor gA_nxt = local_tile(mA_mk, TileShape{}, make_coord(nxt.m_coord, nxt.n_coord, _), Step<_1, Underscore, _1>{});
          Tensor tAgA_nxt = gmem_thr_copy_A.partition_S(gA_nxt);
          copy(gmem_tiled_copy_A, tAgA_nxt(_,_,_,next_k), tAsA(_,_,_,slot));
        }
        if (warp_idx == AIU_SFA_WARP) {
          Tensor mSFA_mk = make_tensor(
              make_gmem_ptr(reinterpret_cast<const ElementSFA*>(nxt.ptr_scale_A)),
              make_layout(make_shape(nxt.m, cute::ceil_div(K, 16 * 2)), LayoutLeft{}));
          Tensor gSFA_nxt = local_tile(make_mix_tensor_like(mSFA_mk), make_shape(shape<0>(TileShape{}), Int<BlockKSF>{}), make_coord(nxt.m_coord, _));
          Tensor tSFAgSFA_nxt = gmem_thr_copy_SFA.partition_S(gSFA_nxt);
          copy(gmem_tiled_copy_SFA, tSFAgSFA_nxt(_,_,_,next_k), tSFAsSFA(_,_,_,slot));
        }
        if (warp_idx == AIU_SFB_WARP) {
          auto* dst = storage.smem_sfb.data() + slot * SfbColumns * BlockKSF;
          const int sf_panel = static_cast<int>(nxt.n_coord) * SfbPanels;
          asm volatile(
#if DG_MEGAMOE_DECODE_GROUP_M > 1
              "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b16 "
#else
              "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.padz.linear.b16 "
#endif
              "[%0], [%1], {%2,%3,%4}, {%2,%5,%6}, {%7,%8}, {%9,%10,%11}, %9;"
              :: "r"(dst), "l"(nxt.ptr_scale_B), "r"(SfbPanelColumns), "r"(N / SfbPanelColumns),
                 "r"(K / deep_gemm::kFp4PackedBytesPerScale), "r"(SfbPanels), "r"(BlockKSF),
                 "l"(uint64_t(SfbPanelColumns) * sizeof(ElementSFB)), "l"(uint64_t(N) * sizeof(ElementSFB)),
                 "r"(0), "r"(sf_panel), "r"(next_k * BlockKSF) : "memory");
        }
        ++next_k;
        cp_async_fence();
      };
      const int next_pipe_base = smem_pipe_read;
      CUTLASS_PRAGMA_UNROLL
      for (int d = 0; d < Stages - 1; ++d) {
        if (d < PreloadStages) {
          step_iter(load_nxt, Int<0>{});
        } else {
          step_iter([&](int) {}, Int<0>{});
        }
      }
      step_iter([&](int) {}, Int<1>{});
      pipeline.preloaded_stages = PreloadStages;
      pipeline.pipe_base = next_pipe_base;
      pipeline.free_slot = (next_pipe_base + PreloadStages) % Stages;
      return;
    }

    auto load_noop = [&](int) __attribute__((always_inline)) { cp_async_fence(); };
    CUTLASS_PRAGMA_UNROLL
    for (int d = 0; d < Stages - 1; ++d) {
      step_iter(load_noop, Int<0>{});
    }
    step_iter([&](int) {}, Int<1>{});
    cp_async_wait<0>();
    pipeline.preloaded_stages = 0;
    pipeline.pipe_base = 0;
    pipeline.free_slot = 0;
  }
#endif

  /// Perform a collective-scoped matrix multiply-accumulate
  template <int Rows = BlockM, int PrefetchOnly = 0, int StripeK = 0,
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
      char *smem_buf, PipelineState pipeline = {})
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
#if defined(DG_MEGAMOE_FP4_DECODE)
      // Grouped M panels reuse both weight columns and their scales.
      if (warp_idx == 1) {
        constexpr int bn = size<1>(TileShape{}), bk = size<2>(TileShape{});
        static_assert(bk == 64);
        auto* dst = raw_pointer_cast(tBsB(_,_,_,k_pipe_write).data());
        asm volatile(
#if DG_MEGAMOE_DECODE_GROUP_M > 1
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b8 "
#else
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.LLC::128B.padz.swzl.b8 "
#endif
            "[%0], [%1], {%2,%3,%4}, {%5,%3,%4}, {%6,%7}, {%8,%9,%9}, %4;"
            :: "r"(dst), "l"(weight_tile), "r"(K), "r"(bn), "r"(1), "r"(bk),
               "l"(uint64_t(K)), "l"(uint64_t(K) * bn), "r"(k_idx * bk), "r"(0) : "memory");
      }
      if (warp_idx == 0)
        copy(gmem_tiled_copy_A, tAgA(_,_,_,k_idx), tAsA(_,_,_,k_pipe_write));
#else
      copy_aiu<SplitAIU>(
        gmem_tiled_copy_A, tAgA(_,_,_,k_idx), tAsA(_,_,_,k_pipe_write),
        gmem_tiled_copy_B, tBgB(_,_,_,k_idx), tBsB(_,_,_,k_pipe_write),
        warp_idx
      );
#endif
      if (warp_idx == AIU_SFA_WARP) {
        copy(gmem_tiled_copy_SFA, tSFAgSFA(_,_,_,k_idx), tSFAsSFA(_,_,_,k_pipe_write));
      }
      if (warp_idx == AIU_SFB_WARP) {
#if defined(DG_MEGAMOE_FP4_DECODE)
        // Fetch all 64-column panels for one K tile in one AIU operation.
        auto* dst = storage.smem_sfb.data() + k_pipe_write * SfbColumns * BlockKSF;
        asm volatile(
#if DG_MEGAMOE_DECODE_GROUP_M > 1
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b16 "
#else
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.padz.linear.b16 "
#endif
            "[%0], [%1], {%2,%3,%4}, {%2,%5,%6}, {%7,%8}, {%9,%10,%11}, %9;"
            :: "r"(dst), "l"(params_.ptr_scale_B), "r"(SfbPanelColumns), "r"(N / SfbPanelColumns),
               "r"(K / deep_gemm::kFp4PackedBytesPerScale), "r"(SfbPanels), "r"(BlockKSF),
               "l"(uint64_t(SfbPanelColumns) * sizeof(ElementSFB)), "l"(uint64_t(N) * sizeof(ElementSFB)),
               "r"(0), "r"(weight_sf_panel), "r"(k_idx * BlockKSF) : "memory");
#else
        copy(gmem_tiled_copy_SFB, tSFBgSFB(_,_,_,k_idx), tSFBsSFB(_,_,_,k_pipe_write));
#endif
      }
    };

    // L1 callers that prime K0 have already acquired every active SFA partition.
    if constexpr (SfaScaleBlocks > 0 && PrefetchOnly == 0) {
      if (!pipeline.preloaded_stages) wait_sfa(params_, warp_idx, lane_idx);
    }

    if constexpr (PrefetchOnly > 0) {
      static_assert(PrefetchOnly < DispatchPolicy::Stages);
      CUTLASS_PRAGMA_UNROLL
      for (int slot = 0; slot < PrefetchOnly; ++slot) {
        copy_to_tsm(slot, slot, warp_idx);
        cp_async_fence();
      }
      return;
    }

    // Before issuing the async load of K tile t, wait until the copy CTA has
    // published stripe floor(t / KTilesPerFlag) into the local buffer.
    int ks_loaded_k = 0;
    int ks_next_bnd = 0;
    uint32_t ks_cur_stripe = 0;
#if defined(DG_MEGAMOE_FP4_DECODE)
    if constexpr (SfaScaleBlocks > 0 && CopyWorkers > 1) {
      // K0 has already acquired the first stripe from all producers.
      if (pipeline.preloaded_stages) {
        ks_next_bnd = params_.copy_k_tiles_per_flag;
        ks_cur_stripe = 1;
      }
    }
#endif
    auto wait_stripe = [&]() {
      static_assert(StripeK == 0 || CopyWorkers == 1 || StripeK >= SfaTotalKTiles);
      if constexpr (StripeK > 0 && StripeK >= SfaTotalKTiles) {
        // K0 acquires the entire M block when the producer publishes just once.
        if (warp_idx == 0 && !pipeline.preloaded_stages && ks_loaded_k == 0) {
          if constexpr (CopyWorkers == 1) {
            deep_gemm::comm::wait_copy_stripe(params_.copy_ready_flags, params_.generation, 1);
          } else {
            if (lane_idx < CopyWorkers)
              deep_gemm::comm::wait_copy_stripe(params_.copy_ready_flags + lane_idx, params_.generation, 1);
            __syncwarp();
          }
        }
      } else if constexpr (StripeK > 0) {
        if (warp_idx == 0 && ks_loaded_k >= pipeline.preloaded_stages && ks_loaded_k % StripeK == 0)
          deep_gemm::comm::wait_copy_stripe(params_.copy_ready_flags, params_.generation,
                                            ks_loaded_k / StripeK + 1);
      } else if constexpr (SfaScaleBlocks > 0) {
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
          if constexpr (CopyWorkers == 1) {
            deep_gemm::comm::wait_copy_stripe(ks_flags, ks_generation, stripe_ready);
          } else {
            if (lane_idx < CopyWorkers)
              deep_gemm::comm::wait_copy_stripe(ks_flags + lane_idx, ks_generation, stripe_ready);
            __syncwarp();
          }
          ++ks_cur_stripe;
          ks_next_bnd += ks_ktpf;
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
        if (k_pipe >= pipeline.preloaded_stages) copy_to_tsm(k_pipe, *k_tile_iter, warp_idx);
        advance_k_tile();
      }
      if (k_pipe >= pipeline.preloaded_stages) cp_async_fence();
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
    if constexpr (RegisterQuant) {
      // Match the four consecutive 16-column fragments owned by this warp.
      cal_ldmat_offset(base_offset_sfb, SmemLayoutSFB{}, lane_idx, warp_n_idx * 4, Int<4>{}, Int<16>{});
    } else {
      cal_ldmat_offset(base_offset_sfb, SmemLayoutSFB{}, lane_idx, warp_n_idx, Int<warp_iter_num_sfb>{}, Int<warp_iter_stride_sfb>{});
    }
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
    }

    // Only MegaMoE L1 supplies a static K extent through its SFA partitions.
    // Leave the first tile in the existing prologue and peel the last one.
#if defined(DG_MEGAMOE_FP4_DECODE)
    // Both projections contain at least two K tiles, including short M panels.
    constexpr bool peel_last = true;
#else
    constexpr bool peel_last = SfaTotalKTiles > 1 && (BlockM == 128 || BlockM == 256);
#endif
    auto process_kblock_iterations = [&](auto k_block, auto last) {
      if constexpr (k_block == K_BLOCK_MAX - 1)
      {
        if constexpr (!decltype(last)::value) {
          // Prefetch the next tile only if another MMA will consume it.
          tCsA_p = tCsA(_,_,_,smem_pipe_read);
          tCsB_p = tCsB(_,_,_,smem_pipe_read);
          copy(smem_tiled_copy_A, tCsA_p(_,_,_0{}), tCrA_copy_view(_,_,_0{}));
          copy(smem_tiled_copy_B, tCsB_p(_,_,_0{}), tCrB_copy_view(_,_,_0{}));
          sf_s2r(sSFA, tCrSFA, base_offset_sfa, lane_idx, Int<0>{}, smem_pipe_read);
          sf_s2r(sSFB, tCrSFB, base_offset_sfb, lane_idx, Int<0>{}, smem_pipe_read);
        }
      } else {
        auto k_block_next = k_block + Int<1>{};  // static
        copy(smem_tiled_copy_A, tCsA_p(_,_,k_block_next), tCrA_copy_view(_,_,k_block_next));
        copy(smem_tiled_copy_B, tCsB_p(_,_,k_block_next), tCrB_copy_view(_,_,k_block_next));
        sf_s2r(sSFA, tCrSFA, base_offset_sfa, lane_idx, k_block_next, smem_pipe_read);
        sf_s2r(sSFB, tCrSFB, base_offset_sfb, lane_idx, k_block_next, smem_pipe_read);
      }
      // Transform before compute
      cute::transform(tCrA(_,_,k_block), TransformA{});
      cute::transform(tCrB(_,_,k_block), TransformB{});
      static_assert(Rows > 0 && Rows <= BlockM);
      if constexpr (Rows < BlockM) {
        static_assert(AdaptiveRows && Rows % RowsPerGroup == 0);
        constexpr int ActiveM = Rows / RowsPerGroup;
        static_assert(decltype(size<1>(tCrA))::value * RowsPerGroup == BlockM);
        static_assert(decltype(size<1>(tCrSFA))::value == 1);
        auto scale = make_tensor<uint32_t>(Int<4>{});
        constexpr int sN = decltype(size<1>(tCrB))::value / decltype(size<1>(tCrSFB))::value;
        CUTLASS_PRAGMA_UNROLL
        for (int nn = 0; nn < size<1>(tCrB); ++nn) {
          CUTLASS_PRAGMA_UNROLL
          for (int mi = 0; mi < ActiveM; ++mi) {
            const int mm = (nn & 1) ? ActiveM - 1 - mi : mi;
            auto a = tCrA(_, mm, k_block);
            auto b = tCrB(_, nn, k_block);
            auto c = src_accum(_, mm, nn);
            auto result = accum(_, mm, nn);
            scale[0] = tCrSFA(0, 0, k_block);
            scale[1] = tCrSFB(0, nn / sN, k_block);
            scale[2] = mm;
            scale[3] = nn % sN;
            cute::mma_unpack(tiled_mma, result, a, b, c, scale);
          }
        }
      } else {
        cute::gemm(tiled_mma, accum, tCrA(_,_,k_block), tCrSFA(_,_,k_block), tCrB(_,_,k_block), tCrSFB(_,_,k_block), src_accum);
      }
      if constexpr (k_block == K_BLOCK_MAX - 2) {
        // Commit the smem for smem_pipe_read
        cp_async_wait<DispatchPolicy::Stages-2>();
        sync_compute_group();

        // All SMEM reads are complete. The final fragment still runs from registers.
        if constexpr (decltype(last)::value) return;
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
    if constexpr (kDynamicTileId != deep_gemm::FP4DynamicTileId::LargeEM) {
      for_each(make_int_sequence<K_BLOCK_MAX>{}, [&] (auto k_block)
      {
        process_kblock_iterations(k_block, Int<0>{});
      });
      --k_tile_count;
    }
    constexpr int stop = (peel_last ? 1 : 0) - DispatchPolicy::Stages;
    CUTLASS_PRAGMA_NO_UNROLL
    for (; k_tile_count > stop; --k_tile_count)
    {
      // Pipeline the outer products with a static for loop.
      // Note, the for_each() function is required here to ensure `k_block` is of type Int<x>.
      for_each(make_int_sequence<K_BLOCK_MAX>{}, [&] (auto k_block)
      {
        process_kblock_iterations(k_block, Int<0>{});
      });
    }

    if constexpr (peel_last) {
      for_each(make_int_sequence<K_BLOCK_MAX>{}, [&](auto kb) {
        process_kblock_iterations(kb, Int<1>{});
      });
    } else {
      cp_async_wait<0>();
      sync_compute_group();
    }
  }
};
/////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace cutlass::gemm::collective
