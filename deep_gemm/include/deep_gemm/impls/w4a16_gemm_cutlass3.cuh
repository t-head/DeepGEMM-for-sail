#pragma once
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"
#pragma clang diagnostic ignored "-Wswitch"


#include <deep_gemm/common/types.cuh>
#include <deep_gemm/common/math.cuh>

#include <deep_gemm/tix/cvt.cuh>
#include <deep_gemm/epilogue/w4_bf16_store.cuh>
#include <cute/ppu_tensor_mix.hpp>
#include <cutlass/gemm/config/gemm_operands.hpp>
#include <cute/atom/mma_traits_ppu0010.hpp>
#include <cute/atom/mma_traits_ppu0015.hpp>
#include <cute/atom/copy_traits_ppu0010_aiu.hpp>
#include <cute/atom/copy_traits_ppu0015_aiu.hpp>
#include <cute/algorithm/ppu_copy.hpp>
#include <deep_gemm/impls/dequant_w4a16.cuh>
#include <deep_gemm/scheduler/scheduler_cutlass3.cuh>
#include <deep_gemm/scheduler/fused_scheduler.cuh>
#include <deep_gemm/scheduler/mega_moe_common.cuh>
#include <deep_gemm/impls/fused_gemm_util.cuh>
#include <deep_gemm/common/utils_cutlass3.cuh>
#include <deep_gemm/impls/w4fa16_gemm.cuh>

using namespace cute;

namespace cutlass::gemm::kernel {

using deep_gemm::GemmType;

template <typename ElementB, typename ElementScale,
          int ShapeN, int ShapeK,
          int BlockM, int BlockN, int BlockK,
          int WarpM, int WarpN, int WarpK,
          int kNumGroups, int kNumStages, GemmType kGemmType,
          int kGroupSize = 32, int N_EXPAND = 1, class Scheduler = void>
class W4A16GEMM {
public:
  using ElementA = cutlass::bfloat16_t;
  using ElementD = ElementA;
  using ElementAcc = float;

  // basic
  static constexpr bool Fused = (kGemmType == GemmType::MGroupedFused);
  static constexpr bool E8M0_scale = cute::is_same_v<ElementScale, uint8_t>;
  static_assert((cute::is_same_v<ElementB, cutlass::int4b_t> && cute::is_same_v<ElementScale, cutlass::bfloat16_t>) ||
                (cute::is_same_v<ElementB, cutlass::float4_t> && E8M0_scale),
                "W4A16 supports INT4 with BF16 scales or MXFP4 with E8M0 scales");
  static constexpr int N = ShapeN;
  static constexpr int K = ShapeK;
  static constexpr int L = kNumGroups;
  // Now only support WarpK >= groupsize, TODO: group_size > WarpK
  static_assert(WarpK >= kGroupSize && WarpK % kGroupSize == 0);
  static constexpr int GroupsPerBlock = BlockK / kGroupSize;
  static constexpr int GroupsPerWarp = WarpK / kGroupSize;
  static constexpr int MmaPerGroup = kGroupSize / 16;
  using TileShape = Shape<Int<BlockM>, Int<BlockN>, Int<BlockK>>;
  static constexpr int N_Blocks = ceil_div(ShapeN, BlockN * N_EXPAND);
  static constexpr int scheduler_swizzle = (BlockM == 16) ? 1: 2;
  using DefaultScheduler = cute::conditional_t<
    Fused,
    deep_gemm::FusedGemmScheduler<kGemmType, ShapeN, ShapeK, BlockM, BlockN * N_EXPAND, kNumGroups, N_Blocks, scheduler_swizzle>,
    deep_gemm::DeepGemmScheduler<kGemmType, ShapeN, ShapeK, BlockM, BlockN * N_EXPAND, kNumGroups, N_Blocks, scheduler_swizzle>
  >;
  using TileScheduler = cute::conditional_t<cute::is_same_v<Scheduler, void>, DefaultScheduler, Scheduler>;
#if __HGGC_ARCH__ == 100
    using ArchTag = cutlass::arch::PPU0010;
#else
    using ArchTag = cutlass::arch::PPU0015;
#endif

  // mma
  using MmaInst = typename cutlass::gemm::config::GetAiuMmaInst<ArchTag, ElementA, ElementA, ElementAcc>::type;
  static constexpr int WarpsOnM = BlockM / WarpM;
  static constexpr int WarpsOnN = BlockN / 64; // WarpN = 64
  static constexpr int WarpsOnK = BlockK / WarpK;
  static constexpr bool CompactFragments = (WarpM == 80 || WarpM == 96) &&
      BlockM == WarpM && WarpsOnK == 1 && N_EXPAND == 1;
  using PermutationMNK = Tile<
    Int<WarpsOnM * 16>,
    Layout<Shape<_16, Int<WarpsOnN>, _4>, Stride<_1, _64, _16>>,
    Int<WarpsOnK * 16>,
  >;
  using TiledMma = TiledMMA<MMA_Atom<MmaInst>, Layout<Shape<Int<WarpsOnM>, Int<WarpsOnN>, Int<WarpsOnK>>>, PermutationMNK>;
  static constexpr int MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMma{}));
  static constexpr int MinBlocksPerMultiprocessor = 1;
  static constexpr bool SplitAIU = (MaxThreadsPerBlock / NumThreadsPerWarp) > 1;

  // sA
  static constexpr int AlignA = 128 / cutlass::sizeof_bits<ElementA>::value;
  using ACopyInst = cute::PPU_CP_ASYNC_CACHEALWAYS_ZFILL<cutlass::uint128_t>;
#if __HGGC_ARCH__ == 150
  using FusedOperandA = cutlass::gemm::config::Gemm_Hybrid_Operand<
    ArchTag, ElementA, false, AlignA, Int<BlockK>, MaxThreadsPerBlock,
    ACopyInst, Int<BlockM>>;
#else
  using FusedOperandA = cutlass::gemm::config::DefaultGemm_TensorOpPPU_Operand<
    ElementA, false, AlignA, Int<BlockK>, MaxThreadsPerBlock, ACopyInst>;
#endif
  using DefaultOperandA = cute::conditional_t<
    Fused,
    FusedOperandA,
    cutlass::gemm::config::DefaultGemm_AIU_Operand<ArchTag, ElementA, false, Int<BlockM>, Int<BlockK>, false, 0, true>
  >;
  using SmemLayoutAtomA = typename DefaultOperandA::SmemLayoutAtom;
  using SmemCopyAtomA = typename DefaultOperandA::SmemCopyAtom;
  using GmemTiledCopyA = typename DefaultOperandA::GmemTiledCopy;
  using TilerA = typename GmemTiledCopyA::Tiler_MN;
  using CopyAConfig = deep_gemm::CopyAToTsmConfig<ElementA, TilerA, BlockM, BlockK, MaxThreadsPerBlock>;
  using SmemLayoutA = decltype(tile_to_shape(SmemLayoutAtomA{}, make_shape(Int<BlockM>{}, Int<BlockK>{}, Int<kNumStages>{})));

  // sB
  using TileB = Shape<Int<BlockK / 16>, Int<BlockN * 2>>;
  using DefaultOperandB = cutlass::gemm::config::DefaultGemm_AIU_Operand<ArchTag, int, false, decltype(get<0>(TileB{})), decltype(get<1>(TileB{})), false, 0, false>;
  using SmemLayoutAtomB = typename DefaultOperandB::SmemLayoutAtom;
  using GmemTiledCopyB = typename DefaultOperandB::GmemTiledCopy;
  using SmemLayoutB = decltype(tile_to_shape(SmemLayoutAtomB{}, make_shape(get<0>(TileB{}), get<1>(TileB{}), Int<kNumStages>{})));
  // custom s2r copy B
  using CopyOp = UniversalCopy<cute::uint128_t>;
  using CopyTraits = Copy_Traits<CopyOp>;
  using SmemCopyAtomB = Copy_Atom<CopyTraits, int>;
  using SmemThrLayoutB = Layout<
    Shape<Int<WarpsOnK>, Shape<_32, Int<WarpsOnN>>>,
    Stride<Int<32 * WarpsOnN>, Stride<_1, _32>>
  >;
  using SmemValLayoutB = Layout<Shape<_1, _4>>;
  using SmemTiledCopyB = decltype(make_tiled_copy(SmemCopyAtomB{}, SmemThrLayoutB{}, SmemValLayoutB{}));

  // sScale
  using TileScale = Shape<Int<GroupsPerBlock>, Int<BlockN>>;
  using DefaultOperandScale = cutlass::gemm::config::DefaultGemm_AIU_Operand<ArchTag, ElementScale, false, Int<GroupsPerBlock>, Int<BlockN>, false, 0, false>;
  using SmemLayoutAtomScale = typename DefaultOperandScale::SmemLayoutAtom;
  using GmemTiledCopyScale = typename DefaultOperandScale::GmemTiledCopy;
  using SmemLayoutScale = decltype(tile_to_shape(SmemLayoutAtomScale{}, make_shape(Int<GroupsPerBlock>{}, Int<BlockN>{}, Int<kNumStages>{})));
  // The single-M-warp layout permits row-wise activation stores and tail trimming.
  static constexpr bool kInt4Gemm1Rows =
      deep_gemm::MegaMoEDispatchTraits<Scheduler>::kIsLinear1 &&
      cute::is_same_v<ElementB, cutlass::int4b_t> && BlockM == 64 && WarpM == 64 &&
      BlockN == 256 && WarpsOnK == 1;
  // H6144/I2048 stalled on repeated EP16 forwards with the new operand pipeline.
  // Keep its original copy and dequant schedule independent of row processing.
  static constexpr bool kInt4Gemm1 = kInt4Gemm1Rows && !(K == 6144 && N == 4096);
  static constexpr bool kUse64BitScaleCopy =
      E8M0_scale || (deep_gemm::MegaMoEDispatchTraits<Scheduler>::kIsLinear1 && WarpsOnK == 1 && !kInt4Gemm1);
  using ScaleCopyOp = cute::conditional_t<kUse64BitScaleCopy, UniversalCopy<cute::uint64_t>, UniversalCopy<cute::uint128_t>>;
  using ScaleCopyTraits = Copy_Traits<ScaleCopyOp>;
  using SmemCopyAtomScale = Copy_Atom<ScaleCopyTraits, ElementScale>;
  using SmemThrLayoutScale = Layout<
    Shape<Int<WarpsOnK>, Shape<_8, Int<WarpsOnN>>>,
    Stride<Int<8 * WarpsOnN>, Stride<_1, _8>>
  >;
  using SmemValLayoutScale = Layout<Shape<_1, _8>>;
  using SmemTiledCopyScale = decltype(make_tiled_copy(SmemCopyAtomScale{}, SmemThrLayoutScale{}, SmemValLayoutScale{}));

  // epilogue cta reduce
  static_assert(WarpsOnM == 1 || WarpsOnK == 1); // TODO: support WarpsOnM >= 1 reduce.
  using SmemLayoutReduce = decltype(make_layout(make_shape(Int<16 * 64>{}, Int<WarpsOnN>{}, Int<WarpsOnK>{}), LayoutLeft{}));

  struct SharedStorage {
    union {
      struct {
        cute::array_aligned<ElementA, cute::cosize_v<SmemLayoutA>> smem_a;
        cute::array_aligned<int, cute::cosize_v<SmemLayoutB>> smem_b;
        cute::array_aligned<ElementScale, cute::cosize_v<SmemLayoutScale>> smem_scale;
      }; // mainloop
      cute::array_aligned<ElementAcc, cute::cosize_v<SmemLayoutReduce>> smem_reduce; // epilogue cta reduce
    };
  };

  struct NormalArguments {
    int* block_m_info;
  };
  struct FusedArguments {
    const int* expert_ids_and_cumsum;
    const int* sorted_token_ids;
    const int* aligned_num_m_blocks;
    int topk;
  };
  using Arguments = cute::conditional_t<Fused, FusedArguments, NormalArguments>;

  struct Params {
    const ElementA* ptr_a;
    const int* ptr_b;
    const ElementScale* ptr_scale;
    ElementD* ptr_d;
    int num_token;
    const int* sorted_token_ids;
    typename TileScheduler::Params scheduler;

    CUTLASS_HOST_DEVICE
    Params(const ElementA* ptr_a_,
          const int* ptr_b_,
          const ElementScale* ptr_scale_,
          ElementD* ptr_d_)
        : ptr_a(ptr_a_),
          ptr_b(ptr_b_),
          ptr_scale(ptr_scale_),
          ptr_d(ptr_d_) {}
  };

  // for constexpr patial initialize
  struct NoTensor {};

  template<int mode=0, typename Tensor>
  CUTLASS_DEVICE constexpr
  auto reshape_warpk(Tensor& t) {
    static_assert(mode == 0 || mode == 1);
    if constexpr(mode == 0) { // sB: (k_tiles, ..., stage), sScale: (k_tiles / MmaPerGroup, ..., stage)
      constexpr int k = decltype(size<mode>(t))::value;
      constexpr int ko = k / WarpsOnK;
      auto atom_tiler = make_layout(make_shape(Int<WarpsOnK>{}, Int<ko>{}), make_stride(Int<ko>{}, _1{}));
      auto tiler = make_shape(atom_tiler, size<1>(t));
      return flat_divide(t, tiler)(_,_,0,0,_);
    } else { // sA: (..., blockk, stage) where blockk = 16 * k_tiles.
      constexpr int k = BlockK / 16;
      constexpr int ko = k / WarpsOnK;
      auto atom_tiler = make_layout(
        make_shape(_16{}, make_shape(Int<WarpsOnK>{}, Int<ko>{})),
        make_stride(_1{}, make_stride(Int<ko * 16>{}, _16{}))
      );
      auto tiler = make_shape(size<0>(t), atom_tiler);
      return flat_divide(t, tiler)(_,_,0,0,_);
    }
  }

  template <class Output = std::false_type>
  CUTLASS_DEVICE void operator()(Params const& params, char* smem_buf, Output output = {}) {
    int thread_idx = threadIdx.x;
    int warp_idx = canonical_warp_idx_sync();
    int warpn_idx = (warp_idx / WarpsOnM) % WarpsOnN;
    int warpk_idx = (warp_idx / WarpsOnM) / WarpsOnN;
    int lane_idx = thread_idx % NumThreadsPerWarp;
    TileScheduler deep_scheduler{params.scheduler};
    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem_buf);
    Tensor sA = make_tensor(make_smem_ptr(storage.smem_a.data()), SmemLayoutA{}); // (BLK_M,BLK_K,PIPE)
    Tensor sB = make_tensor(make_smem_ptr(storage.smem_b.data()), SmemLayoutB{}); // (BLK_K/16,BLK_N*2,PIPE)
    Tensor sScale = make_tensor(make_smem_ptr(storage.smem_scale.data()), SmemLayoutScale{}); // (BLK_K/GROUP_SIZE,BLK_N,PIPE)
    Tensor sReduce = make_tensor(make_smem_ptr<ElementAcc>(storage.smem_reduce.data()), SmemLayoutReduce{}); // (16*64,WARPS_ON_N,WARPS_ON_K)
    auto sReduce_tile = local_tile(sReduce, make_tile(_8{}), make_coord(_)); // (8,128,WARPS_ON_N,WARPS_ON_K)

    auto strideA = make_stride(Int<K>{}, _1{});
    auto strideB = make_stride(Int<N * 2>{}, _1{}, Int<K * N / 8>{});
    auto strideScale = make_stride(Int<N>{}, _1{}, Int<K * N / kGroupSize>{});
    auto strideD = make_stride(Int<N>{}, _1{});
    GmemTiledCopyA gmem_tiled_copy_A;
    GmemTiledCopyB gmem_tiled_copy_B;
    GmemTiledCopyScale gmem_tiled_copy_scale;
    gmem_tiled_copy_B.desc_.template init<int, false, get<0>(TileB{}), get<1>(TileB{})>(nullptr, K / 16, N * 2, strideB);
    gmem_tiled_copy_scale.desc_.template init<ElementScale, false, GroupsPerBlock, BlockN>(nullptr, K / kGroupSize, N, strideScale);
    uint32_t thread_idx_A = Fused ? CopyAConfig::logical_thread_idx(thread_idx) : thread_idx;
    auto gmem_thr_copy_A = gmem_tiled_copy_A.get_slice(thread_idx_A);
    auto gmem_thr_copy_B = gmem_tiled_copy_B.get_slice(thread_idx);
    auto gmem_thr_copy_scale = gmem_tiled_copy_scale.get_slice(thread_idx);
    Tensor tAsA = gmem_thr_copy_A.partition_D(sA);
    Tensor tBsB = gmem_thr_copy_B.partition_D(sB);
    Tensor tSsS = gmem_thr_copy_scale.partition_D(sScale);

    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    auto tCrA = [&]() {
      auto full = thr_mma.partition_fragment_A(sA(_,_,0));
      if constexpr (CompactFragments) {
        return make_tensor<typename decltype(full)::value_type>(make_shape(shape<0>(full), shape<1>(full), _1{}));
      } else {
        return full;
      }
    }();
    constexpr bool kLookAheadB = !cute::is_same_v<Output, std::false_type> &&
        (kInt4Gemm1 || !deep_gemm::MegaMoEDispatchTraits<Scheduler>::kIsLinear1) &&
        cute::is_same_v<ElementB, cutlass::int4b_t> && WarpsOnK == 1;
    // Compact tiles need a second slot when the next N fragment is decoded early.
    constexpr int kBSlots = kLookAheadB ? 2 : 1;
    auto tCrB = [&]() {
      auto full_shape = partition_shape_B(tiled_mma, take<1,3>(TileShape{}));
      if constexpr (CompactFragments)
        return make_tensor<typename TiledMma::FrgTypeB>(make_shape(get<0>(full_shape), Int<kBSlots>{}, _1{}));
      else
        return make_tensor<typename TiledMma::FrgTypeB>(full_shape);
    }();
    Tensor tCrB_dequant_view = make_tensor(tCrB.data(),
      Layout<Shape<_4, _2, decltype(size<1>(tCrB)), decltype(size<2>(tCrB))>, Stride<_1, _4, _8, _32>>{});
    Tensor accum = partition_fragment_C(tiled_mma, take<0,2>(TileShape{}));

    auto smem_tiled_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
    auto [smem_thr_copy_A, tCsA] = [&]() {
      if constexpr (Fused && cute::is_same_v<ArchTag, cutlass::arch::PPU0010>) {
        auto smem_thr_copy_A = smem_tiled_copy_A.get_thread_slice(thread_idx);
        auto sA_r2s = reshape_warpk<1>(sA);
        auto tCsA = smem_thr_copy_A.partition_S(sA_r2s);
        return cute::make_tuple(smem_thr_copy_A, tCsA);
      } else {
        if constexpr (!Fused)
          smem_tiled_copy_A.smem_base_ = storage.smem_a.data();
        auto smem_thr_copy_A = smem_tiled_copy_A.get_thread_slice(warp_idx * 32);
        auto mix_sA = make_mix_tensor_like(sA);
        auto sA_r2s = reshape_warpk<1>(mix_sA);
        auto tCsA = smem_thr_copy_A.partition_S(sA_r2s);
        return cute::make_tuple(smem_thr_copy_A, tCsA);
      }
    }();
    Tensor tCrA_copy_view  = smem_thr_copy_A.retile_D(tCrA); // (CPY,CPY_M,CPY_K)
    constexpr int K_BLOCK_MAX = CompactFragments ? WarpK / 16 : decltype(size<2>(tCrA_copy_view))::value;
    static_assert(K_BLOCK_MAX >= 2, "W4A16 uses at least two K16 MMA steps per warp K tile.");
    static_assert(size<2>(tCrA) == size<2>(tCrA_copy_view), "A copies must each load one K atom.");
    if constexpr (CompactFragments)
      static_assert(decltype(size<2>(tCsA))::value == K_BLOCK_MAX);

    SmemTiledCopyB smem_tiled_copy_B;
    int threadidx_nk = (warp_idx / WarpsOnM) * NumThreadsPerWarp + lane_idx;
    auto smem_thr_copy_B = smem_tiled_copy_B.get_thread_slice(threadidx_nk);
    Tensor sB_r2s = reshape_warpk<0>(sB);
    Tensor tCsB = smem_thr_copy_B.partition_S(sB_r2s); // (4,CPY_K,CPY_N,PIPE) CPY_N=1
    auto tCrB_copy_view = [&]() {
      if constexpr (CompactFragments)
        return make_tensor<int>(make_shape(shape<0>(tCsB), _1{}, shape<2>(tCsB)));
      else
        return make_tensor_like(tCsB(_,_,_,0));
    }(); // (4,CPY_K,CPY_N)
    Tensor tCrB_i32 = composition(tCrB_copy_view, select<0, 2, 1>(tCrB_copy_view.layout())); // (4,CPY_N,CPY_K)

    SmemTiledCopyScale smem_tiled_copy_scale;
    auto smem_thr_copy_scale = smem_tiled_copy_scale.get_thread_slice(threadidx_nk / 4); // thread 0-3 share the same scale
    Tensor sScale_r2s = reshape_warpk<0>(sScale);
    Tensor tCsS = smem_thr_copy_scale.partition_S(sScale_r2s); // (8,CPY_K,CPY_N,PIPE) CPY_N=1
    auto tCrS_copy_view = [&]() {
      if constexpr (CompactFragments)
        return make_tensor<ElementScale>(make_shape(shape<0>(tCsS), _1{}, shape<2>(tCsS)));
      else
        return make_tensor_like(tCsS(_,_,_,0));
    }(); // (8,CPY_K,CPY_N)
    Tensor tCrS = composition(tCrS_copy_view, select<0, 2, 1>(tCrS_copy_view.layout())); // (8,CPY_N,CPY_K)
    static_assert(size<2>(tCsS) * size<1>(tCsS) == GroupsPerWarp);
    constexpr int ScaleFragments = CompactFragments ? 1 : GroupsPerWarp;
    cutlass::bfloat16_t tCrS_bf16_data[8 * ScaleFragments];
    Tensor tCrS_bf16 = make_tensor(static_cast<cutlass::bfloat16_t*>(tCrS_bf16_data), make_shape(_8{}, _1{}, Int<ScaleFragments>{})); // (8,CPY_N,CPY_K) bf16
    auto dequant_scale_e8m0 = [&](int group_idx) {
      deep_gemm::DequantE8M0<8>::convert(
          reinterpret_cast<const uint8_t*>(tCrS(_, 0, group_idx).data()),
          reinterpret_cast<cutlass::bfloat16_t*>(tCrS_bf16(_, 0, group_idx).data()));
    };
    Tensor tCrS_dequant_view = [&]() {
      if constexpr (E8M0_scale) {
        return make_tensor(tCrS_bf16.data(), Layout<Shape<_4, _2, _4, Int<ScaleFragments>>, Stride<_0, _1, _2, _8>>{});
      } else {
        return make_tensor(tCrS.data(), Layout<Shape<_4, _2, _4, Int<ScaleFragments>>, Stride<_0, _1, _2, _8>>{});
      }
    }();

    uint32_t m_block_idx, n_block_idx;
    #pragma clang loop licm(disable)
    while (deep_scheduler.fetch_next_work(m_block_idx, n_block_idx)) {

      int coord_l = deep_scheduler.curr_group_idx;
      auto w = params.ptr_b;
      auto sf = params.ptr_scale;
      if constexpr (!std::is_same_v<Output, std::false_type>) {
        output.select_bank(coord_l, w, sf);
      }
      n_block_idx *= N_EXPAND;

      Tensor mB_nkl = make_tensor(make_gmem_ptr(w), make_shape(Int<K / 16>{}, Int<N * 2>{}, Int<L>{}), strideB); // (k/16,n*2,l)
      Tensor mB_nk = make_mix_tensor_like(mB_nkl(_,_,coord_l)); // (k/16,n*2)
      Tensor gB = local_tile(mB_nk, TileB{}, make_coord(_, n_block_idx)); // (BLK_K/16,BLK_N*2,blocks_k)
      Tensor tBgB = gmem_thr_copy_B.partition_S(gB);

      Tensor mScale_nkl = make_tensor(make_gmem_ptr(sf), make_shape(Int<K / kGroupSize>{}, Int<N>{}, Int<L>{}), strideScale); // (k/group_size,n,l)
      Tensor mScale_nk = make_mix_tensor_like(mScale_nkl(_,_,coord_l)); // (k/group_size,n)
      Tensor gScale = local_tile(mScale_nk, TileScale{}, make_coord(_, n_block_idx)); // (BLK_K/group_size,BLOCK_N,blocks_k)
      Tensor tSgS = gmem_thr_copy_scale.partition_S(gScale);

      Tensor cD = make_identity_tensor(make_shape(Int<BlockM>{}, Int<BlockN>{}));
      const int* blk_token_base = nullptr;
      constexpr bool CacheTokenOffsets = !CompactFragments || CopyAConfig::Rebalance;
      uint32_t token_offsets[CopyAConfig::M_ITER];
      auto [tAgA, residual_m, gD] = [&]() {
        if constexpr(!Fused) {
          int M = deep_scheduler.curr_group_m;
          gmem_tiled_copy_A.desc_.template init<ElementA, false, BlockM, BlockK>(nullptr, M, K, strideA);
          Tensor mA_mkl = make_tensor(make_gmem_ptr(params.ptr_a + deep_scheduler.curr_offset_a()), make_shape(M, Int<K>{}), strideA); // (m,k)
          Tensor mA_mk = make_mix_tensor_like(mA_mkl); // (m,k)
          Tensor gA = local_tile(mA_mk, TileShape{}, make_coord(m_block_idx, n_block_idx, _), Step<_1, X,_1>{}); // (BLK_M,BLK_K,blocks_k)
          Tensor tAgA = gmem_thr_copy_A.partition_S(gA);

          Tensor mD_mn = make_tensor(make_gmem_ptr(params.ptr_d + deep_scheduler.curr_offset_c()), make_shape(M, Int<N>{}), strideD); // (m,n)
          Tensor gD = local_tile(mD_mn, TileShape{}, make_coord(m_block_idx, n_block_idx, _), Step<_1, _1, X>{}); // (BLK_M,BLK_N)
          int residual_m = M - BlockM * m_block_idx;

          return cute::make_tuple(tAgA, residual_m, gD);
        } else {
          blk_token_base = params.sorted_token_ids + deep_scheduler.cumsum_m_block_idx * BlockM;
          if constexpr (CacheTokenOffsets)
            deep_gemm::prefetch_A_token_offsets<ElementA, TilerA, BlockM, BlockK, MaxThreadsPerBlock>(
              token_offsets, blk_token_base, params.num_token, thread_idx);
          Tensor mD_mn = make_tensor(make_gmem_ptr(params.ptr_d + deep_scheduler.curr_block_m_offset * N), make_shape(Int<BlockM>{}, Int<N>{}), strideD); // (m,n)
          Tensor gD = local_tile(mD_mn, TileShape{}, make_coord(_0{}, n_block_idx, _), Step<_1, _1, X>{}); // (BLK_M,BLK_N)
          int residual_m = deep_scheduler.valid_m_in_block;
          return cute::make_tuple(NoTensor{}, residual_m, gD);
        }
      }();

      // mainloop
      clear(accum);
      int k_tile_iter = 0;
      int k_tile_count = size<2>(gB);
      int smem_pipe_read  = 0;
      Tensor tCsA_p = tCsA(_,_,_,smem_pipe_read);
      Tensor tCsB_p = tCsB(_,_,_,smem_pipe_read);
      Tensor tCsS_p = tCsS(_,_,_,smem_pipe_read);

      auto g2s_copy_A = [&](int k_tile_iter, int k_pipe) {
        if constexpr(!Fused) { // aiu copy
          if (warp_idx == 0) {
            if constexpr (!std::is_same_v<Output, std::false_type>)
              output.wait_for_input(deep_scheduler, k_tile_iter);
            copy(gmem_tiled_copy_A, tAgA(_,_,_,k_tile_iter), tAsA(_,_,_,k_pipe));
          }
        } else if constexpr (CacheTokenOffsets) {
          deep_gemm::copy_A_to_tsm<ElementA, ACopyInst, TilerA, BlockM, BlockK, K>(
              tAsA(_,_,_,k_pipe), params.ptr_a, token_offsets,
              BlockK * k_tile_iter, params.num_token, thread_idx,
              Int<MaxThreadsPerBlock>{});
        } else {
          // Load route indices on demand to leave registers for the FP32 accumulators.
          deep_gemm::copy_A_to_tsm<ElementA, ACopyInst, TilerA, BlockM, BlockK, K, false>(
              tAsA(_,_,_,k_pipe), params.ptr_a, blk_token_base,
              BlockK * k_tile_iter, params.num_token, thread_idx);
        }
      };

      auto g2s_copy_B_and_scale = [&](int k_tile_iter, int k_pipe) {
        constexpr int copy_warp_idx = SplitAIU ? 1 : 0;
        if (warp_idx == copy_warp_idx) {
          copy(gmem_tiled_copy_B, tBgB(_,_,_,k_tile_iter), tBsB(_,_,_,k_pipe));
        }
        // The four-warp CTA has a spare warp to issue scale transfers alongside B.
        constexpr bool split_scale = kInt4Gemm1 || (!cute::is_same_v<Output, std::false_type> &&
            !deep_gemm::MegaMoEDispatchTraits<Scheduler>::kIsLinear1 &&
            cute::is_same_v<ElementB, cutlass::int4b_t> && BlockM == 64 && WarpM == 64 &&
            BlockN == 256 && WarpsOnK == 1);
        if (warp_idx == (split_scale ? 2 : copy_warp_idx)) {
          copy(gmem_tiled_copy_scale, tSgS(_,_,_,k_tile_iter), tSsS(_,_,_,k_pipe));
        }
      };

      auto g2s = [&](int k_tile_iter, int k_pipe) {
        g2s_copy_A(k_tile_iter, k_pipe);
        g2s_copy_B_and_scale(k_tile_iter, k_pipe);
      };

      auto s2r_prologue = [&]() {
        copy(smem_tiled_copy_A, tCsA_p(_,_,0), tCrA_copy_view(_,_,0));
        copy(smem_tiled_copy_B, tCsB_p(_,0,_), tCrB_copy_view(_,0,_));
        if constexpr(GroupsPerWarp > 1) {
          copy(smem_tiled_copy_scale, tCsS_p(_,0,_), tCrS_copy_view(_,0,_));
          if constexpr (E8M0_scale) dequant_scale_e8m0(0);
        }
      };

      auto update_s2r_source = [&](int smem_pipe_read) {
        tCsA_p = tCsA(_,_,_,smem_pipe_read);
        tCsB_p = tCsB(_,_,_,smem_pipe_read);
        tCsS_p = tCsS(_,_,_,smem_pipe_read);
      };

      auto s2r_next = [&](int k_block) {
        auto k_block_next = (k_block + 1) % K_BLOCK_MAX;
        copy(smem_tiled_copy_A, tCsA_p(_,_,k_block_next), tCrA_copy_view(_,_,k_block_next));
        copy(smem_tiled_copy_B, tCsB_p(_,k_block_next,_), tCrB_copy_view(_,k_block_next,_));
        if ((GroupsPerWarp > 1 && k_block_next % MmaPerGroup == 0) || (GroupsPerWarp == 1 && k_block == 0)) {
          copy(smem_tiled_copy_scale, tCsS_p(_,k_block_next/MmaPerGroup,_), tCrS_copy_view(_,k_block_next/MmaPerGroup,_));
          if constexpr (E8M0_scale) dequant_scale_e8m0(k_block_next/MmaPerGroup);
        }
      };

      auto mix_gemm_rows = [&](int k_block, auto row_groups) {
        const int fragment_k = CompactFragments ? 0 : k_block;
        auto unpack_at = [&](int n_idx, int fragment_n, int source_k) {
          constexpr int InterleavedElems = 8;
          using Dequant = deep_gemm::DequantW4A16<ElementA, ElementB, InterleavedElems>;

          const int* src = tCrB_i32(n_idx,_,source_k).data();
          cutlass::bfloat16_t* dst = reinterpret_cast<cutlass::bfloat16_t*>(tCrB(_,fragment_n,source_k).data());
          if constexpr (kInt4Gemm1)
            Dequant::template convert<true>(src, dst);
          else
            Dequant::convert(src, dst);
          cute::transform(
            tCrB_dequant_view(_,_,fragment_n,source_k),
            tCrS_dequant_view(_,_,n_idx,source_k/MmaPerGroup),
            tCrB_dequant_view(_,_,fragment_n,source_k),
            cute::multiplies{}
          );
        };

        // EP8 single-K-warp GEMM1 has the next K16 operands in registers.
        // Decode three N fragments ahead, starting after the first M atom.
        // Keep the original schedule for other grids and compact fragments.
        constexpr bool cross_k = [] {
          if constexpr (kInt4Gemm1 && WarpK == 64) return Scheduler::kNumRanks == 8;
          return false;
        }();
        if constexpr (cross_k) {
          if (k_block == 0) {
            CUTLASS_PRAGMA_UNROLL
            for (int f = 0; f < 3; ++f) unpack_at(f, f, 0);
          }
        } else if constexpr (kLookAheadB) {
          unpack_at(0, 0, fragment_k);
        }
        CUTLASS_PRAGMA_UNROLL
        for (int n_idx = 0; n_idx < 4; n_idx++) {
          const int fragment_n = CompactFragments ? n_idx % kBSlots : n_idx;
          if constexpr (!kLookAheadB) {
            unpack_at(n_idx, fragment_n, fragment_k);
          } else if constexpr (!cross_k) {
            if (n_idx < 3)
              unpack_at(n_idx + 1, CompactFragments ? (n_idx + 1) % kBSlots : n_idx + 1, fragment_k);
          }
          CUTLASS_PRAGMA_UNROLL
          for (int m_idx = 0; m_idx < row_groups; m_idx++) {
            if constexpr (cross_k) {
              const int next_k = k_block + (n_idx + 3) / 4;
              const int next_n = (n_idx + 3) % 4;
              if (m_idx == 1 && next_k < K_BLOCK_MAX)
                unpack_at(next_n, next_n, next_k);
            }
            cute::gemm(tiled_mma, tCrA(_,m_idx,fragment_k), tCrB(_,fragment_n,fragment_k), accum(_,m_idx,n_idx));
          }
        }
      };

      auto mix_gemm = [&](int k_block) { mix_gemm_rows(k_block, size<1>(accum)); };
      auto epilogue_cta_reduce = [&]() {
        #pragma unroll
        for (int m_idx = 0; m_idx < size<1>(accum); m_idx++) {
          #pragma unroll
          for (int warp_offset = WarpsOnK / 2; warp_offset > 0; warp_offset >>= 1) {
            if (warp_offset <= warpk_idx && warpk_idx < 2 * warp_offset) {
              #pragma unroll
              for (int n_idx = 0; n_idx < size<2>(accum); n_idx++) {
                int r2s_idx = lane_idx + n_idx * NumThreadsPerWarp;
                if (warp_offset < WarpsOnK / 2) {
                  auto partial_sum0 = make_tensor_like(accum(_, m_idx, n_idx));
                  auto partial_sum1 = make_tensor_like(partial_sum0);
                  copy_aligned(sReduce_tile(_, r2s_idx, warpn_idx, 2 * warpk_idx), partial_sum0);
                  copy_aligned(sReduce_tile(_, r2s_idx, warpn_idx, 2 * warpk_idx + 1), partial_sum1);
                  #pragma unroll
                  for (int fragc_idx = 0; fragc_idx < size(partial_sum0); fragc_idx++) {
                    accum(fragc_idx, m_idx, n_idx) += partial_sum0(fragc_idx) + partial_sum1(fragc_idx);
                  }
                }
                copy_aligned(accum(_, m_idx, n_idx), sReduce_tile(_, r2s_idx, warpn_idx, warpk_idx));
              }
            }
            __syncthreads();
          }
          if (warpk_idx == 0) {
            #pragma unroll
            for (int n_idx = 0; n_idx < size<2>(accum); n_idx++) {
              int r2s_idx = lane_idx + n_idx * NumThreadsPerWarp;
              auto partial_sum = make_tensor_like(accum(_, m_idx, n_idx));
              copy_aligned(sReduce_tile(_, r2s_idx, warpn_idx, _1{}), partial_sum);
              #pragma unroll
              for (int fragc_idx = 0; fragc_idx < size(partial_sum); fragc_idx++) {
                accum(fragc_idx, m_idx, n_idx) += partial_sum(fragc_idx);
              }
            }
          }
          // The next M fragment reuses the scratch. After the last one, reuse
          // is protected by the CTA barrier at the end of the work item.
          if (m_idx + 1 < size<1>(accum))
            __syncthreads();
        }
      };

      #if __HGGC_ARCH__ == 100
      const int lane_col = lane_idx & 3;
      auto store_row_fragment = [&](float v0, float v1, float v2, float v3, auto coord, ElementD* dst) {
        const auto packed = deep_gemm::epilogue::pack_bf16_row4_sm80(v0, v1, v2, v3, lane_col);
        bool valid = get<0>(coord) < residual_m;
        if constexpr (N % BlockN)
          valid = valid && get<1>(coord) < N - n_block_idx * BlockN;
        if (valid)
          *reinterpret_cast<uint2*>(dst + 3 * lane_col) = packed;
      };
      #else
      // Adjacent lanes exchange one pair so each stores four values of one row.
      const bool odd_lane = (lane_idx & 1) != 0;
      const int row_offset = odd_lane ? 8 : 0;
      const int dst_offset = odd_lane ? 8 * N - 2 : 0;
      auto store_row_fragment = [&](float v0, float v1, float v2, float v3, auto coord, ElementD* dst) {
        // Both lanes must exchange their pairs even when only one row is valid.
        const auto packed = deep_gemm::epilogue::pack_bf16_row4(v0, v1, v2, v3, odd_lane);
        bool valid = get<0>(coord) + row_offset < residual_m;
        if constexpr (N % BlockN)
          valid = valid && get<1>(coord) < N - n_block_idx * BlockN;
        if (valid)
          *reinterpret_cast<uint2*>(dst + dst_offset) = packed;
      };
      #endif

      auto epilogue_split_k_no_tsm = [&]() {
        auto coords = thr_mma.partition_C(cD);
        auto dst = thr_mma.partition_C(gD);
        deep_gemm::epilogue::reduce_split_k_to_rows<WarpsOnK, NumThreadsPerWarp>(
            accum, sReduce_tile, lane_idx, warpn_idx, warpk_idx,
            [&](int i, float v0, float v1, float v2, float v3) {
              store_row_fragment(v0, v1, v2, v3, coords(i), &dst(i));
            });
      };

      auto epilogue_no_tsm = [&]() {
        auto coords = thr_mma.partition_C(cD);
        auto dst = thr_mma.partition_C(gD);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(coords); i += 4) {
          store_row_fragment(accum(i), accum(i + 1), accum(i + 2), accum(i + 3), coords(i), &dst(i));
        }
      };

      if constexpr(N_EXPAND > 1) {
        static_assert(N % (BlockN * N_EXPAND) == 0);
        static_assert(WarpsOnK == 1, "N_EXPAND is incompatible with WarpsOnK > 1.");
        constexpr int K_TILE_COUNT = size<2>(gB);
        auto k_tile_iter_reset = k_tile_iter;
        int num_n_copy_done = 0;

        CUTLASS_PRAGMA_UNROLL
        for (int k_pipe = 0; k_pipe < kNumStages; ++k_pipe) {
          if (k_tile_count > 0) {
            g2s(k_tile_iter, k_pipe);
            ++k_tile_iter;
          }
          cp_async_fence();
          --k_tile_count;
        }
        auto k_tile_count_reset = k_tile_count;

        cp_async_wait<kNumStages - 1>();
        __syncthreads();
        s2r_prologue();

        for (int n_iter = 0; n_iter < N_EXPAND; n_iter++) {
          auto process_kblock_iterations = [&](int k_block) {
            if (k_block == K_BLOCK_MAX - 1) {
              update_s2r_source(smem_pipe_read);
            }

            s2r_next(k_block);

            if (k_block == K_BLOCK_MAX - 2) {
              cp_async_wait<kNumStages-2>();
              __syncthreads();
              if (k_tile_count > 0 || n_iter < N_EXPAND - 1) {
                if (k_tile_iter == K_TILE_COUNT) {
                  num_n_copy_done++;
                  if (num_n_copy_done < N_EXPAND) {
                    tBgB.data() = tBgB.data() + 2 * BlockN;
                    tSgS.data() = tSgS.data() + BlockN;
                  }
                  k_tile_iter = k_tile_iter_reset;
                }

                g2s(k_tile_iter, smem_pipe_read);
                ++k_tile_iter;
              }
              cp_async_fence();
              --k_tile_count;

              smem_pipe_read = (smem_pipe_read + 1) % kNumStages;
            }

            mix_gemm(k_block);
          };

          #if __HGGC_ARCH__ == 150 // mm instruction, but increase vreg
          for_each(make_int_sequence<K_BLOCK_MAX >{}, [&] (auto k_block) {
              process_kblock_iterations(k_block);
            });
          #endif

          CUTLASS_PRAGMA_NO_UNROLL
          while (k_tile_count > -kNumStages) {
            for_each(make_int_sequence<K_BLOCK_MAX>{}, [&] (auto k_block) {
              process_kblock_iterations(k_block);
            });
          }

          // epilogue
          if (n_iter > 0) {
            n_block_idx++;
            gD.data() = gD.data() + BlockN;
          }
          epilogue_no_tsm();

          if (n_iter < N_EXPAND - 1) {
            clear(accum);
            k_tile_count = k_tile_count_reset;

            cp_async_wait<kNumStages-1>();
            __syncthreads();

            s2r_prologue();
          }
        }
        continue;
      } else {
        int smem_pipe_write = kNumStages-1;
        CUTLASS_PRAGMA_UNROLL
        for (int k_pipe = 0; k_pipe < kNumStages-1; ++k_pipe) {
          if (k_tile_count > 0) {
            g2s(k_tile_iter, k_pipe);
            ++k_tile_iter;
          }
          cp_async_fence();
          --k_tile_count;
        }

        cp_async_wait<kNumStages-2>();
        __syncthreads();
        if constexpr (!CompactFragments)
          s2r_prologue();

        // Keep the next fragments out of registers while issuing the shared-memory refill.
        constexpr bool kDeferFragmentLoad = !cute::is_same_v<Output, std::false_type> &&
                                            cute::is_same_v<ElementB, cutlass::int4b_t> && WarpsOnK > 1;
        auto run_k = [&](auto row_groups) {
        auto process_kblock_iterations = [&](int k_block) {
          auto g2s_next = [&]() {
            if (k_block == 0) {
              if (k_tile_count > 0) {
                g2s(k_tile_iter, smem_pipe_write);
                ++k_tile_iter;
              }
              cp_async_fence();
              --k_tile_count;

              smem_pipe_write = smem_pipe_read;
              smem_pipe_read = (smem_pipe_read + 1) % kNumStages;
            }
          };
          if constexpr (CompactFragments) {
            // Issue the next stage's copies before bringing the current operands into registers.
            g2s_next();
            copy(smem_tiled_copy_A, tCsA_p(_,_,k_block), tCrA_copy_view(_,_,0));
            copy(smem_tiled_copy_B, tCsB_p(_,k_block,_), tCrB_copy_view(_,0,_));
            if (k_block % MmaPerGroup == 0) {
              copy(smem_tiled_copy_scale, tCsS_p(_,k_block/MmaPerGroup,_), tCrS_copy_view(_,0,_));
              if constexpr (E8M0_scale) dequant_scale_e8m0(0);
            }
            mix_gemm_rows(k_block, row_groups);
          }
          if (k_block == K_BLOCK_MAX - 1) {
            update_s2r_source(smem_pipe_read);
            cp_async_wait<kNumStages-2>();
            __syncthreads();
          }

          if constexpr (!CompactFragments) {
            if constexpr (!kDeferFragmentLoad) s2r_next(k_block);
            g2s_next();
            if constexpr (kDeferFragmentLoad) s2r_next(k_block);
            mix_gemm_rows(k_block, row_groups);
          }
        };

        #if __HGGC_ARCH__ == 150 // mm instruction, but increase vreg
          if constexpr (!(Fused && CompactFragments)) {
            for_each(make_int_sequence<K_BLOCK_MAX>{}, [&](auto k_block) {
              process_kblock_iterations(k_block);
            });
          }
        #endif

        CUTLASS_PRAGMA_NO_UNROLL
        while (k_tile_count > -(kNumStages-1)) {
          for_each(make_int_sequence<K_BLOCK_MAX>{}, [&] (auto k_block) {
            process_kblock_iterations(k_block);
          });
        }
        };
        if constexpr (!std::is_same_v<Output,std::false_type>) {
          if constexpr (kInt4Gemm1Rows) {
            // Skip the upper two M fragments only when the expert tail fits in 32 rows.
            static_assert(decltype(size<1>(accum))::value == 4);
            if (residual_m <= 32) run_k(Int<2>{});
            else run_k(Int<4>{});
          } else if constexpr (BlockM==128 && WarpM==64 && WarpsOnK==1) {
            static_assert(decltype(size<1>(accum))::value==4);
            if (residual_m <= 32) run_k(Int<1>{});
            else if (residual_m <= 64) run_k(Int<2>{});
            else if (residual_m <= 96) run_k(Int<3>{});
            else run_k(Int<4>{});
          } else run_k(size<1>(accum));
        } else run_k(size<1>(accum));

      }

      cp_async_wait<0>();
      if constexpr (WarpsOnK > 1)
        __syncthreads();

      if constexpr (!std::is_same_v<Output, std::false_type>) {
        auto coords = thr_mma.partition_C(cD);
        if constexpr (WarpsOnK == 2 || WarpsOnK == 4 || WarpsOnK == 8) {
          deep_gemm::epilogue::reduce_split_k_to_rows<WarpsOnK, NumThreadsPerWarp>(
              accum, sReduce_tile, lane_idx, warpn_idx, warpk_idx,
              [&](int i, float v0, float v1, float v2, float v3) {
                output.store_fragment(coords(i), deep_scheduler.curr_cumsum_m, m_block_idx,
                                      n_block_idx, residual_m, v0, v1, v2, v3);
              });
        } else {
          static_assert(WarpsOnK == 1);
          output.template store<kInt4Gemm1Rows>(accum, coords, tiled_mma, deep_scheduler.curr_cumsum_m,
                       m_block_idx, n_block_idx, residual_m, smem_buf);
        }
      } else if constexpr (WarpsOnK == 1) {
        epilogue_no_tsm();
      } else if constexpr (WarpsOnK == 2 || WarpsOnK == 4 || WarpsOnK == 8) {
        epilogue_split_k_no_tsm();
      } else {
        // Explicit configurations can use other K warp counts.
        epilogue_cta_reduce();
        if (warpk_idx == 0)
          epilogue_no_tsm();
      }
      __syncthreads();
    }
  }
};

} // namespace cutlass::gemm::kernel
