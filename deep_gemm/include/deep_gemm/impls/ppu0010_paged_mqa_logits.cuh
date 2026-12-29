#pragma once
#include <deep_gemm/common/api_builtin.cuh>
#include <deep_gemm/tix/cvt.cuh>
#include <deep_gemm/tix/ld_st.cuh>
#include <deep_gemm/tix/utils.cuh>
#include <deep_gemm/common/exception.cuh>
#include <deep_gemm/impls/mqa_logits_utils.cuh>
#include <deep_gemm/scheduler/paged_mqa_logits_scheduler.cuh>

namespace cutlass::gemm::kernel {

template <typename ElementQK, typename ElementAcc, typename ElementLogits, typename ElementWeights,
          uint32_t kNextN, uint32_t kNumHeads,
          uint32_t kHeadDim, uint32_t PAGE_KV, uint32_t SPLIT_KV, uint32_t BLOCK_KV, uint32_t WARP_KV,
          uint32_t kNumQStages, uint32_t kNumKVStages,
          bool SPLIT_MBLOCK = false,
          uint32_t kScaleMode = deep_gemm::kScaleModeWeights,
          bool kDirectScale = false, bool kHasKVScale = true, typename TableOffset = uint32_t,
          bool PipelineEpilogue = false, bool RequestGrouped = false, uint32_t MaxKVPack = kNextN,
          uint32_t WorkerStride = 1, uint32_t ScheduleWorkersPerCU = 0, typename QueryScheduler = void>
class PPU0010_PagedMqaLogits {
public:
  static constexpr bool kIsFP8Avg = kNumHeads == 4 && cute::is_same_v<ElementQK, cutlass::float_e4m3_t> && kScaleMode == deep_gemm::kScaleModeUnity;
  static_assert(kHasKVScale || kIsFP8Avg, "Only FP8 AVG supports unscaled K");
  static_assert(PAGE_KV == 16 || PAGE_KV == 32 || (PAGE_KV > 0 && PAGE_KV % BLOCK_KV == 0),
                "KV page must be 16, 32 or a positive multiple of the compute tile");
  static_assert(not SPLIT_MBLOCK, "SPLIT_MBLOCK is only supported for FP4");
  // Avg variant (kScaleMode = kScaleModeUnity): no per-head weights,
  // logits = sum_h(relu(qk)) * k_scale / sqrt(kHeadDim)
  static constexpr bool kIsFP8H8 = kNumHeads == 8 && cute::is_same_v<ElementQK, cutlass::float_e4m3_t> &&
      kScaleMode == deep_gemm::kScaleModeWeights;
  static constexpr float kInvSqrtHeadDim = kHeadDim == 32 ? 0x1.6a09e6p-3f : (kHeadDim == 64 ? 0x1p-3f : 0x1.6a09e6p-4f);
  // N16 packs four H4 AVG tokens or two H8 weighted tokens. Round odd
  // query tails up to a whole tile; the Q/weight copies zero-fill pad rows.
  static constexpr uint32_t kMMANumHeads = kNumHeads < 16 ? 16 : kNumHeads;
  static constexpr int WARP_Q = kMMANumHeads / kNumHeads;
  static constexpr int BLOCK_M = BLOCK_KV;
  static constexpr int BLOCK_N = ((kNextN + WARP_Q - 1) / WARP_Q) * kMMANumHeads;
  static constexpr int BLOCK_K = kHeadDim;
  static constexpr int WARP_M = WARP_KV;
  static constexpr int WARP_N = kMMANumHeads;

  static constexpr int BLOCK_Q = kNextN;
  static_assert(!kDirectScale || (kIsFP8H8 && PAGE_KV >= BLOCK_KV),
                "direct scales require FP8 H8 with page size >= compute tile");
  // 4-head avg tile: parity-split epilogue, each lane loads/stores only its own
  // kv row half (see operator()). Applies to both float and bf16 logits
  static constexpr bool kWq4 = WARP_Q == 4;
  static constexpr int kNumMathWarpGroups = SPLIT_KV / BLOCK_KV;

  using StrideAB = Stride<Int<BLOCK_K>, _1>;

  using TileShape = Shape<Int<BLOCK_M>, Int<BLOCK_N>, Int<BLOCK_K>>;
  static constexpr int WarpOnM = BLOCK_M / WARP_M;
  static constexpr int WarpOnN = BLOCK_N / WARP_N;
#if __HGGC_ARCH__ == 100
    using ArchTag = cutlass::arch::PPU0010;
#else
    using ArchTag = cutlass::arch::PPU0015;
#endif

  using MmaInst = typename cutlass::gemm::config::GetAiuMmaInst<ArchTag, ElementQK,ElementQK,ElementAcc>::type;
  static_assert(sizeof(ElementQK) == 1, "MQA Q/K must use FP8 or INT8 storage");

  static constexpr int InstM = 16;
  static constexpr int InstN = 16;
  using WarpIterM = Int<BLOCK_M / WARP_M>;
  using WarpIterN = Int<BLOCK_N / WARP_N>;
  using MmaIterM = Int<WARP_M / InstM>;
  using MmaIterN = Int<WARP_N / InstN>;
  using PermutationMNK = Tile<
      Layout<Shape<Int<InstM>, WarpIterM, MmaIterM>, Stride<_1, Int<WARP_M>, Int<InstM>> >,
      Layout<Shape<Int<InstN>, WarpIterN, MmaIterN>, Stride<_1, Int<WARP_N>, Int<InstN>> >,
      _32
    >;
  using TiledMma = TiledMMA<MMA_Atom<MmaInst>, Layout<Shape<WarpIterM, WarpIterN, _1>>, PermutationMNK>;


  static constexpr int MaxThreadsPerBlock = kNumMathWarpGroups * size(TiledMma{});
  static constexpr int WarpOnGroup = size(TiledMma{}) / 32;
  static constexpr int MinBlocksPerMultiprocessor = 1;
  static constexpr bool WarpInterleaving = (MaxThreadsPerBlock == 512);
  static_assert(!(WarpInterleaving && kNumQStages == 1), "warp-interleave does not support stage_q = 1");
  static_assert(!PipelineEpilogue || (cute::is_same_v<ElementLogits, float>
      && kScaleMode == deep_gemm::kScaleModeWeights && WARP_Q == 1 && !WarpInterleaving),
      "Pipelined epilogue requires weighted FP32 logits without warp interleaving");
  static_assert(!RequestGrouped || (kScaleMode == deep_gemm::kScaleModeWeights
      && cute::is_same_v<ElementLogits, float> && !WarpInterleaving),
      "Request-grouped FP8 requires weighted FP32 logits without warp interleaving");

  // Match each physical page transfer's swizzle.
  static constexpr int kKVSmemRows = PAGE_KV < BLOCK_KV ? PAGE_KV : BLOCK_KV;
  // A stage spans the complete compute tile, even when AIU copies one smaller
  // page at a time. The page-sized default advances ldmatrix into the wrong
  // stage after the first iteration when PAGE_KV < BLOCK_KV.
  using DefaultOperandA = cutlass::gemm::config::DefaultGemm_AIU_Operand<
      ArchTag, ElementQK, false, Int<kKVSmemRows>, Int<BLOCK_K>, false,
      (kKVSmemRows < BLOCK_KV ? BLOCK_KV * BLOCK_K : 0)>;
  using DefaultOperandB = cutlass::gemm::config::DefaultGemm_AIU_Operand<ArchTag, ElementQK, false, Int<BLOCK_N>, Int<BLOCK_K>, true>;

  // A
  using SmemLayoutAtomA = typename DefaultOperandA::SmemLayoutAtom; // M, K
  using SmemCopyAtomA = typename DefaultOperandA::SmemCopyAtom;
  using GmemTiledCopyA = typename DefaultOperandA::GmemTiledCopy;
  // B
  using SmemLayoutAtomB = typename DefaultOperandB::SmemLayoutAtom; // N, K
  using SmemCopyAtomB = typename DefaultOperandB::SmemCopyAtom;
  using GmemTiledCopyB = typename DefaultOperandB::GmemTiledCopy;

  static_assert(rank(SmemLayoutAtomA{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
  static_assert((size<0>(TileShape{}) % size<0>(SmemLayoutAtomA{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");
  static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomA{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");

  static_assert(rank(SmemLayoutAtomB{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
  static_assert((size<1>(TileShape{}) % size<0>(SmemLayoutAtomB{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");
  static_assert((size<2>(TileShape{}) % size<1>(SmemLayoutAtomB{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");

  using SmemLayoutA = decltype(tile_to_shape(
      SmemLayoutAtomA{},
      make_shape(shape<0>(TileShape{}), shape<2>(TileShape{}), Int<kNumKVStages>{}, Int<kNumMathWarpGroups>{})));
  static_assert(kNumKVStages == 1 || stride<2>(SmemLayoutA{}) == BLOCK_KV * BLOCK_K,
                "K matrix-load stage stride must match the full shared tile");
  using SmemLayoutB = decltype(tile_to_shape(
      SmemLayoutAtomB{},
      make_shape(shape<1>(TileShape{}), shape<2>(TileShape{}), Int<kNumQStages>{})));

  constexpr static uint32_t CTA_M = shape<0>(TileShape{});
  constexpr static uint32_t CTA_N = shape<1>(TileShape{});
  constexpr static uint32_t CTA_K = shape<2>(TileShape{});

  // ScaleA (k_scales, float per KV row) -- AIU load, no pre-rearrangement
  using DefaultOperandSFA =
      cutlass::gemm::config::DefaultGemm_AIU_Operand<ArchTag, float, false, _1, Int<CTA_M>, false, 0, false>;
  using SmemLayoutAtomSFA = typename DefaultOperandSFA::SmemLayoutAtom;
  using GmemTiledCopySFA = typename DefaultOperandSFA::GmemTiledCopy;
  using SmemLayoutSFA = decltype(tile_to_shape(
      SmemLayoutAtomSFA{},
      make_shape(_1{}, Int<CTA_M>{}, Int<kNumKVStages>{}, Int<kNumMathWarpGroups>{})));

  // ScaleB (weights, ElementWeights per Q head) -- AIU load, no pre-rearrangement
  using DefaultOperandSFB =
      cutlass::gemm::config::DefaultGemm_AIU_Operand<ArchTag, ElementWeights, false, _1, Int<CTA_N>, false, 0, false>;
  using SmemLayoutAtomSFB = typename DefaultOperandSFB::SmemLayoutAtom;
  using GmemTiledCopySFB = typename DefaultOperandSFB::GmemTiledCopy;
  using SmemLayoutSFB = decltype(tile_to_shape(
      SmemLayoutAtomSFB{},
      make_shape(_1{}, Int<CTA_N>{}, Int<kNumQStages>{})));

  using StrideSFA = Stride<Int<CTA_M>, _1>;
  using StrideSFB = Stride<Int<CTA_N>, _1>;

  static_assert(kNumQStages <= 2 && kNumKVStages >= 3, "q_stage <= 2 and kv_stage >= 3");

  // Kernel level shared memory storage
  struct SharedStorage {
    cute::array_aligned<ElementQK, cute::cosize_v<SmemLayoutA>> smem_k;
    cute::array_aligned<ElementQK, cute::cosize_v<SmemLayoutB>> smem_q;
    cute::array_aligned<float, cute::cosize_v<SmemLayoutSFA>> smem_k_scales;
    cute::array_aligned<ElementWeights, cute::cosize_v<SmemLayoutSFB>> smem_weight;
  };
  static constexpr int SharedStorageSize = sizeof(SharedStorage);

  // Device side arguments
  struct Arguments {
    const ElementQK * ptr_q;
    const ElementQK * ptr_k;
    const float * k_scales;
    // kScaleModeWeights: per-(q, head) weights; kScaleModeUnity: unused
    const ElementWeights * weights;
    const uint32_t batch_size;
    const uint64_t logits_stride;
    const uint64_t kv_cache_stride_bytes;
    const uint64_t block_table_stride;
    const uint32_t* context_lens;
    ElementLogits* logits;
    const uint32_t* block_table;
    const uint32_t* schedule_meta;
    const uint32_t* indices;
  };

  // Kernel entry point API
  using Params = Arguments;

  GmemTiledCopyA gmem_tiled_copy_A;
  GmemTiledCopyB gmem_tiled_copy_B;

  GmemTiledCopySFA gmem_tiled_copy_SFA;
  GmemTiledCopySFB gmem_tiled_copy_SFB;

  CUTLASS_DEVICE void
  init_aiu_copy() {
    using TilerA = typename GmemTiledCopyA::Tiler_MN;
    using TilerB = typename GmemTiledCopyB::Tiler_MN;
    using TilerSFA = typename GmemTiledCopySFA::Tiler_MN;
    using TilerSFB = typename GmemTiledCopySFB::Tiler_MN;

    gmem_tiled_copy_A.desc_.template init<ElementQK, false, get<0>(TilerA{}), get<1>(TilerA{})>(nullptr, CTA_M, CTA_K, StrideAB{});
    gmem_tiled_copy_B.desc_.template init<ElementQK, false, get<0>(TilerB{}), get<1>(TilerB{})>(nullptr, CTA_N, CTA_K, StrideAB{});

    gmem_tiled_copy_SFA.desc_.template init<float, false, get<0>(TilerSFA{}), get<1>(TilerSFA{})>(
        nullptr, 1, CTA_M, StrideSFA{});
    gmem_tiled_copy_SFB.desc_.template init<ElementWeights, false, get<0>(TilerSFB{}), get<1>(TilerSFB{})>(
        nullptr, 1, CTA_N, StrideSFB{});
  };

  CUTLASS_DEVICE auto
  load_init(Params const& params) {
    // load init A
    Tensor mA_mk = make_tensor(make_gmem_ptr(params.ptr_k), Shape<Int<CTA_M>, Int<CTA_K>>{}, StrideAB{});  // (m,k)
    Tensor mA_mk_mix = make_mix_tensor_like(mA_mk);                                                          // (m,k)
    Tensor gA = local_tile(mA_mk_mix, TileShape{}, make_coord(0, 0, _), Step<_1, X, _1>{});                  // (BLK_M,BLK_K,k)

    // load init B
    Tensor mB_nk = make_tensor(make_gmem_ptr(params.ptr_q), Shape<Int<CTA_N>, Int<CTA_K>>{}, StrideAB{});  //(n,k)
    Tensor mB_nk_mix = make_mix_tensor_like(mB_nk);                                                          // (n,k)
    Tensor gB = local_tile(mB_nk_mix, TileShape{}, make_coord(0, _, 0), Step<X, _1, _1>{});                  // (BLK_N,BLK_K,k)

    // // load init scale A/B
    Tensor mSFA_m = make_tensor(make_gmem_ptr(params.k_scales), Shape<_1, Int<CTA_M>>{}, StrideSFA{});
    Tensor mSFA_m_mix = make_mix_tensor_like(mSFA_m);
    Tensor gSFA = local_tile(mSFA_m_mix, Shape<_1, Int<CTA_M>>{}, make_coord(_, 0));

    Tensor mSFB_n = make_tensor(make_gmem_ptr(params.weights), Shape<_1, Int<CTA_N>>{}, StrideSFB{});
    Tensor mSFB_n_mix = make_mix_tensor_like(mSFB_n);
    Tensor gSFB = local_tile(mSFB_n_mix, Shape<_1, Int<CTA_N>>{}, make_coord(0, _));

    return cute::make_tuple(gA, gB, gSFA, gSFB);
  }

  CUTLASS_DEVICE
  void
  operator()(Params const& params, char* smem_buf) {
    run_task(params, smem_buf);
  }

  template <bool FullQ = false, int QSpan = kNextN>
  CUTLASS_DEVICE void run_task(Params const& params, char* smem_buf,
      deep_gemm::FP4VarlenQBlock group = {}, uint32_t begin = 0, uint32_t end = 0) {
    // Full Q tiles keep the three-stage N5 pipeline. Partial tiles share the
    // same storage and scheduling format, packing independent KV blocks into
    // otherwise unused Q positions.
    constexpr int QueryWarps = (QSpan + WARP_Q - 1) / WARP_Q;
    constexpr int AvailablePack = WarpOnN / QueryWarps;
    constexpr int Pack = RequestGrouped ? (AvailablePack < MaxKVPack ? AvailablePack : MaxKVPack) : 1;
    constexpr int ActiveStages = RequestGrouped ? (Pack == 1 ? 3 : kNumKVStages / Pack) : kNumKVStages;
    constexpr bool UsePipeline = PipelineEpilogue && Pack == 1;
    constexpr bool CustomQueries = !cute::is_same_v<QueryScheduler, void>;
    constexpr bool MaskCurrentQuery = (RequestGrouped && WARP_Q == 1 && !UsePipeline)
        || (CustomQueries && kNumMathWarpGroups > 1);
    // Grouped tasks keep one Q block and traverse KV with a fixed step.
    // Keep the cursor in a register instead of dynamically indexing a stage array.
    constexpr bool LinearKV = RequestGrouped && ActiveStages > 1;
    static_assert(ActiveStages >= 1);
    int warp_idx = canonical_warp_idx_sync();
    int thread_idx = int(threadIdx.x);
    auto [warp_group_idx, local_warp_idx, local_thread_idx] = [&]() {
        if constexpr (kNumMathWarpGroups == 1) {
            return cute::make_tuple(0, warp_idx, thread_idx);
        } else {
            int warp_group_idx = warp_idx / WarpOnGroup;
            int local_warp_idx = warp_idx % WarpOnGroup;
            int local_thread_idx = thread_idx % (32 * WarpOnGroup);
            return cute::make_tuple(warp_group_idx, local_warp_idx, local_thread_idx);
        }
    }();

    // Kernel level shared memory storage
    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

    // init aiu copy and async copy
    init_aiu_copy();
    // Clamp the Q copy to the real rows; pad rows are zero-filled by hardware
    if constexpr (BLOCK_N != kNextN * kNumHeads)
        gmem_tiled_copy_B.desc_.dim_h = kNextN * kNumHeads;
    if constexpr (kIsFP8H8)
        gmem_tiled_copy_SFB.desc_.dim_w = kNextN * kNumHeads;
    if constexpr (RequestGrouped && !FullQ) {
        gmem_tiled_copy_B.desc_.dim_h = group.valid_q * kNumHeads;
        gmem_tiled_copy_SFB.desc_.dim_w = group.valid_q * kNumHeads;
    }

    // init input tensors
    auto load_inputs = load_init(params);
    Tensor gA = get<0>(load_inputs);
    Tensor gB = get<1>(load_inputs);
    Tensor gSFA = get<2>(load_inputs);
    Tensor gSFB = get<3>(load_inputs);

    // 4D KV smem: (BLOCK_M, BLOCK_K, kNumKVStages, kNumMathWarpGroups)
    // Slice by warp_group_idx to get this warp_group's 3D region
    Tensor sA_full = make_tensor(make_smem_ptr(shared_storage.smem_k.data()), SmemLayoutA{}); // 4D
    Tensor sA = sA_full(_, _, _, warp_group_idx); // 3D slice for this warp_group
    Tensor sB = make_tensor(make_smem_ptr(shared_storage.smem_q.data()), SmemLayoutB{}); // (BLK_N,BLK_K,PIPE)
    // Partition the copying of A and B tiles across the threads (use local_thread_idx)
    auto gmem_thr_copy_A = gmem_tiled_copy_A.get_slice(local_thread_idx);
    auto gmem_thr_copy_B = gmem_tiled_copy_B.get_slice(local_thread_idx);
    Tensor tAgA = gmem_thr_copy_A.partition_S(gA);                             // (ACPY,ACPY_M,ACPY_K,k)
    Tensor tAsA = gmem_thr_copy_A.partition_D(sA);                             // (ACPY,ACPY_M,ACPY_K,PIPE)
    Tensor tBgB = gmem_thr_copy_B.partition_S(gB);                             // (BCPY,BCPY_N,BCPY_K,k)
    Tensor tBsB = gmem_thr_copy_B.partition_D(sB);                             // (BCPY,BCPY_N,BCPY_K,PIPE)

    // 4D SFA smem: (_1, BLOCK_M, kNumKVStages, kNumMathWarpGroups)
    Tensor sSFA_full = make_tensor(make_smem_ptr(shared_storage.smem_k_scales.data()), SmemLayoutSFA{}); // 4D
    Tensor sSFA = sSFA_full(_, _, _, warp_group_idx); // 3D slice for this warp_group
    Tensor sSFB = make_tensor(make_smem_ptr(shared_storage.smem_weight.data()), SmemLayoutSFB{});

    auto gmem_thr_copy_SFA = gmem_tiled_copy_SFA.get_thread_slice(local_thread_idx);
    auto gmem_thr_copy_SFB = gmem_tiled_copy_SFB.get_thread_slice(local_thread_idx);

    Tensor tSFAgSFA = gmem_thr_copy_SFA.partition_S(gSFA);
    Tensor tSFAsSFA = gmem_thr_copy_SFA.partition_D(sSFA);

    Tensor tSFBgSFB = gmem_thr_copy_SFB.partition_S(gSFB);
    Tensor tSFBsSFB = gmem_thr_copy_SFB.partition_D(sSFB);

    TiledMma tiled_mma;
    Tensor accum = partition_fragment_C(tiled_mma, take<0,2>(TileShape{}));
    auto thr_mma = tiled_mma.get_thread_slice(local_thread_idx);
    Tensor tCrA = thr_mma.partition_fragment_A(sA(_,_,0));                     // (MMA,MMA_M,MMA_K)
    Tensor tCrB = thr_mma.partition_fragment_B(sB(_,_,0));                     // (MMA,MMA_N,MMA_K)

    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum));                 // MMA_M
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum));                 // MMA_M
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum));                 // MMA_N
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum));                 // MMA_N
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                  // MMA_K

    auto smem_tiled_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
    auto smem_thr_copy_A   = smem_tiled_copy_A.get_thread_slice(local_warp_idx * 32);
    Tensor tCsA            = smem_thr_copy_A.partition_S(make_mix_tensor_like(sA));                  // (CPY,CPY_M,CPY_K,PIPE)
    Tensor tCrA_copy_view  = smem_thr_copy_A.retile_D(tCrA);                   // (CPY,CPY_M,CPY_K)
    CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));            // CPY_M
    CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCrA_copy_view));            // CPY_K

    auto smem_tiled_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
    auto smem_thr_copy_B   = smem_tiled_copy_B.get_thread_slice(local_warp_idx * 32);
    Tensor tCsB            = smem_thr_copy_B.partition_S(make_mix_tensor_like(sB));                  // (CPY,CPY_N,CPY_K,PIPE)
    Tensor tCrB_copy_view  = smem_thr_copy_B.retile_D(tCrB);                   // (CPY,CPY_N,CPY_K)
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // CPY_N
    CUTE_STATIC_ASSERT_V(size<2>(tCsB) == size<2>(tCrB_copy_view));            // CPY_K

    constexpr bool enable_print = false;
    bool thread_print = enable_print && cute::thread(0, 0);

    // Scheduler
    auto scheduler = [&]() {
        if constexpr (CustomQueries)
            return QueryScheduler(params.batch_size, blockIdx.x, params.context_lens, params.indices, params.schedule_meta);
        else if constexpr (RequestGrouped)
            return deep_gemm::FP4SingleGroupScheduler<BLOCK_KV, kNumMathWarpGroups, kNextN>(
                group.source_q, begin, end, group.context_len, Pack);
        else {
            uint32_t worker = blockIdx.x;
            if constexpr (ScheduleWorkersPerCU != 0) {
                const uint32_t cus = gridDim.x / ScheduleWorkersPerCU;
                const uint32_t slot = blockIdx.x / cus;
                worker = slot * cus + (blockIdx.x % cus + slot) % cus;
            }
            return deep_gemm::PagedMQALogitsScheduler<
                BLOCK_KV, kNumMathWarpGroups, kNextN, kIsFP8H8>(
                    params.batch_size, worker * WorkerStride, params.context_lens, params.schedule_meta,
                    WorkerStride);
        }
    }();
    DG_STATIC_ASSERT(SPLIT_KV % BLOCK_KV == 0, "Unaligned SPLIT_KV");
    // Idle workers (including an entirely empty batch) must not prefetch Q,
    // weights, a page-table entry, or an uninitialized KV pipeline slot.
    if (scheduler.is_last_task(scheduler.current_q_idx, scheduler.current_kv_idx)) return;

    ElementLogits weights[WARP_N / 4];
    float q_head_scales[4];

    clear(accum);
    auto tKgK = tAgA;
    auto tSFKgSFK = tSFAgSFA;
    auto tQgQ = tBgB;
    auto tSFQgSFQ = tSFBgSFB;

    const auto& lane_idx = deep_gemm::tix::get_lane_idx();
    int warp_m_idx = local_warp_idx % WarpOnM;
    int warp_n_idx = local_warp_idx / WarpOnM;
    const auto& warp_offset = warp_m_idx * WARP_M;
    const auto& v_0_offset = lane_idx / 4 + 0;
    const auto& v_1_offset = lane_idx / 4 + 8;
    // Lane-parity kv row half used by the kWq4 epilogue split
    const uint32_t r_mine = lane_idx & 1;
    const uint32_t v_offset_mine = r_mine ? v_1_offset : v_0_offset;
    const uint32_t kv_lane = Pack > 1 ? warp_n_idx / QueryWarps : 0;
    uint32_t warp_q_idx = Pack > 1 ? warp_n_idx % QueryWarps : warp_n_idx;
    // Packed-query epilogues already mask each query using its length.
    // Keep their warp control uniform; KV packing still needs a warp guard.
    const bool valid_q_warp = !RequestGrouped ||
        (kv_lane < Pack && (WARP_Q > 1 || FullQ || warp_q_idx * WARP_Q < group.valid_q));
    bool valid_query = valid_q_warp;
    int warp_group_id = warp_idx / 8;

    uint32_t q_idx = scheduler.current_q_idx;
    uint32_t query_length;
    uint32_t q_stage_valid = RequestGrouped ? group.valid_q : kNextN; // A partial request group has fewer live queries.
    ElementLogits* query_logits;
    uint32_t kv_idx_base;
    uint32_t kv_idx_array[ActiveStages];
    uint32_t prefetched_q_idx = 0;
    uint32_t smem_pipe_read_q = 0, smem_pipe_read_kv = 0;
    uint32_t smem_pipe_write_q = 0, smem_pipe_write_kv = 0;

    const auto table_row_offset = [&](uint32_t row) {
        return row * static_cast<TableOffset>(params.block_table_stride);
    };
    auto load_q_g2s = [&](uint32_t q_idx) {
        // gmem rows per token are the real heads only (BLOCK_N counts the padded heads)
        const uint64_t q_offset = static_cast<uint64_t>(q_idx) * (RequestGrouped ? 1 : kNextN) * kNumHeads;
        tBgB.data() = tQgQ.data() + q_offset * kHeadDim;
        copy_aiu(gmem_tiled_copy_B, tBgB(_,_,_,0), tBsB(_,_,_,smem_pipe_write_q), warp_idx);
        if constexpr (kScaleMode == deep_gemm::kScaleModeWeights) {
            tSFBgSFB.data() = tSFQgSFQ.data() + q_offset;
            copy_aiu(gmem_tiled_copy_SFB, tSFBgSFB(_,_,_,0), tSFBsSFB(_,_,_,smem_pipe_write_q), warp_idx);
        }
        if (thread_print) {
            printf("  copy_q q_idx = %u, q_offset = %llu, stage = %u\n", q_idx,
                   static_cast<unsigned long long>(q_offset), smem_pipe_write_q);
        }
        smem_pipe_write_q = (smem_pipe_write_q + 1) % kNumQStages;
    };

    auto load_kv_g2s = [&](uint32_t q_idx, uint32_t kv_idx) {
        if constexpr (RequestGrouped) q_idx = group.table_row;
        const uint32_t packed_write_stage = smem_pipe_write_kv * Pack + kv_lane;
        int issue_warp = Pack > 1 ? local_warp_idx % (QueryWarps * WarpOnM) : local_warp_idx;
        // Use the copy traits for full tiles, including the 810E linear-scale descriptor.
        if constexpr (PAGE_KV >= BLOCK_KV) {
            const uint32_t token = kv_idx * BLOCK_KV;
            const uint32_t row_in_page = token % PAGE_KV;
            auto kv_offset = __ldg(params.block_table + table_row_offset(q_idx) + token / PAGE_KV);
            tAgA.data() = tKgK.data() + kv_offset * params.kv_cache_stride_bytes + static_cast<uint64_t>(row_in_page) * BLOCK_K;
            // Split the value/scale AIU copies across warps 0/1 only when the group
            // has >= 2 warps; otherwise warp 0 issues both (as fp4's SPLIT_AIU)
            constexpr bool SPLIT_AIU = (WarpOnGroup >= 2);
            if constexpr (kDirectScale || !kHasKVScale) {
                copy_aiu(gmem_tiled_copy_A, tAgA(_,_,_,0), tAsA(_,_,_,packed_write_stage), issue_warp);
            } else {
                tSFAgSFA.data() = tSFKgSFK.data() + kv_offset * params.kv_cache_stride_bytes / 4 + row_in_page;
                copy_aiu<SPLIT_AIU>(gmem_tiled_copy_A, tAgA(_,_,_,0), tAsA(_,_,_,packed_write_stage),
                    gmem_tiled_copy_SFA, tSFAgSFA(_,_,_,0), tSFAsSFA(_,_,_,packed_write_stage), issue_warp);
            }
            if (thread_print) {
                printf("  copy_k q_idx = %d, kv_idx = %d, kv_offset = %d, wg = %d, stage = %d\n", q_idx, kv_idx, kv_offset, warp_group_idx, smem_pipe_write_kv);
            }
        } else {
            // Each copy starts at the first key in a physical page.
            static_assert(BLOCK_KV % PAGE_KV == 0);
            constexpr uint32_t kCopyRows = PAGE_KV;
            using ChunkKV = cutlass::gemm::config::DefaultGemm_AIU_Operand<
                ArchTag, ElementQK, false, Int<kCopyRows>, Int<BLOCK_K>, false>;
            using ChunkSF = cutlass::gemm::config::DefaultGemm_AIU_Operand<
                ArchTag, float, false, _1, Int<kCopyRows>, false, 0, false>;
            using ChunkKVCopy = typename ChunkKV::CopyInst;
            using ChunkSFCopy = typename ChunkSF::CopyInst;
            const uint32_t context_len = scheduler.context_len(q_idx);
            const uint32_t first_page = kv_idx * BLOCK_KV / PAGE_KV;
            CUTE_UNROLL
            for (uint32_t row = 0; row < BLOCK_KV; row += kCopyRows) {
                const uint32_t token = kv_idx * BLOCK_KV + row;
                const bool valid_page = token < context_len;
                const uint32_t logical_page = valid_page ? token / PAGE_KV : first_page;
                const uint32_t physical_page = __ldg(params.block_table + table_row_offset(q_idx) + logical_page);
                cute::AiuDesc kv_desc;
                kv_desc.template init<ElementQK, false, kCopyRows, BLOCK_K>(
                    nullptr, kCopyRows, BLOCK_K, StrideAB{});
                if (issue_warp == 0 && lane_idx == 0) {
                    auto src = reinterpret_cast<const ElementQK*>(
                        reinterpret_cast<const uint8_t*>(params.ptr_k) + physical_page * params.kv_cache_stride_bytes * sizeof(ElementQK));
                    CUTE_UNROLL
                    for (int k = 0; k < BLOCK_K; k += ChunkKV::CUBE_W) {
                        auto dst_k = shared_storage.smem_k.data() + SmemLayoutA{}(make_coord(row, k, packed_write_stage, warp_group_idx));
                        ChunkKVCopy::copy(dst_k, src, kv_desc, k, 0, 0);
                    }
                }
                if constexpr (!kHasKVScale)
                    continue;
                cute::AiuDesc sf_desc;
                sf_desc.template init<float, false, 1, kCopyRows>(
                    nullptr, 1, kCopyRows, Stride<Int<kCopyRows>, _1>{});
                constexpr uint32_t kScaleWarp = WarpOnGroup >= 2 ? 1 : 0;
                if (issue_warp == kScaleWarp && lane_idx == 0) {
                    auto dst = shared_storage.smem_k_scales.data() + SmemLayoutSFA{}(make_coord(0, row, packed_write_stage, warp_group_idx));
                    auto src = reinterpret_cast<const float*>(
                        reinterpret_cast<const uint8_t*>(params.k_scales) + physical_page * params.kv_cache_stride_bytes);
                    CUTE_UNROLL
                    for (int k = 0; k < kCopyRows; k += ChunkSF::CUBE_W)
                        ChunkSFCopy::copy(dst + k, src, sf_desc, k, 0, 0);
                }
            }
        }
    };

    auto load_q_s2r = [&]() {
        if constexpr (Pack > 1) {
            auto remapped_q_copy = smem_tiled_copy_B.get_thread_slice(
                (warp_q_idx * WarpOnM + warp_m_idx) * 32);
            auto remapped_q = remapped_q_copy.partition_S(make_mix_tensor_like(sB));
            copy(smem_tiled_copy_B, remapped_q(_,_,_,smem_pipe_read_q), tCrB_copy_view);
        } else {
            copy(smem_tiled_copy_B, tCsB(_,_,_,smem_pipe_read_q), tCrB_copy_view);
        }
        if (thread_print) {
            printf("    copy q to vreg, q_stage_idx = %d,\n", smem_pipe_read_q);
        }

        if constexpr (kScaleMode == deep_gemm::kScaleModeWeights) {
            // Q state must refresh even if the preceding query's final KV warp was masked.
            if (valid_q_warp) {
                deep_gemm::load_weights_from_smem_ld_shared<ElementWeights, ElementLogits, WARP_N>(
                    sSFB(_,_,smem_pipe_read_q), weights, lane_idx, warp_q_idx);
            }
        }
        if constexpr (kScaleMode == deep_gemm::kScaleModeQHead) {
            #pragma unroll
            for (uint32_t j = 0; j < 4; ++j) {
                const uint32_t column = 4 * j + lane_idx % 4;
                const uint32_t local_q = column / kNumHeads;
                const uint32_t head = column % kNumHeads;
                const uint32_t token = q_idx * kNextN + min(warp_q_idx * WARP_Q + local_q, kNextN - 1);
                q_head_scales[j] = __ldg(params.weights + token * kNumHeads + head);
            }
        } else if constexpr (kIsFP8H8) {
            // Query state is invariant across its KV tiles. Refresh it together
            // with Q so persistent request switches and graph replay stay live.
            const uint32_t query = warp_q_idx * WARP_Q + (lane_idx % 4) / 2;
            const bool live = query < q_stage_valid;
            const uint32_t row = q_idx * (RequestGrouped ? 1 : kNextN) + (live ? query : 0);
            query_length = live ? __ldg(params.context_lens + row) : 0;
            query_logits = params.logits + row * params.logits_stride;
        }
        if constexpr (MaskCurrentQuery)
            query_length = valid_q_warp ? __ldg(params.context_lens + q_idx + warp_q_idx) : 0;
        smem_pipe_read_q = (smem_pipe_read_q + 1) % kNumQStages;
    };

    auto load_next_qk_g2s = [&](bool load_q) {
        uint32_t q_idx = group.source_q, kv_idx_base = scheduler.end_kv_idx, num_kv;
        if constexpr (!RequestGrouped) q_idx = scheduler.end_q_idx;
        if (scheduler.fetch_next_task(q_idx, kv_idx_base, num_kv)) {
            if (load_q) load_q_g2s(q_idx);
            uint32_t actual_kv = kv_idx_base + warp_group_idx + kv_lane * kNumMathWarpGroups;
            if constexpr (CustomQueries) actual_kv = scheduler.map_kv(actual_kv, q_idx);
            if (valid_q_warp && actual_kv < num_kv)
                load_kv_g2s(q_idx, actual_kv);
        }
        if constexpr (!LinearKV)
            kv_idx_array[smem_pipe_write_kv] = kv_idx_base;
        smem_pipe_write_kv = (smem_pipe_write_kv + 1) % ActiveStages;
        if (thread_print) printf("cp_async commit, write_stage = %d\n", smem_pipe_write_kv);
        cp_async_fence();
    };

    static constexpr uint32_t kMmaIterM = MmaIterM{};
    float scale_kv_array[kMmaIterM * 2]{};
    float pending_partial[kMmaIterM * 2];
    uint32_t pending_q = 0, pending_kv = 0;

    auto load_kv_scale_s2r = [&]() {
        if constexpr ((RequestGrouped && !FullQ) || MaskCurrentQuery)
            if (!valid_query) return;
        if constexpr (kDirectScale) {
            // Each lane guards the scale page for its own query.
            const uint32_t key_base = (kv_idx_base + warp_group_idx + kv_lane * kNumMathWarpGroups) * BLOCK_KV + warp_offset;
            if (key_base < query_length) {
                const uint32_t page = __ldg(params.block_table + table_row_offset(RequestGrouped ? group.table_row : q_idx) + key_base / PAGE_KV);
                const auto* scales = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(params.k_scales)
                    + page * params.kv_cache_stride_bytes) + key_base % PAGE_KV;
                #pragma unroll
                for (int m = 0; m < kMmaIterM; ++m)
                    scale_kv_array[m] = __ldg(scales + m * InstM + v_offset_mine);
            }
            return;
        }
        float * smem_kv_scales = sSFA(_,_,smem_pipe_read_kv * Pack + kv_lane).data().get();
        for (int m = 0; m < kMmaIterM; m++) {
            uint32_t mma_offset = m * InstM;
            if constexpr (kScaleMode == deep_gemm::kScaleModeQHead || kWq4 || kIsFP8H8) {
                // Each lane loads the scale for the KV row it writes.
                scale_kv_array[m] = deep_gemm::tix::ld_shared(smem_kv_scales + warp_offset + mma_offset + v_offset_mine);
                if constexpr (kScaleMode != deep_gemm::kScaleModeWeights) {
                    scale_kv_array[m] *= kInvSqrtHeadDim;
                }
            } else {
                scale_kv_array[m * 2    ] = deep_gemm::tix::ld_shared(smem_kv_scales + warp_offset + mma_offset + v_0_offset);
                scale_kv_array[m * 2 + 1] = deep_gemm::tix::ld_shared(smem_kv_scales + warp_offset + mma_offset + v_1_offset);
                if constexpr (kScaleMode != deep_gemm::kScaleModeWeights) {
                    scale_kv_array[m * 2    ] *= kInvSqrtHeadDim;
                    scale_kv_array[m * 2 + 1] *= kInvSqrtHeadDim;
                }
            }
        }
    };

    // Reduce over heads, scale by per-row KV scale and store logits
    auto epilogue = [&](uint32_t q_idx, uint32_t kv_idx) {
        if constexpr ((RequestGrouped && !FullQ) || MaskCurrentQuery)
            if (!valid_query) return;
        static constexpr uint32_t kNumAccumPerMma = 8;
        CUTE_STATIC_ASSERT(kMMANumHeads % 16 == 0);
        CUTE_STATIC_ASSERT(WARP_Q == 1 || WARP_Q == 2 || WARP_Q == 4);
        for (int m = 0; m < kMmaIterM; m++) {
            uint32_t mma_offset = m * InstM;
            float scale_kv_0, scale_kv_1;
            if constexpr (kScaleMode != deep_gemm::kScaleModeQHead && !kWq4 && !kIsFP8H8) {
                scale_kv_0 = scale_kv_array[m * 2];
                scale_kv_1 = scale_kv_array[m * 2 + 1];
            }

            if constexpr (kScaleMode == deep_gemm::kScaleModeQHead) {
                CUTE_STATIC_ASSERT(MmaIterN{} == 1);
                CUTE_STATIC_ASSERT(cute::is_same_v<ElementLogits, __ppu_bfloat16>);
                float totals[2];
                deep_gemm::int8_avg_head_sum<kNumHeads>(accum, m, q_head_scales, lane_idx, totals);
                #pragma unroll
                for (int t = 0; t < (kNumHeads == 4 ? 2 : 1); ++t) {
                    const uint32_t local_q = 2 * t + (lane_idx % 4) / 2;
                    const uint32_t token = warp_q_idx * WARP_Q + local_q;
                    if (token < kNextN) {
                        const auto row = (q_idx * kNextN + token) * params.logits_stride;
                        const uint32_t col = kv_idx * BLOCK_KV + warp_offset + mma_offset + v_offset_mine;
                        params.logits[row + col] = static_cast<ElementLogits>(totals[t] * scale_kv_array[m]);
                    }
                }
            } else if constexpr (kIsFP8H8) {
                CUTE_STATIC_ASSERT(MmaIterN{} == 1);
                const float value = deep_gemm::float_epilogue_reduce_weights_h8_output<true>(accum, m, weights, lane_idx);
                const uint32_t key = kv_idx * BLOCK_KV + warp_offset + mma_offset + v_offset_mine;
                if (key < query_length)
                    query_logits[key] = value * scale_kv_array[m];
            } else if constexpr (kWq4 && kScaleMode == deep_gemm::kScaleModeUnity) {
                const float scale = kHasKVScale ? scale_kv_array[m] : kInvSqrtHeadDim;
                // 4-head avg epilogue, parity split as the non-paged kernel: each lane
                // stores its own parity's kv row; the token guard skips pad tokens
                static constexpr int kQPerLane = 2;
                CUTE_STATIC_ASSERT(MmaIterN{} == 1);
                const uint32_t lane_in_quad = lane_idx % 4;
                #pragma unroll
                for (int t = 0; t < kQPerLane; ++t) {
                    if constexpr (cute::is_same_v<ElementLogits, float>) {
                        float sums[kQPerLane][2];
                        deep_gemm::float_epilogue_reduce_wq4(accum, m, sums);
                        const float recv = __shfl_xor_sync(0xffffffffu, sums[t][r_mine ^ 1], 1);
                        const float total = sums[t][r_mine] + recv;
                        const uint32_t token = warp_q_idx * WARP_Q + 2 * t + lane_in_quad / 2;
                        if (token < kNextN) {
                            auto kv_offset = (q_idx * kNextN + token) * params.logits_stride + kv_idx * BLOCK_KV;
                            params.logits[kv_offset + warp_offset + mma_offset + v_offset_mine] = total * scale;
                        }
                    } else {
                        // BF16: cvt relu-packs the two rows of one head (lo = v_0,
                        // hi = v_1), hadd2 sums the lane's two heads
                        uint32_t pa, pb;
                        pa = deep_gemm::tix::cvt_rte_bf16x2_f32_relu(accum(4 * t + 2, m, 0), accum(4 * t + 0, m, 0));
                        pb = deep_gemm::tix::cvt_rte_bf16x2_f32_relu(accum(4 * t + 3, m, 0), accum(4 * t + 1, m, 0));
                        const __ppu_bfloat162 partial = __hadd2(reinterpret_cast<__ppu_bfloat162&>(pa),
                                                                reinterpret_cast<__ppu_bfloat162&>(pb));
                        const uint32_t recv = __shfl_xor_sync(0xffffffffu, reinterpret_cast<const uint32_t&>(partial), 1);
                        const __ppu_bfloat162 total2 = __hadd2(partial, reinterpret_cast<const __ppu_bfloat162&>(recv));
                        const __ppu_bfloat16 total = r_mine ? DG_HIGH2BF16(total2) : DG_LOW2BF16(total2);
                        const uint32_t token = warp_q_idx * WARP_Q + 2 * t + lane_in_quad / 2;
                        if (token < kNextN) {
                            auto kv_offset = (q_idx * kNextN + token) * params.logits_stride + kv_idx * BLOCK_KV;
                            params.logits[kv_offset + warp_offset + mma_offset + v_offset_mine] =
                                __hmul(total, (__ppu_bfloat16)scale);
                        }
                    }
                }
            } else if constexpr (cute::is_same_v<ElementLogits, float>) {
                CUTE_STATIC_ASSERT(kNumHeads == kMMANumHeads);
                // Float epilogue: reduce over heads, scale by per-row KV scale and store
                float v_0, v_1;
                if constexpr (kScaleMode == deep_gemm::kScaleModeWeights) {
                    deep_gemm::float_epilogue_reduce_weights(accum, m, weights, v_0, v_1);
                } else {
                    deep_gemm::float_epilogue_reduce_avg(accum, m, v_0, v_1);
                }

                // Inter-thread reduction
                deep_gemm::shfl_xor_reduce_2(v_0, v_1);

                // Store into the global memory
                // NOTES: we have redundant writes here, consider more carefully
                auto kv_offset = ((RequestGrouped ? q_idx : q_idx * kNextN) + warp_q_idx)
                    * params.logits_stride + kv_idx * BLOCK_KV;
                if (valid_query) {
                    params.logits[kv_offset + warp_offset + mma_offset + v_0_offset] = v_0 * scale_kv_0;
                    params.logits[kv_offset + warp_offset + mma_offset + v_1_offset] = v_1 * scale_kv_1;
                }
            } else {
                // BF16 vectorized epilogue (unpadded layout; 4-head padding is avg-only)
                CUTE_STATIC_ASSERT(kNumHeads == kMMANumHeads);
                constexpr int kTotalTransforms = 4 * (kMMANumHeads / InstN);
                __ppu_bfloat162 sum_0 = {0, 0}, sum_1 = {0, 0};
                uint32_t cvt_buf[kTotalTransforms];

                // cvt phase: issue all ppu.cvt.rtte.bf16x2.f32.relu
                deep_gemm::cvt_accum_to_bf16x2_buf<kTotalTransforms>(accum, m, cvt_buf);
                __ppu_sched_bound();
                // fma2 phase: issue all __hfma2
                deep_gemm::fma2_phase_weights<kTotalTransforms>(cvt_buf, weights, sum_0, sum_1);
                const auto columns = deep_gemm::sum_bf16_head_pairs(sum_0, sum_1);
                const __ppu_bfloat162 kv_scale = {(__ppu_bfloat16)scale_kv_0, (__ppu_bfloat16)scale_kv_1};
                const auto packed = deep_gemm::shfl_xor_reduce_bf16x2(__hmul2(columns, kv_scale));

                // Store into the global memory
                auto kv_offset = (q_idx * kNextN + warp_q_idx) * params.logits_stride + kv_idx * BLOCK_KV;
                params.logits[kv_offset + warp_offset + mma_offset + v_0_offset] = DG_LOW2BF16(packed);
                params.logits[kv_offset + warp_offset + mma_offset + v_1_offset] = DG_HIGH2BF16(packed);
            }
        }
    };
    // Finish the previous tile after the next tile's first MMA. Cache the
    // weighted lane-local sums so changing requests cannot change its weights.
    auto prepare_partial = [&]() {
        if constexpr (UsePipeline) {
            if constexpr (RequestGrouped && !FullQ)
                if (!valid_query) return;
            #pragma unroll
            for (int m = 0; m < kMmaIterM; ++m) {
                deep_gemm::float_epilogue_reduce_weights(
                    accum, m, weights, pending_partial[2 * m], pending_partial[2 * m + 1]);
            }
        }
    };
    auto finish_partial = [&]() {
        if constexpr (UsePipeline) {
            if constexpr (RequestGrouped && !FullQ)
                if (!valid_query) return;
            const auto base = ((RequestGrouped ? pending_q : pending_q * kNextN) + warp_q_idx) * params.logits_stride
                + pending_kv * BLOCK_KV + warp_offset;
            #pragma unroll
            for (int m = 0; m < kMmaIterM; ++m) {
                float v_0 = pending_partial[2 * m];
                float v_1 = pending_partial[2 * m + 1];
                deep_gemm::shfl_xor_reduce_2(v_0, v_1);
                if (valid_query) {
                    params.logits[base + m * InstM + v_0_offset] = v_0 * scale_kv_array[2 * m];
                    params.logits[base + m * InstM + v_1_offset] = v_1 * scale_kv_array[2 * m + 1];
                }
            }
        }
    };

    // load qk
    for (int i = 0; i < (ActiveStages == 1 ? 1 : ActiveStages - 1); i++) {
        load_next_qk_g2s(i == 0);
    }
    if constexpr (LinearKV)
        kv_idx_base = begin;
    else
        kv_idx_base = kv_idx_array[0];
    // wait AIU Q and first K
    cp_async_wait<(ActiveStages > 1 ? ActiveStages - 2 : 0)>();
    __syncthreads();

    deep_gemm::warp_interleave_start<WarpInterleaving>(warp_group_id, MaxThreadsPerBlock);

    auto handle_q_change = [&]() {
        const uint32_t next_q_idx = [&]() {
            if constexpr (RequestGrouped) return q_idx + 1;
            else return scheduler.next_q_idx(q_idx);
        }();
        prefetched_q_idx = next_q_idx;
        if constexpr (kNumQStages == 1) {
            load_q_s2r();
            // Only a next-Q prefetch can overwrite the single Q buffer within a task.
            if constexpr (!RequestGrouped) __syncthreads();
        }
        if (scheduler.exist_q_idx(next_q_idx))
            load_q_g2s(next_q_idx);
        cp_async_fence();
        if constexpr (kNumQStages > 1)
            load_q_s2r();
    };

    // Make `first` a compile-time constant via cute::true_type / cute::false_type
    // so the compiler can fold the first-iteration branch and avoid the runtime
    // check on the first iteration.
    // Rotate packed queries or packed KV at compile time. Each stage
    // occupies Pack slots, so the ring wraps at ActiveStages.
    static constexpr bool kStaticPipeline = (kIsFP8H8 || Pack > 1) && ActiveStages == 3;
    auto mainloop = [&](auto first_ic, auto stage_ic) {
        constexpr bool first = decltype(first_ic)::value;
        if constexpr (kStaticPipeline) {
            constexpr int stage = decltype(stage_ic)::value;
            smem_pipe_read_kv = stage;
            smem_pipe_write_kv = (stage + ActiveStages - 1) % ActiveStages;
        }
        if (thread_print) {
            printf("q_idx = %d, kv_idx_base = %d, wg = %d, read_stage = %d\n", q_idx, kv_idx_base, warp_group_idx, smem_pipe_read_kv);
        }

        deep_gemm::warp_interleave_sync<WarpInterleaving>(warp_group_id, MaxThreadsPerBlock);

        // A grouped task keeps the same Q for its entire KV range.
        if constexpr (first) {
            handle_q_change();
        } else if (!RequestGrouped && kv_idx_base == 0) {
            handle_q_change();
        }

        // Issue next KV load (overlap with current compute)
        if constexpr (ActiveStages > 1) load_next_qk_g2s(false);

        // s2r KV + compute GEMM from current read stage
        constexpr int K_BLOCK_MAX = size<2>(tCrA);
        uint32_t actual_kv = kv_idx_base + warp_group_idx + kv_lane * kNumMathWarpGroups;
        if constexpr (CustomQueries) actual_kv = scheduler.map_kv(actual_kv, q_idx);
        valid_query = valid_q_warp && (Pack == 1 || actual_kv < scheduler.current_num_kv);
        if constexpr (MaskCurrentQuery)
            valid_query &= actual_kv * BLOCK_KV + warp_offset < query_length;
        if constexpr (ActiveStages == 1) {
            // Retain current operands in registers before reusing the shared stage.
            load_kv_scale_s2r();
            for_each(make_int_sequence<K_BLOCK_MAX>{}, [&](auto k_block) {
                copy(smem_tiled_copy_A, tCsA(_,_,k_block,smem_pipe_read_kv * Pack + kv_lane), tCrA_copy_view(_,_,k_block));
            });
            __syncthreads();
            load_next_qk_g2s(false);
        }
        for_each(make_int_sequence<K_BLOCK_MAX>{}, [&](auto k_block) {
            if (!MaskCurrentQuery || valid_query) {
                if constexpr (ActiveStages > 1)
                    copy(smem_tiled_copy_A, tCsA(_,_,k_block,smem_pipe_read_kv * Pack + kv_lane), tCrA_copy_view(_,_,k_block));
                cute::gemm(tiled_mma, accum, tCrA(_,_,k_block), tCrB(_,_,k_block), accum);
            }
            if constexpr (UsePipeline && !first && decltype(k_block)::value == 0)
                finish_partial();
        });

        deep_gemm::warp_interleave_arrive<WarpInterleaving>(warp_group_id, MaxThreadsPerBlock);

        if constexpr (ActiveStages > 1 && kHasKVScale) load_kv_scale_s2r();
        if constexpr (UsePipeline) {
            prepare_partial();
            pending_q = q_idx;
            pending_kv = actual_kv;
        } else {
            epilogue(q_idx, actual_kv);
        }

        cp_async_wait<(ActiveStages > 1 ? ActiveStages - 2 : 0)>();
        if constexpr (!WarpInterleaving) {
            __syncthreads();
        }
        // move to next kv_block
        smem_pipe_read_kv = (smem_pipe_read_kv + 1) % ActiveStages;
        if constexpr (LinearKV)
            kv_idx_base = __shfl_sync(0xffffffffu, kv_idx_base + kNumMathWarpGroups * Pack, 0);
        else
            kv_idx_base = kv_idx_array[smem_pipe_read_kv];
        if constexpr (!RequestGrouped)
            if (kv_idx_base == 0) q_idx = prefetched_q_idx;

        clear(accum);
    };

    // Preserve a separate first-iteration block for full-Q software pipelining.
    if (!(UsePipeline && FullQ) || !scheduler.is_last_task(q_idx, kv_idx_base))
        mainloop(cute::true_type{}, cute::Int<0>{});
    if constexpr (kStaticPipeline) {
        while (!scheduler.is_last_task(q_idx, kv_idx_base)) {
            mainloop(cute::false_type{}, cute::Int<1>{});
            if (scheduler.is_last_task(q_idx, kv_idx_base)) break;
            mainloop(cute::false_type{}, cute::Int<2>{});
            if (scheduler.is_last_task(q_idx, kv_idx_base)) break;
            mainloop(cute::false_type{}, cute::Int<0>{});
        }
    } else {
        while (!scheduler.is_last_task(q_idx, kv_idx_base))
            mainloop(cute::false_type{}, cute::Int<0>{});
    }
    if constexpr (UsePipeline) finish_partial();

    deep_gemm::warp_interleave_end<WarpInterleaving>(warp_group_id, MaxThreadsPerBlock);

    cp_async_wait<0>();
    __syncthreads();

  }

};

template <typename Q, typename Acc, typename Out, typename W, uint32_t BQ, uint32_t H,
          uint32_t D, uint32_t Page, uint32_t Split, uint32_t BK, uint32_t WK,
          uint32_t SQ, uint32_t SK, bool SplitM, uint32_t Scale,
          bool DirectScale = false, bool HasKVScale = true, typename TableOffset = uint32_t>
using PPU0015_IndependentPagedMqaLogitsFP8 = PPU0010_PagedMqaLogits<
    Q, Acc, Out, W, BQ, H, D, Page, Split, BK, WK, SQ, SK, SplitM, Scale,
    DirectScale, HasKVScale, TableOffset, false, false, 1, 1, 0,
    deep_gemm::PagedMqaGridScheduler<BK, Split / BK>>;

template <typename Q, typename Acc, typename Out, typename W, uint32_t BQ, uint32_t H,
          uint32_t D, uint32_t Page, uint32_t Split, uint32_t BK, uint32_t WK,
          uint32_t SQ, uint32_t SK, bool SplitM, uint32_t Scale,
          uint32_t WorkersPerCU, bool PipelineEpilogue, bool DirectScale = false, uint32_t MaxKVPack = BQ,
          typename TableOffset = uint32_t, uint32_t MathSplit = Split, uint32_t WorkerStride = 1>
class PPU0015_GroupedPagedMqaLogitsFP8 {
    // Reuse continuous Q traversal for complete cooperative KV tiles.
    static constexpr bool kContinuousQ = BQ == 1 && MathSplit == Split && Split > BK;
    using Kernel = PPU0010_PagedMqaLogits<Q, Acc, Out, W, BQ, H, D, Page, MathSplit, BK, WK * MathSplit / Split,
                                    SQ, SK, SplitM, Scale, DirectScale, true, TableOffset, PipelineEpilogue, !kContinuousQ, MaxKVPack,
                                    WorkerStride, kContinuousQ ? WorkersPerCU : 0>;
public:
    using Params = typename Kernel::Params;
    static constexpr int SharedStorageSize = Kernel::SharedStorageSize;
    static constexpr int MaxThreadsPerBlock = Kernel::MaxThreadsPerBlock;
    static constexpr int MinBlocksPerMultiprocessor = WorkersPerCU;
    CUTLASS_DEVICE void operator()(Params const& p, char* smem) {
        if constexpr (kContinuousQ) {
            Kernel{}(p, smem);
        } else {
            deep_gemm::FP8GroupedPagedScheduler<BQ, Split, BK, WorkersPerCU, Kernel::WARP_Q, MaxKVPack, WorkerStride> scheduler{
                reinterpret_cast<const deep_gemm::FP4VarlenCTAStart*>(p.schedule_meta),
                p.indices, p.context_lens, p.batch_size};
            Kernel op;
            auto run = [&](deep_gemm::FP4VarlenQBlock q, uint32_t begin, uint32_t end) {
                const uint32_t query_warps = (q.valid_q + Kernel::WARP_Q - 1) / Kernel::WARP_Q;
                if (q.valid_q == BQ)
                    op.template run_task<true, BQ>(p, smem, q, begin, end);
                else if (query_warps == 1)
                    op.template run_task<false, Kernel::WARP_Q>(p, smem, q, begin, end);
                else if (query_warps == 2)
                    op.template run_task<false, (BQ < 2 * Kernel::WARP_Q ? BQ : 2 * Kernel::WARP_Q)>(p, smem, q, begin, end);
                else
                    op.template run_task<false, BQ>(p, smem, q, begin, end);
            };
            // Keep one compute call site for FP8 software pipelining.
            scheduler.template for_each_task<false>(run, run);
        }
    }
};

} // namespace cutlass::gemm::kernel
