#pragma once
#include <deep_gemm/common/api_builtin.cuh>
#include <deep_gemm/tix/ld_st.cuh>
#include <deep_gemm/tix/utils.cuh>
#include <deep_gemm/impls/sparse_mqa_logits_layout.cuh>
#include <deep_gemm/impls/mqa_logits_utils.cuh>

namespace cutlass::gemm::kernel {

namespace SML = deep_gemm::sparse_mqa_logits;

// ============================================================================
// FP4 Sparse MQA Logits Kernel (DeepSeek V4.1 DSA indexer, contiguous and paged KV)
// ============================================================================
// When kIndependent is set, each warp reads two adjacent physical block IDs
// for one query directly. Otherwise the kernel consumes the metadata produced by the sparse metadata kernel: one
// ScheduleEntry per (Q-pair, 128-token KV tile) work unit, one column per
// schedule slot (num_cu x tb_per_cu resident CTAs). Persistent CTA loop:
//   for each wave: entry = schedule[wave * kNumSlots + blockIdx.x]
//     load Q (2 tokens x 32 heads packed fp4) + q_sf + weights once (AIU copy)
//     for each kv_split in the entry: gather the split's SPARSE_BLOCK_KV-token
//     blocks from the KV pool by physical block id (one AIU copy per block —
//     the AIU writer and the tc02.ldmatrix.swzl reader share the same hardware
//     smem swizzle, so manual row-major writes are NOT readable back correctly),
//     MMA (A=KV, B=Q), ReLU + weighted-sum epilogue, and write each bf16 logit
//     to its compressed column (slot_base + slot_offset) * sparse_block_kv +
//     token_in_block.
// Split metadata (slot bases / offsets) is read straight from global by the
// consuming threads. The original path uses a three-stage asynchronous ring;
// calibrated block8 shapes use threaded 16B gathers for paged and contiguous KV.
// The generic path uses a whole-tile AIU copy for full contiguous splits and
// per-block gathers otherwise.
// ============================================================================
template <typename ElementQK, typename ElementAcc, typename ElementLogits, typename ElementWeights,
          int BLOCK_QH, int BLOCK_KV, int WARP_QH, int WARP_KV, int kNumQStages, int kNumKVStages,
          uint32_t SPARSE_BLOCK_KV, uint32_t kNumSlots, bool kIsPaged = false, uint32_t PAGE_KV = 0,
          bool kOptimizedPaged = false, bool kCompactGather = false, bool kMayGatherRows = false,
          bool kTightLayout = false, uint32_t kPoolStages = 0, bool kIndependent = false>
class PPUSparseMqaLogitsFP4 {
public:
    static_assert(cute::is_same_v<ElementQK, uint8_t>, "FP4 sparse MQA logits requires uint8_t ElementQK");
    static_assert(SPARSE_BLOCK_KV == 8 or SPARSE_BLOCK_KV == 16, "Invalid sparse block size");
    static_assert(BLOCK_KV == deep_gemm::sparse_mqa_logits::kSplitKV, "BLOCK_KV must equal one split");
    static_assert(not kIsPaged or (PAGE_KV > 0 and PAGE_KV % SPARSE_BLOCK_KV == 0), "Invalid page shape");

    static constexpr int kNumHeads = SML::kNumHeads;            // 32
    static constexpr int kHeadDim = 64;                          // packed (128 / 2)
    static constexpr int kNumKVBlocksPerSplit = SML::kSplitKV / SPARSE_BLOCK_KV;

    static constexpr int BLOCK_M = BLOCK_KV;
    static constexpr int BLOCK_N = BLOCK_QH;
    static constexpr int BLOCK_K = kHeadDim;                     // 64 (packed)
    static constexpr int WARP_M = WARP_KV;
    static constexpr int WARP_N = WARP_QH;
    static constexpr int BLOCK_Q = BLOCK_QH / kNumHeads;         // 2
    static constexpr int WARP_Q = WARP_QH / kNumHeads;           // 1

    using TileShape = Shape<Int<BLOCK_M>, Int<BLOCK_N>, Int<BLOCK_K>>;
    static constexpr int WarpOnM = BLOCK_M / WARP_M;
    static constexpr int WarpOnN = BLOCK_N / WARP_N;

    // MMA: F32F4F4F32 (16x16x64)
    using MmaInst = PPU0015_16x16x64_F32F4F4F32_TN;
    using MmaK_type = _32;

    static constexpr int InstM = 16;
    static constexpr int InstN = 16;
    static constexpr int MmaIterM = WARP_M / InstM;
    static constexpr int MmaIterN = WARP_N / InstN;
    using PermutationMNK =
        Tile<Layout<Shape<Int<InstM>, Int<WarpOnM>, Int<MmaIterM>>, Stride<_1, Int<WARP_M>, Int<InstM>>>,
             Layout<Shape<Int<InstN>, Int<WarpOnN>, Int<MmaIterN>>, Stride<_1, Int<WARP_N>, Int<InstN>>>, MmaK_type>;
    using TiledMma = TiledMMA<MMA_Atom<MmaInst>, Layout<Shape<Int<WarpOnM>, Int<WarpOnN>, _1>>, PermutationMNK>;

    static constexpr int NumThreadsPerCTA = size(TiledMma{});
    static constexpr int MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMma{}));
    static_assert(!kOptimizedPaged || (kIsPaged && (PAGE_KV == 64 || PAGE_KV == 128) &&
                                       SPARSE_BLOCK_KV == 8 && NumThreadsPerCTA == 256));
    // The same 8x64 byte swizzle applies to contiguous K and a block inside a page.
    static constexpr bool kThreadedGather = kOptimizedPaged ||
        (!kIsPaged && SPARSE_BLOCK_KV == 8 && NumThreadsPerCTA == 256);
    static_assert(kNumKVStages == 3 || (kOptimizedPaged && kNumKVStages == 2), "Invalid KV pipeline depth");
    static constexpr bool WarpInterleaving = NumThreadsPerCTA == 512;
    static_assert((NumThreadsPerCTA == 256 || NumThreadsPerCTA == 512) && 32 + BLOCK_M <= 256,
                  "KV/SF pipeline producers must fit in warp group 0");

    // AIU operands for Q (B operand; KV uses per-block AIU gather)
    using DefaultOperandB =
        cutlass::gemm::config::DefaultGemm_AIU_Operand<cutlass::arch::PPU0015, ElementQK, false, Int<BLOCK_N>, Int<BLOCK_K>, true>;
    using SmemLayoutAtomB = typename DefaultOperandB::SmemLayoutAtom;
    using SmemCopyAtomB = typename DefaultOperandB::SmemCopyAtom;
    using GmemTiledCopyB = typename DefaultOperandB::GmemTiledCopy;
    using SmemLayoutB =
        decltype(tile_to_shape(SmemLayoutAtomB{}, Shape<Int<BLOCK_N>, Int<BLOCK_K>, Int<kNumQStages>>{}));

    // Use the dense KV layout and hardware swizzle.
    using DefaultOperandA =
        cutlass::gemm::config::DefaultGemm_AIU_Operand<cutlass::arch::PPU0015, ElementQK, false, Int<BLOCK_M>, Int<BLOCK_K>, false>;
    using SmemLayoutAtomA = typename DefaultOperandA::SmemLayoutAtom;
    using SmemCopyAtomA = typename DefaultOperandA::SmemCopyAtom;
    using SmemLayoutA =
        decltype(tile_to_shape(SmemLayoutAtomA{}, Shape<Int<BLOCK_M>, Int<BLOCK_K>, Int<kNumKVStages>>{}));

    // AIU gathers preserve the hardware swizzle; block offsets are swizzle-aligned.
    using DefaultOperandAGather =
        cutlass::gemm::config::DefaultGemm_AIU_Operand<cutlass::arch::PPU0015, ElementQK, false, Int<SPARSE_BLOCK_KV>, Int<BLOCK_K>, false>;
    using GatherAiuCopy = typename DefaultOperandAGather::CopyInst;
    // Each pair of non-paged block8 warps consumes the same 32 KV rows.
    // The paged P128 pipeline chooses its grouping per schedule entry.
    static constexpr bool kPerWarpPair = !kIsPaged && kThreadedGather;
    static constexpr bool kTightPages = kIndependent && kTightLayout;
    static constexpr bool kPaged128 = kOptimizedPaged && PAGE_KV == 128;
    static_assert(!kCompactGather || (kOptimizedPaged && kNumKVStages == (kPaged128 ? 3 : 2)));
    static constexpr bool kTunedBlock8 = kPerWarpPair || kPaged128 || kCompactGather;
    static constexpr bool kShareSlots = kTunedBlock8 && !kCompactGather && !kIndependent;
    static constexpr bool kPrefetchBlockIds = kPerWarpPair || (kTunedBlock8 && kNumKVStages == 2);
    static constexpr int kNumKVGroups = kPerWarpPair ? 4 : (!kIsPaged && !WarpInterleaving ? 2 : 1);
    static constexpr int kRowsPerKVGroup = BLOCK_M / kNumKVGroups;
    static constexpr int kWarpMPerKVGroup = WarpOnM / kNumKVGroups;
    static constexpr int kThreadsPerKVGroup = NumThreadsPerCTA / kNumKVGroups;
    static_assert(WarpOnM % kNumKVGroups == 0);
    static_assert(!kPerWarpPair || (kRowsPerKVGroup == 32 && kThreadsPerKVGroup == 64));
    using DefaultOperandAGroup = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        cutlass::arch::PPU0015, ElementQK, false, Int<kRowsPerKVGroup>, Int<BLOCK_K>, false>;
    using ContiguousAiuCopy = typename DefaultOperandAGroup::CopyInst;

    // SFA / SFB / Weight AIU operands
    using DefaultOperandSFA =
        cutlass::gemm::config::DefaultGemm_AIU_Operand<cutlass::arch::PPU0015, uint32_t, false, _1, Int<BLOCK_M>, false, 0, false>;
    using SmemLayoutAtomSFA = typename DefaultOperandSFA::SmemLayoutAtom;
    using SmemLayoutSFA =
        decltype(tile_to_shape(SmemLayoutAtomSFA{}, make_shape(_1{}, Int<BLOCK_M>{}, Int<kNumKVStages>{})));

    using DefaultOperandSFB =
        cutlass::gemm::config::DefaultGemm_AIU_Operand<cutlass::arch::PPU0015, uint32_t, false, _1, Int<BLOCK_N>, false, 0, false>;
    using SmemLayoutAtomSFB = typename DefaultOperandSFB::SmemLayoutAtom;
    using GmemTiledCopySFB = typename DefaultOperandSFB::GmemTiledCopy;
    using SmemLayoutSFB =
        decltype(tile_to_shape(SmemLayoutAtomSFB{}, make_shape(_1{}, Int<BLOCK_N>{}, Int<kNumQStages>{})));

    using DefaultOperandWeight =
        cutlass::gemm::config::DefaultGemm_AIU_Operand<cutlass::arch::PPU0015, ElementWeights, false, _1, Int<BLOCK_N>, false, 0, false>;
    using SmemLayoutAtomWeight = typename DefaultOperandWeight::SmemLayoutAtom;
    using GmemTiledCopyWeight = typename DefaultOperandWeight::GmemTiledCopy;
    using SmemLayoutWeight =
        decltype(tile_to_shape(SmemLayoutAtomWeight{}, make_shape(_1{}, Int<BLOCK_N>{}, Int<kNumQStages>{})));

    MQA_DEFINE_FP4_S2R_LAYOUTS(WarpOnM, MmaIterM, kNumKVStages, BLOCK_M,
                               WarpOnN, MmaIterN, kNumQStages, BLOCK_N)
    using WeightCopyAtomType = cute::conditional_t<cute::is_same_v<ElementWeights, __ppu_bfloat16>, uint16_t, uint64_t>;
    using SmemTiledCopyWeights = decltype(make_tiled_copy(
        Copy_Atom<UniversalCopy<WeightCopyAtomType>, ElementWeights>{},
        Layout<Shape<Shape<_4, Int<WarpOnN>>, _1>, Stride<Stride<_1, _4>, _1>>{}, Layout<Shape<_2, _1>>{}));

    // Shared memory
    struct SharedStorage {
        cute::array_aligned<ElementQK, cute::cosize_v<SmemLayoutA>> smem_k;       // gathered KV (packed FP4)
        cute::array_aligned<ElementQK, cute::cosize_v<SmemLayoutB>> smem_q;       // Q packed FP4
        cute::array_aligned<uint32_t, cute::cosize_v<SmemLayoutSFA>> smem_k_sf;   // KV e8m0 scales
        cute::array_aligned<uint32_t, cute::cosize_v<SmemLayoutSFB>> smem_q_sf;   // Q e8m0 scales
        cute::array_aligned<ElementWeights, cute::cosize_v<SmemLayoutWeight>> smem_weight;
    };
    static constexpr int SharedStorageSize = sizeof(SharedStorage);

    // Contiguous KV uses ptr_k/k_sf; paged KV uses kv_cache/kv_page_stride_bytes.
    struct Arguments {
        const ElementQK* ptr_q;
        const uint32_t* q_sf;
        const ElementQK* ptr_k;
        const uint32_t* k_sf;
        const uint8_t* kv_cache;
        uint32_t kv_page_stride_bytes;
        const ElementWeights* weights;
        const uint8_t* metadata;
        ElementLogits* logits;
        const uint32_t logits_stride;
        const uint32_t rows, blocks;
    };

    using Params = Arguments;

    template <class ArgumentsT>
    CUTLASS_DEVICE void operator()(ArgumentsT const& params, char* smem_buf) {
        if constexpr (kPoolStages && !kMayGatherRows) {
            // A merged list can use as few as half the original splits.
            // Keep shared slot loads while merging saves at least 3/8.
            using SharedSlots = PPUSparseMqaLogitsFP4<ElementQK, ElementAcc, ElementLogits, ElementWeights,
                BLOCK_QH, BLOCK_KV, WARP_QH, WARP_KV, kNumQStages, kPoolStages, SPARSE_BLOCK_KV, kNumSlots,
                kIsPaged, PAGE_KV, kOptimizedPaged>;
            static_assert(SharedSlots::SharedStorageSize <= SharedStorageSize);
            const auto splits = reinterpret_cast<const SML::MetadataHeader*>(params.metadata)->num_kv_splits;
            if (uint64_t(splits) * (BLOCK_KV / SPARSE_BLOCK_KV) * 8 <= uint64_t(params.rows) * params.blocks * 5)
                return SharedSlots{}(params, smem_buf);
        }
        if constexpr (kMayGatherRows) {
            // Only the metadata producer sees the page-table width. Read its
            // decision on device so a captured consumer can replay either plan.
            using Rows = PPUSparseMqaLogitsFP4<ElementQK, ElementAcc, ElementLogits, ElementWeights,
                BLOCK_QH, BLOCK_KV, WARP_QH, WARP_KV, kNumQStages, 2, SPARSE_BLOCK_KV, kNumSlots,
                kIsPaged, PAGE_KV, kOptimizedPaged, false, false, kTightLayout, 0, true>;
            static_assert(Rows::SharedStorageSize <= SharedStorageSize);
            if (__builtin_expect(reinterpret_cast<const SML::MetadataHeader*>(params.metadata)->num_kv_splits == SML::kRowSchedule, 0))
                return Rows{}(params, smem_buf);
        }
        int warp_idx = canonical_warp_idx_sync();
        int thread_idx = int(threadIdx.x);
        int warp_m_idx = warp_idx % WarpOnM;
        int warp_n_idx = warp_idx / WarpOnM;
        int lane_idx = deep_gemm::tix::get_lane_idx();
        const uint32_t warp_q_idx = warp_idx / WarpOnM;

        SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

        // AIU copy init (Q / SFB / weights only)
        GmemTiledCopyB gmem_tiled_copy_B;
        GmemTiledCopySFB gmem_tiled_copy_SFB;
        GmemTiledCopyWeight gmem_tiled_copy_weight;
        using TilerB = typename GmemTiledCopyB::Tiler_MN;
        using TilerSFB = typename GmemTiledCopySFB::Tiler_MN;
        using TilerWeight = typename GmemTiledCopyWeight::Tiler_MN;
        using StrideAB = Stride<Int<BLOCK_K>, _1>;
        using StrideSFB = Stride<Int<BLOCK_N>, _1>;
        gmem_tiled_copy_B.desc_.template init<ElementQK, false, get<0>(TilerB{}), get<1>(TilerB{})>(
            nullptr, BLOCK_N, BLOCK_K, StrideAB{});
        gmem_tiled_copy_SFB.desc_.template init<uint32_t, false, get<0>(TilerSFB{}), get<1>(TilerSFB{})>(
            nullptr, 1, BLOCK_N, StrideSFB{});
        gmem_tiled_copy_weight.desc_.template init<ElementWeights, false, get<0>(TilerWeight{}), get<1>(TilerWeight{})>(
            nullptr, 1, BLOCK_N, StrideSFB{});

        // Q gmem/smem partitions
        Tensor mB_nk = make_tensor(make_gmem_ptr(params.ptr_q), Shape<Int<BLOCK_N>, Int<BLOCK_K>>{}, StrideAB{});
        Tensor mB_nk_mix = make_mix_tensor_like(mB_nk);
        Tensor gB = local_tile(mB_nk_mix, TileShape{}, make_coord(0, _, 0), Step<X, _1, _1>{});
        Tensor mSFB_n = make_tensor(make_gmem_ptr(params.q_sf), Shape<_1, Int<BLOCK_N>>{}, StrideSFB{});
        Tensor mSFB_n_mix = make_mix_tensor_like(mSFB_n);
        Tensor gSFB = local_tile(mSFB_n_mix, Shape<_1, Int<BLOCK_N>>{}, make_coord(0, _));
        Tensor mW_n = make_tensor(make_gmem_ptr(params.weights), Shape<_1, Int<BLOCK_N>>{}, StrideSFB{});
        Tensor mW_n_mix = make_mix_tensor_like(mW_n);
        Tensor gW = local_tile(mW_n_mix, Shape<_1, Int<BLOCK_N>>{}, make_coord(0, _));

        // Independent rows assign one 16-key fragment to each warp. Warps
        // for the second Q use the upper half of each 32-key panel.
        const int half_row = kIndependent ? warp_n_idx * InstM : 0;
        Tensor sA = make_tensor(make_smem_ptr(shared_storage.smem_k.data() + half_row * BLOCK_K), SmemLayoutA{});
        Tensor sB = make_tensor(make_smem_ptr(shared_storage.smem_q.data()), SmemLayoutB{});

        auto gmem_thr_copy_B = gmem_tiled_copy_B.get_slice(thread_idx);
        Tensor tBgB = gmem_thr_copy_B.partition_S(gB);
        Tensor tBsB = gmem_thr_copy_B.partition_D(sB);

        Tensor sSFA = make_tensor(make_smem_ptr(shared_storage.smem_k_sf.data() + half_row), SmemLayoutSFA{});
        Tensor sSFB = make_tensor(make_smem_ptr(shared_storage.smem_q_sf.data()), SmemLayoutSFB{});
        Tensor sW = make_tensor(make_smem_ptr(shared_storage.smem_weight.data()), SmemLayoutWeight{});

        auto gmem_thr_copy_SFB = gmem_tiled_copy_SFB.get_thread_slice(thread_idx);
        auto gmem_thr_copy_weight = gmem_tiled_copy_weight.get_thread_slice(thread_idx);
        Tensor tSFBgSFB = gmem_thr_copy_SFB.partition_S(gSFB);
        Tensor tSFBsSFB = gmem_thr_copy_SFB.partition_D(sSFB);
        Tensor tWgW = gmem_thr_copy_weight.partition_S(gW);
        Tensor tWsW = gmem_thr_copy_weight.partition_D(sW);

        // MMA setup
        TiledMma tiled_mma;
        Tensor accum = partition_fragment_C(tiled_mma, take<0, 2>(TileShape{}));
        auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
        Tensor tCrA = thr_mma.partition_fragment_A(sA(_, _, 0));
        Tensor tCrB = thr_mma.partition_fragment_B(sB(_, _, 0));

        // S2R copies for A / B
        auto smem_tiled_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
        auto smem_thr_copy_A = smem_tiled_copy_A.get_thread_slice(warp_idx * 32);
        Tensor tCsA = smem_thr_copy_A.partition_S(make_mix_tensor_like(sA));
        Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);

        auto smem_tiled_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
        auto smem_thr_copy_B = smem_tiled_copy_B.get_thread_slice(warp_idx * 32);
        Tensor tCsB = smem_thr_copy_B.partition_S(make_mix_tensor_like(sB));
        Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);

        // SFA s2r setup
        Tensor sSFAUint16 = recast<uint16_t>(sSFA);
        // The second scale fragment is unused by a one-fragment warp.
        // Alias it to the first, so all lanes stay inside their own 16 rows.
        using WarpScaleLayout = Layout<Shape<Shape<Int<WarpOnM>, Int<MmaIterM>>, Shape<_2, _8, _2>, Int<kNumKVStages>>,
                                       Stride<Stride<Int<MmaIterM * 32>, _0>, Stride<_16, _2, _1>, Int<BLOCK_M * 2>>>;
        using ScaleLayout = cute::conditional_t<kIndependent, WarpScaleLayout, sSFATransLayout>;
        Tensor sSFATrans = make_tensor(sSFAUint16.data(), ScaleLayout{});
        SmemTiledCopySFA smem_tiled_copy_SFA;
        auto smem_thr_copy_SFA = smem_tiled_copy_SFA.get_slice(warp_m_idx * 32 + lane_idx);
        Tensor tCsSFA = smem_thr_copy_SFA.partition_S(sSFATrans);
        Tensor tCrSFA_stage = smem_thr_copy_SFA.partition_D(sSFATrans(_, _, 0));
        using SFARegType = decltype(make_fragment_like(tCrSFA_stage));
        SFARegType tCrSFA_copy_view;
        Tensor tCrSFA = recast<uint32_t>(tCrSFA_copy_view);

        // SFB s2r setup
        Tensor sSFBUint16 = recast<uint16_t>(sSFB);
        Tensor sSFBTrans = make_tensor(sSFBUint16.data(), sSFBTransLayout{});
        SmemTiledCopySFB smem_tiled_copy_SFB;
        auto smem_thr_copy_SFB = smem_tiled_copy_SFB.get_slice(warp_n_idx * 32 + lane_idx);
        Tensor tCsSFB = smem_thr_copy_SFB.partition_S(sSFBTrans);
        Tensor tCrSFB_stage = smem_thr_copy_SFB.partition_D(sSFBTrans(_, _, 0));
        using SFBRegType = decltype(make_fragment_like(tCrSFB_stage));
        SFBRegType tCrSFB_copy_view;
        Tensor tCrSFB = recast<uint32_t>(tCrSFB_copy_view);

        // Weights s2r setup
        constexpr int elem_weights = kNumHeads / 4;
        Tensor sW_copy = make_tensor(sW.data(), sWCopyLayout{});
        SmemTiledCopyWeights smem_tiled_copy_weights;
        auto smem_thr_copy_weights = smem_tiled_copy_weights.get_slice(warp_n_idx * 4 + lane_idx % 4);
        Tensor tCsW = smem_thr_copy_weights.partition_S(sW_copy);
        Tensor tCrW_copy_view = make_tensor_like(tCsW(_, _, _, 0));
        using WeightRegLayout = Layout<Shape<Shape<_2, _2, _2>, Int<MmaIterN>>, Stride<Stride<_1, _0, _2>, _4>>;
        alignas(4) ElementLogits weights[elem_weights];
        Tensor tCrW = make_tensor(static_cast<ElementLogits*>(weights), WeightRegLayout{});

        // Metadata handles
        const auto header = reinterpret_cast<const SML::MetadataHeader*>(params.metadata);
        const auto kv_splits = reinterpret_cast<const SML::KVSplit<kNumKVBlocksPerSplit>*>(
            params.metadata + sizeof(SML::MetadataHeader));
        const auto schedule_entries = reinterpret_cast<const SML::ScheduleEntry*>(
            kv_splits + (kIndependent ? 0 : header->num_kv_splits));

        // Paged scales use 16-byte copies. Unaligned non-paged starts use u32.
        constexpr int kScaleRowsPerThread = kIsPaged ? 4 : 1;
        const int kv_group = kNumKVGroups == 1 ? 0 : warp_m_idx / kWarpMPerKVGroup;
        const uint32_t group_first_row = kv_group * kRowsPerKVGroup;
        const int group_warp = kNumKVGroups == 1 ? warp_idx :
            warp_n_idx * kWarpMPerKVGroup + warp_m_idx % kWarpMPerKVGroup;
        const int group_thread = kNumKVGroups == 1 ? thread_idx : group_warp * 32 + lane_idx;
        constexpr int kFirstScaleThread = kNumKVGroups == 1 ? 32 : 0;
        bool scale_producer = group_thread >= kFirstScaleThread &&
                              group_thread < kFirstScaleThread + kRowsPerKVGroup / kScaleRowsPerThread;
        uint32_t scale_row = group_first_row + (group_thread - kFirstScaleThread) * kScaleRowsPerThread;

        if constexpr (kPerWarpPair) {
            // Each warp loads two consecutive K blocks. Its first 16 lanes
            // also copy those scales, reusing the same physical block IDs.
            constexpr uint32_t kRowsPerWarp = 2 * SPARSE_BLOCK_KV;
            static_assert(kRowsPerWarp == 16 && kRowsPerKVGroup == 2 * kRowsPerWarp);
            scale_row = group_first_row + group_warp * kRowsPerWarp + lane_idx % kRowsPerWarp;
            scale_producer = lane_idx < kRowsPerWarp;
        }
        cute::AiuDesc gather_desc;
        gather_desc.template init<ElementQK, false, SPARSE_BLOCK_KV, BLOCK_K>(
            nullptr, SPARSE_BLOCK_KV, BLOCK_K, StrideAB{});
        cute::AiuDesc contiguous_desc;
        if constexpr (!kIsPaged && !kThreadedGather)
            contiguous_desc.template init<ElementQK, false, kRowsPerKVGroup, BLOCK_K>(
                nullptr, kRowsPerKVGroup, BLOCK_K, StrideAB{});
        constexpr int kStageBytes = BLOCK_M * BLOCK_K;
        constexpr int kGatherChunkBytes = SPARSE_BLOCK_KV * BLOCK_K;

        auto tQgQ = tBgB;
        auto tSFQgSFQ = tSFBgSFB;
        auto tWgW_base = tWgW;
        auto load_q_g2s = [&](const SML::ScheduleEntry& entry) {
            const uint32_t q_offset = entry.q_token_base * kNumHeads;
            const uint32_t q_heads = entry.num_q_tokens * kNumHeads;
            gmem_tiled_copy_B.desc_.dim_h = q_heads;
            gmem_tiled_copy_SFB.desc_.dim_w = q_heads;
            gmem_tiled_copy_weight.desc_.dim_w = q_heads;
            tBgB.data() = tQgQ.data() + q_offset * BLOCK_K;
            tSFBgSFB.data() = tSFQgSFQ.data() + q_offset;
            tWgW.data() = tWgW_base.data() + q_offset;
            copy_aiu(gmem_tiled_copy_B, tBgB(_, _, _, 0), tBsB(_, _, _, 0), warp_idx);
            copy_aiu<true>(gmem_tiled_copy_SFB, tSFBgSFB(_, _, _, 0), tSFBsSFB(_, _, _, 0), gmem_tiled_copy_weight,
                           tWgW(_, _, _, 0), tWsW(_, _, _, 0), warp_idx);
        };

        auto load_q_s2r = [&]() {
            copy(smem_tiled_copy_B, tCsB(_, _, _, 0), tCrB_copy_view);
            copy(smem_tiled_copy_SFB, tCsSFB(_, _, _, 0), tCrSFB_copy_view);
            copy(smem_tiled_copy_weights, tCsW(_, _, _, 0), tCrW_copy_view);
            deep_gemm::load_weights_from_copy_view<ElementWeights, ElementLogits>(
                tCrW_copy_view, weights, elem_weights);
        };

        // Contiguous physical IDs are token offsets; paged IDs are sparse-block offsets.
        // Each page stores packed KV followed by SF values.
        const auto resolve_block = [&](const uint32_t physical, const uint32_t token_in_block,
                                       const ElementQK** src_kv, uint32_t* src_sf) {
            if constexpr (kIsPaged) {
                constexpr uint32_t kNumKVBlocksPerPage = PAGE_KV / SPARSE_BLOCK_KV;
                const uint32_t page_idx = physical / kNumKVBlocksPerPage;
                const uint32_t block_in_page = physical % kNumKVBlocksPerPage;
                const uint8_t* page = params.kv_cache +
                                      static_cast<uint64_t>(page_idx) * params.kv_page_stride_bytes;
                *src_kv = reinterpret_cast<const ElementQK*>(page + block_in_page * (SPARSE_BLOCK_KV * BLOCK_K));
                *src_sf = *reinterpret_cast<const uint32_t*>(
                    page + PAGE_KV * BLOCK_K + (block_in_page * SPARSE_BLOCK_KV + token_in_block) * sizeof(uint32_t));
            } else {
                *src_kv = params.ptr_k + static_cast<uint64_t>(physical) * BLOCK_K + token_in_block * BLOCK_K;
                *src_sf = __ldg(params.k_sf + static_cast<uint64_t>(physical) + token_in_block);
            }
        };

        constexpr bool kReorderGather = kPaged128 && kNumKVStages == 3;
        const int kv_half = warp_m_idx / 2;
        bool independent_halves = false;
        bool reverse_gather = false;
        // Prefill and two-stage P128 give every warp two adjacent blocks.
        // The three-stage P128 gather may reverse the second block instead.
        uint32_t next_physical[2] = {};
        auto prefetch_blocks = [&](uint32_t idx) {
            if constexpr (kPrefetchBlockIds) {
                static_assert(kRowsPerKVGroup / SPARSE_BLOCK_KV == 2 * (kThreadsPerKVGroup / 32));
                const uint32_t first = group_first_row / SPARSE_BLOCK_KV + group_warp * 2;
                const auto& split = kv_splits[idx];
                next_physical[0] = __ldg(&split.kv_block_infos[first].physical_kv_block_idx);
                next_physical[1] = __ldg(&split.kv_block_infos[first + 1].physical_kv_block_idx);
            }
        };
        auto load_kv_gather = [&](uint32_t kv_split_idx, uint32_t kv_stage_idx,
                                  bool prefetched = false, uint32_t prefetched_physical = 0) {
            const auto& split = kv_splits[kv_split_idx];
            constexpr int kGatherWarpsPerGroup = cute::min(kThreadsPerKVGroup / 32, 8);
            constexpr int kBlocksPerGroup = kRowsPerKVGroup / SPARSE_BLOCK_KV;
            constexpr int kBlocksPerGatherWarp = kBlocksPerGroup / kGatherWarpsPerGroup;
            static_assert(kBlocksPerGroup % kGatherWarpsPerGroup == 0);
            bool is_contiguous = false;
            if constexpr (!kIsPaged && !kThreadedGather)
                is_contiguous = SML::KVSplitHeader::is_contiguous(__ldg(&split.header.packed_num_kv_blocks));
            if (is_contiguous) {
                if (group_thread == 0) {
                    const uint32_t physical = __ldg(&split.kv_block_infos[0].physical_kv_block_idx) + group_first_row;
                    auto* destination = shared_storage.smem_k.data() +
                        kv_stage_idx * kStageBytes + group_first_row * BLOCK_K;
                    ContiguousAiuCopy::copy(destination, params.ptr_k + static_cast<uint64_t>(physical) * BLOCK_K,
                                           contiguous_desc, 0, 0, 0);
                }
            } else if ((!WarpInterleaving || group_warp < kGatherWarpsPerGroup) &&
                       (kThreadedGather || lane_idx == 0)) {
                CUTE_UNROLL
                for (int j = 0; j < kBlocksPerGatherWarp; ++j) {
                    int b = kv_group * kBlocksPerGroup + group_warp * kBlocksPerGatherWarp + j;
                    if constexpr (kReorderGather) {
                        static_assert(kNumKVGroups == 1 && kGatherWarpsPerGroup == 8 && kBlocksPerGatherWarp == 2);
                        static_assert(WarpOnM == 4 && WarpOnN == 2 && kScaleRowsPerThread == 4);
                        if (independent_halves) {
                            // The four warps consuming each 64-row half also
                            // load its eight blocks, even on a scattered tail.
                            const int warp_in_half = warp_n_idx * 2 + warp_m_idx % 2;
                            b = kv_half * 8 + warp_in_half * 2 + j;
                        } else if (reverse_gather) {
                            b = j == 0 ? group_warp : kBlocksPerGroup - 1 - group_warp;
                        }
                    }
                    const uint32_t physical = kPrefetchBlockIds && prefetched ? next_physical[j] :
                        __ldg(&split.kv_block_infos[b].physical_kv_block_idx);
                    const ElementQK* src_kv;
                    uint32_t src_sf;
                    resolve_block(physical, 0, &src_kv, &src_sf);
                    ElementQK* dst_kv = shared_storage.smem_k.data() +
                                        kv_stage_idx * kStageBytes + b * kGatherChunkBytes;
                    if constexpr (kThreadedGather) {
                        // Preserve the AIU8x64 shared byte layout with 16B lane copies.
                        const uint32_t source = lane_idx * 16;
                        const uint32_t destination = source ^ ((source & 0x180u) >> 3);
                        PPU_CP_ASYNC_CACHEALWAYS<uint4>::copy(
                            *reinterpret_cast<const uint4*>(src_kv + source),
                            *reinterpret_cast<uint4*>(dst_kv + destination));
                    } else {
                        GatherAiuCopy::copy(dst_kv, src_kv, gather_desc, 0, 0, 0);
                    }
                }
            }
            // Each group issues KV and scale copies for its own shared-memory rows.
            if (scale_producer) {
                const uint32_t row = scale_row;
                const uint32_t physical = prefetched
                    ? (kPerWarpPair ? next_physical[(lane_idx / SPARSE_BLOCK_KV) & 1] : prefetched_physical)
                    : __ldg(&split.kv_block_infos[row / SPARSE_BLOCK_KV].physical_kv_block_idx);
                const uint32_t* src;
                if constexpr (kIsPaged) {
                    constexpr uint32_t kBlocksPerPage = PAGE_KV / SPARSE_BLOCK_KV;
                    const uint8_t* page = params.kv_cache +
                        static_cast<uint64_t>(physical / kBlocksPerPage) * params.kv_page_stride_bytes;
                    // A page stores packed KV first, followed by the SF region.
                    src = reinterpret_cast<const uint32_t*>(page + PAGE_KV * BLOCK_K) +
                          (physical % kBlocksPerPage) * SPARSE_BLOCK_KV + row % SPARSE_BLOCK_KV;
                } else {
                    src = params.k_sf + physical + row % SPARSE_BLOCK_KV;
                }
                uint32_t* dst = shared_storage.smem_k_sf.data() +
                                SmemLayoutSFA{}(0, row, kv_stage_idx);
                if constexpr (kIsPaged)
                    PPU_CP_ASYNC_CACHEALWAYS<uint4>::copy(
                        *reinterpret_cast<const uint4*>(src), *reinterpret_cast<uint4*>(dst));
                else
                    PPU_CP_ASYNC_CACHEALWAYS<uint32_t>::copy(*src, *dst);
            }
        };

        // Epilogue: ReLU + weighted head-sum, written to compressed columns
        const auto& warp_offset = warp_m_idx * WARP_M;
        const bool high_row = (lane_idx & 1) != 0;
        ElementLogits first_m_value;
        uint32_t first_m_slots;
        const uint32_t lane_row = lane_idx / 4 + (high_row ? 8 : 0);
        uint32_t row_blocks = 0;
        auto epilogue_mblock = [&](const uint32_t row, const uint32_t q_slot_base,
                                   const uint32_t output_row_offset, const uint32_t num_q_tokens,
                                   const uint32_t packed_slot_offsets, int m_block) {
            if (warp_q_idx >= num_q_tokens)
                return;

            using HeadMma = PPU0015_16x8x16_BF16BF16BF16BF16_TN;
            static_assert(MmaIterM == 2 && cute::is_same_v<ElementLogits, __ppu_bfloat16>);
            uint32_t lo = 0, hi = 0;
            for_each(make_int_sequence<size<2>(accum)>{}, [&](auto n) {
                // Each FP4 score fragment already matches the BF16 MMA A layout.
                uint32_t scores[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    scores[i] = deep_gemm::tix::cvt_rte_bf16x2_f32_relu(
                        accum(2 * i + 1, m_block, n), accum(2 * i, m_block, n));
                if constexpr (!kTightPages)
                    __ppu_sched_bound();
                const uint32_t weight0 = reinterpret_cast<const uint32_t&>(weights[4 * n]);
                const uint32_t weight1 = reinterpret_cast<const uint32_t&>(weights[4 * n + 2]);
                HeadMma::fma(lo, hi, scores[0], scores[1], scores[2], scores[3],
                             weight0, weight1, lo, hi);
            });
            // Weight columns are identical. Keep the column owned by this lane
            // and select its KV row from the two MMA output registers.
            const uint32_t row_value = high_row ? hi : lo;
            const auto value = DG_LOW2BF16(reinterpret_cast<const __ppu_bfloat162&>(row_value));
            if constexpr (kIndependent) {
                if (!(lane_idx & 2) && q_slot_base + lane_row / SPARSE_BLOCK_KV < row_blocks)
                    params.logits[output_row_offset + q_slot_base * SPARSE_BLOCK_KV + lane_row] = value;
                return;
            }
            if (m_block == 0) {
                first_m_value = value;
                if constexpr (!kShareSlots)
                    first_m_slots = packed_slot_offsets;
                return;
            }
            const bool second_m = lane_idx & 2;
            // The M blocks start 16 rows apart, so their in-block row
            // offsets match for either supported sparse block size.
            const uint32_t slots = (kShareSlots || second_m) ? packed_slot_offsets : first_m_slots;
            const uint32_t q_slot = (slots >> (warp_q_idx * SML::kNumSparseSlotBits)) & SML::kInvalidSparseSlot;
            if (q_slot != SML::kInvalidSparseSlot)
                params.logits[output_row_offset + (q_slot_base + q_slot) * SPARSE_BLOCK_KV + row % SPARSE_BLOCK_KV] =
                    second_m ? value : first_m_value;
        };

        static_assert(!kIndependent || (kThreadedGather && SPARSE_BLOCK_KV == 8 && kNumKVStages == 2));
        constexpr uint32_t kBlocksPerPage = kIsPaged ? PAGE_KV / SPARSE_BLOCK_KV : 1;
        const int row_base = warp_m_idx * WARP_M + half_row;
        const uint32_t source = lane_idx * 16;
        const uint32_t dest = source ^ ((source & 0x180u) >> 3);
        auto gather_physical = [&](uint2 info, int stage) {
            // A tight P128 page has sixteen 512-byte K blocks followed
            // by one 512-byte scale strip. Count these in block units.
            static_assert(!kTightPages || (kIndependent && kPaged128 && SPARSE_BLOCK_KV == 8));
            constexpr uint32_t kDataBytes = SPARSE_BLOCK_KV * BLOCK_K;
            constexpr uint32_t kScaleBytes = SPARSE_BLOCK_KV * sizeof(uint32_t);
            const uint32_t id0 = info.x, id1 = info.y;
            uint32_t offset = stage * BLOCK_M + row_base;
            auto* dst = shared_storage.smem_k.data() + offset * BLOCK_K;
            auto* sf = shared_storage.smem_k_sf.data() + offset;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const auto id = j == 0 ? id0 : id1;
                const uint8_t* src;
                if constexpr (kTightPages)
                    src = params.kv_cache + uint64_t(id + id / kBlocksPerPage) * kDataBytes;
                else
                    src = params.kv_cache + uint64_t(id / kBlocksPerPage) * params.kv_page_stride_bytes +
                          (id % kBlocksPerPage) * SPARSE_BLOCK_KV * BLOCK_K;
                PPU_CP_ASYNC_CACHEALWAYS<uint4>::copy(
                    *reinterpret_cast<const uint4*>(src + source),
                    *reinterpret_cast<uint4*>(dst + j * SPARSE_BLOCK_KV * BLOCK_K + dest));
            }
            using ScaleCopy = uint32_t;
            constexpr uint32_t kScaleLanes = kScaleBytes / sizeof(ScaleCopy);
            if (lane_idx < 2 * kScaleLanes) {
                const auto id = lane_idx < kScaleLanes ? id0 : id1;
                const uint32_t offset = (lane_idx % kScaleLanes) * sizeof(ScaleCopy);
                const uint8_t* src;
                if constexpr (kTightPages) {
                    constexpr uint32_t kPageWords = PAGE_KV * BLOCK_K / kScaleBytes;
                    const uint32_t scale = id + (id / kBlocksPerPage) * kPageWords;
                    src = params.kv_cache + uint64_t(scale) * kScaleBytes +
                          PAGE_KV * BLOCK_K + offset;
                } else
                    src = params.kv_cache + uint64_t(id / kBlocksPerPage) * params.kv_page_stride_bytes +
                          PAGE_KV * BLOCK_K + (id % kBlocksPerPage) * SPARSE_BLOCK_KV * 4 + offset;
                PPU_CP_ASYNC_CACHEALWAYS<ScaleCopy>::copy(
                    *reinterpret_cast<const ScaleCopy*>(src), reinterpret_cast<ScaleCopy*>(sf)[lane_idx]);
            }
        };

        // Persistent wave loop
        clear(accum);  // partition_fragment_C leaves registers uninitialized
        // Each warp handles two blocks of its own query. Share the CTA
        // loop bound but suppress stores beyond each row's valid prefix.
        constexpr uint32_t kBlocksPerStep = 2 * WarpOnM;
        const auto* ids = reinterpret_cast<const uint32_t*>(params.metadata + sizeof(SML::MetadataHeader));
        const uint32_t pairs = (params.rows + 1) / SML::kBlockQ;
        const uint32_t full = pairs / kNumSlots, tail = pairs % kNumSlots;
        // Stagger the two queries by half a panel so corresponding warps
        // issue different gathers even when their candidates coincide.
        const uint32_t pair_in_step = warp_m_idx ^ (warp_n_idx * (WarpOnM / 2));
        auto row_entry = [&](uint32_t wave) {
            // Place adjacent queries on the same CU to share hot KV pages.
            static_assert(kNumSlots % SML::kNumTbPerCuPPU0015 == 0);
            constexpr uint32_t cus = kNumSlots / SML::kNumTbPerCuPPU0015;
            const uint32_t rank = blockIdx.x % cus * SML::kNumTbPerCuPPU0015 + blockIdx.x / cus;
            uint32_t pair = wave * kNumSlots + rank;
            uint32_t part = 0, parts = 1;
            if (wave == full) {
                // Split the final partial wave over the remaining workers.
                parts = kNumSlots / tail;
                if (blockIdx.x >= parts * tail)
                    return SML::ScheduleEntry(0, 0, 0, 0);
                const uint32_t active = parts * tail;
                const uint32_t cu = blockIdx.x % cus;
                const uint32_t slot = cu * (active / cus) + min(cu, active % cus) + blockIdx.x / cus;
                part = slot / tail;
                pair = full * kNumSlots + slot % tail;
            }
            const uint32_t first = pair * SML::kBlockQ;
            const uint32_t count = min(SML::kBlockQ, params.rows - first);
            const auto* counts = ids + params.rows * params.blocks + first;
            const uint32_t a = counts[0], b = counts[count - 1];
            row_blocks = warp_q_idx ? b : a;
            const uint32_t steps = (max(a, b) + kBlocksPerStep - 1) / kBlocksPerStep;
            return SML::ScheduleEntry(part * steps / parts, (part + 1) * steps / parts, first, count);
        };
        const uint32_t num_waves = kIndependent ? full + (tail != 0) : header->num_waves;
        for (uint32_t wave_idx = 0; wave_idx < num_waves; ++wave_idx) {
            const auto entry = kIndependent ? row_entry(wave_idx)
                                           : schedule_entries[wave_idx * kNumSlots + blockIdx.x];
            if (entry.kv_split_begin == entry.kv_split_end)
                continue;
            const uint32_t output_row_offset = (entry.q_token_base + warp_q_idx) * params.logits_stride;

            if constexpr (kReorderGather) {
                // The change in slot bases counts selections across all full
                // splits before the last one. Each shared block advances both
                // slots. A singleton's invalid second base cancels out.
                const auto& first = kv_splits[entry.kv_split_begin].header;
                const auto& last = kv_splits[entry.kv_split_end - 1].header;
                const uint32_t full_splits = entry.kv_split_end - entry.kv_split_begin - 1;
                const uint32_t selections = (last.q0_slot_base - first.q0_slot_base) +
                                            (last.q1_slot_base - first.q1_slot_base);
                // Reverse only for scattered entries with >25% shared blocks.
                // This hint changes issue order, never block membership.
                constexpr uint32_t kThreshold = kNumKVBlocksPerSplit + kNumKVBlocksPerSplit / 4;
                // Large pools favor a CTA-wide gather for scattered Wave
                // entries. Compact pools keep the two producer groups separate.
                independent_halves = (kMayGatherRows && !kPoolStages) ||
                                     SML::KVSplitHeader::is_contiguous(first.packed_num_kv_blocks);
                reverse_gather = selections > kThreshold * full_splits;
                // Keep all scale copies inside the same barrier as their consumers.
                // Warps 0 and 2 each supply half a tile, or warp 1 supplies it all.
                scale_producer = independent_halves ? (warp_n_idx == 0 && warp_m_idx % 2 == 0 && lane_idx < 16)
                                                    : warp_idx == 1;
                scale_row = (independent_halves ? kv_half * 64 : 0) + lane_idx * kScaleRowsPerThread;
            }
            // The previous entry drained copies and synchronized.
            load_q_g2s(entry);
            const uint32_t num_splits = entry.kv_split_end - entry.kv_split_begin;
            // Do not access a nonexistent second row for an odd tail.
            const auto table_row = entry.q_token_base + min(warp_q_idx, uint32_t(entry.num_q_tokens) - 1);
            // Pipeline block IDs one split ahead of the K and scale copies.
            // Each warp reads two of the eight block IDs in a split.
            uint2 ahead;
            auto fetch_pair = [&](uint32_t split) {
                const auto* row = ids + table_row * params.blocks;
                return __ldg(reinterpret_cast<const uint2*>(row) + (entry.kv_split_begin + split) * WarpOnM + pair_in_step);
            };
            if constexpr (kTightPages)
                ahead = fetch_pair(0);
            auto issue_pair = [&](uint32_t split, int stage) {
                if constexpr (kTightPages) {
                    gather_physical(ahead, stage);
                    if (split + 1 < num_splits)
                        ahead = fetch_pair(split + 1);
                } else {
                    gather_physical(fetch_pair(split), stage);
                }
            };
            // Prime two stages; empty commits preserve wait<1> for short entries.
            for (uint32_t pipe = 0; pipe < kNumKVStages - 1; ++pipe) {
                if (pipe < num_splits) {
                    if constexpr (kIndependent)
                        issue_pair(pipe, pipe);
                    else
                        load_kv_gather(entry.kv_split_begin + pipe, pipe);
                }
                cp_async_fence();
            }
            cp_async_wait<kNumKVStages - 2>();
            __syncthreads();
            load_q_s2r();

            deep_gemm::warp_interleave_start<WarpInterleaving>(warp_idx / 8, NumThreadsPerCTA);

            // Prefetch SF indices before the warp-group handoff.
            uint32_t next_sf_physical = 0;
            {
                const uint32_t next = kNumKVStages - 1;
                if (!kIndependent && next < num_splits)
                    prefetch_blocks(entry.kv_split_begin + next);
                if (!kIndependent && !kPerWarpPair && next < num_splits && scale_producer)
                    next_sf_physical = __ldg(&kv_splits[entry.kv_split_begin + next]
                        .kv_block_infos[scale_row / SPARSE_BLOCK_KV].physical_kv_block_idx);
            }

            uint32_t kv_stage_idx = 0;
            for (uint32_t split_in_entry = 0; split_in_entry < num_splits; ++split_in_entry) {
                const uint32_t kv_split_idx = entry.kv_split_begin + split_in_entry;
                const auto* split = kIndependent ? nullptr : &kv_splits[kv_split_idx];
                // A lane stores only one of the two M blocks. Its lane
                // index chooses the slot when both calls use a single read.
                uint32_t store_slots = 0;
                if constexpr (kShareSlots) {
                    const uint32_t store_row = warp_offset + (lane_idx & 2 ? InstM : 0) + lane_row;
                    store_slots = __ldg(&split->kv_block_infos[store_row / SPARSE_BLOCK_KV].packed_slot_offsets);
                }
                const uint32_t q_slot_base = kIndependent ? kv_split_idx * kBlocksPerStep + pair_in_step * 2 : __ldg(
                    warp_q_idx == 0 ? &split->header.q0_slot_base : &split->header.q1_slot_base);

                deep_gemm::warp_interleave_sync<WarpInterleaving>(warp_idx / 8, NumThreadsPerCTA);
                {
                    // Wait for group 1 before reusing its stage.
                    const uint32_t next = split_in_entry + kNumKVStages - 1;
                    if constexpr (kIndependent) {
                        if (next < num_splits)
                            issue_pair(next, 1 - kv_stage_idx);
                    } else if (next < num_splits)
                        load_kv_gather(entry.kv_split_begin + next, kv_stage_idx == 0 ? kNumKVStages - 1 : kv_stage_idx - 1, true, next_sf_physical);
                    cp_async_fence();
                }
                next_sf_physical = 0;
                {
                    const uint32_t next = split_in_entry + kNumKVStages;
                    if (!kIndependent && next < num_splits)
                        prefetch_blocks(entry.kv_split_begin + next);
                    if (!kIndependent && !kPerWarpPair && next < num_splits && scale_producer)
                        next_sf_physical = __ldg(&kv_splits[entry.kv_split_begin + next]
                            .kv_block_infos[scale_row / SPARSE_BLOCK_KV].physical_kv_block_idx);
                }
                constexpr int M_BLOCK = kIndependent ? 1 : size<1>(accum);
                constexpr int N_BLOCK = size<2>(accum);
                constexpr int K_BLOCK = size<2>(tCrA);
                constexpr int m_group = size<1>(accum) / size<1>(tCrSFA);
                constexpr int n_group = N_BLOCK / size<1>(tCrSFB);
                for_each(make_int_sequence<M_BLOCK>{}, [&](auto m_block) {
                    if constexpr (m_block > 0)
                        deep_gemm::warp_interleave_sync<WarpInterleaving>(warp_idx / 8, NumThreadsPerCTA);
                    // Prefetch output metadata before MMA.
                    const uint32_t row = warp_offset + m_block * InstM + lane_row;
                    const uint32_t packed_slot_offsets = (kIndependent || kShareSlots) ? store_slots : __ldg(
                        &split->kv_block_infos[row / SPARSE_BLOCK_KV].packed_slot_offsets);
                    auto load_fragment = [&](auto k_block) {
                        copy(smem_tiled_copy_A, tCsA(_, m_block, k_block, kv_stage_idx),
                             tCrA_copy_view(_, m_block, k_block));
                        // Each packed SFA entry serves m_group MMA M blocks.
                        if constexpr (k_block == 0 && m_block % m_group == 0) {
                            deep_gemm::load_fp4_kv_scale_group<InstM / 2>(
                                tCsSFA, tCrSFA, m_block / m_group, kv_stage_idx);
                        }
                    };
                    if constexpr (kTunedBlock8) {
                        // Issue both shared-memory reads before waiting on
                        // either operand in the first FP4 MMA.
                        for_each(make_int_sequence<K_BLOCK>{}, load_fragment);
                        if constexpr (!kTightPages)
                            __ppu_sched_bound();
                    }
                    for_each(make_int_sequence<K_BLOCK>{}, [&](auto k_block) {
                        if constexpr (!kTunedBlock8)
                            load_fragment(k_block);
                        for_each(make_int_sequence<N_BLOCK>{}, [&](auto n_block) {
                            Tensor s = make_tensor<uint32_t>(Int<4>{});
                            MMA_Atom<MmaInst> mma_atom;
                            Tensor d = accum(_, m_block, n_block);
                            Tensor a = tCrA(_, m_block, k_block);
                            Tensor b = tCrB(_, n_block, k_block);
                            Tensor c = accum(_, m_block, n_block);
                            s[0] = tCrSFA(_, _, k_block)[m_block / m_group];
                            s[1] = tCrSFB(_, _, k_block)[n_block / n_group];
                            s[2] = m_block % m_group;
                            s[3] = n_block % n_group;
                            cute::mma_unpack(mma_atom, d, a, b, c, s);
                        });
                    });
                    deep_gemm::warp_interleave_arrive<WarpInterleaving>(warp_idx / 8, NumThreadsPerCTA);
                    // On tightly packed P128 pages, let the compiler schedule
                    // both K fragments together before the BF16 reduction.
                    if constexpr (kTightPages)
                        __ppu_sched_bound();
                    epilogue_mblock(row, q_slot_base, output_row_offset, entry.num_q_tokens, packed_slot_offsets, m_block);
                });
                cp_async_wait<kNumKVStages - 2>();
                // Groups write and consume disjoint KV rows. The full CTA
                // still synchronizes when replacing the shared query tile.
                if constexpr (kIndependent)
                    __syncwarp();
                else if (independent_halves)
                    __ppu_barrier_sync(1 + kv_half, 128, 0);
                else if constexpr (kNumKVGroups > 1)
                    __ppu_barrier_sync(1 + kv_group, kThreadsPerKVGroup, 0);
                else if constexpr (!WarpInterleaving)
                    __syncthreads();
                clear(accum);
                kv_stage_idx = kv_stage_idx + 1 == kNumKVStages ? 0 : kv_stage_idx + 1;
            }

            deep_gemm::warp_interleave_end<WarpInterleaving>(warp_idx / 8, NumThreadsPerCTA);
            cp_async_wait<0>();
            __syncthreads();
        }
    }
};

} // namespace cutlass::gemm::kernel
