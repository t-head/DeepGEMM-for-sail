#pragma once
#include <deep_gemm/common/api_builtin.cuh>
#include <deep_gemm/tix/cp_async.cuh>
#include <deep_gemm/tix/ld_st.cuh>
#include <deep_gemm/tix/utils.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/impls/mqa_logits_utils.cuh>

namespace cutlass::gemm::kernel {

// ============================================================================
// FP4 (Non-Paged) MQA Logits Kernel
// ============================================================================
// Key differences from PPU0010_MqaLogits (FP8):
//   - ElementQK is uint8_t (packed FP4, 2 elements per byte)
//   - kHeadDim is the *packed* dimension (original_head_dim / 2 = 64)
//   - Additional q_sf (Q scale factor, uint32_t packed from uint8 e8m0) parameter
//   - k_sf is uint32_t (packed e8m0), not float32 per-token scale
//   - Q/K/SFA/SFB/weights all use AIU load
//   - BF16 output (FP32 MMA accumulation)
//   - MMA atom: PPU10500_16x16x64_F32F4F4F32_TN (6-operand)
//   - Non-paged scheduling using cu_seq_len_k_start / cu_seq_len_k_end
// ============================================================================

template <typename ElementQK, typename ElementAcc, typename ElementLogits, typename ElementWeights,
          int kNumHeads, int kHeadDim, int BLOCK_QH,
          int BLOCK_KV, int WARP_QH, int WARP_KV, int kNumQStages, int kNumKVStages,
          typename StrideKType = uint32_t,
          bool kIsCompressedLogits = false,
          uint32_t kScaleMode = deep_gemm::kScaleModeWeights,
          int kMBlockGroup = 1,
          bool kQOwnerEpilogue = false, bool kBalanceOutputTiles = false,
          bool kIsWideDSA = false>
class PPU0015_MqaLogitsFP4 {
public:
    static_assert(cute::is_same_v<ElementQK, uint8_t>, "FP4 MQA logits requires uint8_t ElementQK");
    static_assert(kHeadDim == 64, "FP4 packed head_dim must be 64 (original 128 / 2)");
    static_assert(cute::is_same_v<StrideKType, uint32_t> || cute::is_same_v<StrideKType, uint64_t>,
                  "StrideKType must be uint32_t or uint64_t");

    static constexpr int BLOCK_M = BLOCK_KV;
    static constexpr int BLOCK_N = BLOCK_QH;
    static constexpr int BLOCK_K = kHeadDim; // 64 (packed)
    static constexpr int WARP_M = WARP_KV;
    static constexpr int WARP_N = WARP_QH;
    static constexpr int BLOCK_Q = BLOCK_QH / kNumHeads;
    static constexpr int WARP_Q = WARP_QH / kNumHeads;

    using TileShape = Shape<Int<BLOCK_M>, Int<BLOCK_N>, Int<BLOCK_K>>;
    static constexpr int WarpOnM = BLOCK_M / WARP_M;
    static constexpr int WarpOnN = BLOCK_N / WARP_N;

    static constexpr float kInvSqrtHeadDim = 0x1.6a09e6p-4f;


    // ── MMA: F32F4F4F32 (16×16×64) ────────────────────────────────────
    using MmaInst = PPU0015_16x16x64_F32F4F4F32_TN;
    using MmaK_type = _32;

    static constexpr int InstM = 16;
    static constexpr int InstN = 16;
    static constexpr int MmaIterM = WARP_M / InstM;
    static constexpr int MmaIterN = WARP_N / InstN;
    static constexpr bool kWideBF16DSA = kIsWideDSA;
    // Two equal halves, with at most one K copy per warp in each ring.
    static constexpr bool kGroupedKV = kWideBF16DSA && kBalanceOutputTiles && kNumHeads == 32 &&
        kNumKVStages + BLOCK_N / BLOCK_M <= 2 * WarpOnN;
    static constexpr bool kSingleRing = kGroupedKV && WarpOnM == 1;
    static_assert(!kWideBF16DSA ||
                  (BLOCK_N == 512 && (BLOCK_M == 128 || (kSingleRing && kNumKVStages + 2 == WarpOnN)) &&
                   WARP_N == 64 && WARP_M == 64 &&
                   kNumQStages == 1 && kNumKVStages >= 4 && (kNumKVStages % 2 == 0) &&
                   kIsCompressedLogits && (kNumHeads == 32 || kNumHeads == 64) &&
                   kScaleMode == deep_gemm::kScaleModeWeights &&
                   cute::is_same_v<ElementWeights, __ppu_bfloat16>),
                  "Invalid wide compressed BF16 FP4 DSA tile or KV stage count");
    // Assign adjacent 16-row slices to different warps. Each MMA
    // round then covers a contiguous prefix of the remaining KV rows.
    static constexpr bool InterleaveM = !kWideBF16DSA && kIsCompressedLogits && (kNumHeads == 32 || kNumHeads == 64) &&
        kScaleMode == deep_gemm::kScaleModeWeights && cute::is_same_v<ElementWeights, __ppu_bfloat16>;
    static constexpr int WarpMStride = InterleaveM ? InstM : WARP_M;
    static constexpr int MmaMStride = InterleaveM ? InstM * WarpOnM : InstM;
    using PermutationMNK =
        Tile<Layout<Shape<Int<InstM>, Int<WarpOnM>, Int<MmaIterM>>, Stride<_1, Int<WarpMStride>, Int<MmaMStride>>>,
             Layout<Shape<Int<InstN>, Int<WarpOnN>, Int<MmaIterN>>, Stride<_1, Int<WARP_N>, Int<InstN>>>, MmaK_type>;
    using TiledMma = TiledMMA<MMA_Atom<MmaInst>, Layout<Shape<Int<WarpOnM>, Int<WarpOnN>, _1>>, PermutationMNK>;

    static constexpr int NumThreadsPerCTA = size(TiledMma{});
    static constexpr int MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMma{}));
    static constexpr int MinBlocksPerMultiprocessor = kWideBF16DSA ? 4 / WarpOnM : 1;
    static_assert(cute::is_same_v<ElementLogits, __ppu_bfloat16>, "FP4 MQA requires BF16 output");
    static_assert(kMBlockGroup > 0, "M-block group must be positive");
    static constexpr bool WarpInterleaving = (NumThreadsPerCTA == 512) && !kWideBF16DSA;
    // Output ownership and task distribution are independent of M-block grouping.
    static constexpr bool kIsAvg = kScaleMode != deep_gemm::kScaleModeWeights;
    static_assert(!(kIsAvg && kNumHeads == 8) || (WARP_Q == 2 && MmaIterN == 1),
                  "H8 AVG requires WARP_QH=16");
    static_assert(!kQOwnerEpilogue ||
                  (kIsAvg && kNumHeads == 4 && WARP_Q == 4 && MmaIterN == 1),
                  "Q-owner requires H4 AVG with WARP_Q=4");
    static_assert(!kBalanceOutputTiles ||
                  (kNumQStages == 1 && ((kIsAvg && (kNumHeads == 4 || kNumHeads == 8)) ||
                   (!kIsAvg && kIsCompressedLogits && (kNumHeads == 32 || kNumHeads == 64)))),
                  "balanced output tiles require one Q stage and H4/H8 AVG or H32/H64 compressed logits");


    // ── AIU operands for Q/K ────────────────────────────────────────────
    using DefaultOperandA =
        cutlass::gemm::config::DefaultGemm_AIU_Operand<cutlass::arch::PPU0015, ElementQK, false, Int<BLOCK_M>, Int<BLOCK_K>, false>;
    using DefaultOperandB =
        cutlass::gemm::config::DefaultGemm_AIU_Operand<cutlass::arch::PPU0015,ElementQK, false, Int<BLOCK_N>, Int<BLOCK_K>, true>;
    // A (K)
    using SmemLayoutAtomA = typename DefaultOperandA::SmemLayoutAtom;
    using SmemCopyAtomA = typename DefaultOperandA::SmemCopyAtom;
    using GmemTiledCopyA = typename DefaultOperandA::GmemTiledCopy;
    // B (Q)
    using SmemLayoutAtomB = typename DefaultOperandB::SmemLayoutAtom;
    using SmemCopyAtomB = typename DefaultOperandB::SmemCopyAtom;
    using GmemTiledCopyB = typename DefaultOperandB::GmemTiledCopy;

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

    using SmemLayoutA =
        decltype(tile_to_shape(SmemLayoutAtomA{}, Shape<Int<BLOCK_M>, Int<BLOCK_K>, Int<kNumKVStages>>{}));
    using SmemLayoutB =
        decltype(tile_to_shape(SmemLayoutAtomB{}, Shape<Int<BLOCK_N>, Int<BLOCK_K>, Int<kNumQStages>>{}));

    // ── SFA / SFB / Weight AIU operands ────────────────────────────────
    // SFA (k_sf): one uint32_t per KV row
    using DefaultOperandSFA =
        cutlass::gemm::config::DefaultGemm_AIU_Operand<cutlass::arch::PPU0015, uint32_t, false, _1, Int<BLOCK_M>, false, 0, false>;
    using SmemLayoutAtomSFA = typename DefaultOperandSFA::SmemLayoutAtom;
    using GmemTiledCopySFA = typename DefaultOperandSFA::GmemTiledCopy;
    using SmemLayoutSFA =
        decltype(tile_to_shape(SmemLayoutAtomSFA{}, make_shape(_1{}, Int<BLOCK_M>{}, Int<kNumKVStages>{})));

    // SFB (q_sf): one packed uint32_t scale per Q head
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

    // SFA/SFB/Weight s2r layouts
    MQA_DEFINE_FP4_S2R_LAYOUTS(WarpOnM, MmaIterM, kNumKVStages, BLOCK_M,
                               WarpOnN, MmaIterN, kNumQStages, BLOCK_N)
    // WeightCopyAtomType and SmemTiledCopyWeights are kernel-specific (depend on ElementWeights)
    using WeightCopyAtomType = cute::conditional_t<cute::is_same_v<ElementWeights, __ppu_bfloat16>, uint16_t, uint64_t>;
    using SmemTiledCopyWeights = decltype(make_tiled_copy(
        Copy_Atom<UniversalCopy<WeightCopyAtomType>, ElementWeights>{},
        Layout<Shape<Shape<_4, Int<WarpOnN>>, _1>, Stride<Stride<_1, _4>, _1>>{}, Layout<Shape<_2, _1>>{}));

    // ── Shared memory ──────────────────────────────────────────────────
    struct SharedStorage {
        cute::array_aligned<ElementQK, cute::cosize_v<SmemLayoutA>> smem_k;       // K packed FP4
        cute::array_aligned<ElementQK, cute::cosize_v<SmemLayoutB>> smem_q;       // Q packed FP4
        cute::array_aligned<uint32_t, cute::cosize_v<SmemLayoutSFA>> smem_k_sf;   // K e8m0 scales (uint32_t)
        cute::array_aligned<uint32_t, cute::cosize_v<SmemLayoutSFB>> smem_q_sf;   // Q e8m0 scales (uint32_t)
        cute::array_aligned<ElementWeights, cute::cosize_v<SmemLayoutWeight>> smem_weight; // weights
    };
    static constexpr int SharedStorageSize = sizeof(SharedStorage);

    // ── Device side arguments ──────────────────────────────────────────
    struct Arguments {
        const ElementQK* ptr_q;
        const uint32_t* q_sf; // Q scale factor (packed e8m0, uint32_t)
        const ElementQK* ptr_k;
        const uint32_t* k_sf; // K scale factor (packed e8m0, uint32_t)
        const ElementWeights* weights;
        int* cu_seq_len_k_start;
        int* cu_seq_len_k_end;
        ElementLogits* logits;
        const int seq_len_q;
        const int seq_len_k;
        const StrideKType stride_k;
    };

    using Params = Arguments;

    // ── AIU copy objects (compile-time layout → default-constructed) ────
    GmemTiledCopyA gmem_tiled_copy_A;
    GmemTiledCopyB gmem_tiled_copy_B;
    GmemTiledCopySFA gmem_tiled_copy_SFA;
    GmemTiledCopySFB gmem_tiled_copy_SFB;
    GmemTiledCopyWeight gmem_tiled_copy_weight;

    using StrideAB = Stride<Int<BLOCK_K>, _1>;
    using StrideSFA = Stride<Int<BLOCK_M>, _1>;
    using StrideSFB = Stride<Int<BLOCK_N>, _1>;

    CUTLASS_DEVICE void init_aiu_copy() {
        using TilerA = typename GmemTiledCopyA::Tiler_MN;
        using TilerB = typename GmemTiledCopyB::Tiler_MN;
        using TilerSFA = typename GmemTiledCopySFA::Tiler_MN;
        using TilerSFB = typename GmemTiledCopySFB::Tiler_MN;
        using TilerWeight = typename GmemTiledCopyWeight::Tiler_MN;

        gmem_tiled_copy_A.desc_.template init<ElementQK, false, get<0>(TilerA{}), get<1>(TilerA{})>(
            nullptr, BLOCK_M, BLOCK_K, StrideAB{});
        gmem_tiled_copy_B.desc_.template init<ElementQK, false, get<0>(TilerB{}), get<1>(TilerB{})>(
            nullptr, BLOCK_N, BLOCK_K, StrideAB{});
        gmem_tiled_copy_SFA.desc_.template init<uint32_t, false, get<0>(TilerSFA{}), get<1>(TilerSFA{})>(
            nullptr, 1, BLOCK_M, StrideSFA{});
        gmem_tiled_copy_SFB.desc_.template init<uint32_t, false, get<0>(TilerSFB{}), get<1>(TilerSFB{})>(
            nullptr, 1, BLOCK_N, StrideSFB{});
        gmem_tiled_copy_weight.desc_.template init<ElementWeights, false, get<0>(TilerWeight{}), get<1>(TilerWeight{})>(
            nullptr, 1, BLOCK_N, StrideSFB{});
    };

    CUTLASS_DEVICE auto load_init(Params const& params) {
        // K (A) — packed FP4, row-major [BLOCK_KV, kHeadDim]
        Tensor mA_mk = make_tensor(make_gmem_ptr(params.ptr_k), Shape<Int<BLOCK_M>, Int<BLOCK_K>>{}, StrideAB{});
        Tensor mA_mk_mix = make_mix_tensor_like(mA_mk);
        Tensor gA = local_tile(mA_mk_mix, TileShape{}, make_coord(0, 0, _), Step<_1, X, _1>{});

        // Q (B) — packed FP4, column-major-like [BLOCK_QH, kHeadDim]
        Tensor mB_nk = make_tensor(make_gmem_ptr(params.ptr_q), Shape<Int<BLOCK_N>, Int<BLOCK_K>>{}, StrideAB{});
        Tensor mB_nk_mix = make_mix_tensor_like(mB_nk);
        Tensor gB = local_tile(mB_nk_mix, TileShape{}, make_coord(0, _, 0), Step<X, _1, _1>{});

        // k_sf (SFA)
        Tensor mSFA_m = make_tensor(make_gmem_ptr(params.k_sf), Shape<_1, Int<BLOCK_M>>{}, StrideSFA{});
        Tensor mSFA_m_mix = make_mix_tensor_like(mSFA_m);
        Tensor gSFA = local_tile(mSFA_m_mix, Shape<_1, Int<BLOCK_M>>{}, make_coord(_, 0));

        // q_sf (SFB)
        Tensor mSFB_n = make_tensor(make_gmem_ptr(params.q_sf), Shape<_1, Int<BLOCK_N>>{}, StrideSFB{});
        Tensor mSFB_n_mix = make_mix_tensor_like(mSFB_n);
        Tensor gSFB = local_tile(mSFB_n_mix, Shape<_1, Int<BLOCK_N>>{}, make_coord(0, _));

        // weights
        Tensor mW_n = make_tensor(make_gmem_ptr(params.weights), Shape<_1, Int<BLOCK_N>>{}, StrideSFB{});
        Tensor mW_n_mix = make_mix_tensor_like(mW_n);
        Tensor gW = local_tile(mW_n_mix, Shape<_1, Int<BLOCK_N>>{}, make_coord(0, _));

        return cute::make_tuple(gA, gB, gSFA, gSFB, gW);
    }

    CUTLASS_DEVICE
    void operator()(Params const& params, char* smem_buf) {
#if __HGGC_ARCH__ == 100
        return;
#endif
        int warp_idx = canonical_warp_idx_sync();
        int thread_idx = int(threadIdx.x);
        // Consecutive warps now consume the same K ring. The Q copy still
        // uses the logical (M, N) warp index expected by the CuTe layout.
        const int warp_m_idx = kGroupedKV ? warp_idx / WarpOnN : warp_idx % WarpOnM;
        const int warp_n_idx = kGroupedKV ? warp_idx % WarpOnN : warp_idx / WarpOnM;
        int lane_idx = deep_gemm::tix::get_lane_idx();

        // ── Shared memory ─────────────────────────────────────────────────
        SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

        // ── Init AIU copy ─────────────────────────────────────────────────
        init_aiu_copy();

        // ── Init input tensors ────────────────────────────────────────────
        auto [gA, gB, gSFA, gSFB, gW] = load_init(params);

        // ── Smem tensors ──────────────────────────────────────────────────
        Tensor sA = make_tensor(make_smem_ptr(shared_storage.smem_k.data()), SmemLayoutA{});
        Tensor sB = make_tensor(make_smem_ptr(shared_storage.smem_q.data()), SmemLayoutB{});

        auto gmem_thr_copy_A = gmem_tiled_copy_A.get_slice(thread_idx);
        auto gmem_thr_copy_B = gmem_tiled_copy_B.get_slice(thread_idx);
        Tensor tAgA = gmem_thr_copy_A.partition_S(gA);
        Tensor tAsA = gmem_thr_copy_A.partition_D(sA);
        Tensor tBgB = gmem_thr_copy_B.partition_S(gB);
        Tensor tBsB = gmem_thr_copy_B.partition_D(sB);

        // Scale / weight smem tensors
        Tensor sSFA = make_tensor(make_smem_ptr(shared_storage.smem_k_sf.data()), SmemLayoutSFA{});
        Tensor sSFB = make_tensor(make_smem_ptr(shared_storage.smem_q_sf.data()), SmemLayoutSFB{});
        Tensor sW = make_tensor(make_smem_ptr(shared_storage.smem_weight.data()), SmemLayoutWeight{});

        auto gmem_thr_copy_SFA = gmem_tiled_copy_SFA.get_thread_slice(thread_idx);
        auto gmem_thr_copy_SFB = gmem_tiled_copy_SFB.get_thread_slice(thread_idx);
        auto gmem_thr_copy_weight = gmem_tiled_copy_weight.get_thread_slice(thread_idx);

        Tensor tSFAgSFA = gmem_thr_copy_SFA.partition_S(gSFA);
        Tensor tSFAsSFA = gmem_thr_copy_SFA.partition_D(sSFA);
        Tensor tSFBgSFB = gmem_thr_copy_SFB.partition_S(gSFB);
        Tensor tSFBsSFB = gmem_thr_copy_SFB.partition_D(sSFB);
        Tensor tWgW = gmem_thr_copy_weight.partition_S(gW);
        Tensor tWsW = gmem_thr_copy_weight.partition_D(sW);

        // ── MMA setup ─────────────────────────────────────────────────────
        TiledMma tiled_mma;
        auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
        Tensor tCrB = thr_mma.partition_fragment_B(sB(_, _, 0));

        auto smem_tiled_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
        const int q_warp = kGroupedKV ? warp_n_idx * WarpOnM + warp_m_idx : warp_idx;
        auto smem_thr_copy_B = smem_tiled_copy_B.get_thread_slice(q_warp * 32);
        Tensor tCsB = smem_thr_copy_B.partition_S(make_mix_tensor_like(sB));
        Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
        CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));
        CUTE_STATIC_ASSERT_V(size<2>(tCsB) == size<2>(tCrB_copy_view));

        // ── SFB s2r setup ─────────────────────────────────────────────────
        Tensor sSFBUint16 = recast<uint16_t>(sSFB);
        Tensor sSFBTrans = make_tensor(sSFBUint16.data(), sSFBTransLayout{});
        SmemTiledCopySFB smem_tiled_copy_SFB;
        auto smem_thr_copy_SFB = smem_tiled_copy_SFB.get_slice(warp_n_idx * 32 + lane_idx);
        Tensor tCsSFB = smem_thr_copy_SFB.partition_S(sSFBTrans);
        Tensor tCrSFB_stage = smem_thr_copy_SFB.partition_D(sSFBTrans(_, _, 0));
        using SFBRegType = decltype(make_fragment_like(tCrSFB_stage));
        SFBRegType tCrSFB_copy_view;
        Tensor tCrSFB = recast<uint32_t>(tCrSFB_copy_view);

        // After Q is in registers, its K-sized storage and scale slots
        // extend the second half of the double buffer.
        constexpr uint32_t kRingSlots = kGroupedKV ? kNumKVStages + BLOCK_N / BLOCK_M : kNumKVStages;
        constexpr uint32_t kBatchKV = kRingSlots / 2;
        constexpr uint32_t kHalfStride = kBatchKV * (kGroupedKV ? WarpOnM : 1);
        constexpr uint32_t kRingStride = kGroupedKV ? kBatchKV : kNumKVStages;
        constexpr int N_BLOCK = MmaIterN;
        constexpr int n_group = N_BLOCK / size<1>(tCrSFB);

        auto load_q_range = [&](uint32_t raw_q, uint32_t& ks, uint32_t& ke) {
            ks = static_cast<uint32_t>(min(max(__ldg(params.cu_seq_len_k_start + raw_q), 0), params.seq_len_k));
            ke = max(ks, static_cast<uint32_t>(min(max(__ldg(params.cu_seq_len_k_end + raw_q), 0), params.seq_len_k)));
        };
        const uint32_t t0 = static_cast<uint32_t>(lane_idx & 3), t1 = static_cast<uint32_t>(lane_idx >> 2);
        const uint32_t kv_ring = static_cast<uint32_t>(warp_m_idx), warp_offset = kv_ring * WARP_M;
        uint32_t block_q_idx = 0, kv_start = 0, kv_end = 0, last_begin = 0, num_kv_blocks = 0;
        uint32_t ks0 = 0, ke0 = 0;
        if constexpr (kWideBF16DSA) {
            if (params.seq_len_q <= 0 || params.seq_len_k <= 0) return;
            const uint32_t num_q_blocks = deep_gemm::math::ceil_div(params.seq_len_q, BLOCK_Q);
            // A packed batch can begin with a long cached prefix and end with
            // a shorter request. Default to the heavier end and reverse on ties.
            uint32_t x_id = blockIdx.x, grid_x = gridDim.x, grid_y = gridDim.y;
            const bool packed_grid = kSingleRing && gridDim.z > 1;
            bool pair_rings = false, forward = false, uniform_splits = false, alternate = false;
            if constexpr (kGroupedKV) {
                uint32_t first_start, first_end, last_start, last_end;
                load_q_range(0, first_start, first_end);
                load_q_range(params.seq_len_q - 1, last_start, last_end);
                forward = first_end - first_start > last_end - last_start;
                if constexpr (kSingleRing) {
                    // Use the end points and midpoint as a cost estimate only.
                    // Both schedules partition the exact per-tile KV range.
                    uint32_t mid_start, mid_end;
                    load_q_range(params.seq_len_q / 2, mid_start, mid_end);
                    const uint32_t ends = first_end + last_end;
                    const uint32_t middle = 2u * mid_end;
                    const uint32_t span = max(mid_end - mid_start, max(first_end - first_start, last_end - last_start));
                    // An odd number of packed waves can leave the last
                    // single-ring wave half occupied. Use both K slices there.
                    pair_rings = grid_x / 2u == num_q_blocks || (grid_y & 1u) ||
                        (span > kRingSlots * WARP_M &&
                         (first_start != mid_start || mid_start != last_start ||
                          max(ends, middle) - min(ends, middle) > BLOCK_Q));
                    if (packed_grid) {
                        // The sample selects a partition only. All tiles still
                        // use their exact per-row bounds below.
                        const uint32_t shortest = min(mid_end - mid_start,
                            min(first_end - first_start, last_end - last_start));
                        uniform_splits = span - shortest > span / gridDim.z;
                        if (!uniform_splits && blockIdx.z) return;
                        // Reverse alternate full waves near capacity so the same
                        // CU does not always receive the longest tiles. Limit the
                        // sampled slack per CTA to one KV span divided by grid_x.
                        const uint32_t filled = min(mid_end - mid_start, last_end - last_start);
                        alternate = !uniform_splits && first_start != last_start && shortest < span &&
                                    params.stride_k - filled <= span / grid_x;
                        if (alternate) forward = false;
                        pair_rings = false;
                    } else if (pair_rings) {
                        x_id /= 2;
                        grid_x /= 2;
                    } else {
                        // Two complementary tail waves suffice at the new capacity.
                        grid_y = num_q_blocks / grid_x + 2u;
                        if (blockIdx.y >= grid_y) return;
                    }
                }
            }
            uint32_t q_tile = x_id, split = blockIdx.y, splits = grid_y, extent = 1u;
            // A uniform grid uses X for Q and Y for KV. A resident-wave grid uses
            // Y for successive waves. Only the residual Q tiles share KV work.
            if (uniform_splits) {
                q_tile += blockIdx.y * grid_x;
                split = blockIdx.z;
                splits = gridDim.z;
            } else if (kBalanceOutputTiles && grid_x != num_q_blocks) {
                const uint32_t first = blockIdx.y * grid_x;
                // Group first and second halves in pairs and leave any remainder in place.
                const uint32_t width = grid_x / 4u * 2u;
                const uint32_t tile = x_id / 4u * 2u + x_id % 2u + ((x_id & 2u) ? width : 0u);
                q_tile = first + (!packed_grid && x_id < 2u * width ? tile : x_id);
                split = 0;
                splits = 1;
                if (first + grid_x > num_q_blocks) {
                    const uint32_t cap = grid_x;
                    const uint32_t tail = num_q_blocks % cap;
                    const uint32_t base = num_q_blocks - tail;
                    const uint32_t slots = grid_y * cap - base;
                    const uint32_t slot = first - base + x_id;
                    // A partial Q tile can delay the first wave. With no other
                    // full wave to absorb the delay, keep the slices uniform.
                    const bool short_partial = base == cap && params.seq_len_q % BLOCK_Q != 0;
                    if (slots == cap || short_partial) {
                        split = slot / tail;
                        const uint32_t q = slot - split * tail;
                        q_tile = base + q;
                        splits = deep_gemm::math::ceil_div(slots - q, tail);
                    } else {
                        // Divide each residual Q tile into cap units. Row q starts
                        // with a prefix of q+1 units, then whole slices of length
                        // tail and a possible suffix. Pair long and short ends
                        // across the two waves so each pair spans tail units.
                        splits = cap;
                        if (slot >= tail && slot < cap) {
                            split = cap - slot;
                            extent = tail;
                            q_tile = base + (split - 1u) % tail;
                        } else {
                            const uint32_t edge = slot < tail ? tail - 1u - slot : tail + slot - cap;
                            if (edge >= 2u * tail - 1u) return;
                            extent = tail - (edge + 1u) / 2u;
                            const bool suffix = edge & 1u;
                            split = suffix ? cap - extent : 0u;
                            q_tile = base + (suffix ? (split - 1u) % tail : extent - 1u);
                        }
                    }
                } else if (alternate && (blockIdx.y & 1u)) {
                    q_tile = first + grid_x - 1u - x_id;
                }
            }
            if (q_tile >= num_q_blocks) return;

            if (pair_rings) {
                split += (blockIdx.x & 1u) * splits;
                splits *= 2;
            }
            block_q_idx = forward ? q_tile : num_q_blocks - 1u - q_tile;
            uint32_t s_min = static_cast<uint32_t>(params.seq_len_k), e_max = 0u;
            if constexpr (kGroupedKV) {
                // Each half warp covers all 16 rows. Broadcast a uniform
                // range before testing whether this CTA has any work.
                const uint32_t raw_q = block_q_idx * BLOCK_Q + lane_idx % BLOCK_Q;
                if (raw_q < static_cast<uint32_t>(params.seq_len_q))
                    load_q_range(raw_q, ks0, ke0);
                if (ks0 < ke0) { s_min = ks0; e_max = ke0; }
                #pragma unroll
                for (int step = BLOCK_Q / 2; step; step /= 2) {
                    s_min = min(s_min, __shfl_xor_sync(0xffffffffu, s_min, step));
                    e_max = max(e_max, __shfl_xor_sync(0xffffffffu, e_max, step));
                }
                s_min = __shfl_sync(0xffffffffu, s_min, 0);
                e_max = __shfl_sync(0xffffffffu, e_max, 0);
            } else {
                #pragma unroll 4
                for (uint32_t q = 0; q < BLOCK_Q; ++q) {
                    const uint32_t raw_q = block_q_idx * BLOCK_Q + q;
                    if (raw_q >= static_cast<uint32_t>(params.seq_len_q)) continue;
                    uint32_t ks, ke; load_q_range(raw_q, ks, ke);
                    if (ks < ke) { s_min = min(s_min, ks); e_max = max(e_max, ke); }
                }
            }
            if (s_min >= e_max) return;
            kv_start = (s_min / 4u) * 4u;
            kv_end = e_max;
            const uint32_t total_kv_blocks = deep_gemm::math::ceil_div(kv_end - kv_start, static_cast<uint32_t>(BLOCK_KV));
            const uint32_t split_begin = (total_kv_blocks * split) / splits;
            const uint32_t split_end = (total_kv_blocks * (split + extent)) / splits;
            if (split_begin >= split_end) return;
            kv_start += split_begin * BLOCK_KV;
            kv_end = min(kv_end, kv_start + (split_end - split_begin) * BLOCK_KV);

            // Each ring covers WARP_M rows of a KV block. Only its last panel can be empty.
            last_begin = kv_start + (split_end - split_begin - 1u) * BLOCK_KV + warp_offset;
            num_kv_blocks = split_end - split_begin - (kBalanceOutputTiles && last_begin >= kv_end);
        }
        // In the standard balanced layout each producer owns one K panel
        // and its scales. One warp issues all three copies for paired K.
        static_assert(!kWideBF16DSA || !kBalanceOutputTiles || kBatchKV <= WarpOnN);
        const uint32_t copy_slot = kGroupedKV ? (warp_n_idx + 1) % WarpOnN : warp_n_idx;
        const bool issues_k_copy = copy_slot < (kBalanceOutputTiles ? kBatchKV : 1u);
        auto run_panels = [&](auto paired) {
            // Keep the Q fragments local to each layout so the compiler
            // can allocate registers independently across the two paths.
            Tensor panel_q = thr_mma.partition_fragment_B(sB(_, _, 0));
            Tensor panel_q_view = smem_thr_copy_B.retile_D(panel_q);
            SFBRegType panel_sf_view;
            Tensor panel_q_sf = recast<uint32_t>(panel_sf_view);
            constexpr bool kPairs = decltype(paired)::value;
            constexpr int kWeightGroups = kGroupedKV ? 2 : 1;
            // Pack keys (4i, 4i+1) and (4i+2, 4i+3) in separate banks
            // of 128-byte rows. Each lane writes one quartet of logits.
            const uint32_t lane_col_off = kGroupedKV ? (t0 >> 1) * (WARP_M / 2) + t1 * (kPairs ? 4u : 1u)
                : (kNumHeads == 64 ? t0 : (t0 & 1u)) * 8u + t1;
            const uint32_t sfa_row = t0 * InstM + t1;
            using DefaultOperandAPanel = cutlass::gemm::config::DefaultGemm_AIU_Operand<
                cutlass::arch::PPU0015, ElementQK, false, Int<WARP_M>, Int<BLOCK_K>, false>;
            using LoadKPanel = typename DefaultOperandAPanel::CopyInst;
            using LoadSFPanel = cute::PPU0015_AIU_LOAD<cute::Int<WARP_M * 32>, uint32_t, false, 1, WARP_M, false>;
            using LoadSFBatch = cute::PPU0015_AIU_LOAD<cute::Int<kBatchKV * WARP_M * 32>, uint32_t, false, kBatchKV, WARP_M, false>;
            using FragAType = decltype(make_fragment_like(thr_mma.partition_fragment_A(sA(_, _, 0))(_, _0{}, _0{})));
            constexpr uint32_t kPanelKStageStride = WARP_M * BLOCK_K;
            constexpr uint32_t kRows = WarpOnM * kRingSlots * WARP_M;
            constexpr auto kDataOffset = offsetof(SharedStorage, smem_k);
            constexpr auto kScaleOffset = offsetof(SharedStorage, smem_k_sf);
            static_assert(!kGroupedKV || (kDataOffset + kRows * BLOCK_K <= kScaleOffset &&
                          kScaleOffset + kRows * sizeof(uint32_t) <= offsetof(SharedStorage, smem_weight)));
            ElementQK* const panel_k_base = reinterpret_cast<ElementQK*>(smem_buf + kDataOffset)
                                             + kv_ring * kRingStride * kPanelKStageStride;
            uint32_t* const panel_sf_base = reinterpret_cast<uint32_t*>(smem_buf + kScaleOffset)
                                            + kv_ring * kRingStride * WARP_M;

            tBgB.data() = tBgB.data() + static_cast<size_t>(block_q_idx) * BLOCK_Q * kNumHeads * BLOCK_K;
            tSFBgSFB.data() = tSFBgSFB.data() + static_cast<size_t>(block_q_idx) * BLOCK_Q * kNumHeads;
            tWgW.data() = tWgW.data() + static_cast<size_t>(block_q_idx) * BLOCK_Q * kNumHeads;

            // The first load must fit below Q. After the barrier both
            // banks can use all their slots, including recycled Q storage.
            constexpr bool kStagger = kSingleRing || (kGroupedKV && cute::is_same_v<StrideKType, uint32_t>);
            static_assert(!kSingleRing || kBatchKV == kNumKVStages + 1);
            // A bank occupies kBatchKV half-panels. Before recycling Q,
            // the second bank must end within 2*kNumKVStages half-panels.
            constexpr int kWarmTiles = 2 * kNumKVStages - kBatchKV;
            static_assert(!kPairs || (kWarmTiles > 0 && kWarmTiles <= kBatchKV));
            const uint32_t lead = kPairs ? kBatchKV - kWarmTiles + (blockIdx.x & 1u)
                : kSingleRing ? 1u + (blockIdx.x & 1u) * (kBatchKV / 2u)
                : kStagger ? (blockIdx.x + (kBatchKV / 2u) * kv_ring) % kBatchKV : 0u;
            const uint32_t first_width = kBatchKV - lead;
            const bool copies = kPairs ? copy_slot == 0 : issues_k_copy;
            auto prefetch_kv_batch = [&](uint32_t batch_kv_idx, uint32_t half) {
                if (!copies) return;
                cute::AiuDesc k_desc{}, sf_desc{};
                k_desc.dim_w = k_desc.stride_w = BLOCK_K;
                auto* dst_k = panel_k_base + half * (kHalfStride * kPanelKStageStride);
                auto* dst_sf = panel_sf_base + half * (kHalfStride * WARP_M);
                const uint32_t base_row = kv_start + batch_kv_idx * BLOCK_KV + warp_offset;
                if constexpr (kPairs) {
                    // One producer issues both key banks and their scales. The
                    // second bank starts two rows into each quartet of keys.
                    auto load_panels = [&](auto tiles) {
                        constexpr int width = decltype(tiles)::value * WARP_M;
                        constexpr int rows = width / 4;
                        using Load = cute::PPU0015_AIU_LOAD<cute::Int<rows * 2 * BLOCK_K * 8>,
                                                           ElementQK, false, rows, 2 * BLOCK_K, true>;
                        using Scales = cute::PPU0015_AIU_LOAD<cute::Int<width * 32>,
                                                             uint32_t, false, 1, width, false>;
                        k_desc.dim_w = 2 * BLOCK_K;
                        k_desc.stride_w = 4 * BLOCK_K;
                        sf_desc.dim_w = kv_end;
                        sf_desc.stride_w = (kv_end + 3u) & ~3u;
                        sf_desc.dim_h = 1;
                        auto load_pair = [&](uint32_t part) {
                            k_desc.dim_h = (kv_end + 3u - 2u * part) / 4u;
                            Load::copy(dst_k + part * kBatchKV * (kPanelKStageStride / 2),
                                       params.ptr_k + part * 2 * BLOCK_K, k_desc, 0, base_row / 4);
                        };
                        load_pair(0);
                        load_pair(1);
                        Scales::copy(dst_sf, params.k_sf, sf_desc, base_row, 0);
                    };
                    if (batch_kv_idx) load_panels(Int<kBatchKV>{});
                    else load_panels(Int<kWarmTiles>{});
                } else {
                    const bool full_batch = !kBalanceOutputTiles && base_row + (kBatchKV - 1u) * BLOCK_KV + WARP_M <= kv_end;
                    k_desc.dim_h = WARP_M;
                    sf_desc.dim_w = WARP_M;
                    sf_desc.dim_h = full_batch ? kBatchKV : 1;
                    sf_desc.stride_w = full_batch ? BLOCK_KV : WARP_M;
                    #pragma unroll
                    for (uint32_t i = 0; i < (kBalanceOutputTiles ? 1u : kBatchKV); ++i) {
                        const uint32_t s = kBalanceOutputTiles ? copy_slot : i;
                        const uint32_t row_off = base_row + s * BLOCK_KV;
                        if ((full_batch || row_off < kv_end) && (!kStagger || batch_kv_idx || s < first_width)) {
                            if constexpr (kGroupedKV) {
                                // Keep both tensor bases invariant. AIU zero-pads the final
                                // partial panel at kv_end, including a non-aligned row end.
                                k_desc.dim_h = kv_end;
                                sf_desc.dim_w = kv_end;
                                sf_desc.stride_w = (kv_end + 3u) & ~3u;
                                LoadSFPanel::copy(dst_sf + s * WARP_M, params.k_sf, sf_desc, row_off, 0);
                                LoadKPanel::copy(dst_k + s * kPanelKStageStride, params.ptr_k, k_desc, 0, row_off);
                            } else {
                                if (!full_batch)
                                    k_desc.dim_h = sf_desc.dim_w = min(static_cast<uint32_t>(WARP_M), kv_end - row_off);
                                LoadKPanel::copy(dst_k + s * kPanelKStageStride,
                                                 params.ptr_k + static_cast<size_t>(row_off) * BLOCK_K, k_desc, 0, 0);
                                if (!full_batch)
                                    LoadSFPanel::copy(dst_sf + s * WARP_M, params.k_sf + row_off, sf_desc, 0, 0);
                            }
                        }
                    }
                    if (full_batch)
                        LoadSFBatch::copy(dst_sf, params.k_sf + base_row, sf_desc, 0, 0);
                }
                cp_async_fence();
            };

            {
                const int residual_n = (params.seq_len_q - static_cast<int>(block_q_idx * BLOCK_Q)) * kNumHeads;
                gmem_tiled_copy_B.desc_.dim_h = residual_n;
                gmem_tiled_copy_SFB.desc_.dim_w = residual_n;
                gmem_tiled_copy_weight.desc_.dim_w = residual_n;
                copy_aiu(gmem_tiled_copy_B, tBgB(_, _, _, 0), tBsB(_, _, _, 0), warp_idx);
                copy_aiu<true>(gmem_tiled_copy_SFB, tSFBgSFB(_, _, _, 0), tSFBsSFB(_, _, _, 0),
                               gmem_tiled_copy_weight, tWgW(_, _, _, 0), tWsW(_, _, _, 0), warp_idx);
            }
            if constexpr (kGroupedKV) cp_async_fence();
            prefetch_kv_batch(0u, 0u);
            if (!copies) cp_async_fence();
            if constexpr (kGroupedKV) cp_async_wait<1>();
            else cp_async_wait<0>();
            __syncthreads();

            copy(smem_tiled_copy_B, tCsB(_, _, _, 0), panel_q_view);
            copy(smem_tiled_copy_SFB, tCsSFB(_, _, _, 0), panel_sf_view);
            // In paired mode, columns 0..7 encode (KV half, query, key parity).
            // The two BF16 values of each result word are adjacent keys.
            constexpr int kWeightBanks = kPairs ? MmaIterM : kWeightGroups;
            uint32_t weights[kWeightBanks][8];
            auto& tc_w = weights[0];
            {
                const uint32_t* w32 = reinterpret_cast<const uint32_t*>(sW(_, _, 0).data().get()) + warp_n_idx * 32;
                if constexpr (kGroupedKV) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const auto w = deep_gemm::tix::ld_shared_u32(w32 + i * 4 + t0);
                        #pragma unroll
                        for (int group = 0; group < kWeightBanks; ++group) {
                            const int col = kPairs ? (group / 2) * 4 + group % 2 : group * 4;
                            weights[group][i] = (i / 4 * 2 + col == t1) ? w : 0u;
                        }
                    }
                } else if constexpr (kNumHeads == 64) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) tc_w[i] = deep_gemm::tix::ld_shared_u32(w32 + i * 4 + t0);
                } else {
                    const bool is_q0 = (t1 == 0u || t1 == 2u), is_q1 = (t1 == 4u || t1 == 6u);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        tc_w[i]     = is_q0 ? deep_gemm::tix::ld_shared_u32(w32 + i * 4 + t0) : 0u;
                        tc_w[i + 4] = is_q1 ? deep_gemm::tix::ld_shared_u32(w32 + 16u + i * 4 + t0) : 0u;
                    }
                }
            }
            // Finish every Q and scale read before recycling their storage.
            // Empty rings must also participate in this CTA-wide barrier.
            if constexpr (kGroupedKV) {
                cp_async_wait<0>();
                __syncthreads();
            }
            if (kBalanceOutputTiles && !num_kv_blocks) return;
            if (first_width < num_kv_blocks) prefetch_kv_batch(first_width, 1u);

            const uint32_t query_in_warp = kGroupedKV ? (t0 & 1u) : (kNumHeads == 32 ? t0 >> 1 : 0u);
            const uint32_t local_q = warp_n_idx * WARP_Q + query_in_warp;
            const uint32_t my_q_idx = block_q_idx * BLOCK_Q + local_q;
            uint32_t my_k_start = 0u, my_k_len = 0u;
            if constexpr (kGroupedKV) {
                my_k_start = __shfl_sync(0xffffffffu, ks0, local_q);
                my_k_len = __shfl_sync(0xffffffffu, ke0 - ks0, local_q);
            } else if (my_q_idx < static_cast<uint32_t>(params.seq_len_q)) {
                uint32_t ks, ke;
                load_q_range(my_q_idx, ks, ke);
                my_k_start = ks;
                my_k_len = ke - ks;
            }
            ElementLogits* const my_row_ptr = params.logits + static_cast<StrideKType>(my_q_idx) * params.stride_k;
            uint32_t tile_rel = kv_start + warp_offset + lane_col_off - my_k_start;
            constexpr uint32_t kMaxTileOff = kPairs ? 3u : kGroupedKV ? 3u * (InstM / 2) : (kNumHeads == 64 ? 2u : 3u) * InstM;
            const uint32_t fast_k_len = my_k_len > kMaxTileOff ? my_k_len - kMaxTileOff : 0u;

            // The swizzled load addresses shared memory in 16-byte units.
            const uint32_t panel_base_16 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(panel_k_base) >> 4);
            auto load_k_frag = [&](uint32_t stage, auto k_block, auto m_block, FragAType& dst) {
                if constexpr (kGroupedKV) {
                    using Op = typename DefaultOperandAPanel::SmemCopyOp;
                    const int base = panel_base_16 + stage * (kPanelKStageStride / (kPairs ? 32 : 16));
                    using PairOp = cute::PPU0015_TSM_LD_SWZL<ElementQK, WARP_M / 2, BLOCK_K * 2, false, false, 1>;
                    using Load = cute::conditional_t<kPairs, PairOp, Op>;
                    // Pick key parity in the base address. The second row group
                    // comes from the other bank, two keys later in the quartet.
                    const int row = kPairs ? (int(m_block) / 2) * (WARP_M / 4) + int(m_block) % 2
                                           : int(m_block) * InstM;
                    constexpr int bank_stride = (WARP_M / 2) * kBatchKV * BLOCK_K / 16;
                    const int offset = (row * BLOCK_K + int(k_block) * 32) / 16;
                    cute::PPU0015_TSM_LD_SWZL_IMPL<ElementQK, false>()(
                        reinterpret_cast<int*>(cute::raw_pointer_cast(dst.data())),
                        base + offset, Load::lbo, kPairs ? bank_stride : Load::sbo, Load::swzl_mode);
                } else {
                    DefaultOperandAPanel::SmemCopyOp::copy(
                        cute::raw_pointer_cast(dst.data()), panel_k_base + stage * kPanelKStageStride,
                        int(k_block) * 32, int(m_block) * InstM, 0, 0);
                }
            };
            auto low = [](uint32_t v) {
                return DG_LOW2BF16(reinterpret_cast<const __ppu_bfloat162&>(v));
            };
            auto tc02_pack = [&](uint32_t lo, uint32_t hi) -> __ppu_bfloat16 {
                const uint32_t rv = (t0 & 1u) ? hi : lo;
                return low(rv);
            };

            // Carry only one converted fragment across substeps.
            struct Fragment { uint32_t group[kWeightGroups][16 / kWeightGroups]; };
            Fragment prev_frag;
            uint32_t sfa0 = 0u, sfa1 = 0u;
            ElementLogits pend[3];
            // Paired mode folds all four fragments into one packed result.
            uint32_t carry_lo[2] = {}, carry_hi[2] = {};
            auto fold = [&](uint32_t& lo, uint32_t& hi, int bank, int i) {
                const uint32_t* a = prev_frag.group[i / 2] + 4 * (i % 2);
                cute::PPU0015_16x8x16_BF16BF16BF16BF16_TN::fma(
                    lo, hi, a[0], a[1], a[2], a[3], weights[bank][2 * i], weights[bank][2 * i + 1], lo, hi);
            };
            uint32_t next_scale_lo, next_scale_hi;
            auto load_scales = [&](const uint32_t* base) {
                if constexpr (kPairs) {
                    // lane_col_off is a multiple of four. Select 0/2 or 1/3.
                    next_scale_lo = base[lane_col_off | (t0 & 1u)];
                    next_scale_hi = base[lane_col_off | t0 | 2u];
                } else {
                    next_scale_lo = base[sfa_row];
                    next_scale_hi = base[sfa_row + InstM / 2];
                }
            };
            // Reuse the first K fragment register across consecutive substeps.
            FragAType ka0;
            auto run_step = [&](uint32_t stage, const uint32_t* stage_sf, auto m_block,
                                auto emit_prev, auto do_emit_tag, bool has_next) {
                FragAType ka1;
                if constexpr (!kGroupedKV) load_k_frag(stage, _0{}, m_block, ka0);
                uint32_t row0 = 0u, row1 = 0u;
                constexpr int m = decltype(m_block)::value;
                constexpr bool first = m == 0;
                if constexpr (first) {
                    if constexpr (!kGroupedKV)
                        load_scales(stage_sf);
                    row0 = next_scale_lo;
                    row1 = next_scale_hi;
                }
                if constexpr (kGroupedKV) {
                    // The first panel gets its scales at the ring boundary.
                    // Later panels reuse the scales loaded by run_m123.
                    if constexpr (!kPairs || first)
                        load_k_frag(stage, _0{}, m_block, ka0);
                    if constexpr (!kPairs) {
                        if constexpr (first) __ppu_sched_bound();
                        load_k_frag(stage, _1{}, m_block, ka1);
                    }
                }
                constexpr int prev = (m + MmaIterM - 1) % MmaIterM;
                constexpr int half = kGroupedKV ? prev / 2 : 0;
                constexpr int chain = kPairs ? 0 : prev % 2;
                constexpr int bank = kPairs ? prev : half;
                constexpr bool resume = kPairs || half != 0;
                uint32_t lo[1] = {resume ? carry_lo[chain] : 0u};
                uint32_t hi[1] = {resume ? carry_hi[chain] : 0u};
                constexpr bool reduce = decltype(do_emit_tag)::value;
                if constexpr (reduce) {
                    if constexpr (kGroupedKV) {
                        if constexpr (!kPairs || prev % 2) fold(lo[0], hi[0], bank, 0);
                        if constexpr (!kPairs || prev != 0) fold(lo[0], hi[0], bank, 2);
                        fold(lo[0], hi[0], bank, 1);
                        if constexpr (kPairs) fold(lo[0], hi[0], bank, 3);
                    } else {
                        deep_gemm::tc02_reduce_bf16<4>(prev_frag.group, tc_w, lo, hi);
                    }
                }
                if constexpr (!kGroupedKV || kPairs) load_k_frag(stage, _1{}, m_block, ka1);
                if constexpr (!first && kGroupedKV)
                    __ppu_sched_bound();
                if constexpr (first) {
                    sfa0 = __byte_perm(row0, row1, 0x5410);
                    sfa1 = __byte_perm(row0, row1, 0x7632);
                }
                Tensor accum_m = make_tensor<float>(Shape<_8, _1, Int<N_BLOCK>>{});
                clear(accum_m);
                MMA_Atom<MmaInst> mma_atom;
                for_each(make_int_sequence<2>{}, [&](auto kb) {
                    auto& ka = decltype(kb)::value == 0 ? ka0 : ka1;
                    const uint32_t sfa = decltype(kb)::value == 0 ? sfa0 : sfa1;
                    #pragma unroll
                    for (int step = 0; step < N_BLOCK; ++step) {
                        // Alternate queries without changing the K order of either dot product.
                        const int n = kPairs ? (step % 2) * (N_BLOCK / 2) + step / 2
                                             : kGroupedKV ? N_BLOCK - 1 - step : step;
                        Tensor s = make_tensor<uint32_t>(Int<4>{});
                        s[0] = sfa;
                        s[1] = panel_q_sf(_, _, kb)[n / n_group];
                        s[2] = m_block;
                        s[3] = n % n_group;
                        Tensor d = accum_m(_, _0{}, n);
                        cute::mma_unpack(mma_atom, d, ka, panel_q(_, n, kb), d, s);
                    }
                    if constexpr (kGroupedKV && !kPairs && decltype(kb)::value == 0) {
                        // Hide the final group between independent FP4 operations.
                        if constexpr (!first) __ppu_sched_bound();
                        if constexpr (reduce) fold(lo[0], hi[0], bank, 3);
                    }
                });
                if constexpr (reduce) {
                    if constexpr (!kGroupedKV) {
                        emit_prev(tc02_pack(lo[0], hi[0]));
                    } else if constexpr (kPairs || half == 0) {
                        carry_lo[chain] = lo[0];
                        carry_hi[chain] = hi[0];
                        if constexpr (prev == MmaIterM - 1) emit_prev(low(hi[0]));
                    } else if constexpr (prev == 2) {
                        pend[0] = low(lo[0]);
                        pend[1] = low(hi[0]);
                    } else {
                        pend[2] = low(lo[0]);
                        emit_prev(low(hi[0]));
                    }
                }
                __ppu_sched_bound();
                // Overlap the next panel's scales with the current BF16 conversions.
                if constexpr (kGroupedKV && m == MmaIterM - 2) {
                    if (has_next)
                        load_scales(stage_sf + WARP_M);
                }
                if constexpr (kGroupedKV) {
                    // FP4 issues columns 0, 2, 1, 3. Convert column 0 before
                    // waiting on column 1 of the same query.
                    if constexpr (kPairs) {
                        #pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            uint32_t column[4];
                            deep_gemm::cvt_accum_to_bf16x2_buf<4>(accum_m, 0, column, n);
                            #pragma unroll
                            for (int i = 0; i < 4; ++i)
                                prev_frag.group[0][4 * n + i] = column[i];
                            if (n == 0) __ppu_sched_bound();
                        }
                    } else {
                        deep_gemm::cvt_accum_to_bf16x2_buf<8>(accum_m, 0, prev_frag.group[0], 0);
                    }
                    __ppu_sched_bound();
                    // Start the next K read while converting the second query.
                    if constexpr (kPairs && m + 1 < MmaIterM)
                        load_k_frag(stage, _0{}, Int<m + 1>{}, ka0);
                    deep_gemm::cvt_accum_to_bf16x2_buf<8>(accum_m, 0, prev_frag.group[1], 2);
                } else {
                    deep_gemm::cvt_accum_to_bf16x2_buf<16>(accum_m, 0, prev_frag.group[0]);
                }
                __ppu_sched_bound();
                // Start group 0 on even fragments and group 2 on the first.
                // The next substep finishes the original 0, 2, 1, 3 sequence.
                if constexpr (kPairs && m % 2 == 0) {
                    if constexpr (first) carry_lo[0] = carry_hi[0] = 0;
                    fold(carry_lo[0], carry_hi[0], m_block, 0);
                    if constexpr (first) fold(carry_lo[0], carry_hi[0], m_block, 2);
                    __ppu_sched_bound();
                }
            };
            auto run_m123 = [&](uint32_t sk, const uint32_t* ssf, bool has_next) {
                for_each(make_int_sequence<3>{}, [&](auto i) {
                    run_step(sk, ssf, Int<decltype(i)::value + 1>{},
                             [&](ElementLogits v) { pend[decltype(i)::value] = v; }, cute::true_type{}, has_next);
                });
            };
            auto store_and_advance = [&](ElementLogits v3, auto interior) {
                // Keep both the vector and the partial store on the same packed path.
                const uint32_t x = kPairs ? carry_lo[0] : 0u;
                const uint32_t y = kPairs ? carry_hi[0] : 0u;
                auto emit = [&](auto put) {
                    if constexpr (kPairs) {
                        put(0, low(x));
                        put(2, low(y));
                        put(1, low(x >> 16));
                        put(3, low(y >> 16));
                    } else if constexpr (kNumHeads == 64) {
                        put(0u, (t0 & 2u) ? pend[1] : pend[0]);
                        put(2u * InstM, (t0 & 2u) ? v3 : pend[2]);
                    } else {
                        put(0u, pend[0]);
                        constexpr uint32_t step = kGroupedKV ? InstM / 2 : InstM;
                        put(step, pend[1]);
                        put(2u * step, pend[2]);
                        put(3u * step, v3);
                    }
                };
                if ((kPairs && decltype(interior)::value) || tile_rel < fast_k_len) {
                    ElementLogits* p = my_row_ptr + tile_rel;
                    if constexpr (kPairs) {
                        *reinterpret_cast<uint2*>(p) = make_uint2(x, y);
                    } else {
                        emit([&](uint32_t o, ElementLogits v) { p[o] = v; });
                    }
                } else {
                    emit([&](uint32_t o, ElementLogits v) {
                        if (tile_rel + o < my_k_len)
                            my_row_ptr[tile_rel + o] = v;
                    });
                }
                tile_rel += BLOCK_KV;
            };

            // The paired path checks all Q rows before the first load.
            // Only the drain may contain a partial panel.
            auto store_inner = [&](ElementLogits v) { store_and_advance(v, cute::true_type{}); };

            const uint32_t num_batches = deep_gemm::math::ceil_div(num_kv_blocks + lead, kBatchKV);
            if constexpr (kGroupedKV) load_scales(panel_sf_base);
            run_step(0u, panel_sf_base, _0{}, [](ElementLogits) {}, cute::false_type{}, false);
            for (uint32_t b = 0u; b < num_batches; ++b) {
                const uint32_t half_k = (b & 1u) * kHalfStride * (kPairs ? 2u : 1u);
                const uint32_t* half_sf = panel_sf_base + (b & 1u) * (kHalfStride * WARP_M);
                if (b > 0u) {
                    // prefetch_kv_batch already commits each group. Waiting for
                    // it directly avoids an empty commit on every ring swap.
                    if constexpr (kPairs)
                        deep_gemm::tix::LdgStsGroupWait<0>();
                    else if (kGroupedKV || copies)
                        cp_async_wait<0>();
                    __ppu_barrier_sync(5 + kv_ring, NumThreadsPerCTA / WarpOnM, 0u);
                    if (kStagger ? b + 1u < num_batches : (b + 1u) * kBatchKV < num_kv_blocks)
                        prefetch_kv_batch(kStagger ? b * kBatchKV + first_width : (b + 1u) * kBatchKV, 1u - (b & 1u));
                    if constexpr (kGroupedKV) load_scales(half_sf);
                    run_step(half_k, half_sf, _0{}, store_inner, cute::true_type{}, false);
                }
                const uint32_t batch_tiles = !kStagger || b ? min(kBatchKV, num_kv_blocks + lead - b * kBatchKV)
                                               : min(first_width, num_kv_blocks);
                run_m123(half_k, half_sf, batch_tiles > 1);
                for_each(make_int_sequence<kBatchKV - 1>{}, [&](auto s_idx) {
                    constexpr uint32_t s = decltype(s_idx)::value + 1u;
                    if (s < batch_tiles) {
                        const uint32_t sk = half_k + s;
                        const uint32_t* ssf = half_sf + s * WARP_M;
                        run_step(sk, ssf, _0{}, store_inner, cute::true_type{}, false);
                        run_m123(sk, ssf, s + 1 < batch_tiles);
                    }
                });
            }
            // Drain the final fragment before applying per-row store bounds.
            const uint32_t last_frag = kv_start + (num_kv_blocks - 1u) * BLOCK_KV +
                                       warp_offset + WARP_M - InstM;
            if constexpr (kGroupedKV) {
                if constexpr (kPairs) {
                    // The last paired fragment starts at the first odd key in the upper half.
                    if (kv_end - last_begin > WARP_M / 2 + 1) {
                        fold(carry_lo[0], carry_hi[0], 3, 0);
                        fold(carry_lo[0], carry_hi[0], 3, 2);
                        fold(carry_lo[0], carry_hi[0], 3, 1);
                        fold(carry_lo[0], carry_hi[0], 3, 3);
                    }
                } else if (last_frag < kv_end) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        fold(carry_lo[1], carry_hi[1], 1, i);
                }
                pend[2] = low(carry_lo[1]);
                store_and_advance(low(carry_hi[1]), cute::false_type{});
            } else {
                uint32_t lo[1] = {}, hi[1] = {};
                if (!kBalanceOutputTiles || last_frag < kv_end)
                    deep_gemm::tc02_reduce_bf16<4>(prev_frag.group, tc_w, lo, hi);
                store_and_advance(tc02_pack(lo[0], hi[0]), cute::false_type{});
            }
            if (kGroupedKV || copies) cp_async_wait<0>();
        };
        if constexpr (kWideBF16DSA) {
            // Each warp sees every Q row. The vote must agree across all warps
            // because both layouts contain CTA-wide barriers. Require aligned
            // output quartets and full coverage through the penultimate panel.
            if constexpr (kSingleRing) {
                if (__all_sync(0xffffffffu, ks0 <= kv_start && ke0 >= last_begin &&
                               !((ks0 | uint32_t(params.stride_k) | uint32_t(params.seq_len_k)) & 3u)) &&
                    (block_q_idx + 1u) * BLOCK_Q <= uint32_t(params.seq_len_q) && kv_end >= 4u) {
                    run_panels(cute::true_type{});
                    return;
                }
            }
            run_panels(cute::false_type{});
        } else {

        Tensor accum = partition_fragment_C(tiled_mma, take<0, 2>(TileShape{}));
        Tensor tCrA = thr_mma.partition_fragment_A(sA(_, _, 0));

        CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum));
        CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum));
        CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));

        // S2R copies for A
        auto smem_tiled_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
        auto smem_thr_copy_A = smem_tiled_copy_A.get_thread_slice(warp_idx * 32);
        Tensor tCsA = smem_thr_copy_A.partition_S(make_mix_tensor_like(sA));
        Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);
        CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));
        CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCrA_copy_view));

        // ── SFA s2r setup ─────────────────────────────────────────────────
        Tensor sSFAUint16 = recast<uint16_t>(sSFA);
        // Scale fragments follow the same warp and M-block strides as K.
        using KvScaleLayout = cute::conditional_t<InterleaveM,
            Layout<Shape<Shape<Int<WarpOnM>, Int<MmaIterM>>, Shape<_2, _8, _2>, Int<kNumKVStages>>,
                   Stride<Stride<Int<WarpMStride * 2>, Int<MmaMStride * 2>>, Stride<_16, _2, _1>, Int<BLOCK_M * 2>>>,
            sSFATransLayout>;
        Tensor sSFATrans = make_tensor(sSFAUint16.data(), KvScaleLayout{});
        SmemTiledCopySFA smem_tiled_copy_SFA;
        auto smem_thr_copy_SFA = smem_tiled_copy_SFA.get_slice(warp_m_idx * 32 + lane_idx);
        Tensor tCsSFA = smem_thr_copy_SFA.partition_S(sSFATrans);
        Tensor tCrSFA_stage = smem_thr_copy_SFA.partition_D(sSFATrans(_, _, 0));
        using SFARegType = decltype(make_fragment_like(tCrSFA_stage));
        SFARegType tCrSFA_copy_view;

        // FP4 scale as uint32_t for the 6-operand gemm
        Tensor tCrSFA = recast<uint32_t>(tCrSFA_copy_view);

        // ── Weights s2r setup ─────────────────────────────────────────────
        constexpr int elem_weights = WARP_QH / 4;
        Tensor sW_copy = make_tensor(sW.data(), sWCopyLayout{});
        SmemTiledCopyWeights smem_tiled_copy_weights;
        auto smem_thr_copy_weights = smem_tiled_copy_weights.get_slice(warp_n_idx * 4 + lane_idx % 4);
        Tensor tCsW = smem_thr_copy_weights.partition_S(sW_copy);
        Tensor tCrW_copy_view = make_tensor_like(tCsW(_, _, _, 0));
        using WeightRegLayout = Layout<Shape<Shape<_2, _2, _2>, Int<MmaIterN>>, Stride<Stride<_1, _0, _2>, _4>>;
        // The S2R helper copies or converts weights into the epilogue tensor.
        alignas(4) ElementLogits weights[elem_weights];
        // Avg variants
        float scale_q = 1.0f;
        if constexpr (kScaleMode == deep_gemm::kScaleModeQScalar) {
            scale_q = __ldg(params.weights);
        }
        // Only kScaleModeQRow reads scale_q_row
        float scale_q_row[WARP_Q];

        static constexpr bool kCompressedBF16DSA = kIsCompressedLogits &&
            kScaleMode == deep_gemm::kScaleModeWeights &&
            cute::is_same_v<ElementWeights, __ppu_bfloat16>;
        static_assert(!kCompressedBF16DSA ||
                      (WARP_N == 64 && MmaIterM == 4 && (WARP_Q == 1 || WARP_Q == 2) &&
                       kNumKVStages == 3 && kMBlockGroup == 1 && WarpInterleaving),
                      "Compressed BF16 DSA requires the interleaved wide tile");
        constexpr bool kTwoQueriesPerWarp = kCompressedBF16DSA && WARP_Q == 2;
        constexpr bool kTensorHeadReduction = kCompressedBF16DSA;
        Tensor tCrW = make_tensor(static_cast<ElementLogits*>(weights), WeightRegLayout{});
        uint32_t column_weights[4 * MmaIterN];

        // ── Block scheduler (non-paged) ───────────────────────────────────
        // The template permits balancing; every CTA probes the same global
        // rows and selects the same scheduler. Sampling is a performance
        // heuristic, not a proof that every row has a long/full window.
        bool balance_active = false;
        if constexpr (kBalanceOutputTiles) {
            if (params.seq_len_q <= 0 || params.seq_len_k <= 0) return;
            const uint32_t probe_q[3] = {
                0u, static_cast<uint32_t>(params.seq_len_q / 2),
                static_cast<uint32_t>(params.seq_len_q - 1)};
            balance_active = true;
            #pragma unroll
            for (int probe = 0; probe < 3; ++probe) {
                const int probe_start = min(max(__ldg(params.cu_seq_len_k_start + probe_q[probe]), 0), params.seq_len_k);
                const int probe_end = min(max(__ldg(params.cu_seq_len_k_end + probe_q[probe]), 0), params.seq_len_k);
                const uint32_t probe_span = probe_end > probe_start
                    ? static_cast<uint32_t>(probe_end - probe_start) : 0u;
                // Widen before multiplying: exact span >= 3*K/4, including
                // K values not divisible by four, without unsigned underflow.
                balance_active &= uint64_t(probe_span) * 4 >= uint64_t(params.seq_len_k) * 3;
            }
        }
        const auto& num_q_blocks = deep_gemm::math::ceil_div(params.seq_len_q, BLOCK_Q);
        uint32_t block_q_idx = blockIdx.x, q_iter_idx = 0;
        uint32_t full_kv_blocks = 0;
        uint64_t output_tile_idx = 0, output_tile_end = 0;
        if constexpr (kBalanceOutputTiles) {
            if (balance_active) {
                // Divide independent output tiles, never the dot-product dimension.
                full_kv_blocks = deep_gemm::math::ceil_div(params.seq_len_k, BLOCK_KV);
                const uint64_t full_tile_count = uint64_t(num_q_blocks) * full_kv_blocks;
                output_tile_idx = full_tile_count * blockIdx.x / gridDim.x;
                output_tile_end = full_tile_count * (uint64_t(blockIdx.x) + 1) / gridDim.x;
            }
        }
        // Per-token KV range arrays for compressed logits mode (dead code when kIsCompressedLogits=false)
        uint32_t seq_k_start[BLOCK_Q], seq_k_end[BLOCK_Q];
        uint32_t full_kv_start = 0, full_kv_end = 0;
        uint32_t row_k_start = 0, row_k_len = 0;
        // Initialized for a nonempty interior. The two-query path also folds in the lane's output column.
        StrideKType full_output_offset = 0;
        __ppu_bfloat162 previous_m_blocks[kTwoQueriesPerWarp ? 1 : 3];
        uint32_t query_starts[2], query_lengths[2];

        // ── Variables ─────────────────────────────────────────────────────
        clear(accum);
        auto tKgK = tAgA;
        auto tSFKgSFK = tSFAgSFA;
        auto tQgQ = tBgB;
        auto tSFQgSFQ = tSFBgSFB;
        auto tWgW_base = tWgW;

        const auto& warp_offset = warp_m_idx * WarpMStride;
        const auto& v_0_offset = lane_idx / 4 + 0;
        const auto& v_1_offset = lane_idx / 4 + 8;
        uint32_t warp_q_idx = warp_idx / WarpOnM;
        int warp_group_id = warp_idx / 8;
        // For DSA, the first warp of group 1 issues both K and K-scale copies.
        int kv_copy_warp = kCompressedBF16DSA ? warp_idx - NumThreadsPerCTA / (2 * 32) : warp_idx;
        // Lane bit 0 selects a query for H32 and a KV column for H64.
        const uint32_t r_mine = lane_idx & 1;
        const uint32_t v_offset_mine = r_mine ? v_1_offset : v_0_offset;

        auto load_q_g2s = [&](uint32_t block_q_idx, uint32_t q_stage_idx) {
            int residual_n = (params.seq_len_q - block_q_idx * BLOCK_Q) * kNumHeads;
            gmem_tiled_copy_B.desc_.dim_h = residual_n;
            gmem_tiled_copy_SFB.desc_.dim_w = residual_n;
            copy_aiu(gmem_tiled_copy_B, tBgB(_, _, _, 0), tBsB(_, _, _, q_stage_idx), warp_idx);
            if constexpr (kScaleMode == deep_gemm::kScaleModeWeights) {
                gmem_tiled_copy_weight.desc_.dim_w = residual_n;
                copy_aiu<true>(gmem_tiled_copy_SFB, tSFBgSFB(_, _, _, 0), tSFBsSFB(_, _, _, q_stage_idx), gmem_tiled_copy_weight,
                               tWgW(_, _, _, 0), tWsW(_, _, _, q_stage_idx), warp_idx);
            } else {
                copy_aiu(gmem_tiled_copy_SFB, tSFBgSFB(_, _, _, 0), tSFBsSFB(_, _, _, q_stage_idx), warp_idx);
            }
        };

        auto load_kv_g2s = [&](int residual_m, uint32_t smem_stage) {
            gmem_tiled_copy_A.desc_.dim_h = residual_m;
            gmem_tiled_copy_SFA.desc_.dim_w = residual_m;
            copy_aiu<!kCompressedBF16DSA>(gmem_tiled_copy_A, tAgA(_, _, _, 0), tAsA(_, _, _, smem_stage), gmem_tiled_copy_SFA,
                                     tSFAgSFA(_, _, _, 0), tSFAsSFA(_, _, _, smem_stage), kv_copy_warp);
            tAgA.data() = tAgA.data() + BLOCK_KV * BLOCK_K;
            tSFAgSFA.data() = tSFAgSFA.data() + BLOCK_KV;
        };

        auto load_weights_s2r = [&](uint32_t q_stage_idx) {
            if constexpr (kCompressedBF16DSA) {
                deep_gemm::load_weights_from_smem_ld_shared<ElementWeights, ElementLogits, WARP_N>(
                    sW(_, _, q_stage_idx), weights, lane_idx, warp_q_idx);
                if constexpr (kTwoQueriesPerWarp) {
                    #pragma unroll
                    for (int i = 0; i < elem_weights / 2; ++i) {
                        uint32_t pair;
                        __builtin_memcpy(&pair, weights + 2 * i, sizeof(pair));
                        column_weights[2 * i] = __byte_perm(pair, pair, 0x1010);
                        column_weights[2 * i + 1] = __byte_perm(pair, pair, 0x3232);
                    }
                }
            } else {
                copy(smem_tiled_copy_weights, tCsW(_, _, _, q_stage_idx), tCrW_copy_view);
                deep_gemm::load_weights_from_copy_view<ElementWeights, ElementLogits>(
                    tCrW_copy_view, weights, elem_weights);
            }
        };

        auto load_q_s2r = [&](uint32_t q_stage_idx) {
            copy(smem_tiled_copy_B, tCsB(_, _, _, q_stage_idx), tCrB_copy_view);
            copy(smem_tiled_copy_SFB, tCsSFB(_, _, _, q_stage_idx), tCrSFB_copy_view);
            if constexpr (kScaleMode == deep_gemm::kScaleModeWeights) {
                load_weights_s2r(q_stage_idx);
            } else if constexpr (kScaleMode == deep_gemm::kScaleModeQRow) {
                // The weights slot carries the per-Q-row float scale; clamped for partial tail blocks
                #pragma unroll
                for (uint32_t i = 0; i < WARP_Q; ++i) {
                    const uint32_t q_idx = min(block_q_idx * BLOCK_Q + warp_q_idx * WARP_Q + i, params.seq_len_q - 1);
                    scale_q_row[i] = __ldg(params.weights + q_idx);
                }
            }
        };

        auto load_kv_sfa_s2r_group = [&](uint32_t kv_stage_idx, int scale_group) {
            deep_gemm::load_fp4_kv_scale_group<InstM / 2>(tCsSFA, tCrSFA, scale_group, kv_stage_idx);
        };

        auto load_kv_a_s2r_mblock = [&](int k_block, uint32_t kv_stage_idx, int m_block) {
            copy(smem_tiled_copy_A, tCsA(_, m_block, k_block, kv_stage_idx), tCrA_copy_view(_, m_block, k_block));
        };

        auto weighted_columns = [&](int m_block, int query) {
            constexpr int kMmaPerQuery = kTwoQueriesPerWarp ? kNumHeads / InstN : MmaIterN;
            constexpr int kTransformsPerQuery = 4 * kMmaPerQuery;
            const int first_n = query * kMmaPerQuery;
            uint32_t cvt[kTransformsPerQuery];
            __ppu_bfloat162 sum_0 = {0, 0}, sum_1 = {0, 0};
            if constexpr (kTwoQueriesPerWarp) {
                // Pack KV columns of the same head together so the reduction
                // can add the two BF16x2 sums directly.
                #pragma unroll
                for (int i = 0; i < kTransformsPerQuery; ++i) {
                    const int n = first_n + i / 4;
                    const int head = i % 4;
                    const int j = head + (head & 2);
                    cvt[i] = deep_gemm::tix::cvt_rte_bf16x2_f32_relu(accum(j + 2, m_block, n), accum(j, m_block, n));
                }
                __ppu_sched_bound();
                #pragma unroll
                for (int i = 0; i < kTransformsPerQuery; ++i) {
                    const auto score = reinterpret_cast<const __ppu_bfloat162&>(cvt[i]);
                    const auto weight = reinterpret_cast<const __ppu_bfloat162&>(column_weights[4 * first_n + i]);
                    if ((i & 1) == 0)
                        sum_0 = __hfma2(score, weight, sum_0);
                    else
                        sum_1 = __hfma2(score, weight, sum_1);
                }
                return __hadd2(sum_0, sum_1);
            } else {
                deep_gemm::cvt_accum_to_bf16x2_buf<kTransformsPerQuery>(accum, m_block, cvt, first_n);
                __ppu_sched_bound();
                deep_gemm::fma2_phase_tCrW<kTransformsPerQuery>(cvt, tCrW, sum_0, sum_1, first_n);
                if constexpr (kCompressedBF16DSA)
                    return deep_gemm::sum_bf16_head_pairs(sum_0, sum_1);
                else
                    return __ppu_bfloat162{__hadd(DG_LOW2BF16(sum_0), DG_HIGH2BF16(sum_0)),
                                           __hadd(DG_LOW2BF16(sum_1), DG_HIGH2BF16(sum_1))};
            }
        };

        auto reduce_m_blocks = [](uint32_t local, uint32_t send) {
            const uint32_t peer = __shfl_xor_sync(0xffffffffu, send, 2);
            return __hadd2(reinterpret_cast<const __ppu_bfloat162&>(local),
                           reinterpret_cast<const __ppu_bfloat162&>(peer));
        };
        auto store_m_blocks = [](ElementLogits* dst, __ppu_bfloat162 reduced) {
            dst[0] = DG_LOW2BF16(reduced);
            dst[MmaMStride] = DG_HIGH2BF16(reduced);
        };
        __ppu_bfloat162 pending_output;
        ElementLogits previous_tensor_output;

        auto reduce_heads_mma = [&](auto m, auto query) {
            using HeadMma = PPU0015_16x8x16_BF16BF16BF16BF16_TN;
            constexpr int HeadTiles = kNumHeads / InstN;
            uint32_t lo = 0, hi = 0;
            for_each(make_int_sequence<HeadTiles>{}, [&](auto tile) {
                constexpr int n = decltype(query)::value * HeadTiles + decltype(tile)::value;
                uint32_t scores[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    scores[i] = deep_gemm::tix::cvt_rte_bf16x2_f32_relu(
                        accum(2 * i + 1, decltype(m)::value, n), accum(2 * i, decltype(m)::value, n));
                uint32_t pairs[2];
                __builtin_memcpy(pairs, weights + 4 * n, sizeof(pairs));
                HeadMma::fma(lo, hi, scores[0], scores[1], scores[2], scores[3],
                             pairs[0], pairs[1], lo, hi);
            });
            const uint32_t value = (lane_idx & 2) ? hi : lo;
            return DG_LOW2BF16(reinterpret_cast<const __ppu_bfloat162&>(value));
        };

        auto epilogue_mblock = [&](uint32_t kv_start, uint32_t kv_block_idx, auto m_block, auto full_kv_tag) {
            // Reduce over heads and store logits
            static constexpr int kNumAccumPerMma = size<0>(accum);
            CUTE_STATIC_ASSERT(kNumHeads % 4 == 0);
            const auto& kv_offset = kv_start + kv_block_idx * BLOCK_KV + warp_offset;
            {
                int m = m_block;
                int mma_offset = m * MmaMStride;
                auto logits_q_offset = (block_q_idx * BLOCK_Q + warp_q_idx) * params.stride_k;
                auto logits_kv_offset = kv_offset + mma_offset;

                if constexpr (kIsAvg && kNumHeads == 8) {
                    // Each quad owns two queries and two KV row halves, one output per lane.
                    const uint32_t local_q = warp_q_idx * WARP_Q + (lane_idx % 4) / 2;
                    const uint32_t q_idx = block_q_idx * BLOCK_Q + local_q;
                    const uint32_t kv_idx = kv_offset + mma_offset + v_offset_mine;
                    float q_scale = 1.0f;
                    if constexpr (kScaleMode == deep_gemm::kScaleModeQRow)
                        q_scale = scale_q_row[(lane_idx % 4) / 2];
                    else if constexpr (kScaleMode == deep_gemm::kScaleModeQScalar)
                        q_scale = scale_q;

                    const __ppu_bfloat16 total = deep_gemm::bf16_epilogue_reduce_wq2(accum, m, lane_idx);
                    const float scale = kInvSqrtHeadDim * q_scale;
                    const uint32_t scale2 = deep_gemm::tix::cvt_rte_bf16x2_f32(scale, scale);
                    const ElementLogits value = __hmul(total, DG_LOW2BF16(reinterpret_cast<const __ppu_bfloat162&>(scale2)));
                    if (q_idx < static_cast<uint32_t>(params.seq_len_q)) {
                        if constexpr (kIsCompressedLogits) {
                            const uint32_t column = kv_idx - seq_k_start[local_q];
                            if (column < seq_k_end[local_q] - seq_k_start[local_q])
                                params.logits[q_idx * params.stride_k + column] = value;
                        } else if (kv_idx < static_cast<uint32_t>(params.seq_len_k)) {
                            params.logits[q_idx * params.stride_k + kv_idx] = value;
                        }
                    }
                } else if constexpr (kTensorHeadReduction) {
                    const uint32_t column = v_0_offset + ((lane_idx & 2) ? 8 : 0);
                    if constexpr (kTwoQueriesPerWarp) {
                        const auto q0 = reduce_heads_mma(m_block, Int<0>{});
                        const auto q1 = reduce_heads_mma(m_block, Int<1>{});
                        const auto value = r_mine ? q1 : q0;
                        if constexpr (decltype(full_kv_tag)::value) {
                            params.logits[full_output_offset + mma_offset] = value;
                        } else {
                            const auto q = r_mine;
                            const StrideKType row = (block_q_idx * BLOCK_Q + warp_q_idx * WARP_Q + q) * params.stride_k;
                            const uint32_t relative = logits_kv_offset + column - query_starts[q];
                            if (relative < query_lengths[q])
                                params.logits[row + relative] = value;
                        }
                    } else {
                        const auto value = reduce_heads_mma(m_block, Int<0>{});
                        if constexpr (decltype(full_kv_tag)::value) {
                            if (m % 2 == 0) {
                                previous_tensor_output = value;
                            } else {
                                params.logits[full_output_offset + (m - 1 + r_mine) * MmaMStride + column] =
                                    r_mine ? value : previous_tensor_output;
                            }
                        } else if (r_mine == 0) {
                            const uint32_t relative = logits_kv_offset + column - row_k_start;
                            if (relative < row_k_len)
                                params.logits[logits_q_offset + relative] = value;
                        }
                    }
                } else if constexpr (kTwoQueriesPerWarp) {
                    if constexpr (decltype(full_kv_tag)::value) {
                        // Lane bit 0 selects the query. Exchange the other query's
                        // contribution in the first reduction, then reduce within that query.
                        const auto q0 = weighted_columns(m, 0);
                        const auto q1 = weighted_columns(m, 1);
                        const auto local = r_mine ? q1 : q0;
                        const auto send = r_mine ? q0 : q1;
                        const auto peer = __shfl_xor_sync(0xffffffffu, reinterpret_cast<const uint32_t&>(send), 1);
                        const auto pair = __hadd2(local, reinterpret_cast<const __ppu_bfloat162&>(peer));
                        if (m % 2 == 0) {
                            previous_m_blocks[0] = pair;
                            return;
                        }

                        // Same query in both lanes. Exchange the other lane's column from two M blocks.
                        const uint32_t column_selector = 0x5410 + 0x1111 * (lane_idx & 2);
                        const uint32_t other_selector = 0x5410 + 0x1111 * ((lane_idx & 2) ^ 2);
                        const uint32_t first = reinterpret_cast<const uint32_t&>(previous_m_blocks[0]);
                        const uint32_t second = reinterpret_cast<const uint32_t&>(pair);
                        const uint32_t local_columns = __byte_perm(first, second, column_selector);
                        const uint32_t send_columns = __byte_perm(first, second, other_selector);
                        const auto reduced = reduce_m_blocks(local_columns, send_columns);
                        if (m == 1)
                            pending_output = reduced;
                        else
                            store_m_blocks(params.logits + full_output_offset + mma_offset - MmaMStride, reduced);
                    } else {
                        #pragma unroll
                        for (int q = 0; q < WARP_Q; ++q) {
                            const auto packed = deep_gemm::shfl_xor_reduce_bf16x2(weighted_columns(m, q));
                            const StrideKType row = (block_q_idx * BLOCK_Q + warp_q_idx * WARP_Q + q) * params.stride_k;
                            const uint32_t lo = kv_offset + mma_offset + v_0_offset - query_starts[q];
                            const uint32_t hi = kv_offset + mma_offset + v_1_offset - query_starts[q];
                            if (lo < query_lengths[q])
                                params.logits[row + lo] = DG_LOW2BF16(packed);
                            if (hi < query_lengths[q])
                                params.logits[row + hi] = DG_HIGH2BF16(packed);
                        }
                    }
                } else if constexpr (kCompressedBF16DSA && decltype(full_kv_tag)::value) {
                    const auto columns = weighted_columns(m, 0);
                    const uint32_t bits = reinterpret_cast<const uint32_t&>(columns);
                    const uint32_t peer = __shfl_xor_sync(0xffffffffu, bits, 1);
                    const auto packed = __hadd2(columns, reinterpret_cast<const __ppu_bfloat162&>(peer));
                    // Complete the first reduction per M block, then exchange two blocks at once.
                    if (m + 1 < MmaIterM) {
                        previous_m_blocks[m] = packed;
                        return;
                    }

                    const uint32_t selector = 0x5410 + 0x2222 * r_mine;
                    const uint32_t m01 = __byte_perm(reinterpret_cast<const uint32_t&>(previous_m_blocks[0]),
                                                     reinterpret_cast<const uint32_t&>(previous_m_blocks[1]), selector);
                    const uint32_t m23 = __byte_perm(reinterpret_cast<const uint32_t&>(previous_m_blocks[2]),
                                                     reinterpret_cast<const uint32_t&>(packed), selector);
                    const bool late = lane_idx & 2;
                    const uint32_t own = late ? m23 : m01;
                    const uint32_t send = late ? m01 : m23;
                    // Lane bit 1 chooses M0/M1 or M2/M3. Bit 0 chooses the KV column.
                    const auto column = mma_offset - (MmaIterM - 1) * MmaMStride
                        + (late ? 2 * MmaMStride : 0) + v_offset_mine;
                    store_m_blocks(params.logits + full_output_offset + column, reduce_m_blocks(own, send));
                } else {
                    if constexpr (kScaleMode == deep_gemm::kScaleModeWeights) {
                        const auto packed = deep_gemm::shfl_xor_reduce_bf16x2(weighted_columns(m, 0));
                        if constexpr (kIsCompressedLogits) {
                            // Widen before subtracting an unaligned request start.
                            const StrideKType store_base = logits_q_offset
                                + static_cast<StrideKType>(logits_kv_offset)
                                - static_cast<StrideKType>(row_k_start);
                            const uint32_t rel_lo = static_cast<uint32_t>(logits_kv_offset) + v_0_offset - row_k_start;
                            const uint32_t rel_hi = static_cast<uint32_t>(logits_kv_offset) + v_1_offset - row_k_start;
                            if (rel_lo < row_k_len)
                                params.logits[store_base + v_0_offset] = DG_LOW2BF16(packed);
                            if (rel_hi < row_k_len)
                                params.logits[store_base + v_1_offset] = DG_HIGH2BF16(packed);
                        } else {
                            params.logits[logits_q_offset + logits_kv_offset + v_0_offset] = DG_LOW2BF16(packed);
                            params.logits[logits_q_offset + logits_kv_offset + v_1_offset] = DG_HIGH2BF16(packed);
                        }
                    } else {
                        if constexpr (kQOwnerEpilogue) {
                            // BF16 Q-owner: pack two KV rows of the same Q token.
                            // lo = KV row 0, hi = KV row 1; no FP32 reduction.
                            CUTE_STATIC_ASSERT(MmaIterN == 1);
                            CUTE_STATIC_ASSERT(WARP_Q == 4 && kNumHeads == 4);
                            const uint32_t lane_in_quad = lane_idx % 4;
                            const uint32_t q_owner = lane_idx & 1;
                            const uint32_t local_q_warp = 2 * q_owner + lane_in_quad / 2;
                            const uint32_t q_idx = block_q_idx * BLOCK_Q + warp_q_idx * WARP_Q + local_q_warp;
                            uint32_t pa0, pb0, pa1, pb1;
                            pa0 = deep_gemm::tix::cvt_rte_bf16x2_f32_relu(accum(2, m, 0), accum(0, m, 0));
                            pb0 = deep_gemm::tix::cvt_rte_bf16x2_f32_relu(accum(3, m, 0), accum(1, m, 0));
                            pa1 = deep_gemm::tix::cvt_rte_bf16x2_f32_relu(accum(6, m, 0), accum(4, m, 0));
                            pb1 = deep_gemm::tix::cvt_rte_bf16x2_f32_relu(accum(7, m, 0), accum(5, m, 0));
                            __ppu_bfloat162 partial0 = __hadd2(reinterpret_cast<__ppu_bfloat162&>(pa0),
                                                            reinterpret_cast<__ppu_bfloat162&>(pb0));
                            __ppu_bfloat162 partial1 = __hadd2(reinterpret_cast<__ppu_bfloat162&>(pa1),
                                                            reinterpret_cast<__ppu_bfloat162&>(pb1));
                            // The neighbor owns the opposite Q token. It must send
                            // its non-owned partial so this lane receives its own Q.
                            const __ppu_bfloat162 partial_mine = q_owner ? partial1 : partial0;
                            const __ppu_bfloat162 partial_send = q_owner ? partial0 : partial1;
                            const uint32_t recv = __shfl_xor_sync(0xffffffffu, reinterpret_cast<const uint32_t&>(partial_send), 1);
                            __ppu_bfloat162 total = __hadd2(partial_mine, reinterpret_cast<const __ppu_bfloat162&>(recv));
                            // Both packed values belong to one Q: preserve FP32
                            // scale construction, then BF16 scale cvt and BF16 mul.
                            float scale_q_t = kInvSqrtHeadDim;
                            if constexpr (kScaleMode == deep_gemm::kScaleModeQRow)
                                scale_q_t *= scale_q_row[local_q_warp];
                            else if constexpr (kScaleMode == deep_gemm::kScaleModeQScalar)
                                scale_q_t *= scale_q;
                            const uint32_t scale2 = deep_gemm::tix::cvt_rte_bf16x2_f32(scale_q_t, scale_q_t);
                            const __ppu_bfloat162 out2 = __hmul2(total, reinterpret_cast<const __ppu_bfloat162&>(scale2));
                            if constexpr (kIsCompressedLogits) {
                                const uint32_t lq = warp_q_idx * WARP_Q + local_q_warp;
                                // Finish each unsigned relative column before adding the 64-bit row base.
                                const uint32_t rel_lo = kv_offset + mma_offset + v_0_offset - seq_k_start[lq];
                                const uint32_t rel_hi = kv_offset + mma_offset + v_1_offset - seq_k_start[lq];
                                const uint32_t len = seq_k_end[lq] - seq_k_start[lq];
                                if (rel_lo < len)
                                    params.logits[q_idx * params.stride_k + rel_lo] = DG_LOW2BF16(out2);
                                if (rel_hi < len)
                                    params.logits[q_idx * params.stride_k + rel_hi] = DG_HIGH2BF16(out2);
                            } else {
                                auto* out_ptr = params.logits + q_idx * params.stride_k + kv_offset + mma_offset + v_0_offset;
                                out_ptr[0] = DG_LOW2BF16(out2);
                                out_ptr[8] = DG_HIGH2BF16(out2);
                            }
                        } else {
                            // BF16 t-packed epilogue: each bf16x2 packs the two q tokens of one
                            // kv row (lo = t0, hi = t1); select/scale/mul run once per m, not per t
                            CUTE_STATIC_ASSERT(MmaIterN == 1);
                            const uint32_t q_base = block_q_idx * BLOCK_Q + warp_q_idx * WARP_Q;
                            const uint32_t lane_in_quad = lane_idx % 4;

                            uint32_t pa0, pb0, pa1, pb1;
                            pa0 = deep_gemm::tix::cvt_rte_bf16x2_f32_relu(accum(4, m, 0), accum(0, m, 0));
                            pb0 = deep_gemm::tix::cvt_rte_bf16x2_f32_relu(accum(5, m, 0), accum(1, m, 0));
                            pa1 = deep_gemm::tix::cvt_rte_bf16x2_f32_relu(accum(6, m, 0), accum(2, m, 0));
                            pb1 = deep_gemm::tix::cvt_rte_bf16x2_f32_relu(accum(7, m, 0), accum(3, m, 0));
                            __ppu_bfloat162 partial0 = __hadd2(reinterpret_cast<__ppu_bfloat162&>(pa0),
                                                            reinterpret_cast<__ppu_bfloat162&>(pb0));
                            __ppu_bfloat162 partial1 = __hadd2(reinterpret_cast<__ppu_bfloat162&>(pa1),
                                                            reinterpret_cast<__ppu_bfloat162&>(pb1));
                            const uint32_t recv0 = __shfl_xor_sync(0xffffffffu, reinterpret_cast<const uint32_t&>(partial0), 1);
                            const uint32_t recv1 = __shfl_xor_sync(0xffffffffu, reinterpret_cast<const uint32_t&>(partial1), 1);
                            __ppu_bfloat162 total0 = __hadd2(partial0, reinterpret_cast<const __ppu_bfloat162&>(recv0));
                            __ppu_bfloat162 total1 = __hadd2(partial1, reinterpret_cast<const __ppu_bfloat162&>(recv1));
                            __ppu_bfloat162 total = r_mine ? total1 : total0;

                            // Scale both t outputs with one packed cvt + one packed mul;
                            // QRow's per-row scale_q rides in the two f32 cvt sources
                            float scale_lo = kInvSqrtHeadDim, scale_hi = kInvSqrtHeadDim;
                            if constexpr (kScaleMode == deep_gemm::kScaleModeQRow) {
                                scale_lo *= scale_q_row[lane_in_quad / 2];
                                scale_hi *= scale_q_row[2 + lane_in_quad / 2];
                            } else if constexpr (kScaleMode == deep_gemm::kScaleModeQScalar) {
                                scale_lo *= scale_q;
                                scale_hi *= scale_q;
                            }
                            const uint32_t scale2 = deep_gemm::tix::cvt_rte_bf16x2_f32(scale_hi, scale_lo);
                            const __ppu_bfloat162 out2 = __hmul2(total, reinterpret_cast<const __ppu_bfloat162&>(scale2));

                            const uint32_t q_idx_lo = q_base + lane_in_quad / 2;
                            const uint32_t q_idx_hi = q_base + 2 + lane_in_quad / 2;
                            if constexpr (kIsCompressedLogits) {
                                const uint32_t lq_lo = warp_q_idx * WARP_Q + lane_in_quad / 2;
                                const uint32_t lq_hi = warp_q_idx * WARP_Q + 2 + lane_in_quad / 2;
                                const uint32_t rel_lo = kv_offset + mma_offset + v_offset_mine - seq_k_start[lq_lo];
                                const uint32_t rel_hi = kv_offset + mma_offset + v_offset_mine - seq_k_start[lq_hi];
                                if (rel_lo < seq_k_end[lq_lo] - seq_k_start[lq_lo])
                                    params.logits[q_idx_lo * params.stride_k + rel_lo] = DG_LOW2BF16(out2);
                                if (rel_hi < seq_k_end[lq_hi] - seq_k_start[lq_hi])
                                    params.logits[q_idx_hi * params.stride_k + rel_hi] = DG_HIGH2BF16(out2);
                            } else {
                                params.logits[q_idx_lo * params.stride_k + kv_offset + mma_offset + v_offset_mine] = DG_LOW2BF16(out2);
                                params.logits[q_idx_hi * params.stride_k + kv_offset + mma_offset + v_offset_mine] = DG_HIGH2BF16(out2);
                            }
                        }
                    }
                }
            }
        };

        // ── Outer loop: Q blocks ──────────────────────────────────────────
        // Test the range before dividing by full_kv_blocks, including empty Q/K.
        while (balance_active ? output_tile_idx < output_tile_end
                              : block_q_idx < num_q_blocks) {
            uint64_t segment_end = 0;
            uint32_t full_first = 0, full_last = 0;
            if constexpr (kBalanceOutputTiles) {
                if (balance_active) {
                    block_q_idx = static_cast<uint32_t>(output_tile_idx / full_kv_blocks);
                    full_first = static_cast<uint32_t>(output_tile_idx % full_kv_blocks);
                    const uint64_t q_tile_end = (uint64_t(block_q_idx) + 1) * full_kv_blocks;
                    segment_end = q_tile_end < output_tile_end ? q_tile_end : output_tile_end;
                    full_last = full_first + static_cast<uint32_t>(segment_end - output_tile_idx);
                }
            }
            CUTE_TIE_DECL(
                (deep_gemm::load_schedule<BLOCK_Q, kNumQStages, BLOCK_KV, kIsCompressedLogits>(
                    block_q_idx, q_iter_idx, 0, params.seq_len_q, params.seq_len_k,
                    params.cu_seq_len_k_start, params.cu_seq_len_k_end,
                    seq_k_start, seq_k_end)),
                q_stage_idx, q_phase, kv_start, kv_end, num_kv_blocks);

            if constexpr (kBalanceOutputTiles) {
                if (balance_active) {
                    // Clip this worker's virtual segment to the scheduled window;
                    // retain load_schedule's original aligned KV origin.
                    const uint32_t first_kv_tile = min(full_first, num_kv_blocks);
                    const uint32_t last_kv_tile = min(full_last, num_kv_blocks);
                    const uint32_t original_kv_start = kv_start;
                    const uint32_t original_kv_end = kv_end;
                    kv_start = original_kv_start + first_kv_tile * BLOCK_KV;
                    num_kv_blocks = last_kv_tile - first_kv_tile;
                    kv_end = num_kv_blocks ? min(original_kv_end, original_kv_start + last_kv_tile * BLOCK_KV) : kv_start;
                }
            }

            if constexpr (kCompressedBF16DSA) {
                full_kv_start = 0;
                full_kv_end = params.seq_len_k;
                // Only the intersection is valid for every output row of this CTA.
                #pragma unroll
                for (int q = 0; q < BLOCK_Q; ++q) {
                    full_kv_start = max(full_kv_start, seq_k_start[q]);
                    full_kv_end = min(full_kv_end, seq_k_end[q]);
                    if constexpr (kTwoQueriesPerWarp) {
                        if (q / WARP_Q == warp_q_idx) {
                            query_starts[q % WARP_Q] = seq_k_start[q];
                            query_lengths[q % WARP_Q] = seq_k_end[q] - seq_k_start[q];
                        }
                    } else {
                        if (q == warp_q_idx) {
                            row_k_start = seq_k_start[q];
                            row_k_len = seq_k_end[q] - seq_k_start[q];
                        }
                    }
                }
            }

            // ── Offset Q / K / scale data pointers ──────────────────────────
            tAgA.data() = tKgK.data() + kv_start * BLOCK_K;
            tSFAgSFA.data() = tSFKgSFK.data() + kv_start;
            tBgB.data() = tQgQ.data() + block_q_idx * BLOCK_Q * kNumHeads * BLOCK_K;
            tSFBgSFB.data() = tSFQgSFQ.data() + block_q_idx * BLOCK_Q * kNumHeads;
            tWgW.data() = tWgW_base.data() + block_q_idx * BLOCK_Q * kNumHeads;

            uint32_t read_stage_kv = 0, current_stage_kv = 0;
            if (num_kv_blocks > 0) {
                // ── Load Q + q_sf + weights (AIU) ──────────────────────────
                load_q_g2s(block_q_idx, q_stage_idx);

                // ── Prologue: load first (kNumKVStages - 1) K blocks (AIU) ──
                for (uint32_t kv_pipe = 0; kv_pipe < kNumKVStages - 1; kv_pipe++) {
                    if (kv_pipe < num_kv_blocks) {
                        load_kv_g2s(kv_end - (kv_start + kv_pipe * BLOCK_KV), kv_pipe);
                    }
                    if constexpr (!kCompressedBF16DSA)
                        ++current_stage_kv;
                    cp_async_fence();
                }

                // ── Wait for Q + first K ───────────────────────────────────
                cp_async_wait<kNumKVStages - 2>();
                __syncthreads();

                // ── Load Q + q_sf + weights from smem to vreg ──────────────
                load_q_s2r(q_stage_idx);
            }

            deep_gemm::warp_interleave_start<WarpInterleaving>(warp_group_id, NumThreadsPerCTA);

            // Segment dispatch selects the store masks and whether a future KV block is known to exist.
            auto process_kv_block = [&](uint32_t kv_block_idx, auto full_kv_tag, auto has_next_kv_tag) {
                const uint32_t kv_stage_idx = kCompressedBF16DSA ? read_stage_kv : kv_block_idx % kNumKVStages;
                deep_gemm::warp_interleave_sync<WarpInterleaving>(warp_group_id, NumThreadsPerCTA);

                // Issue next K block
                uint32_t next_kv_block_idx = kv_block_idx + kNumKVStages - 1;
                if (decltype(has_next_kv_tag)::value || next_kv_block_idx < num_kv_blocks) {
                    // After the prologue, the free ring slot precedes the read slot.
                    const uint32_t write_stage = kCompressedBF16DSA
                        ? (kv_stage_idx ? kv_stage_idx - 1 : kNumKVStages - 1) : current_stage_kv;
                    const int residual = decltype(has_next_kv_tag)::value
                        ? BLOCK_KV : kv_end - (kv_start + next_kv_block_idx * BLOCK_KV);
                    load_kv_g2s(residual, write_stage);
                }
                cp_async_fence();
                if constexpr (kCompressedBF16DSA)
                    read_stage_kv = kv_stage_idx + 1 == kNumKVStages ? 0 : kv_stage_idx + 1;
                else
                    current_stage_kv = (current_stage_kv + 1) % kNumKVStages;

                constexpr int M_BLOCK = size<1>(accum);
                constexpr int N_BLOCK = size<2>(accum);
                constexpr int K_BLOCK = size<2>(tCrA);
                static_assert(kMBlockGroup > 0 && M_BLOCK % kMBlockGroup == 0, "invalid M-block group");
                // Each packed SFA entry serves m_group MMA M blocks.
                constexpr int m_group = M_BLOCK / size<1>(tCrSFA);
                constexpr int n_group = N_BLOCK / size<1>(tCrSFB);
                // G=1 keeps the original grouped schedule. Larger groups expose independent
                // MMA work before each handoff.
                if constexpr (kMBlockGroup == 1) {
                    constexpr bool trim_tail = InterleaveM && !decltype(full_kv_tag)::value;
                    uint32_t m_blocks = M_BLOCK;
                    if constexpr (trim_tail) {
                        // Every warp uses the same KV union bound so both
                        // groups perform the same number of handoffs.
                        const uint32_t remaining = kv_end - (kv_start + kv_block_idx * BLOCK_KV);
                        m_blocks = min(m_blocks, deep_gemm::math::ceil_div(remaining, static_cast<uint32_t>(MmaMStride)));
                    }
                    for_each(make_int_sequence<M_BLOCK>{}, [&](auto m_block) {
                        if constexpr (trim_tail) {
                            if (m_block >= m_blocks)
                                return;
                        }
                        constexpr bool preload_k = kCompressedBF16DSA && m_block > 0;
                        if constexpr (preload_k) {
                            // This KV tile is already in shared memory. Load the
                            // next M block while the peer group works.
                            for_each(make_int_sequence<K_BLOCK>{}, [&](auto k_block) {
                                load_kv_a_s2r_mblock(k_block, kv_stage_idx, m_block);
                            });
                            if constexpr (m_block % m_group == 0)
                                load_kv_sfa_s2r_group(kv_stage_idx, m_block / m_group);
                        }
                        if constexpr (m_block > 0)
                            deep_gemm::warp_interleave_sync<WarpInterleaving>(warp_group_id, NumThreadsPerCTA);
                        for_each(make_int_sequence<K_BLOCK>{}, [&](auto k_block) {
                            if constexpr (!preload_k) {
                                load_kv_a_s2r_mblock(k_block, kv_stage_idx, m_block);
                                if constexpr (k_block == 0 && m_block % m_group == 0)
                                    load_kv_sfa_s2r_group(kv_stage_idx, m_block / m_group);
                            }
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
                        // The next tile can start as soon as the other group arrives.
                        if constexpr (kCompressedBF16DSA) {
                            if (m_block + 1 == m_blocks && warp_group_id == 1)
                                cp_async_wait<kNumKVStages - 2>();
                        }
                        deep_gemm::warp_interleave_arrive<WarpInterleaving>(warp_group_id, NumThreadsPerCTA);
                        // The next group's MMA can run during the first pair's stores.
                        if constexpr (!kTensorHeadReduction && kTwoQueriesPerWarp && decltype(full_kv_tag)::value && m_block == 2)
                            store_m_blocks(params.logits + full_output_offset, pending_output);
                        epilogue_mblock(kv_start, kv_block_idx, m_block, full_kv_tag);
                    });
                } else {
                    for_each(make_int_sequence<M_BLOCK / kMBlockGroup>{}, [&](auto group_block) {
                        if constexpr(group_block > 0) deep_gemm::warp_interleave_sync<WarpInterleaving>(warp_group_id, NumThreadsPerCTA);
                        for_each(make_int_sequence<kMBlockGroup>{}, [&](auto group_offset) {
                            constexpr int m_block = decltype(group_block)::value * kMBlockGroup + decltype(group_offset)::value;
                            for_each(make_int_sequence<K_BLOCK>{}, [&](auto k_block) {
                                load_kv_a_s2r_mblock(k_block, kv_stage_idx, m_block);
                                if constexpr (k_block == 0 && m_block % m_group == 0) {
                                    load_kv_sfa_s2r_group(kv_stage_idx, m_block / m_group);
                                }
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
                        });
                        deep_gemm::warp_interleave_arrive<WarpInterleaving>(warp_group_id, NumThreadsPerCTA);
                        for_each(make_int_sequence<kMBlockGroup>{}, [&](auto group_offset) {
                            constexpr int m_block = decltype(group_block)::value * kMBlockGroup + decltype(group_offset)::value;
                            epilogue_mblock(kv_start, kv_block_idx, m_block, full_kv_tag);
                        });
                    });
                }

                // Wait for next K
                cp_async_wait<kNumKVStages - 2>();
                if constexpr (!WarpInterleaving) {
                    __syncthreads();
                }
                clear(accum);
            };
            if constexpr (kCompressedBF16DSA) {
                const uint32_t first_full = min(num_kv_blocks,
                    deep_gemm::math::ceil_div(max(full_kv_start, kv_start) - kv_start,
                                              static_cast<uint32_t>(BLOCK_KV)));
                const uint32_t last_full = max(first_full, min(num_kv_blocks,
                    (max(full_kv_end, kv_start) - kv_start) / BLOCK_KV));
                // Keep the pipeline live across prefix, interior and suffix.
                // An empty intersection has no unmasked segment.
                uint32_t kv_block_idx = 0;
                for (; kv_block_idx < first_full; ++kv_block_idx)
                    process_kv_block(kv_block_idx, cute::false_type{}, cute::false_type{});
                if (first_full < last_full) {
                    const uint32_t first_kv = kv_start + first_full * BLOCK_KV;
                    auto tile_offset = [&](uint32_t query, uint32_t query_start) {
                        const StrideKType row_base = (block_q_idx * BLOCK_Q + query) * params.stride_k;
                        // The full-tile intersection guarantees a nonnegative column.
                        return row_base + (first_kv - query_start) + warp_offset;
                    };
                    if constexpr (kTwoQueriesPerWarp) {
                        const auto q0 = tile_offset(warp_q_idx * WARP_Q, query_starts[0]);
                        const auto q1 = tile_offset(warp_q_idx * WARP_Q + 1, query_starts[1]);
                        full_output_offset = (r_mine ? q1 : q0) + v_0_offset + ((lane_idx & 2) ? 8 : 0);
                    } else {
                        full_output_offset = tile_offset(warp_q_idx, row_k_start);
                    }
                    // The steady loop always prefetches a complete input tile.
                    const uint32_t full_input_tiles = (kv_end - kv_start) / BLOCK_KV;
                    const uint32_t steady_end = min(last_full,
                        full_input_tiles - min(full_input_tiles, static_cast<uint32_t>(kNumKVStages - 1)));
                    if constexpr (kTwoQueriesPerWarp) {
                        // Align to a ring turn so the main loop can use fixed
                        // shared-memory offsets for all read and write slots.
                        for (; kv_block_idx < steady_end && read_stage_kv != 0; ++kv_block_idx) {
                            process_kv_block(kv_block_idx, cute::true_type{}, cute::true_type{});
                            full_output_offset += BLOCK_KV;
                        }
                        for (; kv_block_idx + kNumKVStages <= steady_end;) {
                            read_stage_kv = 0;
                            #pragma unroll
                            for (int stage = 0; stage < kNumKVStages; ++stage) {
                                process_kv_block(kv_block_idx, cute::true_type{}, cute::true_type{});
                                ++kv_block_idx;
                                full_output_offset += BLOCK_KV;
                            }
                        }
                    }
                    for (; kv_block_idx < steady_end; ++kv_block_idx) {
                        process_kv_block(kv_block_idx, cute::true_type{}, cute::true_type{});
                        full_output_offset += BLOCK_KV;
                    }
                    for (; kv_block_idx < last_full; ++kv_block_idx) {
                        process_kv_block(kv_block_idx, cute::true_type{}, cute::false_type{});
                        full_output_offset += BLOCK_KV;
                    }
                }
                for (; kv_block_idx < num_kv_blocks; ++kv_block_idx)
                    process_kv_block(kv_block_idx, cute::false_type{}, cute::false_type{});
            } else {
                for (uint32_t kv_block_idx = 0; kv_block_idx < num_kv_blocks; ++kv_block_idx)
                    process_kv_block(kv_block_idx, cute::false_type{}, cute::false_type{});
            } // end KV loop

            deep_gemm::warp_interleave_end<WarpInterleaving>(warp_group_id, NumThreadsPerCTA);

            cp_async_wait<0>();
            __syncthreads();

            // Jump to next Q block
            if constexpr (kBalanceOutputTiles) {
                if (balance_active) {
                    output_tile_idx = segment_end;
                    ++q_iter_idx;
                } else {
                    CUTE_TIE(deep_gemm::get_next_block_q_idx(block_q_idx, q_iter_idx), block_q_idx, q_iter_idx);
                }
            } else {
                CUTE_TIE(deep_gemm::get_next_block_q_idx(block_q_idx, q_iter_idx), block_q_idx, q_iter_idx);
            }
        } // end Q loop
        } // end else (!kCompressedBF16DSA)
    }
};

} // namespace cutlass::gemm::kernel
