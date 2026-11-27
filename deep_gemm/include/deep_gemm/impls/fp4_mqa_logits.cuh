#pragma once
#include <deep_gemm/tix/ld_st.cuh>
#include <deep_gemm/tix/utils.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/impls/mqa_logits_utils.cuh>

namespace cutlass::gemm::kernel {

// ============================================================================
// FP4 (Non-Paged) MQA Logits Kernel
// ============================================================================
// Key differences from PPUMqaLogits (FP8):
//   - ElementQK is uint8_t (packed FP4, 2 elements per byte)
//   - kHeadDim is the *packed* dimension (original_head_dim / 2 = 64)
//   - Additional q_sf (Q scale factor, uint32_t packed from uint8 e8m0) parameter
//   - k_sf is uint32_t (packed e8m0), not float32 per-token scale
//   - Q/K/SFA/SFB/weights all use AIU load
//   - Output dtype controlled by ElementLogits (float or bfloat16)
//   - MMA atom: PPU10500_16x16x64_F32F4F4F32_TN (6-operand)
//   - Non-paged scheduling using cu_seq_len_k_start / cu_seq_len_k_end
// ============================================================================

template <typename ElementQK, typename ElementAcc, typename ElementLogits, typename ElementWeights,
          int kNumHeads, int kHeadDim, int BLOCK_QH,
          int BLOCK_KV, int WARP_QH, int WARP_KV, int kNumQStages, int kNumKVStages,
          typename StrideKType = uint32_t,
          bool kIsCompressedLogits = false,
          uint32_t kScaleMode = deep_gemm::kScaleModeWeights,
          int kMBlockGroup = cute::is_same_v<ElementLogits, float> ? 0 : 1,
          bool kQOwnerEpilogue = false, bool kBalanceOutputTiles = false>
class PPUMqaLogitsFP4 {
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
    using PermutationMNK =
        Tile<Layout<Shape<Int<InstM>, Int<WarpOnM>, Int<MmaIterM>>, Stride<_1, Int<WARP_M>, Int<InstM>>>,
             Layout<Shape<Int<InstN>, Int<WarpOnN>, Int<MmaIterN>>, Stride<_1, Int<WARP_N>, Int<InstN>>>, MmaK_type>;
    using TiledMma = TiledMMA<MMA_Atom<MmaInst>, Layout<Shape<Int<WarpOnM>, Int<WarpOnN>, _1>>, PermutationMNK>;

    static constexpr int NumThreadsPerCTA = size(TiledMma{});
    static constexpr int MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMma{}));
    static constexpr int MinBlocksPerMultiprocessor = 1;
    // G=0 selects the original FP32 coarse schedule; positive G groups M blocks.
    static_assert(kMBlockGroup >= 0, "M-block group must be nonnegative");
    static_assert(cute::is_same_v<ElementLogits, float> || kMBlockGroup > 0,
                  "BF16 M-block group must be positive");
    static constexpr bool WarpInterleaving = NumThreadsPerCTA == 512;
    // Output ownership and task distribution are independent of M-block grouping.
    static constexpr bool kIsAvg = kScaleMode != deep_gemm::kScaleModeWeights;
    static_assert(!(kIsAvg && kNumHeads == 8) || (WARP_Q == 2 && MmaIterN == 1),
                  "H8 AVG requires WARP_QH=16");
    static_assert(!kQOwnerEpilogue ||
                  (kIsAvg && kNumHeads == 4 && WARP_Q == 4 && MmaIterN == 1),
                  "Q-owner requires H4 AVG with WARP_Q=4");
    static_assert(!kBalanceOutputTiles ||
                  (kIsAvg && (kNumHeads == 4 || kNumHeads == 8) && kNumQStages == 1),
                  "balanced output tiles require H4/H8 AVG with one Q stage");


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
        int warp_m_idx = warp_idx % WarpOnM;
        int warp_n_idx = warp_idx / WarpOnM;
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
        Tensor accum = partition_fragment_C(tiled_mma, take<0, 2>(TileShape{}));
        auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
        Tensor tCrA = thr_mma.partition_fragment_A(sA(_, _, 0));
        Tensor tCrB = thr_mma.partition_fragment_B(sB(_, _, 0));

        CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum));
        CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum));
        CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));

        // S2R copies for A / B
        auto smem_tiled_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
        auto smem_thr_copy_A = smem_tiled_copy_A.get_thread_slice(warp_idx * 32);
        Tensor tCsA = smem_thr_copy_A.partition_S(make_mix_tensor_like(sA));
        Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);
        CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));
        CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCrA_copy_view));

        auto smem_tiled_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
        auto smem_thr_copy_B = smem_tiled_copy_B.get_thread_slice(warp_idx * 32);
        Tensor tCsB = smem_thr_copy_B.partition_S(make_mix_tensor_like(sB));
        Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
        CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));
        CUTE_STATIC_ASSERT_V(size<2>(tCsB) == size<2>(tCrB_copy_view));

        // ── SFA s2r setup ─────────────────────────────────────────────────
        Tensor sSFAUint16 = recast<uint16_t>(sSFA);
        Tensor sSFATrans = make_tensor(sSFAUint16.data(), sSFATransLayout{});
        SmemTiledCopySFA smem_tiled_copy_SFA;
        auto smem_thr_copy_SFA = smem_tiled_copy_SFA.get_slice(warp_m_idx * 32 + lane_idx);
        Tensor tCsSFA = smem_thr_copy_SFA.partition_S(sSFATrans);
        Tensor tCrSFA_stage = smem_thr_copy_SFA.partition_D(sSFATrans(_, _, 0));
        using SFARegType = decltype(make_fragment_like(tCrSFA_stage));
        SFARegType tCrSFA_copy_view;

        // ── SFB s2r setup ─────────────────────────────────────────────────
        Tensor sSFBUint16 = recast<uint16_t>(sSFB);
        Tensor sSFBTrans = make_tensor(sSFBUint16.data(), sSFBTransLayout{});
        SmemTiledCopySFB smem_tiled_copy_SFB;
        auto smem_thr_copy_SFB = smem_tiled_copy_SFB.get_slice(warp_n_idx * 32 + lane_idx);
        Tensor tCsSFB = smem_thr_copy_SFB.partition_S(sSFBTrans);
        Tensor tCrSFB_stage = smem_thr_copy_SFB.partition_D(sSFBTrans(_, _, 0));
        using SFBRegType = decltype(make_fragment_like(tCrSFB_stage));
        SFBRegType tCrSFB_copy_view;

        // FP4 scale as uint32_t for the 6-operand gemm
        Tensor tCrSFA = recast<uint32_t>(tCrSFA_copy_view);
        Tensor tCrSFB = recast<uint32_t>(tCrSFB_copy_view);

        // ── Weights s2r setup ─────────────────────────────────────────────
        constexpr int elem_weights = WARP_QH / 4;
        Tensor sW_copy = make_tensor(sW.data(), sWCopyLayout{});
        SmemTiledCopyWeights smem_tiled_copy_weights;
        auto smem_thr_copy_weights = smem_tiled_copy_weights.get_slice(warp_n_idx * 4 + lane_idx % 4);
        Tensor tCsW = smem_thr_copy_weights.partition_S(sW_copy);
        Tensor tCrW_copy_view = make_tensor_like(tCsW(_, _, _, 0));
        using WeightRegLayout = Layout<Shape<Shape<_2, _2, _2>, Int<MmaIterN>>, Stride<Stride<_1, _0, _2>, _4>>;
        // The S2R helper copies or converts weights into the epilogue tensor.
        ElementLogits weights[elem_weights];
        // Avg variants
        // FP32 Q-owner combines the two output factors once per Q load.
        // Arithmetic remains FP32; reassociation may change the final rounding.
        float scale_q = 1.0f;
        if constexpr (kScaleMode == deep_gemm::kScaleModeQScalar) {
            scale_q = __ldg(params.weights);
            if constexpr (cute::is_same_v<ElementLogits, float> && kQOwnerEpilogue)
                scale_q *= kInvSqrtHeadDim;
        }
        // Only kScaleModeQRow reads scale_q_row
        float scale_q_row[WARP_Q];

        static constexpr bool kCompressedBF16DSA = kIsCompressedLogits &&
            kScaleMode == deep_gemm::kScaleModeWeights &&
            cute::is_same_v<ElementWeights, __ppu_bfloat16> &&
            cute::is_same_v<ElementLogits, __ppu_bfloat16>;
        static_assert(!kCompressedBF16DSA ||
                      (WARP_N == 64 && MmaIterM == 4 && (WARP_Q == 1 || WARP_Q == 2) &&
                       kNumKVStages == 3 && kMBlockGroup == 1 && WarpInterleaving),
                      "Compressed BF16 DSA requires the interleaved wide tile");
        constexpr bool kTwoQueriesPerWarp = kCompressedBF16DSA && WARP_Q == 2;
        Tensor tCrW = make_tensor(static_cast<ElementLogits*>(weights), WeightRegLayout{});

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

        const auto& warp_offset = warp_m_idx * WARP_M;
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

        auto load_kv_g2s = [&](uint32_t kv_start, uint32_t kv_end, uint32_t kv_block_idx, uint32_t smem_stage) {
            int residual_m = kv_end - (kv_start + kv_block_idx * BLOCK_KV);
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
                    if constexpr (cute::is_same_v<ElementLogits, float> && kQOwnerEpilogue)
                        scale_q_row[i] *= kInvSqrtHeadDim;
                }
            }
        };

        auto load_kv_sfa_s2r_group = [&](uint32_t kv_stage_idx, int scale_group) {
            deep_gemm::load_fp4_kv_scale_group<InstM / 2>(tCsSFA, tCrSFA, scale_group, kv_stage_idx);
        };

        auto load_kv_s2r = [&](auto k_block, uint32_t kv_stage_idx) {
            copy(smem_tiled_copy_A, tCsA(_, _, k_block, kv_stage_idx), tCrA_copy_view(_, _, k_block));
            if constexpr (k_block == 0) {
                constexpr int scale_groups = size<1>(tCrSFA);
                for_each(make_int_sequence<scale_groups>{}, [&](auto scale_group) {
                    load_kv_sfa_s2r_group(kv_stage_idx, scale_group);
                });
            }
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
            deep_gemm::cvt_accum_to_bf16x2_buf<kTransformsPerQuery>(accum, m_block, cvt, first_n);
            __ppu_sched_bound();
            deep_gemm::fma2_phase_tCrW<kTransformsPerQuery>(cvt, tCrW, sum_0, sum_1, first_n);
            if constexpr (kCompressedBF16DSA) {
                return deep_gemm::sum_bf16_head_pairs(sum_0, sum_1);
            } else {
                return __ppu_bfloat162{__hadd(__low2bfloat16(sum_0), __high2bfloat16(sum_0)),
                                       __hadd(__low2bfloat16(sum_1), __high2bfloat16(sum_1))};
            }
        };

        auto reduce_and_store_m_blocks = [](ElementLogits* dst, uint32_t local, uint32_t send) {
            const uint32_t peer = __shfl_xor_sync(0xffffffffu, send, 2);
            const auto reduced = __hadd2(reinterpret_cast<const __ppu_bfloat162&>(local),
                                         reinterpret_cast<const __ppu_bfloat162&>(peer));
            dst[0] = __low2bfloat16(reduced);
            dst[InstM] = __high2bfloat16(reduced);
        };

        auto epilogue_mblock = [&](uint32_t kv_start, uint32_t kv_block_idx, int m_block, auto full_kv_tag) {
            // Reduce over heads and store logits
            static constexpr int kNumAccumPerMma = size<0>(accum);
            CUTE_STATIC_ASSERT(kNumHeads % 4 == 0);
            const auto& kv_offset = kv_start + kv_block_idx * BLOCK_KV + warp_offset;
            {
                int m = m_block;
                int mma_offset = m * InstM;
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

                    static_assert(cute::is_same_v<ElementLogits, __ppu_bfloat16>, "H8 AVG requires BF16 output");
                    const __ppu_bfloat16 total = deep_gemm::bf16_epilogue_reduce_wq2(accum, m, lane_idx);
                    const float scale = kInvSqrtHeadDim * q_scale;
                    const uint32_t scale2 = deep_gemm::tix::cvt_rte_bf16x2_f32(scale, scale);
                    const ElementLogits value = __hmul(total, __low2bfloat16(reinterpret_cast<const __ppu_bfloat162&>(scale2)));
                    if (q_idx < static_cast<uint32_t>(params.seq_len_q)) {
                        if constexpr (kIsCompressedLogits) {
                            const uint32_t column = kv_idx - seq_k_start[local_q];
                            if (column < seq_k_end[local_q] - seq_k_start[local_q])
                                params.logits[q_idx * params.stride_k + column] = value;
                        } else if (kv_idx < static_cast<uint32_t>(params.seq_len_k)) {
                            params.logits[q_idx * params.stride_k + kv_idx] = value;
                        }
                    }
                } else if constexpr (cute::is_same_v<ElementLogits, float>) {
                    float v_0, v_1;
                    if constexpr (kScaleMode == deep_gemm::kScaleModeWeights) {
                        deep_gemm::float_epilogue_reduce_tCrW(accum, m, tCrW, v_0, v_1);
                        deep_gemm::shfl_xor_reduce_2(v_0, v_1);
                        if constexpr (kIsCompressedLogits) {
                            // Finish each uint32 relative column before adding the row base.
                            const uint32_t rel_lo = static_cast<uint32_t>(logits_kv_offset) + v_0_offset - seq_k_start[warp_q_idx];
                            const uint32_t rel_hi = static_cast<uint32_t>(logits_kv_offset) + v_1_offset - seq_k_start[warp_q_idx];
                            const uint32_t len = seq_k_end[warp_q_idx] - seq_k_start[warp_q_idx];
                            if (rel_lo < len)
                                params.logits[logits_q_offset + rel_lo] = v_0;
                            if (rel_hi < len)
                                params.logits[logits_q_offset + rel_hi] = v_1;
                        } else {
                            params.logits[logits_q_offset + logits_kv_offset + v_0_offset] = v_0;
                            params.logits[logits_q_offset + logits_kv_offset + v_1_offset] = v_1;
                        }
                    } else {
                        if constexpr (kQOwnerEpilogue) {
                            // Adjacent lanes own
                            // different Q tokens, each writing both KV row halves.
                            // Exactly two xor shuffles, unchanged head-pair grouping.
                            CUTE_STATIC_ASSERT(MmaIterN == 1);
                            CUTE_STATIC_ASSERT(WARP_Q == 4 && kNumHeads == 4);
                            float sums[2][2];
                            deep_gemm::float_epilogue_reduce_wq4(accum, m, sums);
                            const uint32_t lane_in_quad = lane_idx % 4;
                            const uint32_t q_owner = lane_idx & 1;
                            const uint32_t local_q_warp = 2 * q_owner + lane_in_quad / 2;
                            const uint32_t q_idx = block_q_idx * BLOCK_Q + warp_q_idx * WARP_Q + local_q_warp;
                            float scale_q_t = kInvSqrtHeadDim;
                            if constexpr (kScaleMode == deep_gemm::kScaleModeQRow)
                                scale_q_t = scale_q_row[local_q_warp];
                            else if constexpr (kScaleMode == deep_gemm::kScaleModeQScalar)
                                scale_q_t = scale_q;

                            // A single Q-row base serves both outputs. Lane T^1 sends
                            // the same Q token's complementary head pair for each row.
                            const float recv_lo = __shfl_xor_sync(0xffffffffu, sums[q_owner ^ 1][0], 1);
                            const float total_lo = sums[q_owner][0] + recv_lo;
                            const float recv_hi = __shfl_xor_sync(0xffffffffu, sums[q_owner ^ 1][1], 1);
                            const float total_hi = sums[q_owner][1] + recv_hi;
                            const float out_lo = total_lo * scale_q_t;
                            const float out_hi = total_hi * scale_q_t;
                            if constexpr (kIsCompressedLogits) {
                                const uint32_t lq = warp_q_idx * WARP_Q + local_q_warp;
                                // Finish each unsigned relative column before adding the 64-bit row base.
                                const uint32_t rel_lo = kv_offset + mma_offset + v_0_offset - seq_k_start[lq];
                                const uint32_t rel_hi = kv_offset + mma_offset + v_1_offset - seq_k_start[lq];
                                const uint32_t len = seq_k_end[lq] - seq_k_start[lq];
                                if (rel_lo < len)
                                    params.logits[q_idx * params.stride_k + rel_lo] = out_lo;
                                if (rel_hi < len)
                                    params.logits[q_idx * params.stride_k + rel_hi] = out_hi;
                            } else {
                                auto* out_ptr = params.logits + q_idx * params.stride_k + kv_offset + mma_offset + v_0_offset;
                                out_ptr[0] = out_lo;
                                out_ptr[8] = out_hi;
                            }
                        } else {
                            static constexpr int kQPerLane = 2;
                            // CUTE_STATIC_ASSERT(MmaIterN{} == 1);
                            float sums[kQPerLane][2];
                            deep_gemm::float_epilogue_reduce_wq4(accum, m, sums);
                            const uint32_t q_base = block_q_idx * BLOCK_Q + warp_q_idx * WARP_Q;
                            const uint32_t lane_in_quad = lane_idx % 4;
                            #pragma unroll
                            for (int t = 0; t < kQPerLane; ++t) {
                                // sums[t] belongs to warp-local q token 2*t + lane_in_quad/2
                                const uint32_t local_q_warp = 2 * t + lane_in_quad / 2;
                                float scale_q_t = 1.0f;
                                if constexpr (kScaleMode == deep_gemm::kScaleModeQRow)
                                    scale_q_t = scale_q_row[local_q_warp];
                                else if constexpr (kScaleMode == deep_gemm::kScaleModeQScalar)
                                    scale_q_t = scale_q;
                                const float recv = __shfl_xor_sync(0xffffffffu, sums[t][r_mine ^ 1], 1);
                                const float total = sums[t][r_mine] + recv;
                                const uint32_t q_idx = q_base + local_q_warp;
                                if constexpr (kIsCompressedLogits) {
                                    const uint32_t lq = warp_q_idx * WARP_Q + local_q_warp;
                                    const uint32_t rel_kv = kv_offset + mma_offset + v_offset_mine - seq_k_start[lq];
                                    const uint32_t len = seq_k_end[lq] - seq_k_start[lq];
                                    if (rel_kv < len)
                                        params.logits[q_idx * params.stride_k + rel_kv] = total * kInvSqrtHeadDim * scale_q_t;
                                } else {
                                    params.logits[q_idx * params.stride_k + kv_offset + mma_offset + v_offset_mine] = total * kInvSqrtHeadDim * scale_q_t;
                                }
                            }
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
                        auto* dst = params.logits + full_output_offset + mma_offset - InstM;
                        reduce_and_store_m_blocks(dst, local_columns, send_columns);
                    } else {
                        #pragma unroll
                        for (int q = 0; q < WARP_Q; ++q) {
                            const auto packed = deep_gemm::shfl_xor_reduce_bf16x2(weighted_columns(m, q));
                            const StrideKType row = (block_q_idx * BLOCK_Q + warp_q_idx * WARP_Q + q) * params.stride_k;
                            const uint32_t lo = kv_offset + mma_offset + v_0_offset - query_starts[q];
                            const uint32_t hi = kv_offset + mma_offset + v_1_offset - query_starts[q];
                            if (lo < query_lengths[q])
                                params.logits[row + lo] = __low2bfloat16(packed);
                            if (hi < query_lengths[q])
                                params.logits[row + hi] = __high2bfloat16(packed);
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
                    const auto column = mma_offset - (MmaIterM - 1) * InstM
                        + (late ? 2 * InstM : 0) + v_offset_mine;
                    reduce_and_store_m_blocks(params.logits + full_output_offset + column, own, send);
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
                                params.logits[store_base + v_0_offset] = __low2bfloat16(packed);
                            if (rel_hi < row_k_len)
                                params.logits[store_base + v_1_offset] = __high2bfloat16(packed);
                        } else {
                            params.logits[logits_q_offset + logits_kv_offset + v_0_offset] = __low2bfloat16(packed);
                            params.logits[logits_q_offset + logits_kv_offset + v_1_offset] = __high2bfloat16(packed);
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
                                    params.logits[q_idx * params.stride_k + rel_lo] = __low2bfloat16(out2);
                                if (rel_hi < len)
                                    params.logits[q_idx * params.stride_k + rel_hi] = __high2bfloat16(out2);
                            } else {
                                auto* out_ptr = params.logits + q_idx * params.stride_k + kv_offset + mma_offset + v_0_offset;
                                out_ptr[0] = __low2bfloat16(out2);
                                out_ptr[8] = __high2bfloat16(out2);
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
                                    params.logits[q_idx_lo * params.stride_k + rel_lo] = __low2bfloat16(out2);
                                if (rel_hi < seq_k_end[lq_hi] - seq_k_start[lq_hi])
                                    params.logits[q_idx_hi * params.stride_k + rel_hi] = __high2bfloat16(out2);
                            } else {
                                params.logits[q_idx_lo * params.stride_k + kv_offset + mma_offset + v_offset_mine] = __low2bfloat16(out2);
                                params.logits[q_idx_hi * params.stride_k + kv_offset + mma_offset + v_offset_mine] = __high2bfloat16(out2);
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
                        load_kv_g2s(kv_start, kv_end, kv_pipe, kv_pipe);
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
                    load_kv_g2s(kv_start, kv_end, next_kv_block_idx, write_stage);
                }
                cp_async_fence();
                if constexpr (kCompressedBF16DSA)
                    read_stage_kv = kv_stage_idx + 1 == kNumKVStages ? 0 : kv_stage_idx + 1;
                else
                    current_stage_kv = (current_stage_kv + 1) % kNumKVStages;

                constexpr int M_BLOCK = size<1>(accum);
                constexpr int N_BLOCK = size<2>(accum);
                constexpr int K_BLOCK = size<2>(tCrA);
                // FP32 defaults to the original coarse path; positive G shares the
                // grouped schedule below while retaining the FP32 epilogue.
                if constexpr (cute::is_same_v<ElementLogits, float> && kMBlockGroup == 0) {
                    for_each(make_int_sequence<K_BLOCK>{}, [&](auto k_block) {
                        load_kv_s2r(k_block, kv_stage_idx);
                        cute::gemm(tiled_mma, accum, tCrA(_, _, k_block), tCrSFA(_, _, k_block), tCrB(_, _, k_block),
                                    tCrSFB(_, _, k_block), accum);
                    });
                    deep_gemm::warp_interleave_arrive<WarpInterleaving>(warp_group_id, NumThreadsPerCTA);
                    #pragma unroll
                    for (int m_block = 0; m_block < size<1>(accum); m_block++) {
                        epilogue_mblock(kv_start, kv_block_idx, m_block, full_kv_tag);
                    }
                } else { // Grouped S2R/MMA and epilogue, independent of output precision
                    static_assert(kMBlockGroup > 0 && M_BLOCK % kMBlockGroup == 0, "invalid M-block group");
                    // Each packed SFA entry serves m_group MMA M blocks.
                    constexpr int m_group = M_BLOCK / size<1>(tCrSFA);
                    constexpr int n_group = N_BLOCK / size<1>(tCrSFB);
                    // G=1 keeps the original grouped schedule. Larger groups expose independent
                    // MMA work before each handoff; epilogue arithmetic stays dtype-specific.
                    if constexpr (kMBlockGroup == 1) {
                        for_each(make_int_sequence<M_BLOCK>{}, [&](auto m_block) {
                            if constexpr (m_block > 0)
                                deep_gemm::warp_interleave_sync<WarpInterleaving>(warp_group_id, NumThreadsPerCTA);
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
                            // The next tile can start as soon as the other group arrives.
                            if constexpr (kCompressedBF16DSA && m_block + 1 == M_BLOCK) {
                                if (warp_group_id == 1)
                                    cp_async_wait<kNumKVStages - 2>();
                            }
                            deep_gemm::warp_interleave_arrive<WarpInterleaving>(warp_group_id, NumThreadsPerCTA);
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
                    // The steady loop always has a future block to load.
                    const uint32_t steady_end = min(last_full,
                        num_kv_blocks - min(num_kv_blocks, static_cast<uint32_t>(kNumKVStages - 1)));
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
    }
};

} // namespace cutlass::gemm::kernel
