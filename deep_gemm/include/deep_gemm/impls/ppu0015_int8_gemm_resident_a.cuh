#pragma once
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

#include <cstdint>
#include <cutlass/cutlass.h>
#include <cutlass/arch/arch.h>
#include <cutlass/arch/mma.h>
#include <cutlass/detail/layout.hpp>
#include <cutlass/gemm/config/gemm_operands.hpp>

#include <cute/algorithm/functional.hpp>
#include <cute/algorithm/gemm.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/ppu_util.hpp>
#include <ppu_include.hpp>

#include <deep_gemm/common/a8w8_grouped_resident_a_params.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/tix/cvt.cuh>
#include <deep_gemm/tix/utils.cuh>

namespace deep_gemm::ppu15_resident_a {

// Standalone PPU0015 MGroupedNoPad Resident-A + 3-Slot Ring-B + Seed-K Pipeline-Drain kernel:
//   1) Keeps all kNumKTiles = SHAPE_K / BLOCK_K tiles of A permanently resident in TSM
//      (BLOCK_M * SHAPE_K bytes), so A is loaded once per M-block instead of once per N-tile.
//   2) Streams B through a 3-slot TSM ring (3 * BLOCK_N * BLOCK_K bytes) via a dedicated
//      ProducerB warp with zero-fence named barriers (__ppu_barrier_sync).
//   3) Overlaps the register-only packed bf16x2 epilogue of tile n directly with K0 MMA
//      of tile n+1 ("Seed-K Pipeline-Drain") using the spare 3rd B ring slot, supporting
//      any kNumKTiles >= 3 (compile-time 1-phase ring when kNumKTiles % 3 == 0, 3-phase
//      unrolled ring otherwise) with zero dynamic SMEM indexing and stack = 0.
template <
    typename ElementAB_,
    uint32_t SHAPE_N_,
    uint32_t SHAPE_K_,
    uint32_t NUM_GROUPS_,
    uint32_t BLOCK_M_,
    uint32_t BLOCK_N_,
    uint32_t BLOCK_K_,
    uint32_t WARP_M_,
    uint32_t WARP_N_,
    int STAGES_,
    bool ALIGNED_D_ = true>
struct A8W8GroupedResidentAKernel {
    using ArchTag = cutlass::arch::PPU0015;
    using ElementA = ElementAB_;
    using ElementB = ElementAB_;
    using ElementD = cutlass::bfloat16_t;
    using ElementAccumulator = cute::conditional_t<cute::is_same_v<ElementA, int8_t>, int32_t, float>;

    static constexpr uint32_t N = SHAPE_N_;
    static constexpr uint32_t K = SHAPE_K_;
    static constexpr uint32_t kNumGroups = NUM_GROUPS_;
    static constexpr uint32_t CTA_M = BLOCK_M_;
    static constexpr uint32_t CTA_N = BLOCK_N_;
    static constexpr uint32_t CTA_K = BLOCK_K_;
    static constexpr uint32_t WARP_M = WARP_M_;
    static constexpr uint32_t WARP_N = WARP_N_;
    static constexpr int kStages = STAGES_;
    static constexpr int kNumKTiles = (CTA_K > 0) ? (int(K) / int(CTA_K)) : 0;
    static constexpr int WarpOnM = int(CTA_M / WARP_M);
    static constexpr int WarpOnN = int(CTA_N / WARP_N);
    static constexpr uint32_t MaxThreadsPerBlock = uint32_t(WarpOnM * WarpOnN * 32);
    static constexpr uint32_t N_PREFETCH_CACHELINE = cute::ceil_div(kNumGroups, 32u);

    // Exact TSM footprint: Resident-A (CTA_M * K) + Ring-B (kStages * CTA_N * CTA_K) + 128B-aligned scales.
    // Matches deep_gemm_ppu15_resident_a::resident_a_smem_bytes on the host and feeds GemmOccModel directly.
    static constexpr size_t kScaleBytes =
        ((size_t(CTA_M) + 2u * size_t(CTA_N)) * sizeof(float) + 127u) & ~size_t(127u);
    static constexpr size_t kResidentABytes =
        size_t(CTA_M) * size_t(K) * sizeof(ElementA) +
        size_t(kStages) * size_t(CTA_N) * size_t(CTA_K) * sizeof(ElementB) +
        kScaleBytes;
    static constexpr int SharedStorageSize = static_cast<int>(kResidentABytes);

    static_assert(kNumGroups >= 128,
                  "A8W8GroupedResidentAKernel requires preprocessed block_m_info layout (NUM_GROUPS >= 128).");
    static_assert(CTA_M >= 64 && sizeof(ElementA) == 1 && sizeof(ElementB) == 1,
                  "A8W8GroupedResidentAKernel requires 1-byte A8W8 operands and CTA_M >= 64.");
    static_assert(kStages == 3 && (K % CTA_K == 0) && (kNumKTiles >= 3),
                  "A8W8GroupedResidentAKernel requires STAGES == 3 and K = kNumKTiles * CTA_K (kNumKTiles >= 3).");
    static_assert((N % CTA_N == 0) && (CTA_N % 2 == 0) && sizeof(ElementD) == 2,
                  "A8W8GroupedResidentAKernel requires N % CTA_N == 0, even CTA_N, and 16-bit ElementD.");
    static_assert(MaxThreadsPerBlock >= 4 * 32,
                  "A8W8GroupedResidentAKernel requires at least 4 warps per CTA for split producers.");

private:
    // Linear AIU copy for per-channel FP32 scales into TSM (up to 4 KiB per chunk).
    template <int Count, bool MayBePartial>
    CUTLASS_DEVICE static void
    load_channel_scales_aiu(float* shared, float const* global, int valid) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
        constexpr int kChunk = 1024;
        cute::for_each(cute::make_int_sequence<(Count + kChunk - 1) / kChunk>{}, [&](auto chunk) {
            constexpr int offset = int(chunk) * kChunk;
            constexpr int width = (Count - offset < kChunk) ? (Count - offset) : kChunk;
            if constexpr (MayBePartial && offset > 0) {
                if (valid <= offset) {
                    return;
                }
            }
            cute::AiuDesc desc;
            desc.init(nullptr, 1, valid - offset, width);
            cute::PPU0015_AIU_LOAD<cute::Int<width * 32>, float, false, 1, width, false>::copy(
                shared + offset, global + offset, desc, 0, 0);
        });
#endif
    }

    // Zero-fence named CTA barrier on PPU0015: synchronizes warps for TSM producer/consumer
    // handoff without emitting vmem.fence.blk or stalling on asynchronous global output stores.
    template <int BarId>
    CUTLASS_DEVICE static void cta_bar_sync() {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
        __ppu_barrier_sync(BarId, MaxThreadsPerBlock, 0);
#else
        __syncthreads();
#endif
    }

public:
    CUTLASS_DEVICE void
    operator()(A8W8GroupedResidentAParams const& params, char* smem_buf) const {
        using namespace cute;
        using X = Underscore;

        const int warp_idx = cutlass::canonical_warp_idx_sync();
        if (warp_idx < int(N_PREFETCH_CACHELINE)) {
            __ppu_prefetch_KSD((void*)(params.grouped_layout + (warp_idx << 5)));
        }

        constexpr uint32_t kNumNBlocks = N / CTA_N;
        const uint32_t total_m_blocks = static_cast<uint32_t>(params.grouped_layout[0]);
        if (total_m_blocks == 0u) {
            return;
        }

        const uint32_t grid = gridDim.x;
        const uint32_t full_wave_m = (total_m_blocks / grid) * grid;
        const uint32_t tail_m = total_m_blocks - full_wave_m;
        const uint32_t tail_tiles = tail_m * kNumNBlocks;
        const uint32_t tail_begin = static_cast<uint32_t>((uint64_t(blockIdx.x) * tail_tiles) / grid);
        const uint32_t tail_end   = static_cast<uint32_t>((uint64_t(blockIdx.x + 1u) * tail_tiles) / grid);

        const int thread_idx = int(threadIdx.x);
        const int64_t ldd = params.ldd;
        constexpr uint32_t L = 1;

        using TileShape = Shape<Int<CTA_M>, Int<CTA_N>, Int<CTA_K>>;
        using MmaInst = typename cutlass::gemm::config::GetAiuMmaInst<
            ArchTag, ElementA, ElementB, ElementAccumulator>::type;
        using TiledMma = TiledMMA<
            MMA_Atom<MmaInst>,
            Layout<Shape<Int<WarpOnM>, Int<WarpOnN>, _1>>,
            Tile<Int<WarpOnM * 16>, Int<WarpOnN * 16>, _32>>;

        using OperandA = cutlass::gemm::config::DefaultGemm_AIU_Operand<
            ArchTag, ElementA, false, Int<CTA_M>, Int<CTA_K>, false, int(CTA_M * CTA_K)>;
        using OperandB = cutlass::gemm::config::DefaultGemm_AIU_Operand<
            ArchTag, ElementB, false, Int<CTA_N>, Int<CTA_K>, true, int(CTA_N * CTA_K)>;
        using GmemTiledCopyA = typename OperandA::GmemTiledCopy;
        using GmemTiledCopyB = typename OperandB::GmemTiledCopy;
        using SmemLayoutAtomA = typename OperandA::SmemLayoutAtom;
        using SmemLayoutAtomB = typename OperandB::SmemLayoutAtom;
        using SmemCopyAtomA = typename OperandA::SmemCopyAtom;
        using SmemCopyAtomB = typename OperandB::SmemCopyAtom;

        using SmemLayoutAResident = decltype(tile_to_shape(
            SmemLayoutAtomA{},
            make_shape(Int<CTA_M>{}, Int<CTA_K>{}, Int<kNumKTiles>{})));
        using SmemLayoutBRing = decltype(tile_to_shape(
            SmemLayoutAtomB{},
            make_shape(Int<CTA_N>{}, Int<CTA_K>{}, Int<kStages>{})));

        ElementA* smem_a_ptr = reinterpret_cast<ElementA*>(smem_buf);
        ElementB* smem_b_ptr = reinterpret_cast<ElementB*>(
            smem_buf + size_t(CTA_M) * size_t(K) * sizeof(ElementA));
        float* smem_scales = reinterpret_cast<float*>(
            smem_buf + size_t(CTA_M) * size_t(K) * sizeof(ElementA) +
            size_t(kStages) * size_t(CTA_N) * size_t(CTA_K) * sizeof(ElementB));
        float* smem_scale_a  = smem_scales;
        float* smem_scale_b0 = smem_scales + CTA_M;
        float* smem_scale_b1 = smem_scales + CTA_M + CTA_N;

        Tensor sA = make_tensor(make_smem_ptr(smem_a_ptr), SmemLayoutAResident{});
        Tensor sB = make_tensor(make_smem_ptr(smem_b_ptr), SmemLayoutBRing{});

        // Contiguous RowMajor A (M, K) and ColumnMajor-for-GEMM / RowMajor-stored B (N, K).
        const auto dA = make_stride(int64_t(K), _1{}, int64_t(0));
        const auto dB = make_stride(int64_t(K), _1{}, int64_t(0));

        GmemTiledCopyA gmem_tiled_copy_A;
        GmemTiledCopyB gmem_tiled_copy_B;
        using TilerA = typename GmemTiledCopyA::Tiler_MN;
        using TilerB = typename GmemTiledCopyB::Tiler_MN;
        gmem_tiled_copy_A.desc_.template init<ElementA, false, get<0>(TilerA{}), get<1>(TilerA{})>(
            nullptr, CTA_M, K, dA);
        gmem_tiled_copy_B.desc_.template init<ElementB, false, get<0>(TilerB{}), get<1>(TilerB{})>(
            nullptr, N, K, dB);
        uint32_t cached_m = CTA_M;

        auto gmem_thr_copy_A = gmem_tiled_copy_A.get_slice(thread_idx);
        auto gmem_thr_copy_B = gmem_tiled_copy_B.get_slice(thread_idx);
        Tensor tAsA = gmem_thr_copy_A.partition_D(sA);
        Tensor tBsB = gmem_thr_copy_B.partition_D(sB);

        TiledMma tiled_mma;
        auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
        Tensor tCrA = thr_mma.partition_fragment_A(sA(_, _, 0));
        Tensor tCrB = thr_mma.partition_fragment_B(sB(_, _, 0));
        Tensor mma_acc = make_fragment_like<ElementAccumulator>(
            partition_fragment_C(tiled_mma, take<0, 2>(TileShape{})));

        auto smem_tiled_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
        auto smem_thr_copy_A   = smem_tiled_copy_A.get_thread_slice(warp_idx * 32);
        Tensor tCsA            = smem_thr_copy_A.partition_S(make_mix_tensor_like(sA));
        Tensor tCrA_copy_view  = smem_thr_copy_A.retile_D(tCrA);

        auto smem_tiled_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
        auto smem_thr_copy_B   = smem_tiled_copy_B.get_thread_slice(warp_idx * 32);
        Tensor tCsB            = smem_thr_copy_B.partition_S(make_mix_tensor_like(sB));
        Tensor tCrB_copy_view  = smem_thr_copy_B.retile_D(tCrB);

        constexpr int kKBlocks = CUTE_STATIC_V(size<2>(tCrA_copy_view));
        constexpr int kAtomsPerBlock = CUTE_STATIC_V(size<2>(tCrA)) / kKBlocks;
        constexpr int kMmaM = CUTE_STATIC_V(size<1>(decltype(mma_acc){}));
        constexpr int kMmaN = CUTE_STATIC_V(size<2>(decltype(mma_acc){}));

        static_assert(kAtomsPerBlock == 1 && kKBlocks >= 2,
                      "A8W8GroupedResidentAKernel requires 1 MMA atom per SMEM copy block and kKBlocks >= 2.");
        static_assert(kMmaM * kMmaN <= 12,
                      "A8W8GroupedResidentAKernel requires kMmaM * kMmaN <= 12 to keep 2 CTAs/CU zero-spill.");
        static_assert(CUTE_STATIC_V(size<1>(tCrA_copy_view)) == kMmaM,
                      "A8W8GroupedResidentAKernel requires 1-to-1 A copy rows and MMA M fragments.");

        auto cD_epi = make_identity_tensor(make_shape(Int<CTA_M>{}, Int<CTA_N>{}));
        Tensor tCcD_epi = thr_mma.partition_C(cD_epi);

        const uint4* meta_table = reinterpret_cast<const uint4*>(params.grouped_layout) + 1;
        uint32_t cur_m_blk = blockIdx.x;
        uint32_t cur_tail_t = tail_begin;

        constexpr int kProducerA = 0, kProducerB = 1, kProducerScaleA = 2, kProducerScaleB = 3;
        constexpr int kReclaimB = 0, kPublishB = 1;

        ElementD* const ptr_D_base = reinterpret_cast<ElementD*>(params.ptr_D);

        // Two-phase unified work loop:
        //   1) Full waves: each CTA owns whole M-blocks across full N (minimum A prologues,
        //      contiguous expert M-blocks share B tiles in L2 in lockstep).
        //   2) Tail wave (and small-M): linearly partition remaining (m_block, n_tile) work
        //      across all CTAs to within +/-1 N-tile so wave-tail imbalance vanishes.
        while (true) {
            uint32_t m_block_global, n_start, n_end;
            if (cur_m_blk < full_wave_m) {
                m_block_global = cur_m_blk;
                n_start = 0u;
                n_end = kNumNBlocks;
                cur_m_blk += grid;
            } else if (cur_tail_t < tail_end) {
                m_block_global = full_wave_m + (cur_tail_t / kNumNBlocks);
                n_start = cur_tail_t % kNumNBlocks;
                const uint32_t rem_t = tail_end - cur_tail_t;
                const uint32_t max_n = kNumNBlocks - n_start;
                n_end = n_start + (rem_t < max_n ? rem_t : max_n);
                cur_tail_t += (n_end - n_start);
            } else {
                break;
            }

            const uint4 meta = __ldg(meta_table + m_block_global);
            const uint32_t curr_group_idx = meta.x;
            const uint32_t curr_M = meta.y;
            const uint32_t m_coord = m_block_global - meta.z;
            const uint32_t curr_offset_m = meta.w;
            const uint32_t m_max_coord = curr_M - CTA_M * m_coord;

            if (curr_M != cached_m) {
                gmem_tiled_copy_A.desc_.template init<ElementA, false, get<0>(TilerA{}), get<1>(TilerA{})>(
                    nullptr, curr_M, K, dA);
                cached_m = curr_M;
            }

            const ElementA* ptr_A = reinterpret_cast<const ElementA*>(params.ptr_A) +
                                    int64_t(curr_offset_m) * int64_t(K);
            const ElementB* ptr_B = reinterpret_cast<const ElementB*>(params.ptr_B) +
                                    int64_t(curr_group_idx) * int64_t(N) * int64_t(K);

            Tensor mA_mkl = make_tensor(make_gmem_ptr(ptr_A), make_shape(curr_M, K, L), dA);
            Tensor mA_mk  = make_mix_tensor_like(mA_mkl(_, _, 0));
            Tensor gA     = local_tile(mA_mk, TileShape{}, make_coord(m_coord, 0u, _), Step<_1, X, _1>{});
            Tensor tAgA   = gmem_thr_copy_A.partition_S(gA);

            Tensor mB_nkl = make_tensor(make_gmem_ptr(ptr_B), make_shape(N, K, L), dB);
            Tensor mB_nk  = make_mix_tensor_like(mB_nkl(_, _, 0));

            float const* scale_a_base  = params.ptr_scale_A + int64_t(curr_offset_m) + int64_t(m_coord) * CTA_M;
            float const* scale_b_group = params.ptr_scale_B + int64_t(curr_group_idx) * int64_t(N);
            ElementD* dst_m_base = ptr_D_base + int64_t(curr_offset_m) * ldd + int64_t(m_coord) * CTA_M * ldd;

            // Prologue: issue all A[0..kNumKTiles-1] + B[0] + scales in Fence 0, and B[1] in Fence 1.
            Tensor gB_cur = local_tile(mB_nk, TileShape{}, make_coord(0u, n_start, _), Step<X, _1, _1>{});
            Tensor tBgB = gmem_thr_copy_B.partition_S(gB_cur);

            if (warp_idx == kProducerA) {
                for_each(make_int_sequence<kNumKTiles>{}, [&](auto ak) {
                    copy(gmem_tiled_copy_A, tAgA(_, _, _, ak), tAsA(_, _, _, ak));
                });
            } else if (warp_idx == kProducerScaleA) {
                const int valid_m_clamped = (m_max_coord < CTA_M) ? int(m_max_coord) : int(CTA_M);
                load_channel_scales_aiu<CTA_M, true>(smem_scale_a, scale_a_base, valid_m_clamped);
            } else if (warp_idx == kProducerScaleB) {
                load_channel_scales_aiu<CTA_N, false>(smem_scale_b0, scale_b_group + int64_t(n_start) * CTA_N, CTA_N);
            } else if (warp_idx == kProducerB) {
                copy(gmem_tiled_copy_B, tBgB(_, _, _, _0{}), tBsB(_, _, _, _0{}));
            }
            cp_async_fence();
            if (warp_idx == kProducerB) {
                copy(gmem_tiled_copy_B, tBgB(_, _, _, _1{}), tBsB(_, _, _, _1{}));
            }
            cp_async_fence();

            clear(mma_acc);
            cp_async_wait<1>();
            cta_bar_sync<kReclaimB>();

            copy(smem_tiled_copy_A, tCsA(_, _, _0{}, _0{}), tCrA_copy_view(_, _, _0{}));
            copy(smem_tiled_copy_B, tCsB(_, _, _0{}, _0{}), tCrB_copy_view(_, _, _0{}));

            float sa_reg[kMmaM][2];
            for_each(make_int_sequence<kMmaM>{}, [&](auto mm_idx) {
                constexpr int mm = int(mm_idx);
                CUTLASS_PRAGMA_UNROLL
                for (int half = 0; half < 2; ++half) {
                    const uint32_t r = get<0>(tCcD_epi(make_coord(_0{}, half, _0{}), Int<mm>{}, _0{}));
                    sa_reg[mm][half] = smem_scale_a[r];
                }
            });

            float2 sb_reg[kMmaN][2];
            auto load_sb_from_tsm = [&](float const* sb_tsm) {
                for_each(make_int_sequence<kMmaN>{}, [&](auto mn_idx) {
                    constexpr int mn = int(mn_idx);
                    CUTLASS_PRAGMA_UNROLL
                    for (int v2 = 0; v2 < 2; ++v2) {
                        const uint32_t col = get<1>(tCcD_epi(make_coord(_0{}, _0{}, v2), _0{}, Int<mn>{}));
                        sb_reg[mn][v2] = *reinterpret_cast<float2 const*>(sb_tsm + col);
                    }
                });
            };
            load_sb_from_tsm(smem_scale_b0);

            // Static-stride CuTe output tensor for full-M tiles (compile-time store offsets).
            auto out_packed = make_tensor(
                make_gmem_ptr(ptr_D_base + int64_t(curr_offset_m) * int64_t(N)),
                make_shape(curr_M, Int<N>{}, Int<1>{}),
                make_stride(Int<N>{}, Int<1>{}, Int<0>{}));
            auto out_tiles_packed = local_tile(out_packed, TileShape{}, make_coord(_, _, _), Step<_1, _1, X>{});
            auto output_packed = thr_mma.partition_C(out_tiles_packed(_, _, m_coord, n_start, 0));

            ElementD* dst_tile_dyn = dst_m_base + int64_t(n_start) * CTA_N;
            const bool is_full_m_chunk = ALIGNED_D_ && (m_max_coord >= CTA_M) && (ldd == int64_t(N));

            auto store_one_row = [&](auto is_full_m, auto mm_idx, auto half_idx) {
                constexpr bool kFullM = decltype(is_full_m)::value;
                constexpr int mm = int(mm_idx);
                constexpr int half = int(half_idx);
                if constexpr (!kFullM) {
                    const uint32_t row_in_cta = get<0>(tCcD_epi(make_coord(_0{}, Int<half>{}, _0{}), Int<mm>{}, _0{}));
                    if (row_in_cta >= m_max_coord) {
                        return;
                    }
                }
                const float sa = sa_reg[mm][half];
                if constexpr (kFullM) {
                    for_each(make_int_sequence<kMmaN>{}, [&](auto mn_idx) {
                        constexpr int mn = int(mn_idx);
                        CUTLASS_PRAGMA_UNROLL
                        for (int v2 = 0; v2 < 2; ++v2) {
                            const float a0 = static_cast<float>(mma_acc(make_coord(_0{}, Int<half>{}, v2), Int<mm>{}, Int<mn>{}));
                            const float a1 = static_cast<float>(mma_acc(make_coord(_1{}, Int<half>{}, v2), Int<mm>{}, Int<mn>{}));
                            const uint32_t pk = deep_gemm::tix::cvt_rte_bf16x2_f32((a1 * sa) * sb_reg[mn][v2].y, (a0 * sa) * sb_reg[mn][v2].x);
                            ElementD* dst_p = output_packed(make_coord(_, Int<half>{}, v2), Int<mm>{}, Int<mn>{}).data().get();
                            *reinterpret_cast<uint32_t*>(dst_p) = pk;
                        }
                    });
                } else {
                    const uint32_t row_in_cta = get<0>(tCcD_epi(make_coord(_0{}, Int<half>{}, _0{}), Int<mm>{}, _0{}));
                    ElementD* dst_row = dst_tile_dyn + int64_t(row_in_cta) * ldd;
                    for_each(make_int_sequence<kMmaN>{}, [&](auto mn_idx) {
                        constexpr int mn = int(mn_idx);
                        CUTLASS_PRAGMA_UNROLL
                        for (int v2 = 0; v2 < 2; ++v2) {
                            const float a0 = static_cast<float>(mma_acc(make_coord(_0{}, Int<half>{}, v2), Int<mm>{}, Int<mn>{}));
                            const float a1 = static_cast<float>(mma_acc(make_coord(_1{}, Int<half>{}, v2), Int<mm>{}, Int<mn>{}));
                            const uint32_t col = get<1>(tCcD_epi(make_coord(_0{}, _0{}, v2), _0{}, Int<mn>{}));
                            const uint32_t pk = deep_gemm::tix::cvt_rte_bf16x2_f32((a1 * sa) * sb_reg[mn][v2].y, (a0 * sa) * sb_reg[mn][v2].x);
                            ElementD* dst_p = dst_row + col;
                            if constexpr (ALIGNED_D_) {
                                *reinterpret_cast<uint32_t*>(dst_p) = pk;
                            } else {
                                *reinterpret_cast<uint16_t*>(dst_p) = static_cast<uint16_t>(pk & 0xffffu);
                                *reinterpret_cast<uint16_t*>(dst_p + 1) = static_cast<uint16_t>(pk >> 16);
                            }
                        }
                    });
                }
            };

            auto drain_k0_and_store = [&](auto seed_next, auto is_full_m) {
                constexpr bool kSeed = decltype(seed_next)::value;
                for_each(make_int_sequence<kMmaM>{}, [&](auto mm_idx) {
                    constexpr int mm = int(mm_idx);
                    if constexpr (!kSeed || mm == 0) {
                        store_one_row(is_full_m, Int<mm>{}, _0{});
                        store_one_row(is_full_m, Int<mm>{}, _1{});
                    }
                    if constexpr (kSeed) {
                        if constexpr (mm == 0) {
                            for_each(make_int_sequence<kKBlocks>{}, [&](auto blk) {
                                copy(smem_tiled_copy_A, tCsA(_, _0{}, blk, _0{}), tCrA_copy_view(_, _0{}, blk));
                            });
                        }
                        for_each(make_int_sequence<kKBlocks>{}, [&](auto atom_idx) {
                            constexpr int atom = int(atom_idx);
                            for_each(make_int_sequence<kMmaN>{}, [&](auto mn) {
                                auto frag = mma_acc(_, Int<mm>{}, mn);
                                if constexpr (atom == 0) {
                                    clear(frag);
                                }
                                cute::gemm(tiled_mma, tCrA(_, _0{}, Int<atom>{}), tCrB(_, mn, Int<atom>{}), frag);
                            });
                            if constexpr (mm + 1 < kMmaM) {
                                copy(smem_tiled_copy_A, tCsA(_, Int<mm + 1>{}, Int<atom>{}, _0{}), tCrA_copy_view(_, _0{}, Int<atom>{}));
                                if constexpr (atom == 0) {
                                    store_one_row(is_full_m, Int<mm + 1>{}, _0{});
                                    store_one_row(is_full_m, Int<mm + 1>{}, _1{});
                                }
                            }
                        });
                    }
                });
            };

            auto issue_future_b = [&](auto k_tile_c, auto dst_slot_c, uint32_t n_tile, uint32_t local_n) {
                constexpr int k_tile = int(k_tile_c);
                if constexpr (k_tile + 2 < kNumKTiles) {
                    copy(gmem_tiled_copy_B, tBgB(_, _, _, Int<k_tile + 2>{}), tBsB(_, _, _, dst_slot_c));
                } else if constexpr (k_tile == kNumKTiles - 2) {
                    tBgB.data() = tBgB.data() + int64_t(K) * int64_t(CTA_N);
                    float* next_sb_tsm = ((local_n + 1u) & 1u) ? smem_scale_b1 : smem_scale_b0;
                    load_channel_scales_aiu<CTA_N, false>(next_sb_tsm, scale_b_group + int64_t(n_tile + 1u) * CTA_N, CTA_N);
                    copy(gmem_tiled_copy_B, tBgB(_, _, _, _0{}), tBsB(_, _, _, dst_slot_c));
                } else {
                    copy(gmem_tiled_copy_B, tBgB(_, _, _, _1{}), tBsB(_, _, _, dst_slot_c));
                }
                cp_async_fence();
            };

            auto run_k_mainloop = [&](auto b_base_c, uint32_t n_tile, uint32_t local_n, bool has_next_n) {
                constexpr int kBBase = int(b_base_c);

                // K0..K(kNumKTiles-1) mainloop; for local_n > 0, K0 was already computed in the previous drain.
                for_each(make_int_sequence<kNumKTiles>{}, [&](auto k_tile_idx) {
                    constexpr int k_tile = int(k_tile_idx);
                    if constexpr (k_tile == 0) {
                        if (local_n != 0u) {
                            return;
                        }
                    }
                    constexpr int b_slot = (kBBase + k_tile) % 3;
                    constexpr int b_next = (kBBase + k_tile + 1) % 3;
                    constexpr int b_fill = (kBBase + k_tile + 2) % 3;
                    const bool has_next_k = (k_tile + 1 < kNumKTiles) || has_next_n;
                    const bool has_future = (k_tile + 2 < kNumKTiles) || has_next_n;

                    if (warp_idx == kProducerB && has_future) {
                        issue_future_b(Int<k_tile>{}, Int<b_fill>{}, n_tile, local_n);
                    }

                    for_each(make_int_sequence<kKBlocks>{}, [&](auto k_block) {
                        constexpr int kb = int(k_block);
                        if constexpr (kb + 1 < kKBlocks) {
                            copy(smem_tiled_copy_A, tCsA(_, _, Int<kb + 1>{}, Int<k_tile>{}), tCrA_copy_view(_, _, Int<kb + 1>{}));
                            copy(smem_tiled_copy_B, tCsB(_, _, Int<kb + 1>{}, Int<b_slot>{}), tCrB_copy_view(_, _, Int<kb + 1>{}));
                        } else if constexpr (k_tile + 1 < kNumKTiles) {
                            copy(smem_tiled_copy_A, tCsA(_, _, _0{}, Int<k_tile + 1>{}), tCrA_copy_view(_, _, _0{}));
                        }

                        cute::gemm(tiled_mma, mma_acc, tCrA(_, _, Int<kb>{}), tCrB(_, _, Int<kb>{}), mma_acc);

                        if constexpr (kb + 1 == kKBlocks) {
                            if (warp_idx == kProducerB) {
                                if (has_future) {
                                    cp_async_wait<1>();
                                } else {
                                    cp_async_wait<0>();
                                }
                            }
                            cta_bar_sync<kPublishB>();
                            if (has_next_k) {
                                copy(smem_tiled_copy_B, tCsB(_, _, _0{}, Int<b_next>{}), tCrB_copy_view(_, _, _0{}));
                            }
                        }
                    });
                });

                if (has_next_n) {
                    constexpr int kBNextBase = (kBBase + kNumKTiles) % 3;
                    constexpr int kBNext2 = (kBNextBase + 2) % 3;
                    if (warp_idx == kProducerB) {
                        copy(gmem_tiled_copy_B, tBgB(_, _, _, _2{}), tBsB(_, _, _, Int<kBNext2>{}));
                        cp_async_fence();
                    }
                    for_each(make_int_sequence<kKBlocks - 1>{}, [&](auto blk) {
                        auto j = blk + _1{};
                        copy(smem_tiled_copy_B, tCsB(_, _, j, Int<kBNextBase>{}), tCrB_copy_view(_, _, j));
                    });
                }
            };

            uint32_t phase = 0u;
            for (uint32_t n_tile = n_start; n_tile < n_end; ++n_tile) {
                const uint32_t local_n = n_tile - n_start;
                const bool has_next_n = (n_tile + 1u < n_end);

                if constexpr (kNumKTiles % 3 == 0) {
                    run_k_mainloop(Int<0>{}, n_tile, local_n, has_next_n);
                } else {
                    if (phase == 0u) {
                        run_k_mainloop(Int<0>{}, n_tile, local_n, has_next_n);
                    } else if (phase == 1u) {
                        run_k_mainloop(Int<kNumKTiles % 3>{}, n_tile, local_n, has_next_n);
                    } else {
                        run_k_mainloop(Int<(2 * kNumKTiles) % 3>{}, n_tile, local_n, has_next_n);
                    }
                }

                // Shared epilogue + Seed-K0 drain (emitted once rather than cloned 3x across phases,
                // keeping LLVM IR compact and avoiding llc register-pressure analysis blowup on INT8).
                if (has_next_n) {
                    if (is_full_m_chunk) {
                        drain_k0_and_store(cute::true_type{}, cute::true_type{});
                        output_packed.data() = output_packed.data() + CTA_N;
                    } else {
                        drain_k0_and_store(cute::true_type{}, cute::false_type{});
                        dst_tile_dyn += CTA_N;
                    }

                    if (warp_idx == kProducerB) {
                        cp_async_wait<1>();
                    }
                    cta_bar_sync<kPublishB>();
                    float const* next_sb_tsm = ((local_n + 1u) & 1u) ? smem_scale_b1 : smem_scale_b0;
                    load_sb_from_tsm(next_sb_tsm);
                    copy(smem_tiled_copy_A, tCsA(_, _, _0{}, _1{}), tCrA_copy_view(_, _, _0{}));

                    if constexpr (kNumKTiles % 3 == 0) {
                        copy(smem_tiled_copy_B, tCsB(_, _, _0{}, _1{}), tCrB_copy_view(_, _, _0{}));
                    } else {
                        if (phase == 0u) {
                            copy(smem_tiled_copy_B, tCsB(_, _, _0{}, Int<(kNumKTiles + 1) % 3>{}), tCrB_copy_view(_, _, _0{}));
                        } else if (phase == 1u) {
                            copy(smem_tiled_copy_B, tCsB(_, _, _0{}, Int<(2 * kNumKTiles + 1) % 3>{}), tCrB_copy_view(_, _, _0{}));
                        } else {
                            copy(smem_tiled_copy_B, tCsB(_, _, _0{}, _1{}), tCrB_copy_view(_, _, _0{}));
                        }
                        phase = (phase == 2u) ? 0u : (phase + 1u);
                    }
                } else {
                    if (is_full_m_chunk) {
                        drain_k0_and_store(cute::false_type{}, cute::true_type{});
                    } else {
                        drain_k0_and_store(cute::false_type{}, cute::false_type{});
                    }
                }
            }
            cta_bar_sync<kReclaimB>();
        }
    }
};

} // namespace deep_gemm::ppu15_resident_a

#pragma clang diagnostic pop
