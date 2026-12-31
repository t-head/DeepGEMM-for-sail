#pragma once

#include <cstdint>
#include <cutlass/bfloat16.h>
#include <cutlass/float8.h>
#include <cutlass/arch/memory_ppu.h>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/fp8_cute_free_params.cuh>
#include <deep_gemm/cute_free/arch/ppu_common.cuh>
#include <deep_gemm/cute_free/copy/aiu_g2s_atom.cuh>
#include <deep_gemm/cute_free/copy/tsm_s2r_atom.cuh>
#include <deep_gemm/cute_free/mma/mma_atom.cuh>
#include <deep_gemm/cute_free/epilogue/epilogue_traits.cuh>
#include <deep_gemm/cute_free/epilogue/warp_k_reduce.cuh>

namespace deep_gemm {
namespace fp8_cute_free {

template <int BLOCK_M, int BLOCK_N, bool kIsBatched, uint32_t kSwizzleGroup = 2, bool kGroupRows = false>
struct Fp8TileScheduler {
  uint32_t m_blocks, n_blocks, per_group_blocks, total_blocks, curr_iter = 0;

  __device__ __forceinline__ explicit Fp8TileScheduler(Fp8DenseCuteFreeParams const& p)
      : m_blocks(math::ceil_div(p.M, BLOCK_M)),
        n_blocks(math::ceil_div(p.N, BLOCK_N)),
        per_group_blocks(m_blocks * n_blocks),
        total_blocks(kIsBatched ? (static_cast<uint32_t>(p.G) * per_group_blocks) : per_group_blocks) {}

  __device__ __forceinline__ void decode(uint32_t idx, int& g, int& m_off, int& n_off) const {
    uint32_t local = idx;
    if constexpr (kIsBatched) {
      g = static_cast<int>(idx / per_group_blocks);
      local = idx - static_cast<uint32_t>(g) * per_group_blocks;
    } else {
      g = 0;
      // Keep B reuse within each pair of rows and move across N for A
      // reuse. Traverse whole columns if a group would leave a lone row.
      if ((BLOCK_M > 16 && !kGroupRows) || m_blocks % kSwizzleGroup) {
        if ((m_blocks & (m_blocks - 1)) == 0) {
          m_off = static_cast<int>(idx & (m_blocks - 1)) * BLOCK_M;
          n_off = static_cast<int>(idx >> (__ffs(m_blocks) - 1)) * BLOCK_N;
        } else {
          m_off = static_cast<int>(idx % m_blocks) * BLOCK_M;
          n_off = static_cast<int>(idx / m_blocks) * BLOCK_N;
        }
        return;
      }
    }
    const uint32_t swz_stride = n_blocks * kSwizzleGroup;
    const uint32_t swz_idx = local / swz_stride;
    const uint32_t first_m = swz_idx * kSwizzleGroup;
    const uint32_t in_swz = local - swz_idx * swz_stride;
    const uint32_t swz_m = (m_blocks - first_m < kSwizzleGroup) ? (m_blocks - first_m) : kSwizzleGroup;
    m_off = static_cast<int>(first_m + (in_swz % swz_m)) * BLOCK_M;
    n_off = static_cast<int>(in_swz / swz_m) * BLOCK_N;
  }

  __device__ __forceinline__ bool fetch_next(int& g, int& m_off, int& n_off) {
    const uint32_t idx = (curr_iter++) * gridDim.x + blockIdx.x;
    if (idx >= total_blocks) return false;
    decode(idx, g, m_off, n_off);
    return true;
  }
};

template <
    int BLOCK_M, int BLOCK_N, int BLOCK_K,
    int WARP_M, int WARP_N,
    int STAGES, int BCachePolicy, bool OverlapPrologue, bool SplitAiu, bool Promote, int WarpsK = 1, int TailPairs = 0, int StaticKTiles = 0>
struct Fp8Mainloop {
  using Element = cutlass::float_e4m3_t;
  using MmaAtom = mma::Fp8MmaAtom;
  using G2SA = copy::AiuG2SAtom<Element, BLOCK_M, BLOCK_K, 1>;
  using G2SB = copy::AiuG2SAtom<Element, BLOCK_N, BLOCK_K, BCachePolicy>;
  using S2RA = copy::TsmS2RAtom<Element, BLOCK_M, BLOCK_K, false>;
  using S2RB = copy::TsmS2RAtom<Element, BLOCK_N, BLOCK_K, true>;

  static constexpr int kWarpsM = BLOCK_M / WARP_M, kWarpsN = BLOCK_N / WARP_N;
  static constexpr int kWarpsMN = kWarpsM * kWarpsN, kTotalWarps = kWarpsMN * WarpsK;
  static constexpr int kMmasM = WARP_M / MmaAtom::kMmaM, kMmasN = WARP_N / MmaAtom::kMmaN;
  static constexpr int kSwzlW = S2RA::kSwzlW, kCoordScale = kSwzlW / 16;
  static constexpr int kKSteps = BLOCK_K / (WarpsK * MmaAtom::kMmaK), kKPairs = kKSteps / 2;

  static_assert(STAGES >= 2 && BLOCK_K % kSwzlW == 0, "Invalid tile/stage geometry");
  static_assert(BLOCK_K % (WarpsK * MmaAtom::kMmaK) == 0, "K groups must contain whole MMA steps");
  static_assert(kKSteps >= 2 && (kKSteps % 2 == 0), "Each warp needs an even number of K steps");

  // Keep adjacent MMA pairs together so local cancellation happens before warp reduction.
  // A partial swizzle plane can only be advanced in aligned pairs.
  static constexpr int kGroupSteps = (BLOCK_K / WarpsK) % kSwzlW == 0 ? kKSteps : 2;

  // Reuse the first released A and B slots for their respective scales during drain.
  static constexpr bool kSingleRowScales = BLOCK_M == WARP_M &&
      BLOCK_M <= BLOCK_N && ((BLOCK_K == 64 && WARP_N == 32 && BLOCK_N >= 320) ||
      (WARP_M > 64 && (BLOCK_K == 128 || BLOCK_K == 256) && (WARP_N == 16 || WARP_N == 32)) ||
      (WARP_M > 32 && WARP_N == 16 && BLOCK_K == 128 && STAGES >= 3 && !TailPairs));
  static constexpr bool kCanStageScales = WarpsK == 1 && !OverlapPrologue && SplitAiu;
  static constexpr bool kWidePanel = kCanStageScales && BLOCK_N > 512;
  static constexpr bool kPersistentScales = OverlapPrologue && SplitAiu && STAGES >= 3 &&
      ((WARP_N == 64 && WARP_M >= 48 && WARP_M <= 64 && kWarpsM >= 4) ||
       (kWarpsM == 1 && WARP_M >= 64 && WARP_N == 32) ||
       (kWarpsM == 2 && WARP_M == 64 && WARP_N == 64) ||
       (kWarpsMN > 4 && WARP_M == 32 && WARP_N >= 64));
  static constexpr bool kMultiRowPanel = kCanStageScales && !kWidePanel &&
      kWarpsM > 1 && WARP_N >= 48 && (WARP_M >= 48 || (WARP_M == 32 && WARP_N > 64));
  // Limit live packed values to four fragments per row, two on wide panels.
  static constexpr bool kPackRows = kPersistentScales || (kWidePanel ? WARP_N == 32 : kCanStageScales &&
      ((kSingleRowScales && BLOCK_K >= 128 && WARP_N == 32) ||
       (WARP_M >= 64 && WARP_N == 32 && kWarpsM >= 2) ||
       (kMultiRowPanel && WARP_N == 64 && (WARP_M <= 64 || kKPairs == 1)) ||
       (WARP_M == 32 && WARP_N == 64 && kWarpsM >= 4 && kWarpsN >= 2)));
  // Traverse tall panels by column to reuse B fragments.
  static constexpr bool kTallPanel = kCanStageScales && kWarpsM > kWarpsN &&
      WARP_M == 32 && WARP_N == 32 && BLOCK_K >= 256 && STAGES >= 3;
  // Peel the K drain on tall single-column grids to skip refill checks in the steady loop.
  static constexpr bool kTallColumn = kCanStageScales && kWarpsN == 1 && kWarpsM > 8 &&
      WARP_M == 32 && WARP_N == 32 && STAGES >= 3 && !TailPairs;
  static constexpr bool kMultiRowScales = BCachePolicy == 1 && BLOCK_M == 128 && BLOCK_N == 128 &&
      BLOCK_K == 256 && WARP_M == 32 && WARP_N == 32 && STAGES == 4;
  // With 20 accumulator fragments (160 floats), keep scales in registers
  // unless the short K step leaves room to pack a whole row without spilling.
  static constexpr bool kStageScales = kPackRows || (kCanStageScales &&
      (kSingleRowScales || kMultiRowScales || kWidePanel ||
       (kMultiRowPanel && kMmasM * kMmasN < 20) ||
       (BCachePolicy == 1 && kWarpsM >= 4 && WARP_N >= 64)));
  static constexpr bool kTallSplit = WarpsK == 2 && WARP_N == 16 && WARP_M <= 96;
  static constexpr bool kSmallPanel = OverlapPrologue && SplitAiu &&
      (STAGES == 2 ? WARP_M == 32 && WARP_N == 64 :
       (WARP_M == 32 && WARP_N == 32 && kWarpsM == 2) || (WARP_M <= 32 && kWarpsMN == 4));
  // Large grids of square warp tiles can also peel the K drain and
  // preload register scales, while retaining the original split AIU warps.
  static constexpr bool kLargePanel = OverlapPrologue && SplitAiu && STAGES >= 3 &&
      WARP_M == 32 && WARP_N == 32 && kWarpsM >= 4 && kWarpsN >= 4;
  static constexpr bool kPersistentPanel = kSmallPanel || kLargePanel;
  static_assert(TailPairs >= 0 && TailPairs < kKPairs && (!TailPairs || WarpsK == 1));
  // Peel the drain for a single column of fragments. Two fragments
  // per warp also fit on panels with at most two warp rows.
  static constexpr bool kFragmentPanel = kCanStageScales && STAGES >= 3 && kWarpsN > 1 && kMmasN == 1 &&
      ((BLOCK_K == 512 && kMmasM == 1) || (BLOCK_K >= 128 && BLOCK_K <= 512 && kTotalWarps >= 4 &&
       !TailPairs && (kMmasM == 1 || (kMmasM == 2 && kWarpsM <= 2))));
  static constexpr bool kPanelDrain = kFragmentPanel ||
      (TailPairs && !kStageScales && (STAGES >= 3 || 2 * TailPairs != kKPairs));

  static constexpr int kPrefetch = STAGES >= 4 && kPersistentScales && WARP_M >= 48 ? 2 : 1;
  static __device__ __forceinline__ int scale_stage(int k) {
    // Keep the prefetched slots free. The drain releases STAGES - 1 slots,
    // so slot kPrefetch is available even when the ring wraps back to zero.
    const int slot = math::ceil_div(k, BLOCK_K) % STAGES;
    return kPersistentScales && slot < kPrefetch ? kPrefetch : slot;
  }

  static __device__ __forceinline__ void issue_scales(
      Fp8DenseCuteFreeParams const& p, Element* slot_a, Element* slot_b, int m_off, int n_off) {
    // A wide panel may have more scale entries than threads in the CTA.
    const int t = threadIdx.x;
    using Copy = cutlass::arch::cp_async_zfill<4, cutlass::arch::CacheOperation::Always>;
    #pragma unroll
    for (int row = t; row < BLOCK_M; row += 32 * kTotalWarps) {
      const int r = m_off + row;
      Copy(reinterpret_cast<float*>(slot_a) + row, p.ptr_scale_A + (r < p.M ? r * p.stride_sa_m : 0), r < p.M);
    }
    #pragma unroll
    for (int j = t; j < BLOCK_N; j += 32 * kTotalWarps) {
      const int col = n_off + j;
      Copy(reinterpret_cast<float*>(slot_b) + j, p.ptr_scale_B + (col < p.N ? col * p.stride_sb_n : 0), col < p.N);
    }
  }

  struct LoopCtx {
    Fp8DenseCuteFreeParams const& p;
    Element *smem_a, *smem_b;
    Element const *A_g, *B_g;
    int warp_id, m_off, n_off, warp_coord_a, warp_coord_b;
  };

  static __device__ __forceinline__ void issue_g2s(
      int warp_id, Element* sa, Element* sb, Element const* A_g, Element const* B_g,
      Fp8DenseCuteFreeParams const& p, int m_off, int n_off, int k_off) {
    if constexpr (SplitAiu && kTotalWarps >= 2) {
      // On larger CTAs issue the two AIU loads from different warp pairs.
      constexpr bool kSeparatePair = kSmallPanel || (kPersistentScales && WARP_M == 32);
      constexpr bool kShortStep = kPersistentScales && BLOCK_K == 64 && WARP_M >= 64;
      constexpr int kPanelWarp = (kFragmentPanel || kShortStep) ? 3 : (kSeparatePair ? 2 : 1);
      constexpr int kBLoadWarp = kTotalWarps >= 4 ? kPanelWarp : 1;
      if (warp_id == 0) G2SA::load(sa, A_g, p.M, p.K, p.stride_a_m, m_off, k_off);
      if (warp_id == kBLoadWarp) G2SB::load(sb, B_g, p.N, p.K, p.stride_b_n, n_off, k_off);
    } else if (warp_id == 0) {
      G2SA::load(sa, A_g, p.M, p.K, p.stride_a_m, m_off, k_off);
      G2SB::load(sb, B_g, p.N, p.K, p.stride_b_n, n_off, k_off);
    }
  }

  static __device__ __forceinline__ void prefetch(
      int warp_id, Element* smem_a, Element* smem_b, Element const* A_g, Element const* B_g,
      Fp8DenseCuteFreeParams const& p, int m_off, int n_off) {
    #pragma unroll
    for (int t = 0; t < kPrefetch; ++t) {
      issue_g2s(warp_id, smem_a + t * BLOCK_M * BLOCK_K, smem_b + t * BLOCK_N * BLOCK_K,
                A_g, B_g, p, m_off, n_off, t * BLOCK_K);
      cutlass::arch::cp_async_fence();
    }
  }

  static __device__ __forceinline__ void compute_bases(
      Element const* cur_a, Element const* cur_b, int wc_a, int wc_b,
      int (&base_a)[kMmasM], int (&base_b)[kMmasN]) {
    const int wb_a = arch::smem_ptr_to_tsm_base(cur_a, wc_a);
    const int wb_b = arch::smem_ptr_to_tsm_base(cur_b, wc_b);
    #pragma unroll
    for (int im = 0; im < kMmasM; ++im) base_a[im] = wb_a + im * MmaAtom::kMmaM * kCoordScale;
    #pragma unroll
    for (int in = 0; in < kMmasN; ++in) base_b[in] = wb_b + in * MmaAtom::kMmaN * kCoordScale;
  }

  template <int SrcKStep>
  static __device__ __forceinline__ void issue_s2r_pair(
      int const (&base_a)[kMmasM], int const (&base_b)[kMmasN],
      uint32_t (&a_dst)[kMmasM][4], uint32_t (&b_dst)[kMmasN][4]) {
    constexpr int step = (SrcKStep / kGroupSteps) * kGroupSteps * WarpsK + SrcKStep % kGroupSteps;
    #pragma unroll
    for (int im = 0; im < kMmasM; ++im) S2RA::load(base_a[im], step, a_dst[im]);
    #pragma unroll
    for (int in = 0; in < kMmasN; ++in) S2RB::load(base_b[in], step, b_dst[in]);
  }

  static __device__ __forceinline__ void mma_step(
      float (&acc)[kMmasM][kMmasN][8],
      uint32_t const (&a_f)[kMmasM][4], uint32_t const (&b_f)[kMmasN][4]) {
    if constexpr (kWidePanel || kPackRows || kMultiRowPanel || kPersistentPanel || kTallPanel) {
      // Match CUTLASS3's column-wise serpentine traversal.
      #pragma unroll
      for (int in = 0; in < kMmasN; ++in) {
        #pragma unroll
        for (int row = 0; row < kMmasM; ++row) {
          const int im = (in & 1) ? kMmasM - 1 - row : row;
          MmaAtom::mma(acc[im][in], a_f[im], b_f[in], acc[im][in]);
        }
      }
    } else {
      #pragma unroll
      for (int im = 0; im < kMmasM; ++im) {
        #pragma unroll
        for (int in = 0; in < kMmasN; ++in) MmaAtom::mma(acc[im][in], a_f[im], b_f[in], acc[im][in]);
      }
    }
  }

  template <int KStep>
  static __device__ __forceinline__ void load_next_fragments(
      LoopCtx const& ctx, int next_stage,
      int const (&base_a)[kMmasM], int const (&base_b)[kMmasN],
      uint32_t (&a_next)[kMmasM][4], uint32_t (&b_next)[kMmasN][4]) {
    if constexpr (KStep < kKSteps - 1) {
      issue_s2r_pair<KStep + 1>(base_a, base_b, a_next, b_next);
    } else {
      int nb_a[kMmasM], nb_b[kMmasN];
      compute_bases(ctx.smem_a + next_stage * BLOCK_M * BLOCK_K,
                    ctx.smem_b + next_stage * BLOCK_N * BLOCK_K,
                    ctx.warp_coord_a, ctx.warp_coord_b, nb_a, nb_b);
      issue_s2r_pair<0>(nb_a, nb_b, a_next, b_next);
    }
  }

  template <int KPair, bool kIsLastK = false>
  static __device__ __forceinline__ void run_k_pairs(
      LoopCtx const& ctx, bool do_g2s, Element* cur_a, Element* cur_b,
      int k_off_next, int next_stage,
      int const (&base_a)[kMmasM], int const (&base_b)[kMmasN],
      float (&acc)[kMmasM][kMmasN][8],
      uint32_t (&a_buf0)[kMmasM][4], uint32_t (&b_buf0)[kMmasN][4],
      uint32_t (&a_buf1)[kMmasM][4], uint32_t (&b_buf1)[kMmasN][4]) {
    constexpr int pairs = kIsLastK && TailPairs ? TailPairs : kKPairs;
    if constexpr (KPair < pairs) {
      load_next_fragments<2 * KPair>(ctx, next_stage, base_a, base_b, a_buf1, b_buf1);
      mma_step(acc, a_buf0, b_buf0);

      if constexpr (KPair == kKPairs - 1 && !kIsLastK) {
        if constexpr (STAGES != 2) cutlass::arch::cp_async_wait<STAGES - 2>();
        __syncthreads();
        if (do_g2s) {
          issue_g2s(ctx.warp_id, cur_a, cur_b, ctx.A_g, ctx.B_g, ctx.p, ctx.m_off, ctx.n_off, k_off_next);
        } else if constexpr (kStageScales) {
          if (cur_b == ctx.smem_b + scale_stage(ctx.p.K) * BLOCK_N * BLOCK_K)
            issue_scales(ctx.p, cur_a, cur_b, ctx.m_off, ctx.n_off);
        }
        cutlass::arch::cp_async_fence();
        if constexpr (STAGES == 2) {
          cutlass::arch::cp_async_wait<1>();
          __syncthreads();
        }
      }

      if constexpr (!(KPair == pairs - 1 && kIsLastK)) {
        load_next_fragments<2 * KPair + 1>(ctx, next_stage, base_a, base_b, a_buf0, b_buf0);
      }
      mma_step(acc, a_buf1, b_buf1);

      run_k_pairs<KPair + 1, kIsLastK>(
          ctx, do_g2s, cur_a, cur_b, k_off_next, next_stage,
          base_a, base_b, acc, a_buf0, b_buf0, a_buf1, b_buf1);
    }
  }

  struct NoHook { __device__ __forceinline__ void operator()() const {} };

  template <bool kNeedEndSync = true, class AfterPrologueFn = NoHook>
  static __device__ __forceinline__ void run(
      Fp8DenseCuteFreeParams const& p, Element* smem_a, Element* smem_b,
      int warp_id, int warp_row, int warp_col,
      Element const* A_g, Element const* B_g, int m_off, int n_off,
      float (&acc)[kMmasM][kMmasN][8], AfterPrologueFn const& after_prologue = NoHook{}) {
    constexpr bool kTwoWarpPanel = kCanStageScales && STAGES >= 3 && BLOCK_K == 128 &&
        kTotalWarps == 2 && kWarpsN == 2 && kMmasM == 1 && kMmasN == 1;
    // Keep the drain in the K loop for persistent scale panels that
    // fit twice per CU. Unrolling the drain extends register lifetimes.
    constexpr bool kPeelDrain = kPanelDrain || kTallColumn || (kPersistentPanel && STAGES >= 3) || kTwoWarpPanel ||
        (kPersistentScales && STAGES * (BLOCK_M + BLOCK_N) * BLOCK_K > 128 * 1024);
    // The host clamps the stage count to ceil(K / BK), with a minimum of two.
    // Keep the guarded prologue on single-row or single-column warp
    // fragments. Unconditional loads can increase register pressure there.
    constexpr bool kFullRing = kPeelDrain ||
        (STAGES >= 3 && (OverlapPrologue || (kMmasM > 1 && kMmasN > 1)));
    const int n_kt = StaticKTiles ? StaticKTiles : math::ceil_div(p.K, BLOCK_K);
    int kt_load = OverlapPrologue ? kPrefetch : 0;
    #pragma unroll
    for (int s = OverlapPrologue ? kPrefetch : 0; s < STAGES && (kFullRing || kt_load < n_kt); ++s) {
      issue_g2s(warp_id, smem_a + s * BLOCK_M * BLOCK_K, smem_b + s * BLOCK_N * BLOCK_K,
                A_g, B_g, p, m_off, n_off, kt_load * BLOCK_K);
      cutlass::arch::cp_async_fence();
      ++kt_load;
    }
    // A single K tile has no drain iteration. Its second slot is already free.
    if constexpr (kStageScales && STAGES == 2) {
      if (n_kt == 1) {
        issue_scales(p, smem_a + BLOCK_M * BLOCK_K, smem_b + BLOCK_N * BLOCK_K, m_off, n_off);
        cutlass::arch::cp_async_fence();
      }
    }
    // With two stages, one empty commit keeps wait_group 1 valid for a single K tile.
    constexpr bool kPad = !OverlapPrologue && SplitAiu && STAGES == 2 && kTotalWarps == 2;
    if constexpr (kPad) {
      if (kt_load < STAGES) cutlass::arch::cp_async_fence();
    }
    after_prologue();
    if (kFullRing || kPad || kt_load >= STAGES) cutlass::arch::cp_async_wait<STAGES - 1>();
    else cutlass::arch::cp_async_wait<0>();
    __syncthreads();

    const int k_origin = WarpsK == 1 ? 0 : (warp_id / kWarpsMN) * kGroupSteps * MmaAtom::kMmaK;
    const LoopCtx ctx{
        p, smem_a, smem_b, A_g, B_g, warp_id, m_off, n_off,
        warp_row * WARP_M * kCoordScale + S2RA::k_offset(k_origin),
        warp_col * WARP_N * kCoordScale + S2RB::k_offset(k_origin)};

    int read_stage = 0, base_a[kMmasM], base_b[kMmasN];
    uint32_t a_reg[2][kMmasM][4], b_reg[2][kMmasN][4];
    compute_bases(smem_a, smem_b, ctx.warp_coord_a, ctx.warp_coord_b, base_a, base_b);
    issue_s2r_pair<0>(base_a, base_b, a_reg[0], b_reg[0]);

    // Match the 512-element FP32 reduction intervals of the dense and AG mainloops.
    static_assert(!Promote || 512 % BLOCK_K == 0);
    float sums[kMmasM][kMmasN][8] = {};
    auto accumulate = [&](bool last) {
      #pragma unroll
      for (int im = 0; im < kMmasM; ++im) {
        #pragma unroll
        for (int in = 0; in < kMmasN; ++in) {
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            sums[im][in][i] += acc[im][in][i];
            acc[im][in][i] = last ? sums[im][in][i] : 0.f;
          }
        }
      }
    };

    auto step = [&](int ki, bool do_g2s) {
      const int next_stage = (read_stage + 1 >= STAGES) ? 0 : (read_stage + 1);
      Element* cur_a = smem_a + read_stage * BLOCK_M * BLOCK_K;
      Element* cur_b = smem_b + read_stage * BLOCK_N * BLOCK_K;
      compute_bases(cur_a, cur_b, ctx.warp_coord_a, ctx.warp_coord_b, base_a, base_b);
      run_k_pairs<0, false>(ctx, do_g2s, cur_a, cur_b, kt_load * BLOCK_K, next_stage,
                            base_a, base_b, acc, a_reg[0], b_reg[0], a_reg[1], b_reg[1]);
      if constexpr (Promote) {
        if ((ki + 1) % (512 / BLOCK_K) == 0) accumulate(false);
      }
      read_stage = next_stage;
    };
    const int steady = kPeelDrain ? n_kt - STAGES : n_kt - 1;
    int ki = 0;
    // Keep the first step in the loop on two-stage wide panels. Peeling it
    // extends live ranges enough to spill the largest accumulator fragments.
    if constexpr (kTallSplit || (kPersistentPanel && WARP_M >= 32) ||
                  kMultiRowPanel || (kStageScales && !(kWidePanel && STAGES == 2))) {
      // Expose the zero accumulator to the first MMA without peeling into the scale drain.
      if (steady > 0 && kt_load < n_kt) {
        step(0, true);
        ++kt_load;
        ++ki;
      }
    }
    for (; ki < steady; ++ki) {
      const bool do_g2s = kPeelDrain || kt_load < n_kt;
      step(ki, do_g2s);
      if (do_g2s) ++kt_load;
    }

    if constexpr (kPeelDrain) {
      // Limit live fragments during the drain on persistent wide K tiles.
      #pragma unroll (OverlapPrologue && BLOCK_K >= 128 ? 1 : 2)
      for (int i = 0; i < STAGES - 1; ++i) step(steady + i, false);
    }

    // Final K iteration: skip further G2S, waits, and next-stage fragment preloads.
    Element* cur_a = smem_a + read_stage * BLOCK_M * BLOCK_K;
    Element* cur_b = smem_b + read_stage * BLOCK_N * BLOCK_K;
    compute_bases(cur_a, cur_b, ctx.warp_coord_a, ctx.warp_coord_b, base_a, base_b);
    run_k_pairs<0, true>(ctx, false, cur_a, cur_b, 0, 0,
                         base_a, base_b, acc, a_reg[0], b_reg[0], a_reg[1], b_reg[1]);

    if constexpr (Promote) accumulate(true);
    if constexpr (kNeedEndSync) {
      cutlass::arch::cp_async_wait<0>();
      __syncthreads();
    }
  }
};

template <
    int BLOCK_M, int BLOCK_N, int BLOCK_K,
    int WARP_M, int WARP_N,
    int STAGES, int BCachePolicy,
    bool NonPersistent, bool IsAlignedN, bool kIsBatched, bool Promote = false, int WarpsK = 1, int TailPairs = 0, int StaticKTiles = 0>
struct Fp8DenseCuteFreeKernel {
  using Element = cutlass::float_e4m3_t;
  using EpilogueTraits = epilogue::EpilogueElementTraits<cutlass::bfloat16_t>;
  using ML = Fp8Mainloop<
      BLOCK_M, BLOCK_N, BLOCK_K, WARP_M, WARP_N,
      STAGES, BCachePolicy, !NonPersistent, !kIsBatched, Promote, WarpsK, TailPairs, StaticKTiles>;
  using Scheduler = Fp8TileScheduler<BLOCK_M, BLOCK_N, kIsBatched, 2, ML::kLargePanel>;

  static constexpr int kWarpsN = ML::kWarpsN;
  static constexpr int kWarpsMN = ML::kWarpsMN;
  static constexpr int kMmasM = ML::kMmasM, kMmasN = ML::kMmasN;
  // Keep the packed path on wide single-pass tiles where most warps are full.
  static constexpr bool kFragmentStore = !IsAlignedN &&
      (ML::kPersistentScales || (ML::kPersistentPanel && STAGES == 2) ||
       (ML::kMultiRowPanel && (!ML::kPackRows || kWarpsN <= 2)));
  static constexpr int MaxThreadsPerBlock = ML::kTotalWarps * 32;
  static constexpr int SharedStorageSize = STAGES * (BLOCK_M + BLOCK_N) * BLOCK_K;
  static_assert(WarpsK == 1 || (NonPersistent && !kIsBatched && !Promote && !ML::kStageScales),
                "WarpOnK requires a drained dense CTA with register scales");

  template <bool kFastAligned>
  static __device__ __forceinline__ void store_pair(
      uint16_t* dst, int col, int N, bool vec_ok, float v0, float v1) {
    const uint32_t packed = EpilogueTraits::cvt_pack(v1, v0);
    if constexpr (kFastAligned) {
      *reinterpret_cast<uint32_t*>(dst + col) = packed;
    } else if (vec_ok) {
      *reinterpret_cast<uint32_t*>(dst + col) = packed;
    } else if constexpr (IsAlignedN) {
      dst[col]     = static_cast<uint16_t>(packed);
      dst[col + 1] = static_cast<uint16_t>(packed >> 16);
    } else {
      if (col < N)     dst[col]     = static_cast<uint16_t>(packed);
      if (col + 1 < N) dst[col + 1] = static_cast<uint16_t>(packed >> 16);
    }
  }

  // Limit the nine-scale preload on 32x80 warp tiles to CTAs with at most 16 warps.
  static constexpr bool kPreloadWideScales =
      !kIsBatched && kMmasM == 2 &&
      ((BLOCK_K == 128 && (kMmasN == 4 || (kMmasN == 5 && kWarpsMN <= 16))) ||
       (BLOCK_K == 64 && BLOCK_M == 128 && BLOCK_N == 128 && kMmasN == 4));
  // Up to nine scale registers fit on 48x16 and 64x16 warps at
  // 30 warps per CTA. Issue the loads before the initial AIU wait.
  static constexpr bool kPreloadTallScales =
      !kIsBatched && BLOCK_K == 128 && WARP_N == 16 &&
      (WARP_M == 48 || WARP_M == 64) && kWarpsMN <= 30;
  static constexpr bool kPreloadScales =
      NonPersistent && !ML::kStageScales && (2 * kMmasM + kMmasN <= 6 || kPreloadWideScales || kPreloadTallScales || ML::kTallSplit);
  struct ScaleCache {
    float sa_lo[kMmasM], sa_hi[kMmasM], sb[kMmasN];
    float const* panel_b;
  };

  __device__ __forceinline__ void load_scales(
      Fp8DenseCuteFreeParams const& p, int g_idx, int m_off, int n_off,
      int warp_row, int warp_col, int lane, ScaleCache& sc) const {
    const int64_t g = kIsBatched ? static_cast<int64_t>(g_idx) : 0;
    float const* __restrict__ SA_g = p.ptr_scale_A + g * p.stride_sa_g;
    float const* __restrict__ SB_g = p.ptr_scale_B + g * p.stride_sb_g;
    const int r_start = m_off + warp_row * WARP_M + (lane >> 2);
    const int n_warp  = n_off + warp_col * WARP_N;
    const bool unit_sb = (p.stride_sb_n == 1);
    #pragma unroll
    for (int im = 0; im < kMmasM; ++im) {
      const int r0 = r_start + im * 16, r1 = r0 + 8;
      sc.sa_lo[im] = (r0 < p.M) ? __ldca(SA_g + static_cast<int64_t>(r0) * p.stride_sa_m) : 0.0f;
      sc.sa_hi[im] = (r1 < p.M) ? __ldca(SA_g + static_cast<int64_t>(r1) * p.stride_sa_m) : 0.0f;
    }
    #pragma unroll
    for (int in = 0; in < kMmasN; ++in) {
      const int n_base = n_warp + in * 16;
      sc.sb[in] = (lane < 16 && (IsAlignedN || (n_base + lane < p.N)))
          ? __ldca(unit_sb ? (SB_g + n_base + lane) : (SB_g + static_cast<int64_t>(n_base + lane) * p.stride_sb_n))
          : 0.0f;
    }
  }

  template <bool kFastAligned>
  __device__ __forceinline__ void store_epilogue_impl(
      Fp8DenseCuteFreeParams const& p, cutlass::bfloat16_t* __restrict__ D_g,
      int r_start, int n_warp, int lane, bool d_aligned_4b,
      ScaleCache const& sc, float const (&acc)[kMmasM][kMmasN][8]) const {
    const int t0 = lane & 3;
    // Pack both lane rows of each 16-row fragment before the M-tail checks.
    // The shared scale panel is zero-filled for rows outside M.
    // A partial warp can still store complete 16-column fragments below.
    if (kFastAligned && ML::kPackRows && (!kFragmentStore || p.N - n_warp >= WARP_N)) {
      #pragma unroll
      for (int im = 0; im < kMmasM; ++im) {
        uint32_t packed[2][2 * kMmasN];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float sa = h ? sc.sa_hi[im] : sc.sa_lo[im];
          #pragma unroll
          for (int j = 0; j < 2 * kMmasN; ++j) {
            const float* sb = sc.panel_b + 2 * t0 + 8 * j;
            const float* a = &acc[im][j / 2][h * 2 + (j % 2) * 4];
            packed[h][j] = EpilogueTraits::cvt_pack(a[1] * sa * sb[1], a[0] * sa * sb[0]);
          }
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = r_start + im * 16 + h * 8;
          if (r < p.M) {
            auto* dst = D_g + static_cast<int64_t>(r) * p.stride_d_m + n_warp + 2 * t0;
            #pragma unroll
            for (int j = 0; j < 2 * kMmasN; ++j)
              *reinterpret_cast<uint32_t*>(dst + 8 * j) = packed[h][j];
          }
        }
      }
      return;
    }

    #pragma unroll
    for (int in = 0; in < kMmasN; ++in) {
      const int n_base = n_warp + in * 16;
      if constexpr (kFastAligned && kFragmentStore) {
        if (n_base >= p.N) continue;
      }
      auto scale_b = [&](int j) {
        if constexpr (WarpsK > 1) return 1.0f;
        else if constexpr (ML::kStageScales) return sc.panel_b[in * 16 + j];
        else return __shfl_sync(0xFFFFFFFFu, sc.sb[in], j);
      };
      const float sb0 = scale_b(2 * t0), sb1 = scale_b(2 * t0 + 1);
      const float sb2 = scale_b(2 * t0 + 8), sb3 = scale_b(2 * t0 + 9);

      const int c0 = n_base + 2 * t0, c2 = c0 + 8;
      const bool c0_vec = kFastAligned || (d_aligned_4b && (IsAlignedN || (c0 + 1 < p.N)));
      const bool c2_vec = kFastAligned || (d_aligned_4b && (IsAlignedN || (c2 + 1 < p.N)));

      const int64_t first_row = static_cast<int64_t>(r_start) * p.stride_d_m + c0;
      auto store_row = [&](int r, float s, float a0, float a1, float a2, float a3) {
        if constexpr (kFastAligned && (ML::kStageScales || ML::kPersistentPanel ||
                                       (ML::kFragmentPanel && kMmasM == 2))) {
          const uint32_t lo = EpilogueTraits::cvt_pack(a1 * s * sb1, a0 * s * sb0);
          const uint32_t hi = EpilogueTraits::cvt_pack(a3 * s * sb3, a2 * s * sb2);
          if (r < p.M && (!ML::kWidePanel || IsAlignedN || c0 < p.N)) {
            auto* dst = D_g + first_row + static_cast<int64_t>(r - r_start) * p.stride_d_m;
            *reinterpret_cast<uint32_t*>(dst) = lo;
            if (!ML::kWidePanel || IsAlignedN || c2 < p.N) *reinterpret_cast<uint32_t*>(dst + 8) = hi;
          }
        } else if (r < p.M) {
          uint16_t* dst = reinterpret_cast<uint16_t*>(D_g + static_cast<int64_t>(r) * p.stride_d_m);
          if constexpr (WarpsK == 1) {
            a0 = a0 * s * sb0;
            a1 = a1 * s * sb1;
            a2 = a2 * s * sb2;
            a3 = a3 * s * sb3;
          }
          store_pair<kFastAligned>(dst, c0, p.N, c0_vec, a0, a1);
          store_pair<kFastAligned>(dst, c2, p.N, c2_vec, a2, a3);
        }
      };
      #pragma unroll
      for (int im = 0; im < kMmasM; ++im) {
        const int r0 = r_start + im * 16;
        store_row(r0,     sc.sa_lo[im], acc[im][in][0], acc[im][in][1], acc[im][in][4], acc[im][in][5]);
        store_row(r0 + 8, sc.sa_hi[im], acc[im][in][2], acc[im][in][3], acc[im][in][6], acc[im][in][7]);
      }
    }
  }

  __device__ __forceinline__ void store_epilogue(
      Fp8DenseCuteFreeParams const& p, int g_idx, int m_off, int n_off,
      int warp_row, int warp_col, int lane,
      ScaleCache const& sc, float const (&acc)[kMmasM][kMmasN][8]) const {
    const int64_t g = kIsBatched ? static_cast<int64_t>(g_idx) : 0;
    auto* __restrict__ D_g = reinterpret_cast<cutlass::bfloat16_t*>(p.ptr_D) + g * p.stride_d_g;
    const int r_start = m_off + warp_row * WARP_M + (lane >> 2);
    const int n_warp  = n_off + warp_col * WARP_N;
    const bool d_aligned_4b = ((reinterpret_cast<uintptr_t>(D_g) & 3u) == 0u) && ((p.stride_d_m & 1) == 0);
    // Both column offsets are even. For an even N each pair is wholly in or out of bounds.
    if constexpr (ML::kWidePanel && !ML::kPackRows && !IsAlignedN) {
      if (d_aligned_4b && p.N % 2 == 0) {
        store_epilogue_impl<true>(p, D_g, r_start, n_warp, lane, true, sc, acc);
        return;
      }
    }
    // A partial warp may still consist of complete 16-column MMA fragments.
    if constexpr (kFragmentStore) {
      if (d_aligned_4b && p.N % 16 == 0) {
        store_epilogue_impl<true>(p, D_g, r_start, n_warp, lane, true, sc, acc);
        return;
      }
    }
    // In a warp-aligned tail tile every warp owns either a full vector span or no columns.
    if constexpr (!IsAlignedN && (ML::kStageScales || ML::kPanelDrain || ML::kPersistentPanel)) {
      if (d_aligned_4b && p.N % WARP_N == 0) {
        if (n_warp < p.N) store_epilogue_impl<true>(p, D_g, r_start, n_warp, lane, true, sc, acc);
        return;
      }
    }
    // In a partial N tile, complete 32- or 64-column warps can skip per-column checks.
    // Keep the original stores for 80-column warps, which regressed on single-wave grids.
    constexpr bool kCheckFullWarp = ML::kPersistentPanel ||
        (NonPersistent && !kIsBatched && BLOCK_K == 128 && (WARP_N == 32 || WARP_N == 64));
    if (IsAlignedN || (kCheckFullWarp && p.N - n_warp >= WARP_N)) {
      if (d_aligned_4b) { store_epilogue_impl<true>(p, D_g, r_start, n_warp, lane, true, sc, acc); return; }
    }
    store_epilogue_impl<false>(p, D_g, r_start, n_warp, lane, d_aligned_4b, sc, acc);
  }

  __device__ void operator()(Fp8DenseCuteFreeParams const& p, char* smem) const {
    Element* __restrict__ smem_a = reinterpret_cast<Element*>(smem);
    Element* __restrict__ smem_b = smem_a + STAGES * BLOCK_M * BLOCK_K;
    Element const* __restrict__ base_A = reinterpret_cast<Element const*>(p.ptr_A);
    Element const* __restrict__ base_B = reinterpret_cast<Element const*>(p.ptr_B);

    const int warp_id = __shfl_sync(0xFFFFFFFFu, threadIdx.x >> 5, 0);
    const int lane = threadIdx.x & 31;
    const int warp_mn = WarpsK == 1 ? warp_id : warp_id % kWarpsMN;
    const int warp_row = warp_mn / kWarpsN, warp_col = warp_mn % kWarpsN;

    auto ptr_a = [&](int g) { return base_A + (kIsBatched ? static_cast<int64_t>(g) * p.stride_a_g : 0); };
    auto ptr_b = [&](int g) { return base_B + (kIsBatched ? static_cast<int64_t>(g) * p.stride_b_g : 0); };

    auto read_scales = [&](ScaleCache& sc) {
      const int stage = ML::scale_stage(p.K);
      const float* row_scales = reinterpret_cast<const float*>(smem_a + stage * BLOCK_M * BLOCK_K) + warp_row * WARP_M;
      #pragma unroll
      for (int im = 0; im < kMmasM; ++im) {
        sc.sa_lo[im] = row_scales[im * 16 + (lane >> 2)];
        sc.sa_hi[im] = row_scales[im * 16 + (lane >> 2) + 8];
      }
      sc.panel_b = reinterpret_cast<const float*>(smem_b + stage * BLOCK_N * BLOCK_K) + warp_col * WARP_N;
    };

    if constexpr (NonPersistent) {
      int g_idx = 0, m_off = 0, n_off = 0;
      bool valid = false;
      if constexpr (!kIsBatched) {
        // The dense selector guarantees one M tile per nonpersistent grid.
        n_off = static_cast<int>(blockIdx.x) * BLOCK_N;
        valid = n_off < p.N;
      } else if (p.M <= BLOCK_M) {
        const int n_blocks = math::ceil_div(p.N, BLOCK_N);
        const int bid = static_cast<int>(blockIdx.x);
        if ((valid = (bid < p.G * n_blocks))) {
          g_idx = bid / n_blocks;
          n_off = (bid - g_idx * n_blocks) * BLOCK_N;
        }
      } else {
        Scheduler scheduler(p);
        if ((valid = (blockIdx.x < scheduler.total_blocks))) scheduler.decode(blockIdx.x, g_idx, m_off, n_off);
      }
      if (valid) {
        ScaleCache sc;
        auto preload = [&]() {
          if constexpr (kPreloadScales) load_scales(p, g_idx, m_off, n_off, warp_row, warp_col, lane, sc);
        };
        float acc[kMmasM][kMmasN][8] = {};
        // Drain all A/B loads before reusing the ring for inter-warp partials.
        ML::template run<ML::kStageScales || (WarpsK > 1)>(
            p, smem_a, smem_b, warp_id, warp_row, warp_col, ptr_a(g_idx), ptr_b(g_idx), m_off, n_off, acc, preload);
        if constexpr (ML::kStageScales) {
          read_scales(sc);
        } else if constexpr (!kPreloadScales) {
          load_scales(p, g_idx, m_off, n_off, warp_row, warp_col, lane, sc);
        }
        if constexpr (WarpsK > 1) {
          // CUTLASS3 dequantizes each partial before the ordered FP32 sum.
          #pragma unroll
          for (int im = 0; im < kMmasM; ++im) {
            #pragma unroll
            for (int in = 0; in < kMmasN; ++in) {
              #pragma unroll
              for (int i = 0; i < 8; ++i) {
                const float sa = (i & 2) ? sc.sa_hi[im] : sc.sa_lo[im];
                const int col = 2 * (lane & 3) + (i & 1) + (i / 4) * 8;
                acc[im][in][i] = acc[im][in][i] * sa * __shfl_sync(0xFFFFFFFFu, sc.sb[in], col);
              }
            }
          }
          const int warp_k = warp_id / kWarpsMN;
          using Reduce = epilogue::WarpKReduce<WarpsK, kWarpsMN, kMmasM, kMmasN, 8, SharedStorageSize / sizeof(float)>;
          Reduce::run(acc, reinterpret_cast<float*>(smem), warp_mn, warp_k, lane);
          if (warp_k != 0) return;
        }
        store_epilogue(p, g_idx, m_off, n_off, warp_row, warp_col, lane, sc, acc);
      }
      return;
    }

    Scheduler scheduler(p);
    int g_cur = 0, m_cur = 0, n_cur = 0;
    bool valid = scheduler.fetch_next(g_cur, m_cur, n_cur);
    if (valid) ML::prefetch(warp_id, smem_a, smem_b, ptr_a(g_cur), ptr_b(g_cur), p, m_cur, n_cur);
    while (valid) {
      float acc[kMmasM][kMmasN][8] = {};
      ScaleCache sc;
      auto preload = [&]() {
        if constexpr (ML::kPersistentPanel)
          load_scales(p, g_cur, m_cur, n_cur, warp_row, warp_col, lane, sc);
      };
      ML::template run<true>(p, smem_a, smem_b, warp_id, warp_row, warp_col,
                             ptr_a(g_cur), ptr_b(g_cur), m_cur, n_cur, acc, preload);
      int g_nxt = 0, m_nxt = 0, n_nxt = 0;
      valid = scheduler.fetch_next(g_nxt, m_nxt, n_nxt);
      if (valid) ML::prefetch(warp_id, smem_a, smem_b, ptr_a(g_nxt), ptr_b(g_nxt), p, m_nxt, n_nxt);
      if constexpr (ML::kPersistentScales) read_scales(sc);
      else if constexpr (!ML::kPersistentPanel)
        load_scales(p, g_cur, m_cur, n_cur, warp_row, warp_col, lane, sc);
      store_epilogue(p, g_cur, m_cur, n_cur, warp_row, warp_col, lane, sc, acc);
      if constexpr (ML::kPersistentScales) {
        // All warps must finish reading SB before the next prologue fills the rest of the ring.
        if (valid) __syncthreads();
      }
      g_cur = g_nxt; m_cur = m_nxt; n_cur = n_nxt;
    }
  }
};

} // namespace fp8_cute_free
} // namespace deep_gemm
