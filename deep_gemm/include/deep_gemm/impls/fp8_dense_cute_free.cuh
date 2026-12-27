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

namespace deep_gemm {
namespace fp8_cute_free {

template <int BLOCK_M, int BLOCK_N, bool kIsBatched, uint32_t kSwizzleGroup = 2>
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
    int STAGES, int BCachePolicy, bool OverlapPrologue, bool SplitAiu, bool Promote>
struct Fp8Mainloop {
  using Element = cutlass::float_e4m3_t;
  using MmaAtom = mma::Fp8MmaAtom;
  using G2SA = copy::AiuG2SAtom<Element, BLOCK_M, BLOCK_K, 1>;
  using G2SB = copy::AiuG2SAtom<Element, BLOCK_N, BLOCK_K, BCachePolicy>;
  using S2RA = copy::TsmS2RAtom<Element, BLOCK_M, BLOCK_K, false>;
  using S2RB = copy::TsmS2RAtom<Element, BLOCK_N, BLOCK_K, true>;

  static constexpr int kWarpsM = BLOCK_M / WARP_M, kWarpsN = BLOCK_N / WARP_N;
  static constexpr int kTotalWarps = kWarpsM * kWarpsN;
  static constexpr int kMmasM = WARP_M / MmaAtom::kMmaM, kMmasN = WARP_N / MmaAtom::kMmaN;
  static constexpr int kSwzlW = S2RA::kSwzlW, kCoordScale = kSwzlW / 16;
  static constexpr int kKSteps = BLOCK_K / MmaAtom::kMmaK, kKPairs = kKSteps / 2;

  static_assert(STAGES >= 2 && BLOCK_K % kSwzlW == 0, "Invalid tile/stage geometry");
  static_assert(kKSteps >= 2 && (kKSteps % 2 == 0), "BLOCK_K / 32 must be even >= 2");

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
      if (warp_id == 0) G2SA::load(sa, A_g, p.M, p.K, p.stride_a_m, m_off, k_off);
      if (warp_id == 1) G2SB::load(sb, B_g, p.N, p.K, p.stride_b_n, n_off, k_off);
    } else if (warp_id == 0) {
      G2SA::load(sa, A_g, p.M, p.K, p.stride_a_m, m_off, k_off);
      G2SB::load(sb, B_g, p.N, p.K, p.stride_b_n, n_off, k_off);
    }
  }

  static __device__ __forceinline__ void issue_stage0(
      int warp_id, Element* smem_a, Element* smem_b, Element const* A_g, Element const* B_g,
      Fp8DenseCuteFreeParams const& p, int m_off, int n_off) {
    issue_g2s(warp_id, smem_a, smem_b, A_g, B_g, p, m_off, n_off, 0);
    cutlass::arch::cp_async_fence();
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
    #pragma unroll
    for (int im = 0; im < kMmasM; ++im) S2RA::load(base_a[im], SrcKStep, a_dst[im]);
    #pragma unroll
    for (int in = 0; in < kMmasN; ++in) S2RB::load(base_b[in], SrcKStep, b_dst[in]);
  }

  static __device__ __forceinline__ void mma_step(
      float (&acc)[kMmasM][kMmasN][8],
      uint32_t const (&a_f)[kMmasM][4], uint32_t const (&b_f)[kMmasN][4]) {
    #pragma unroll
    for (int im = 0; im < kMmasM; ++im) {
      #pragma unroll
      for (int in = 0; in < kMmasN; ++in) MmaAtom::mma(acc[im][in], a_f[im], b_f[in], acc[im][in]);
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
    if constexpr (KPair < kKPairs) {
      load_next_fragments<2 * KPair>(ctx, next_stage, base_a, base_b, a_buf1, b_buf1);
      mma_step(acc, a_buf0, b_buf0);

      if constexpr (KPair == kKPairs - 1 && !kIsLastK) {
        if constexpr (STAGES != 2) cutlass::arch::cp_async_wait<STAGES - 2>();
        __syncthreads();
        if (do_g2s) issue_g2s(ctx.warp_id, cur_a, cur_b, ctx.A_g, ctx.B_g, ctx.p, ctx.m_off, ctx.n_off, k_off_next);
        cutlass::arch::cp_async_fence();
        if constexpr (STAGES == 2) {
          cutlass::arch::cp_async_wait<1>();
          __syncthreads();
        }
      }

      if constexpr (!(KPair == kKPairs - 1 && kIsLastK)) {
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
    // Peel four no-refill steps in pairs on six-warp decode CTAs.
    // cf_clamped_stages guarantees n_kt >= STAGES for this five-stage pipeline.
    constexpr bool kPeelDrain = !OverlapPrologue && SplitAiu && !Promote && STAGES == 5 &&
        BLOCK_M == 48 && BLOCK_N == 32 && BLOCK_K == 128 && WARP_M == 16 && WARP_N == 16;
    const int n_kt = math::ceil_div(p.K, BLOCK_K);
    int kt_load = OverlapPrologue ? 1 : 0;
    #pragma unroll
    for (int s = OverlapPrologue ? 1 : 0; s < STAGES && kt_load < n_kt; ++s) {
      issue_g2s(warp_id, smem_a + s * BLOCK_M * BLOCK_K, smem_b + s * BLOCK_N * BLOCK_K,
                A_g, B_g, p, m_off, n_off, kt_load * BLOCK_K);
      cutlass::arch::cp_async_fence();
      ++kt_load;
    }
    // With two stages, one empty commit keeps wait_group 1 valid for a single K tile.
    constexpr bool kPad = !OverlapPrologue && SplitAiu && !Promote && STAGES == 2 && kTotalWarps == 2;
    if constexpr (kPad) {
      if (kt_load < STAGES) cutlass::arch::cp_async_fence();
    }
    after_prologue();
    if (kPad || kt_load >= STAGES) cutlass::arch::cp_async_wait<STAGES - 1>();
    else cutlass::arch::cp_async_wait<0>();
    __syncthreads();

    const LoopCtx ctx{
        p, smem_a, smem_b, A_g, B_g, warp_id, m_off, n_off,
        warp_row * WARP_M * kCoordScale, warp_col * WARP_N * kCoordScale};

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

    auto step = [&](bool do_g2s) {
      const int next_stage = (read_stage + 1 >= STAGES) ? 0 : (read_stage + 1);
      Element* cur_a = smem_a + read_stage * BLOCK_M * BLOCK_K;
      Element* cur_b = smem_b + read_stage * BLOCK_N * BLOCK_K;
      compute_bases(cur_a, cur_b, ctx.warp_coord_a, ctx.warp_coord_b, base_a, base_b);
      run_k_pairs<0, false>(ctx, do_g2s, cur_a, cur_b, kt_load * BLOCK_K, next_stage,
                            base_a, base_b, acc, a_reg[0], b_reg[0], a_reg[1], b_reg[1]);
      read_stage = next_stage;
    };
    const int steady = kPeelDrain ? n_kt - STAGES : n_kt - 1;
    for (int ki = 0; ki < steady; ++ki) {
      const bool do_g2s = kPeelDrain || kt_load < n_kt;
      step(do_g2s);
      if constexpr (Promote) {
        if ((ki + 1) % (512 / BLOCK_K) == 0) accumulate(false);
      }
      if (do_g2s) ++kt_load;
    }

    if constexpr (kPeelDrain) {
      #pragma unroll 2
      for (int i = 1; i < STAGES; ++i) step(false);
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
    bool NonPersistent, bool IsAlignedN, bool kIsBatched, bool Promote = false>
struct Fp8DenseCuteFreeKernel {
  using Element = cutlass::float_e4m3_t;
  using EpilogueTraits = epilogue::EpilogueElementTraits<cutlass::bfloat16_t>;
  using ML = Fp8Mainloop<
      BLOCK_M, BLOCK_N, BLOCK_K, WARP_M, WARP_N,
      STAGES, BCachePolicy, !NonPersistent, !kIsBatched, Promote>;
  using Scheduler = Fp8TileScheduler<BLOCK_M, BLOCK_N, kIsBatched, 2>;

  static constexpr int kWarpsN = ML::kWarpsN;
  static constexpr int kWarpsMN = ML::kWarpsM * kWarpsN;
  static constexpr int kMmasM = ML::kMmasM, kMmasN = ML::kMmasN;
  static constexpr int MaxThreadsPerBlock = kWarpsMN * 32;
  static constexpr int SharedStorageSize = STAGES * (BLOCK_M + BLOCK_N) * BLOCK_K;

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

  // Hide scale loads behind the prologue AIU wait. A promoted 32x80 warp tile
  // with an N tail uses 248 registers per thread on M890P. Limit its nine-scale
  // preload to CTAs with at most 16 warps.
  static constexpr bool kPreloadPromotedScales =
      Promote && !kIsBatched && BLOCK_K == 128 && kMmasM == 2 &&
      (kMmasN == 4 || (kMmasN == 5 && kWarpsMN <= 16));
  // Up to nine scale registers fit on 48x16 and 64x16 warps at
  // 30 warps per CTA. Issue the loads before the initial AIU wait.
  static constexpr bool kPreloadTallScales =
      !kIsBatched && !Promote && BLOCK_K == 128 && WARP_N == 16 &&
      (WARP_M == 48 || WARP_M == 64) && kWarpsMN <= 30;
  static constexpr bool kPreloadScales =
      NonPersistent && (2 * kMmasM + kMmasN <= 6 || kPreloadPromotedScales || kPreloadTallScales);
  struct ScaleCache { float sa_lo[kMmasM], sa_hi[kMmasM], sb[kMmasN]; };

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
    #pragma unroll
    for (int in = 0; in < kMmasN; ++in) {
      const int n_base = n_warp + in * 16;
      const float sb_lane = sc.sb[in];
      const float sb0 = __shfl_sync(0xFFFFFFFFu, sb_lane, 2 * t0);
      const float sb1 = __shfl_sync(0xFFFFFFFFu, sb_lane, 2 * t0 + 1);
      const float sb2 = __shfl_sync(0xFFFFFFFFu, sb_lane, 2 * t0 + 8);
      const float sb3 = __shfl_sync(0xFFFFFFFFu, sb_lane, 2 * t0 + 9);

      const int c0 = n_base + 2 * t0, c2 = c0 + 8;
      const bool c0_vec = kFastAligned || (d_aligned_4b && (IsAlignedN || (c0 + 1 < p.N)));
      const bool c2_vec = kFastAligned || (d_aligned_4b && (IsAlignedN || (c2 + 1 < p.N)));

      auto store_row = [&](int r, float s, float a0, float a1, float a2, float a3) {
        if (r < p.M) {
          uint16_t* dst = reinterpret_cast<uint16_t*>(D_g + static_cast<int64_t>(r) * p.stride_d_m);
          store_pair<kFastAligned>(dst, c0, p.N, c0_vec, a0 * s * sb0, a1 * s * sb1);
          store_pair<kFastAligned>(dst, c2, p.N, c2_vec, a2 * s * sb2, a3 * s * sb3);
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
    // In a partial N tile, complete 32- or 64-column warps can skip per-column checks.
    // Keep the original stores for 80-column warps, which regressed on single-wave grids.
    constexpr bool kCheckFullWarp = NonPersistent && !kIsBatched && Promote && BLOCK_K == 128 && (WARP_N == 32 || WARP_N == 64);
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
    const int warp_row = warp_id / kWarpsN, warp_col = warp_id % kWarpsN;

    auto ptr_a = [&](int g) { return base_A + (kIsBatched ? static_cast<int64_t>(g) * p.stride_a_g : 0); };
    auto ptr_b = [&](int g) { return base_B + (kIsBatched ? static_cast<int64_t>(g) * p.stride_b_g : 0); };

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
        ML::template run<false>(p, smem_a, smem_b, warp_id, warp_row, warp_col,
                                ptr_a(g_idx), ptr_b(g_idx), m_off, n_off, acc, preload);
        if constexpr (!kPreloadScales) load_scales(p, g_idx, m_off, n_off, warp_row, warp_col, lane, sc);
        store_epilogue(p, g_idx, m_off, n_off, warp_row, warp_col, lane, sc, acc);
      }
      return;
    }

    Scheduler scheduler(p);
    int g_cur = 0, m_cur = 0, n_cur = 0;
    bool valid = scheduler.fetch_next(g_cur, m_cur, n_cur);
    if (valid) ML::issue_stage0(warp_id, smem_a, smem_b, ptr_a(g_cur), ptr_b(g_cur), p, m_cur, n_cur);
    while (valid) {
      float acc[kMmasM][kMmasN][8] = {};
      ML::run(p, smem_a, smem_b, warp_id, warp_row, warp_col,
              ptr_a(g_cur), ptr_b(g_cur), m_cur, n_cur, acc);
      int g_nxt = 0, m_nxt = 0, n_nxt = 0;
      valid = scheduler.fetch_next(g_nxt, m_nxt, n_nxt);
      if (valid) ML::issue_stage0(warp_id, smem_a, smem_b, ptr_a(g_nxt), ptr_b(g_nxt), p, m_nxt, n_nxt);
      ScaleCache sc;
      load_scales(p, g_cur, m_cur, n_cur, warp_row, warp_col, lane, sc);
      store_epilogue(p, g_cur, m_cur, n_cur, warp_row, warp_col, lane, sc, acc);
      g_cur = g_nxt; m_cur = m_nxt; n_cur = n_nxt;
    }
  }
};

} // namespace fp8_cute_free
} // namespace deep_gemm
