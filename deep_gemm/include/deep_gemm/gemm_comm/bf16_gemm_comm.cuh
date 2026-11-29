#pragma once

#include <cstdint>
#include <deep_gemm/gemm_comm/all_gather.cuh>
#include <deep_gemm/gemm_comm/reduce_scatter.cuh>

#if defined(__HGGC__)
#include <cutlass/arch/arch.h>
#include <cutlass/arch/memory_ppu.h>
#include <cutlass/gemm/config/gemm_configs.hpp>
#include <cute/arch/mma_ppu0015.hpp>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/cute_free/arch/ppu_common.cuh>
#include <deep_gemm/cute_free/mainloop/mainloop.cuh>
#include <deep_gemm/impls/bf16_gemm_cute_free.cuh>
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ != 150
#include <deep_gemm/impls/bf16_gemm_cutlass3.cuh>
#endif
#endif

#if defined(__HGGC__)
namespace deep_gemm::mainloop {
struct Bf16GemmCommBlockSync {
    static __device__ __forceinline__ void sync() { __syncthreads(); }
};

// =============================================================================
// Mainloop: the collective K-pipeline of the cute-free GEMM kernel.
//
// This is the "collective mainloop" layer in the cutlass3-style stacking,
// symmetric to epilogue::Epilogue. It owns the whole K-dimension
// pipeline and is agnostic to the concrete copy / mma atoms (injected as
// template parameters). The kernel layer (cute_free/kernel/gemm.cuh) only
// orchestrates: scheduler -> Mainloop::run() -> Epilogue::store().
//
// Pipeline (S2R-first double-buffered, G2S interleaved in k_step):
//   - prologue fills STAGES-1 tiles via G2S
//   - 2-level register double buffer indexed by k_step & 1
//   - S2R-first ordering: load next fragment before MMA compute
//   - cross-tile prefetch: at the last k_step, S2R from the next stage's k=0
//   - G2S for the next tile is issued at k_step == kKStepsPerWarp-2
//
// Template parameters:
//   Element     : matrix element type (e.g. cutlass::bfloat16_t)
//   G2SAtomA/B  : global->shared copy atoms for A / B
//   S2RAtomA/B  : shared->register copy atoms for A / B
//   MmaAtom     : warp-level MMA atom (exposes kMmaM/kMmaN/kMmaK/kAccumPerThread)
//   BLOCK_M/N/K : CTA tile shape
//   WARP_M/N    : warp tile shape
//   STAGES      : number of pipeline stages (>= 2)
// =============================================================================

struct Bf16GemmCommNoReadiness {
  static constexpr bool kEnabled = false;
  static __device__ __forceinline__ void before_load(int) {}
};

template <typename Element,
          typename G2SAtomA, typename G2SAtomB,
          typename S2RAtomA, typename S2RAtomB,
          typename MmaAtom,
          int BLOCK_M, int BLOCK_N, int BLOCK_K,
          int WARP_M, int WARP_N, int WARP_K, int STAGES,
          bool DenseS2Opt, bool OverlapPrologue,
          typename Barrier=Bf16GemmCommBlockSync,bool DedicatedAiuProducer=false, int PrefetchedBStages=0,
          typename Readiness=Bf16GemmCommNoReadiness, bool DrainInput=false>
struct Bf16GemmCommMainloop : public Mainloop<Element, G2SAtomA, G2SAtomB, S2RAtomA, S2RAtomB, MmaAtom,
      BLOCK_M, BLOCK_N, BLOCK_K, WARP_M, WARP_N, WARP_K, STAGES, DenseS2Opt, OverlapPrologue> {
  using Base = Mainloop<Element, G2SAtomA, G2SAtomB, S2RAtomA, S2RAtomB, MmaAtom,
      BLOCK_M, BLOCK_N, BLOCK_K, WARP_M, WARP_N, WARP_K, STAGES, DenseS2Opt, OverlapPrologue>;
  // ---- Constants derived from the MMA atom + tile config ----
  static constexpr int kMmaM = MmaAtom::kMmaM;
  static constexpr int kMmaN = MmaAtom::kMmaN;
  static constexpr int kMmaK = MmaAtom::kMmaK;
  static constexpr int kAccumPerThread = MmaAtom::kAccumPerThread;

  static constexpr int kMmasPerWarpM = WARP_M / kMmaM;
  static constexpr int kMmasPerWarpN = WARP_N / kMmaN;

  // ---- WarpOnK: split BLOCK_K across kWarpsK warp groups ----
  // Each warp group owns the K range [warp_k*WARP_K, (warp_k+1)*WARP_K) and
  // produces a PARTIAL sum; the kernel layer reduces across warp_k afterwards.
  // kWarpsK == 1 reduces to the original single-K-group behaviour exactly.
  static constexpr int kWarpsK = BLOCK_K / WARP_K;
  static constexpr int kKStepsPerWarp = WARP_K / kMmaK;
  // Total k_steps in the CTA tile (kept for reference / smem sizing).
  static constexpr int kKSteps = BLOCK_K / kMmaK;

  // Swizzle-tile width along K (cutlass DefaultGemm_AIU_Operand: AiuContByteSize
  // capped at 128B). BLOCK_K wider than one swizzle tile is stored as
  // kInstNum = BLOCK_K/kSwzlW sub-tiles; the G2S/S2R atoms handle the split, the
  // mainloop only needs kSwzlW to scale the per-row tsm base (sub-tile 0 row).
  static constexpr int kElemBytes = (int)sizeof(Element);
  static constexpr int kSwzlBytes = (BLOCK_K * kElemBytes > 128) ? 128 : BLOCK_K * kElemBytes;
  static constexpr int kSwzlW = kSwzlBytes / kElemBytes;

  static_assert(STAGES >= 2, "STAGES must be >= 2 for the async pipeline");
  static_assert(BLOCK_K % WARP_K == 0, "BLOCK_K must be a multiple of WARP_K");
  static_assert(WARP_K % kMmaK == 0, "WARP_K must be a multiple of kMmaK");
  // A warp group's K slice must start on a swizzle sub-tile boundary, otherwise
  // its base address would straddle two sub-tiles and the tsm addressing breaks.
  static_assert(WARP_K % kSwzlW == 0, "WARP_K must be a multiple of the swizzle-tile width");
  // The G2S issue / wait are placed at kKStepsPerWarp-2, so each warp group needs
  // at least two k_steps of its own for the pipeline to interleave.
  static_assert(kKStepsPerWarp >= 2, "WARP_K / kMmaK must be >= 2 for G2S interleaving");
  // Both unroll shapes need an EVEN number of k_steps per warp group:
  //   - run_k_pairs: kKPairs = kKStepsPerWarp/2 would truncate on an odd count and
  //     silently drop the last k_step (wrong results, no diagnostic).
  //   - run_k_steps: the register ping-pong alternates by KStep parity, so an odd
  //     count leaves the final cross-tile prefetch in buf1 while the next k_iter
  //     starts reading buf0.
  static_assert(kKStepsPerWarp % 2 == 0,
                "WARP_K / kMmaK must be EVEN: both the k_pair and the k_step unroll "
                "rely on steps pairing up (see kUseKPairUnroll)");

  // K offset (in 16B tsm units) that moves a base address by one warp-K slice.
  // WARP_K/kSwzlW whole sub-tiles; A and B differ because the sub-tile stride
  // scales with the tile height (BLOCK_M for A, BLOCK_N for B).
  static constexpr int kWarpKSubTiles  = WARP_K / kSwzlW;
  static constexpr int kWarpKOffsetA   = kWarpKSubTiles * S2RAtomA::kSubTileStride16B;
  static constexpr int kWarpKOffsetB   = kWarpKSubTiles * S2RAtomB::kSubTileStride16B;

  // A/B-side parameters only (decoupled from the kernel's full Params).
  struct Params {
    Element const* ptr_A;
    Element const* ptr_B;
    int M, N, K;
    int lda, ldb;
    Readiness readiness{};
  };

  // Number of k_pairs: each pair does 2 consecutive k_steps, matching cutlass3's
  // K_ATOM_PER_COPY=2 structure. This halves the template recursion depth (4 vs 8),
  // reducing the number of simultaneously live S2R fragments and eliminating the
  // ~166 s.mov register shuffling instructions the compiler inserted at depth 8.
  static constexpr int kKPairs = kKStepsPerWarp / 2;

  // Unroll shape of the K loop, switchable for A/B:
  //   true  -> run_k_pairs: 2 k_steps per recursion level (kKPairs levels), the
  //            half-unroll that mirrors cutlass3's K_ATOM_PER_COPY=2.
  //   false -> run_k_steps: 1 k_step per level (kKStepsPerWarp levels), the
  //            original full unroll.
  // The half-unroll was introduced to cut the s.mov register shuffling that full
  // unroll provokes, but it was benchmarked while the DenseS2Opt wait<0> bug was
  // still masking the pipeline, so its real effect is unverified. Both forms issue
  // G2S at the same point (after the MMA of step kKStepsPerWarp-2) and share
  // issue_g2s_and_wait(), so flipping this only changes the unroll shape.
  static constexpr bool kUseKPairUnroll = true;

  /// Issue the S2R loads for one k_step into the given fragment buffers, grouped
  /// by operand: all A fragments, then all B. SrcKStep is the source k_step
  /// inside the tile.

  static __device__ __forceinline__ void join_input_stage() {
#if __HGGC_ARCH__ == 150
    if constexpr (DrainInput) {
      __ppu_wait_vldcnt(0);
      __ppu_wait_sldcnt(0);
      __ppu_wait_tsmcnt(0);
      __ppu_barrier_sync_nocnt(0, 1);
    } else
#endif
      Barrier::sync();
  }

  /// G2S issue point, shared by both unroll shapes. Placed after the MMA of step
  /// kKStepsPerWarp-2 and before the cross-tile prefetch of step kKStepsPerWarp-1,
  /// with the wait schedule kept isomorphic to cutlass3 (see do_k_pair).
  static __device__ __forceinline__ void issue_g2s_and_wait(
      int warp_id,
      bool issue_g2s,
      Element* g2s_smem_a,
      Element* g2s_smem_b,
      Params const& params,
      int m_offset, int n_offset, int k_offset_next) {
    if constexpr (DenseS2Opt) {
      if constexpr (STAGES > 2) {
        cutlass::arch::cp_async_wait<STAGES - 2>();
        join_input_stage();
      } else {
        join_input_stage();
      }
    } else {
      cutlass::arch::cp_async_wait<STAGES - 2>();
      join_input_stage();
    }
    if (issue_g2s) {
      if (warp_id == 0) {
        issue_copies(g2s_smem_a, g2s_smem_b, params, m_offset, n_offset, k_offset_next, true);
      }
    }
    // Fence stays UNCONDITIONAL: it creates an empty async group in the drain phase so
    // the pending count keeps decaying in FIFO order and wait<STAGES-2> still pops the
    // oldest real group, exactly as cutlass3 does.
    cutlass::arch::cp_async_fence();
    if constexpr (DenseS2Opt && STAGES == 2) {
      // Point of use: the caller's next cross-tile prefetch reads next_stage, so
      // next_stage's G2S must have landed. wait<1> drains the older group while
      // leaving the group just issued -- which targets the stage we have stopped
      // reading -- in flight. That surviving group is the DMA/MMA overlap a
      // wait<0> drain throws away.
      cutlass::arch::cp_async_wait<1>();
      join_input_stage();
    }
  }

  /// Execute one k_pair = 2 consecutive k_steps: (2*KPair) and (2*KPair+1).
  /// This matches cutlass3's "K_ATOM_PER_COPY=2" inner loop that does 2 MMA atoms
  /// per S2R register-pipe slot, halving the recursion depth from 8 to 4.
  ///
  /// Pipeline layout per pair:
  ///   S2R prefetch step 2*KPair+1 into buf_next (for the SECOND step of this pair)
  ///   MMA step 2*KPair (consumes buf_curr)
  ///   S2R prefetch step 2*KPair+2 into buf_curr (for the FIRST step of next pair)
  ///     ↑ at the last pair this becomes the cross-tile prefetch
  ///   MMA step 2*KPair+1 (consumes buf_next)
  ///   [G2S at KPair == kKPairs-1: wait + sync + issue + fence]
  template <int KPair>
  static __device__ __forceinline__ void do_k_pair(
      int warp_id,
      bool issue_g2s,
      Element* g2s_smem_a,
      Element* g2s_smem_b,
      Params const& params,
      int m_offset, int n_offset, int k_offset_next,
      char* smem,
      int next_stage,
      arch::TsmCoord warp_coord_a,
      arch::TsmCoord warp_coord_b,
      arch::TsmBase const (&tsm_add_base_a)[kMmasPerWarpM],
      arch::TsmBase const (&tsm_add_base_b)[kMmasPerWarpN],
      float (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread],
      uint32_t (&a_buf0)[kMmasPerWarpM][4],
      uint32_t (&b_buf0)[kMmasPerWarpN][4],
      uint32_t (&a_buf1)[kMmasPerWarpM][4],
      uint32_t (&b_buf1)[kMmasPerWarpN][4]) {
    static constexpr int S0 = 2 * KPair;      // first step of this pair
    static constexpr int S1 = 2 * KPair + 1;  // second step of this pair

    // --- Step S0: prefetch S1's data into buf1, then MMA with buf0 ---
    Base::template load_next_fragments<S0>(smem, next_stage, warp_coord_a, warp_coord_b,
                            tsm_add_base_a, tsm_add_base_b, a_buf1, b_buf1);
    #pragma unroll
    for (int mma_m = 0; mma_m < kMmasPerWarpM; ++mma_m) {
      #pragma unroll
      for (int mma_n = 0; mma_n < kMmasPerWarpN; ++mma_n) {
        MmaAtom::mma(accum[mma_m][mma_n], a_buf0[mma_m], b_buf0[mma_n], accum[mma_m][mma_n]);
      }
    }
    if constexpr (KPair == kKPairs - 1) {
      issue_g2s_and_wait(warp_id, issue_g2s, g2s_smem_a, g2s_smem_b,
                         params, m_offset, n_offset, k_offset_next);
    }

    // --- Step S1: prefetch (S1+1)'s data into buf0, then MMA with buf1 ---
    // At S1 == kKStepsPerWarp-1 this becomes the cross-tile prefetch (next stage step 0).
    Base::template load_next_fragments<S1>(smem, next_stage, warp_coord_a, warp_coord_b,
                            tsm_add_base_a, tsm_add_base_b, a_buf0, b_buf0);
    #pragma unroll
    for (int mma_m = 0; mma_m < kMmasPerWarpM; ++mma_m) {
      #pragma unroll
      for (int mma_n = 0; mma_n < kMmasPerWarpN; ++mma_n) {
        MmaAtom::mma(accum[mma_m][mma_n], a_buf1[mma_m], b_buf1[mma_n], accum[mma_m][mma_n]);
      }
    }
  }

  template <int KPair>
  static __device__ __forceinline__ void run_k_pairs(
      int warp_id,
      bool issue_g2s,
      Element* g2s_smem_a,
      Element* g2s_smem_b,
      Params const& params,
      int m_offset, int n_offset, int k_offset_next,
      char* smem,
      int next_stage,
      arch::TsmCoord warp_coord_a,
      arch::TsmCoord warp_coord_b,
      arch::TsmBase const (&tsm_add_base_a)[kMmasPerWarpM],
      arch::TsmBase const (&tsm_add_base_b)[kMmasPerWarpN],
      float (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread],
      uint32_t (&a_buf0)[kMmasPerWarpM][4],
      uint32_t (&b_buf0)[kMmasPerWarpN][4],
      uint32_t (&a_buf1)[kMmasPerWarpM][4],
      uint32_t (&b_buf1)[kMmasPerWarpN][4]) {
    if constexpr (KPair < kKPairs) {
      do_k_pair<KPair>(warp_id, issue_g2s, g2s_smem_a, g2s_smem_b,
                       params, m_offset, n_offset, k_offset_next,
                       smem, next_stage, warp_coord_a, warp_coord_b,
                       tsm_add_base_a, tsm_add_base_b, accum,
                       a_buf0, b_buf0, a_buf1, b_buf1);
      run_k_pairs<KPair + 1>(warp_id, issue_g2s, g2s_smem_a, g2s_smem_b,
                             params, m_offset, n_offset, k_offset_next,
                             smem, next_stage, warp_coord_a, warp_coord_b,
                             tsm_add_base_a, tsm_add_base_b, accum,
                             a_buf0, b_buf0, a_buf1, b_buf1);
    }
  }

  template <int KStep>
  static __device__ __forceinline__ void do_k_step(
      int warp_id,
      bool issue_g2s,
      Element* g2s_smem_a,
      Element* g2s_smem_b,
      Params const& params,
      int m_offset, int n_offset, int k_offset_next,
      char* smem,
      int next_stage,
      arch::TsmCoord warp_coord_a,
      arch::TsmCoord warp_coord_b,
      arch::TsmBase const (&tsm_add_base_a)[kMmasPerWarpM],
      arch::TsmBase const (&tsm_add_base_b)[kMmasPerWarpN],
      float (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread],
      uint32_t (&a_curr)[kMmasPerWarpM][4],
      uint32_t (&b_curr)[kMmasPerWarpN][4],
      uint32_t (&a_next)[kMmasPerWarpM][4],
      uint32_t (&b_next)[kMmasPerWarpN][4]) {
    Base::template load_next_fragments<KStep>(smem, next_stage, warp_coord_a, warp_coord_b,
                               tsm_add_base_a, tsm_add_base_b, a_next, b_next);
    #pragma unroll
    for (int mma_m = 0; mma_m < kMmasPerWarpM; ++mma_m) {
      #pragma unroll
      for (int mma_n = 0; mma_n < kMmasPerWarpN; ++mma_n) {
        MmaAtom::mma(accum[mma_m][mma_n], a_curr[mma_m], b_curr[mma_n], accum[mma_m][mma_n]);
      }
    }

    if constexpr (KStep == kKStepsPerWarp - 2) {
      issue_g2s_and_wait(warp_id, issue_g2s, g2s_smem_a, g2s_smem_b,
                         params, m_offset, n_offset, k_offset_next);
    }
  }

  template <int KStep>
  static __device__ __forceinline__ void run_k_steps(
      int warp_id,
      bool issue_g2s,
      Element* g2s_smem_a,
      Element* g2s_smem_b,
      Params const& params,
      int m_offset, int n_offset, int k_offset_next,
      char* smem,
      int next_stage,
      arch::TsmCoord warp_coord_a,
      arch::TsmCoord warp_coord_b,
      arch::TsmBase const (&tsm_add_base_a)[kMmasPerWarpM],
      arch::TsmBase const (&tsm_add_base_b)[kMmasPerWarpN],
      float (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread],
      uint32_t (&a_buf0)[kMmasPerWarpM][4],
      uint32_t (&b_buf0)[kMmasPerWarpN][4],
      uint32_t (&a_buf1)[kMmasPerWarpM][4],
      uint32_t (&b_buf1)[kMmasPerWarpN][4]) {
    if constexpr (KStep < kKStepsPerWarp) {
      // Even steps consume buf0 and prefetch into buf1; odd steps do the reverse.
      if constexpr ((KStep & 1) == 0) {
        do_k_step<KStep>(warp_id, issue_g2s, g2s_smem_a, g2s_smem_b,
                         params, m_offset, n_offset, k_offset_next,
                         smem, next_stage, warp_coord_a, warp_coord_b,
                         tsm_add_base_a, tsm_add_base_b, accum,
                         a_buf0, b_buf0, a_buf1, b_buf1);
      } else {
        do_k_step<KStep>(warp_id, issue_g2s, g2s_smem_a, g2s_smem_b,
                         params, m_offset, n_offset, k_offset_next,
                         smem, next_stage, warp_coord_a, warp_coord_b,
                         tsm_add_base_a, tsm_add_base_b, accum,
                         a_buf1, b_buf1, a_buf0, b_buf0);
      }
      run_k_steps<KStep + 1>(warp_id, issue_g2s, g2s_smem_a, g2s_smem_b,
                             params, m_offset, n_offset, k_offset_next,
                             smem, next_stage, warp_coord_a, warp_coord_b,
                             tsm_add_base_a, tsm_add_base_b, accum,
                             a_buf0, b_buf0, a_buf1, b_buf1);
    }
  }

  /// S2R-first double-buffered mma_tile, expressed with compile-time KStep
  /// selection and two independent register fragments. This avoids the first
  /// dimension `buf[2]` runtime-looking array access and gives the compiler a
  /// CuTe-like def-use shape while preserving the existing wait/G2S pipeline.
  ///
  /// IssueG2S: whether this tile still has a next tile to fetch. Runtime bool -- see
  /// the note in run() for why peeling it into a compile-time constant was rejected.
  static __device__ __forceinline__ void mma_tile(
      int stage, int warp_row, int warp_col, int warp_k,
      char* smem,
      float (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread],
      // G2S pipeline parameters
      int warp_id,
      bool issue_g2s,
      Element* g2s_smem_a,
      Element* g2s_smem_b,
      Params const& params,
      int m_offset, int n_offset, int k_offset_next,
      bool skip_preload,
      int next_stage,
      // Single unified register buffer: [2][mma_dim][4] instead of separate buf0/buf1.
      // This lets the compiler see both ping-pong slots as offsets into the same object,
      // enabling register reuse without the s.mov shuffling it inserts for independent arrays.
      uint32_t (&a_reg)[2][kMmasPerWarpM][4],
      uint32_t (&b_reg)[2][kMmasPerWarpN][4]) {

    Element const* stage_a =
        reinterpret_cast<Element const*>(smem) + stage * BLOCK_M * BLOCK_K;
    Element const* stage_b =
        reinterpret_cast<Element const*>(smem)
        + STAGES * BLOCK_M * BLOCK_K + stage * BLOCK_N * BLOCK_K;

    static constexpr int kCoordScale = kSwzlW * (int)sizeof(Element) / 16;

    // Split the S2R base into a runtime part and a compile-time part.
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
    const int k_cube = warp_k * kWarpKSubTiles;
    const arch::TsmCoord warp_coord_a{warp_row * WARP_M * kCoordScale, k_cube};
    const arch::TsmCoord warp_coord_b{warp_col * WARP_N * kCoordScale, k_cube};
#else
    const int warp_coord_a = warp_row * WARP_M * kCoordScale + warp_k * kWarpKOffsetA;
    const int warp_coord_b = warp_col * WARP_N * kCoordScale + warp_k * kWarpKOffsetB;
#endif

    const arch::TsmBase warp_base_a = arch::smem_ptr_to_tsm_base(stage_a, warp_coord_a);
    const arch::TsmBase warp_base_b = arch::smem_ptr_to_tsm_base(stage_b, warp_coord_b);

    arch::TsmBase tsm_add_base_a[kMmasPerWarpM];
    #pragma unroll
    for (int mma_m = 0; mma_m < kMmasPerWarpM; ++mma_m) {
      tsm_add_base_a[mma_m] = warp_base_a + mma_m * kMmaM * kCoordScale;
    }
    arch::TsmBase tsm_add_base_b[kMmasPerWarpN];
    #pragma unroll
    for (int mma_n = 0; mma_n < kMmasPerWarpN; ++mma_n) {
      tsm_add_base_b[mma_n] = warp_base_b + mma_n * kMmaN * kCoordScale;
    }

    if (!skip_preload) {
      Base::template issue_s2r_pair<0>(tsm_add_base_a, tsm_add_base_b, a_reg[0], b_reg[0]);
    }

    if constexpr (kUseKPairUnroll) {
      run_k_pairs<0>(warp_id, issue_g2s, g2s_smem_a, g2s_smem_b,
                     params, m_offset, n_offset, k_offset_next,
                     smem, next_stage, warp_coord_a, warp_coord_b,
                     tsm_add_base_a, tsm_add_base_b, accum,
                     a_reg[0], b_reg[0], a_reg[1], b_reg[1]);
    } else {
      run_k_steps<0>(warp_id, issue_g2s, g2s_smem_a, g2s_smem_b,
                     params, m_offset, n_offset, k_offset_next,
                     smem, next_stage, warp_coord_a, warp_coord_b,
                     tsm_add_base_a, tsm_add_base_b, accum,
                     a_reg[0], b_reg[0], a_reg[1], b_reg[1]);
    }
  }

  struct NoProgress {
    __device__ __forceinline__ void progress() const {}
  };

  /// Run the whole K-pipeline for one output tile: prologue + mainloop.
  template <class Progress = NoProgress>
  static __device__ __forceinline__ void run(
      Params const& params,
      char* smem,
      int warp_id, int warp_row, int warp_col, int warp_k,
      int m_offset, int n_offset,
      float (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread],
      Progress const& progress = Progress{}) {

    int total_k_tiles = math::ceil_div(params.K, BLOCK_K);

    // Smem base pointers
    Element* smem_a = reinterpret_cast<Element*>(smem);
    Element* smem_b = smem_a + STAGES * BLOCK_M * BLOCK_K;

    // Prologue: fill STAGES tiles (overlap variant starts from stage 1).
    int k_tile_to_load = OverlapPrologue ? 1 : 0;
    int s_start = OverlapPrologue ? 1 : 0;
    #pragma unroll
    for (int s = s_start; s < STAGES && k_tile_to_load < total_k_tiles; ++s) {
      if (warp_id == 0) {
        issue_copies(smem_a + s * BLOCK_M * BLOCK_K, smem_b + s * BLOCK_N * BLOCK_K,
                     params, m_offset, n_offset, k_tile_to_load * BLOCK_K, s >= PrefetchedBStages);
      }
      cutlass::arch::cp_async_fence();
      ++k_tile_to_load;
    }
    if (k_tile_to_load >= STAGES) {
      cutlass::arch::cp_async_wait<STAGES - 1>();
    } else {
      cutlass::arch::cp_async_wait<0>();
    }
    Barrier::sync();

    int read_stage = 0;

    uint32_t a_reg[2][kMmasPerWarpM][4];
    uint32_t b_reg[2][kMmasPerWarpN][4];

    for (int k_iter = 0; k_iter < total_k_tiles; ++k_iter) {
      bool issue_g2s = (k_tile_to_load < total_k_tiles);
      int next_read_stage = (read_stage + 1 >= STAGES) ? 0 : read_stage + 1;

      if constexpr (DedicatedAiuProducer) {
        if (warp_id==0) {
          // Same stage wait/barrier as every math warp, without S2R/MMA.
          issue_g2s_and_wait(warp_id,issue_g2s,
              smem_a+read_stage*BLOCK_M*BLOCK_K,
              smem_b+read_stage*BLOCK_N*BLOCK_K,
              params,m_offset,n_offset,k_tile_to_load*BLOCK_K);
        } else {
      mma_tile(read_stage, warp_row, warp_col, warp_k, smem, accum,
               warp_id, issue_g2s,
               smem_a + read_stage * BLOCK_M * BLOCK_K,
               smem_b + read_stage * BLOCK_N * BLOCK_K,
               params, m_offset, n_offset, k_tile_to_load * BLOCK_K,
               /*skip_preload=*/ (k_iter > 0),
               /*next_stage=*/ next_read_stage,
               a_reg, b_reg);
        }
      } else {
      mma_tile(read_stage, warp_row, warp_col, warp_k, smem, accum,
               warp_id, issue_g2s,
               smem_a + read_stage * BLOCK_M * BLOCK_K,
               smem_b + read_stage * BLOCK_N * BLOCK_K,
               params, m_offset, n_offset, k_tile_to_load * BLOCK_K,
               /*skip_preload=*/ (k_iter > 0),
               /*next_stage=*/ next_read_stage,
               a_reg, b_reg);
      }
      progress.progress();

      if (issue_g2s) ++k_tile_to_load;
      if (++read_stage >= STAGES) read_stage = 0;
    }

    cutlass::arch::cp_async_wait<0>();
    Barrier::sync();
  }

  static __device__ __forceinline__ void issue_weight_prologue(
      char* smem, int warp_id, Params const& params, int n_offset) {
    static_assert(PrefetchedBStages <= STAGES);
    if constexpr (PrefetchedBStages > 0) {
      Element* smem_b = reinterpret_cast<Element*>(smem) + STAGES * BLOCK_M * BLOCK_K;
      if (warp_id == 0) {
        #pragma unroll
        for (int stage = 0; stage < PrefetchedBStages; ++stage) {
          if (stage * BLOCK_K < params.K)
            G2SAtomB::load(smem_b + stage * BLOCK_N * BLOCK_K, params.ptr_B,
                           params.N, params.ldb, n_offset, stage * BLOCK_K);
        }
      }
      cutlass::arch::cp_async_fence();
    }
  }

  static __device__ __forceinline__ void issue_copies(
      Element* a, Element* b, Params const& params, int m, int n, int k, bool load_b) {
    // B is independent of arriving A. Issue it before a readiness wait in
    // every K stage, rather than only in the initial weight prologue.
    if constexpr (Readiness::kEnabled)
      if (load_b) G2SAtomB::load(b, params.ptr_B, params.N, params.ldb, n, k);
    params.readiness.before_load(k);
    G2SAtomA::load(a, params.ptr_A, params.M, params.lda, m, k);
    if constexpr (!Readiness::kEnabled)
      if (load_b) G2SAtomB::load(b, params.ptr_B, params.N, params.ldb, n, k);
  }

  /// Issue stage-0 G2S for a single tile. Called by the kernel's overlap loop.
  /// Only warp 0 issues; all warps observe the fence.
  static __device__ __forceinline__ void issue_prologue_stage0(
      char* smem, int warp_id, Params const& params,
      int m_offset, int n_offset) {
    Element* smem_a = reinterpret_cast<Element*>(smem);
    Element* smem_b = smem_a + STAGES * BLOCK_M * BLOCK_K;
    if (warp_id == 0) {
      issue_copies(smem_a, smem_b, params, m_offset, n_offset, 0, PrefetchedBStages == 0);
    }
    cutlass::arch::cp_async_fence();
  }
};

} // namespace deep_gemm::mainloop
#endif

namespace deep_gemm::gemm_comm {
// Shared host/device launch payload; dimensions and contiguous strides are
// already part of the fused runtime's compile key and generated definitions.
struct Bf16GemmRSParams {
    const void *ptr_A;
    const void *ptr_B;
    void *ptr_D;
    void *workspace;
};

struct AgGemmParams {
    const void *input;
    const void *weight;
    void *output;
    const int64_t *state;
    int rank;
};

struct Bf16AgWaveLayout {
    int prefix_bn, prefix_n, tail_bn, pair_bn, sibling_bn, owner_bn;
    bool enabled, paired, split_owner;

    constexpr Bf16AgWaveLayout(int m, int n, int k, int world, int sms, int bm, int bn,
                             int bk, int wm, int wn, int wk, int stages, bool vector_store)
        : prefix_bn(0), prefix_n(0), tail_bn(0), pair_bn(0), sibling_bn(0), owner_bn(0),
          enabled(false), paired(false), split_owner(false) {
        int low = 32;
        while (2 * low <= (n + sms - 1) / sms) low *= 2;
        const int high_tiles = n > sms * low ? (n - sms * low + low - 1) / low : 0;
        const int low_tiles = sms - high_tiles;
        prefix_bn = high_tiles > low_tiles ? 2 * low : low;
        prefix_n = (high_tiles > low_tiles ? high_tiles : low_tiles) * prefix_bn;
        tail_bn = high_tiles > low_tiles ? low : 2 * low;
        const int pairs = world / 2 - 1, target = sms;
        const int slots = pairs > 0 && target / pairs > 0 ? target / pairs : 1;
        pair_bn = ((n + slots - 1) / slots + 63) / 64 * 64;
        const int pair_tiles = pairs * ((n + pair_bn - 1) / pair_bn);
        const int sibling_slots = target > pair_tiles ? target - pair_tiles : 1;
        sibling_bn = ((n + sibling_slots - 1) / sibling_slots + 63) / 64 * 64;
        const int rows = m / world;
        paired = !vector_store && world >= 4 && rows >= 128 && rows % 64 == 0 && bm == 2 * rows &&
            wm == bm / 4 && bk == wk && (bm / wm) * (bn / wn) == 16 && k / bk >= 4 * stages &&
            n >= sms * 32 && n <= sms * 128 && pair_tiles < target && pair_bn <= bn &&
            rows + sibling_bn <= bm + bn && prefix_n <= n && low <= 128;
        // A complete owner can run narrower local columns while CEs move the
        // other owners. Keep the same warp count and the remote input box.
        const int columns = ((n + sms - 1) / sms + 63) / 64 * 64;
        owner_bn = columns;
        const int remote_columns = (n + bn - 1) / bn;
        const int owner_tasks = (n + owner_bn - 1) / owner_bn + (world - 1) * remote_columns;
        split_owner = !vector_store && world >= 4 && rows == bm && bm / wm == 4 && bn / wn == 4 &&
            bk == wk && k / bk >= 4 * stages && n >= sms * 32 && n <= sms * 256 &&
            owner_bn < bn && owner_bn % 64 == 0 &&
            (owner_tasks + sms - 1) / sms <= (world * remote_columns + sms - 1) / sms;
        enabled = paired || split_owner;
    }
};

// Fold a short tail from every rank into strided row views. Keep the native
// warp count while using the smallest legal M rectangle for each view.
struct Bf16AgRankTailLayout {
    int rows, block_m, warp_n;
    bool compact;
    constexpr Bf16AgRankTailLayout(int m, int n, int k, int world, int bm, int bn,
                                  int wm, int wn, int bk, int wk)
        : rows((m / world) % bm), block_m(bm), warp_n(wn), compact(false) {
        const int warps = (bm / wm) * (bn / wn);
        for (int row_warps = 1; row_warps <= warps; row_warps *= 2) {
            if (warps % row_warps || bn % (16 * (warps / row_warps))) continue;
            block_m = 16 * row_warps;
            warp_n = bn / (warps / row_warps);
            break;
        }
        compact = m / world >= bm && rows > 0 && rows <= 2 && world <= block_m &&
            world * rows <= bm && rows * block_m < bm && wk == bk &&
            world * ((m / world) / bm) <= 16 && int64_t(m / world) * k <= INT32_MAX &&
            int64_t(m / world) * n <= INT32_MAX;
    }
};

inline constexpr int kTinyBf16K = 16;
inline constexpr int kTinyBf16Warps = 16;
// One 128-byte line between producer flags and reader grants.
inline constexpr int kTinyBf16Counters = 32;

constexpr int tiny_bf16_rows(int rows) {
    return rows <= 8 ? 8 : 16;
}

constexpr int tiny_bf16_parts(int rows) {
    return rows > 8 ? 2 : 1;
}

constexpr bool tiny_bf16_counters_fit(int m, int n) {
    return tiny_bf16_parts(m) == 1 || n <= kTinyBf16Counters * tiny_bf16_rows(m);
}

constexpr int tiny_bf16_shared_k(int m, int k) {
    return k / tiny_bf16_parts(m) + (m <= 8 ? 8 : 0);
}

constexpr int tiny_bf16_shared_bytes(int m, int k) {
    const int rows = tiny_bf16_rows(m);
    return 128 + 4 * tiny_bf16_shared_k(m, k) * rows + rows * rows * kTinyBf16Warps * 4;
}

struct ResidentBf16Params {
    AgGemmParams gemm;
    float *partials;
};

constexpr int resident_bf16_warp_k(int output_warps, int bk, int warp_m, int warp_n) {
    // Small accumulators need more independent warps. Prefer one or two
    // warp groups, accounting for each extra partial that K reduction writes.
    const int target = warp_m * warp_n <= 2 * 16 * 16 ? 16 : 8;
    const int minimum_k = output_warps <= 4 ? 64 : 128;
    int best_parts = 1;
    int best_score = output_warps > target ? output_warps - target : target - output_warps;
    for (int parts = 2; bk / parts >= minimum_k && output_warps * parts <= 32; parts *= 2) {
        const int warps = output_warps * parts;
        const int score = (warps > target ? warps - target : target - warps) + parts - 1;
        if (score < best_score || (score == best_score && output_warps * best_parts < 8 && warps >= 8)) {
            best_parts = parts;
            best_score = score;
        }
    }
    return bk / best_parts;
}

#if defined(__HGGC__)
template <class Native, class BlockSync = GemmCommBlockSync> struct GemmCommWarpKReduce : Native::WarpKReduce {
    using Base = typename Native::WarpKReduce;
    using Base::kAccumTotal;
    using Base::kRegionFloats;
    static constexpr int kWarpsK = Native::kWarpsK;
    static constexpr int kMmasPerWarpM = Native::kMmasPerWarpM;
    static constexpr int kMmasPerWarpN = Native::kMmasPerWarpN;
    static constexpr int kAccumPerThread = Native::kAccumPerThread;
    template <bool FinalJoin = true>
    static __device__ __forceinline__ void run(float (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread],
                                               float *smem, int warp_mn, int warp_k, int lane) {
        if constexpr (kWarpsK <= 1) {
            return;
        } else {
            if (warp_k > 0) {
                float *dst = smem + (warp_k - 1) * kRegionFloats + warp_mn * 32 * kAccumTotal + lane;
                int e = 0;
#pragma unroll
                for (int mma_m = 0; mma_m < kMmasPerWarpM; ++mma_m) {
#pragma unroll
                    for (int mma_n = 0; mma_n < kMmasPerWarpN; ++mma_n) {
#pragma unroll
                        for (int i = 0; i < kAccumPerThread; ++i, ++e) {
                            dst[e * 32] = accum[mma_m][mma_n][i];
                        }
                    }
                }
            }
            BlockSync::sync();

            if (warp_k == 0) {
#pragma unroll
                for (int k = 1; k < kWarpsK; ++k) {
                    float const *src = smem + (k - 1) * kRegionFloats + warp_mn * 32 * kAccumTotal + lane;
                    int e = 0;
#pragma unroll
                    for (int mma_m = 0; mma_m < kMmasPerWarpM; ++mma_m) {
#pragma unroll
                        for (int mma_n = 0; mma_n < kMmasPerWarpN; ++mma_n) {
#pragma unroll
                            for (int i = 0; i < kAccumPerThread; ++i, ++e) {
                                accum[mma_m][mma_n][i] += src[e * 32];
                            }
                        }
                    }
                }
            }
            if constexpr (FinalJoin)
                BlockSync::sync();
        }
    }
};

#if defined(__HGGC_ARCH__) && defined(DG_GEMM_RS_M)


#if __HGGC_ARCH__ == 150
// Native CuteFree warps own contiguous WM/WN rectangles. Packet coordinates
// are expressed one MMA atom at a time, independently of the Cutlass warp tiler.
using Bf16PacketAtom = typename cutlass::gemm::config::GetAiuMmaInst<cutlass::arch::PPU0015, cutlass::bfloat16_t,
                                                                     cutlass::bfloat16_t, float>::type;
struct Bf16PacketMma {
    CUTLASS_DEVICE auto get_slice(int) const {
        return cute::make_tiled_mma(cute::MMA_Atom<Bf16PacketAtom>{}).get_slice(0);
    }
};
#endif

#if __HGGC_ARCH__ == 150
// Expose the native warp rectangle through the common packet reducer view.
template <int WM, int WN, int WarpsN> struct Bf16RectangleMma {
    struct Coordinates {
        int row, col;
        CUTLASS_DEVICE auto operator()(int value) const {
            const int packet = value / 8;
            return cute::make_coord(row + packet / (WN / 16) * 16, col + packet % (WN / 16) * 16);
        }
    };
    struct Slice {
        int warp;
        template <class Tensor> CUTLASS_DEVICE auto partition_C(Tensor const&) const {
            return Coordinates{warp / WarpsN * WM, warp % WarpsN * WN};
        }
    };
    CUTLASS_DEVICE auto get_slice(int thread) const { return Slice{thread / 32}; }
};

struct Bf16NoSend {
    CUTLASS_DEVICE void progress() const {}
    CUTLASS_DEVICE void flush() const {}
};

template <bool DrainInput> struct Bf16RSBlockSync : GemmRSBlockSync {
    static __device__ __forceinline__ void join_input_stage() {
        if constexpr (DrainInput) {
            // The AIU wait remains at the call site. Drain input loads while
            // allowing the previous tile's remote output stores to progress.
            __ppu_wait_vldcnt(0);
            __ppu_wait_sldcnt(0);
            __ppu_wait_tsmcnt(0);
        }
        sync();
    }
};
#endif

// A complete native warp rectangle has one row owner. Cache only its
// immutable destination and phase stride for packet emission, after MMA.
struct Bf16PacketStorage {
    int64_t destination, phase_stride;
    CUTLASS_DEVICE int64_t peer(int) const { return destination; }
    CUTLASS_DEVICE int64_t phase_elements() const { return phase_stride; }
};

// Reuse the native BF16 mainloops. Communication replaces only
// the output epilogue; each source rounds its complete partial to BF16 first.
#if __HGGC_ARCH__ == 150
template <int BM, int BN, int BK, int WM, int WN, int WK, int Stages,
          bool DenseS2Opt, bool InputOverlap, bool AlignedN, bool PackedStore,
          class GemmTypeTag, class ElementOutput = cutlass::bfloat16_t,
          int BCachePolicy = 1, bool NonPersistent = false>
#else
template <class ProblemShape_, class Mainloop_, class Epilogue_, class Scheduler_, bool Overlap = false>
#endif
class Bf16GemmRS {
  public:
#if __HGGC_ARCH__ == 150
    using Base = deep_gemm::BF16GemmCuteFreeKernel<BM, BN, BK, WM, WN, WK, Stages,
        DenseS2Opt, InputOverlap, AlignedN, PackedStore, GemmTypeTag, ElementOutput, BCachePolicy, NonPersistent>;
    static_assert(std::is_same_v<ElementOutput, cutlass::bfloat16_t>);
    static_assert(!NonPersistent || !InputOverlap);
    using Params = Bf16GemmRSParams;
    using TileShape = cute::Shape<cute::Int<BM>, cute::Int<BN>, cute::Int<BK>>;
#else
    using Base = cutlass::gemm::kernel::DeepGemmUniversal<ProblemShape_, Mainloop_, Epilogue_, Scheduler_, Overlap>;
    using Params = typename Base::Params;
    using TileShape = typename Base::TileShape;
    using TiledMma = typename Base::TiledMma;
    using CollectiveMainloop = Mainloop_;
    using ElementCompute = typename Epilogue_::ElementCompute;
#endif
    using SharedStorage = typename Base::SharedStorage;
    static constexpr int SharedStorageSize = Base::SharedStorageSize;
    static constexpr int MaxThreadsPerBlock = Base::MaxThreadsPerBlock;
    static constexpr int MinBlocksPerMultiprocessor = Base::MinBlocksPerMultiprocessor;

    CUTLASS_DEVICE void operator()(Params const &params, char *smem) {
        using namespace cute;
        constexpr int M = DG_GEMM_RS_M, N = DG_GEMM_RS_N, K = DG_GEMM_RS_K;
        constexpr int World = DG_GEMM_RS_WORLD, Rank = DG_GEMM_RS_RANK;
        const int thread = threadIdx.x, warp = cutlass::canonical_warp_idx_sync();
        GemmRSState state{static_cast<const int64_t *>(params.workspace)};
#if __HGGC_ARCH__ == 150 && defined(DG_BF16_RS_LOCAL_SHARD)
        const int epoch = begin_warp(state) - 1;
        const auto slots = reduction_slots(state, epoch, Rank);
        wait_sources<World, Rank>(state, epoch);
#elif __HGGC_ARCH__ == 150
        int epoch = NonPersistent ? 0 : begin_epoch(state, smem);
#else
        const int epoch = begin_epoch(state, smem);
#endif
#if __HGGC_ARCH__ == 150
#if defined(DG_BF16_RS_PEER_SHARD) || defined(DG_BF16_RS_LOCAL_SHARD)
        constexpr int Rows = M / World;
        constexpr bool Split = true;
        static_assert(World == 2 && N % BN == 0 && WN % 32 == 0 && WK == BK);
#else
        constexpr int Rows = M;
        constexpr bool Split = false;
#endif
#if defined(DG_BF16_RS_PEER_SHARD)
        constexpr int InputRow = (1 - Rank) * Rows;
#elif defined(DG_BF16_RS_LOCAL_SHARD)
        constexpr int InputRow = Rank * Rows;
#else
        constexpr int InputRow = 0;
#endif
        constexpr int SlotRows = GemmRSPackets<Rows>::StorageRows;
        constexpr int LM = M / World, OwnerTiles = (LM + BM - 1) / BM;
        // Keep a rank boundary between native tiles when this adds no tiles.
        constexpr bool OwnerRows = !Split && can_align_owner_rows(M, World, BM);
        const auto tile_row = [](uint32_t tile) {
            if constexpr (Split)
                return tile;
            else
                return owner_balanced_m_tile<M, World, Rank, BM>(tile);
        };
        DenseGemmScheduler<BM, BN> scheduler{DenseGemmTileSchedulerArguments{Rows, N, K, nullptr}};
        using Native = Base;
        constexpr int SharedPackets = DG_BF16_RS_SHARED_PACKETS;
        using Mainloop = mainloop::Mainloop<cutlass::bfloat16_t, typename Native::G2SAtomA, typename Native::G2SAtomB,
            typename Native::S2RAtomA, typename Native::S2RAtomB, typename Native::MmaAtom,
            BM, BN, BK, WM, WN, WK, Stages, DenseS2Opt, InputOverlap, Bf16RSBlockSync<(SharedPackets > 0 && World == 2)>>;
        constexpr bool Compact = compact_output_packets<World, M, BM, BN>();
        // Stage zero of A/B may be prefetched while retired later stages
        // temporarily hold compact output. Preserve the native overlap window.
        constexpr int AStageBytes = BM * BK * 2, BStageBytes = BN * BK * 2;
        constexpr int OutputBytes = BM * BN * 2;
        constexpr bool FitsA = OutputBytes <= (Stages - 1) * AStageBytes;
        constexpr bool FitsB = OutputBytes <= (Stages - 1) * BStageBytes;
        constexpr bool CompactPrefetch = InputOverlap && Compact && (FitsA || FitsB);
        constexpr int OutputOffset = !CompactPrefetch ? 0 : (FitsA ? AStageBytes : Stages * AStageBytes + BStageBytes);
        char* output_smem = smem + OutputOffset;
        static_assert(!Compact || OutputOffset + OutputBytes <= DG_GEMM_RS_SHARED_BUDGET);
        constexpr bool CompleteSenderWarps = OwnerRows || (M % BM == 0 && LM % WM == 0);
        constexpr bool SendPipeline = !Split && LM >= 16 && SharedPackets > 0;
        static_assert(!NonPersistent || !SendPipeline);
        using Sender = std::conditional_t<SendPipeline,
            GemmRSSendCopy<Bf16NoSend, Bf16RectangleMma<WM, WN, Native::kWarpsN>, TileShape,
                           SharedPackets, N, Native::kWarpsMN * 32, (OwnerRows || M % (World * BM) == 0 ? 0 : LM), N % BN != 0>, Bf16NoSend>;
        Sender sender;
        if constexpr (SendPipeline)
            sender.staging = reinterpret_cast<uint4*>(smem + Base::SharedStorageSize);
        typename Mainloop::Params ml{static_cast<const cutlass::bfloat16_t*>(params.ptr_A) + int64_t(InputRow) * K,
                                     static_cast<const cutlass::bfloat16_t*>(params.ptr_B), Rows, N, K, K, K};
        const auto owner_input = [&](uint32_t tile) {
            auto input = ml;
            input.ptr_A += int64_t(tile / OwnerTiles) * LM * K;
            input.M = LM;
            return input;
        };
        const auto owner_offset = [](uint32_t tile) { return int(tile % OwnerTiles) * BM; };
        const auto issue_owner_prologue = [&](uint32_t mt, uint32_t nt) {
            const auto tile = tile_row(mt);
            Mainloop::issue_prologue_stage0(smem, warp, owner_input(tile), owner_offset(tile), int(nt) * BN);
        };
#if defined(DG_BF16_RS_PEER_SHARD)
        const int64_t phase = int64_t((epoch - 1) & 1) * state.phase_elements();
        auto peer_output = reinterpret_cast<__ppu_bfloat16*>(state.peer(1 - Rank)) +
                           phase + int64_t(Rank) * SlotRows * N;
#endif
        const int warp_mn = warp % Native::kWarpsMN, warp_k = warp / Native::kWarpsMN;
        const int warp_row = warp_mn / Native::kWarpsN, warp_col = warp_mn % Native::kWarpsN;
        uint32_t mt = 0, nt = 0;
        bool tile_valid = false;
        if constexpr (NonPersistent) {
            scheduler.get_swizzled_block_idx(scheduler.num_aligned_m_blocks, blockIdx.x, mt, nt);
        } else if constexpr (InputOverlap) {
            tile_valid = scheduler.fetch_next_work(mt, nt);
            if (tile_valid) {
                if constexpr (OwnerRows)
                    issue_owner_prologue(mt, nt);
                else
                    Mainloop::issue_prologue_stage0(smem, warp, ml, int(tile_row(mt)) * BM,
                                                    int(nt) * BN);
            }
        }
        while (true) {
            if constexpr (!NonPersistent) {
                if constexpr (InputOverlap) {
                    if (!tile_valid)
                        break;
                } else if (!scheduler.fetch_next_work(mt, nt)) {
                    break;
                }
            }
            const auto row = tile_row(mt);
            const auto col = nt;
            float accumulator[Native::kMmasPerWarpM][Native::kMmasPerWarpN][8] = {};
            if constexpr (OwnerRows)
                Mainloop::run(owner_input(row), smem, warp, warp_row, warp_col, warp_k, owner_offset(row),
                              int(col) * BN, accumulator, sender);
            else
                Mainloop::run(ml, smem, warp, warp_row, warp_col, warp_k, int(row) * BM,
                              int(col) * BN, accumulator, sender);
            Native::WarpKReduce::template run<GemmRSBlockSync>(
                accumulator, reinterpret_cast<float *>(smem), warp_mn, warp_k, thread % 32);
#if !defined(DG_BF16_RS_LOCAL_SHARD)
            // A one-tile CTA snapshots before publishing or completing.
            if constexpr (NonPersistent)
                epoch = begin_warp(state);
#endif
            auto prefetch_next = [&] {
                if constexpr (InputOverlap) {
                    tile_valid = scheduler.fetch_next_work(mt, nt);
                    if (tile_valid) {
                        if constexpr (OwnerRows)
                            issue_owner_prologue(mt, nt);
                        else
                            Mainloop::issue_prologue_stage0(
                                smem, warp, ml, int(tile_row(mt)) * BM, int(nt) * BN);
                    }
                }
            };
            if constexpr (!Compact)
                prefetch_next();
            else {
                compact_begin();
                if constexpr (CompactPrefetch)
                    prefetch_next();
            }
#if defined(DG_BF16_RS_LOCAL_SHARD)
            const int out_row = int(row) * BM + warp_row * WM;
            const int out_col = int(col) * BN + warp_col * WN;
            const int lane = thread % 32;
            auto output = static_cast<__ppu_bfloat16*>(params.ptr_D);
#pragma unroll
            for (int im = 0; im < Native::kMmasPerWarpM; ++im) {
#pragma unroll
                for (int in = 0; in < Native::kMmasPerWarpN; in += 2) {
                    const int atom_row = out_row + im * 16, atom_col = out_col + in * 16;
                    if constexpr (Rows % BM != 0)
                        if (atom_row >= Rows)
                            continue;
                    const int packet = atom_row * N + atom_col * 16;
                    uint32_t packed[2][4];
#pragma unroll
                    for (int atom = 0; atom < 2; ++atom) {
                        const int offset = packet + atom * 256;
                        auto acc = make_tensor(make_rmem_ptr(&accumulator[im][in + atom][0]), make_layout(Int<8>{}));
                        uint4 values[World];
                        values[Rank] = pack_accumulator_packet(acc, 0);
                        // The local contribution is already rounded in registers.
                        values[1 - Rank] = __ppu_global_ldcv_bulk_b32x4(slots + (1 - Rank) * SlotRows * N + offset);
                        sum_rank_packets(values, packed[atom]);
                    }
                    const int result_row = atom_row + lane / 4;
                    const int result_col = atom_col + lane % 4 * 8;
                    if constexpr (Rows % 16 == 0)
                        store_reduced_pair<N>(packed, output, result_row, result_col);
                    else if (result_row < Rows)
                        store_reduced_pair<N>(packed, output, result_row, result_col, true, result_row + 8 < Rows);
                }
            }
#else
            if (warp_k == 0) {
                if constexpr (SendPipeline) {
                    const int owner = OwnerRows ? row / OwnerTiles : (int(row) * BM + warp_row * WM) / LM;
                    if (!CompleteSenderWarps || owner != Rank) {
                        sender.flush();
                        auto acc = make_tensor(make_rmem_ptr(&accumulator[0][0][0]),
                                               make_layout(make_shape(Int<8>{}, Int<WN / 16>{}, Int<WM / 16>{})));
                        sender.stage_packets(acc, warp, thread % 32);
                        const auto phase = int64_t((epoch - 1) & 1) * state.phase_elements() / 2 +
                                           int64_t(Rank) * GemmRSPackets<LM>::StorageRows * N / 2;
                        const int column_offset = int(col) * (BN / 16) * 128;
                        if constexpr (CompleteSenderWarps) {
                            sender.destination = reinterpret_cast<uint32_t*>(state.peer(owner)) + phase + column_offset;
                            if constexpr (OwnerRows)
                                sender.destination += owner_offset(row) / 16 * (N / 16) * 128;
                            else if constexpr (M % (World * BM) == 0)
                                sender.destination += ((int(row) * BM) % LM) / 16 * (N / 16) * 128;
                            else
                                sender.m_offset = int(row) * BM;
                        } else {
                            sender.destination = reinterpret_cast<uint32_t*>(state.ptr<int64_t>(Peers));
                            sender.base_offset = phase + (LM % 16 == 0 ? column_offset : 0);
                            sender.own_rank = Rank;
                            sender.m_offset = int(row) * BM;
                            if constexpr (Sender::ReuseOwnerAddress) {
                                const int last_row = sender.m_offset + (warp_row + 1) * WM - 1;
                                if (last_row < M && owner != Rank && last_row / LM == owner) {
                                    const int row_atom = sender.m_offset / 16 - owner * LM / 16;
                                    sender.destination = reinterpret_cast<uint32_t*>(state.peer(owner)) + phase +
                                                         column_offset + row_atom * (N / 16) * 128;
                                    sender.own_rank = -1;
                                }
                            }
                        }
                        if constexpr (!CompleteSenderWarps || N % BN != 0)
                            sender.n_remaining = N - int(col) * BN;
                        sender.calls = 0;
                        continue;
                    }
                }
                const auto send = [&](auto storage, bool local = false) {
#pragma unroll
                    for (int im = 0; im < Native::kMmasPerWarpM; ++im) {
#pragma unroll
                        for (int in = 0; in < Native::kMmasPerWarpN; ++in) {
                            auto acc = make_tensor(make_rmem_ptr(&accumulator[im][in][0]), make_layout(Int<8>{}));
#if defined(DG_BF16_RS_PEER_SHARD)
                            const int owner_row = int(row) * BM + warp_row * WM + im * 16;
                            const int owner_col = int(col) * BN + warp_col * WN + in * 16;
                            if (Rows % BM == 0 || owner_row < Rows)
                                __ppu_remote_store_bulk_ncp_b32x4(
                                    peer_output + owner_row * N + owner_col * 16, pack_accumulator_packet(acc, 0));
#else
                            if constexpr (OwnerRows) {
                                const int out_row = owner_offset(row) + warp_row * WM + im * 16;
                                const int out_col = int(col) * BN + warp_col * WN + in * 16;
                                if (out_row >= LM || (N % BN != 0 && out_col >= N))
                                    continue;
                                auto* packet = storage + int64_t(out_row) * N + out_col * 16;
                                const auto value = pack_accumulator_packet(acc, 0);
                                if (local)
                                    __ppu_global_store_bulk_b32x4(packet, value);
                                else
                                    __ppu_remote_store_bulk_ncp_b32x4(packet, value);
                            } else if constexpr (Compact) {
                                compact_stage<M, N, BM, BN>(output_smem, acc, Bf16PacketMma{}, make_shape(Int<16>{}, Int<16>{}, Int<16>{}),
                                                           int(row), int(col), warp_row * WM + im * 16, warp_col * WN + in * 16);
                            } else {
                                store_packets<M, N, World, Rank>(storage, epoch, acc, Bf16PacketMma{},
                                                             make_shape(Int<16>{}, Int<16>{}, Int<16>{}),
                                                             int(row) * (BM / 16) + warp_row * (WM / 16) + im,
                                                             int(col) * (BN / 16) + warp_col * (WN / 16) + in);
                            }
#endif
                        }
                    }
                };
                if constexpr (OwnerRows) {
                    const int owner = row / OwnerTiles;
                    const int64_t phase = int64_t((epoch - 1) & 1) * state.phase_elements() +
                                          int64_t(Rank) * GemmRSPackets<LM>::StorageRows * N;
                    send(reinterpret_cast<__ppu_bfloat16*>(state.peer(owner)) + phase, owner == Rank);
                } else if constexpr (!Compact && M % BM == 0 && LM % WM == 0 && LM >= 16) {
                    const int owner = (int(row) * BM + warp_row * WM) / LM;
                    send(Bf16PacketStorage{state.peer(owner), state.phase_elements()});
                } else {
                    send(state);
                }
            }
            if constexpr (Compact) {
                compact_emit<M, N, World, Rank, BM, BN>(state, epoch, output_smem, int(row), int(col));
                if constexpr (!CompactPrefetch)
                    prefetch_next();
            }
#endif
            if constexpr (NonPersistent)
                break;
        }
        sender.flush();
#else
        Scheduler_ scheduler{params.scheduler};
        const auto blk_shape = TileShape{};
        const auto problem = ProblemShape_{M, N, K, 1};
        CollectiveMainloop mainloop{params.mainloop, make_shape(M, N, K)};
        uint32_t mt, nt;
        while (scheduler.fetch_next_work(mt, nt)) {
            const auto row = owner_balanced_m_tile<M, World, Rank, size<0>(TileShape{})>(mt);
            const auto *a = params.mainloop.ptr_A + scheduler.curr_offset_a();
            const auto *b = params.mainloop.ptr_B + scheduler.curr_offset_b(mt);
            auto coord = make_coord(row, nt, _, 0);
            auto inputs = mainloop.load_init(problem, coord, params.mainloop, scheduler.curr_offset_m(), 0, a, b);
            auto ga = get<0>(inputs);
            auto gb = get<1>(inputs);
            auto residue = make_tuple(M - size<0>(ga) * row, N - size<0>(gb) * nt, K - size<1>(ga) * size<2>(ga));
            TiledMma mma;
            auto acc = make_fragment_like<ElementCompute>(partition_fragment_C(mma, take<0, 2>(blk_shape)));
            clear(acc);
            mainloop(acc, inputs, acc, make_coord_iterator(shape<2>(ga)), size<2>(ga), residue, thread, warp, smem);
            store_packets<M, N, World, Rank>(state, epoch, acc, mma, blk_shape, int(row), int(nt), smem);
        }
#endif
#if __HGGC_ARCH__ == 150
        auto* output = static_cast<__ppu_bfloat16*>(params.ptr_D);
        const auto* packet_scratch = output_smem;
#else
        auto* output = reinterpret_cast<__ppu_bfloat16*>(params.epilogue.ptr_D);
        const auto* packet_scratch = smem;
#endif
#if __HGGC_ARCH__ == 150 && defined(DG_BF16_RS_PEER_SHARD)
        finish<M, N, World, Rank, BM, BN, true>(state, epoch, output);
#elif __HGGC_ARCH__ != 150 || !defined(DG_BF16_RS_LOCAL_SHARD)
#if __HGGC_ARCH__ == 150
        if constexpr (OwnerRows)
            finish<M, N, World, Rank, BM, BN, false, true>(state, epoch, output);
        else
#endif
            finish_tiles<M, N, World, Rank, size<0>(TileShape{}), size<1>(TileShape{})>(state, epoch, output, packet_scratch);
#endif
    }
};

#endif

// AllGather owns the vector output layout and terminal reduction policy.
// Native GEMM and ReduceScatter keep their original epilogue implementation.
template <class Base> struct AllGatherEpilogue : Base {
    using Element = typename Base::ElementOutput;
    using ElemTraits = typename Base::ElemTraits;
    using Base::kMmaM;
    using Base::kMmaN;
    using Base::kThreadsCol;
    using Base::kAccumPerThread;
    using Base::kMmasPerWarpM;
    using Base::kMmasPerWarpN;
    static constexpr bool IsAlignedN = Base::kIsAlignedN;
    static constexpr bool UsePackedStore = true;

    // Repack one tc02 16x16 output fragment with register shuffles.
    // Bounds are optional; the output and each stored group require 16-byte alignment.
    template <bool BoundRows = false, bool BoundCols = false>
    static __device__ __forceinline__ void store_vector(
            int row, int col, int lane, Element* output, int ldd,
            float const (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread],
            int max_row = 0, int max_col = 0) {
        static_assert(std::is_same_v<Element, cutlass::bfloat16_t> && (IsAlignedN || BoundCols) && UsePackedStore);
        static_assert(kMmaM == 16 && kMmaN == 16 && kThreadsCol == 4 && kAccumPerThread == 8);
        const int r = lane / 4, c = lane % 4;
        #pragma unroll
        for (int mi = 0; mi < kMmasPerWarpM; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < kMmasPerWarpN; ++ni) {
                const auto& v = accum[mi][ni];
                // Transpose four packed words across each four-lane row group.
                const uint32_t p0 = ElemTraits::cvt_pack(v[1], v[0]);
                const uint32_t p1 = ElemTraits::cvt_pack(v[3], v[2]);
                const uint32_t p2 = ElemTraits::cvt_pack(v[5], v[4]);
                const uint32_t p3 = ElemTraits::cvt_pack(v[7], v[6]);
                const bool odd = c & 1, high = c & 2;
                const uint32_t a = __shfl_xor_sync(0xffffffffu, odd ? p0 : p1, 1, 4);
                const uint32_t b = __shfl_xor_sync(0xffffffffu, odd ? p2 : p3, 1, 4);
                const uint32_t q0 = odd ? a : p0, q1 = odd ? p1 : a;
                const uint32_t q2 = odd ? b : p2, q3 = odd ? p3 : b;
                const uint32_t u = __shfl_xor_sync(0xffffffffu, high ? q0 : q2, 2, 4);
                const uint32_t w = __shfl_xor_sync(0xffffffffu, high ? q1 : q3, 2, 4);
                const auto packed = make_uint4(high ? u : q0, high ? w : q1, high ? q2 : u, high ? q3 : w);
                const int output_row = row + 16 * mi + r + 8 * odd;
                const int output_col = col + 16 * ni + 8 * high;
                auto* dst = output + int64_t(output_row) * ldd + output_col;
                if ((!BoundRows || output_row < max_row) && (!BoundCols || output_col + 7 < max_col))
                    __ppu_global_store_b32x4(dst, packed);
            }
        }
    }
};

template <class Native> struct AllGatherMath : Native {
    using Epilogue = AllGatherEpilogue<typename Native::Epilogue>;
    using WarpKReduce = GemmCommWarpKReduce<Native>;
};

enum class AgGemmRows { All, Local, Remote, Sibling, RemotePairs };

template <int M, int N, int K, int BM, int BN, int BK, int WM, int WN, int WK, int Stages, int World, int ChunkRows,
          bool WaitData, int ScheduleN = N, int ColumnOffset = 0, typename BlockSync = mainloop::Bf16GemmCommBlockSync,
          bool DedicatedAiuProducer = false, AgGemmRows Rows = AgGemmRows::All, int PrefetchedBStages = 0, bool LocalFirst = false, bool DeferredRetire = false, bool VectorStore = false>
struct Bf16AGGemm {
    using Tag = std::integral_constant<GemmType, GemmType::Normal>;
    using Native = AllGatherMath<BF16GemmCuteFreeKernel<BM, BN, BK, WM, WN, WK, Stages, true, true, ScheduleN % BN == 0, true, Tag,
                                          cutlass::bfloat16_t, (M <= BM ? 3 : 1)>>;
    using Mainloop = mainloop::Bf16GemmCommMainloop<cutlass::bfloat16_t, typename Native::G2SAtomA, typename Native::G2SAtomB,
                                        typename Native::S2RAtomA, typename Native::S2RAtomB, typename Native::MmaAtom,
                                        BM, BN, BK, WM, WN, WK, Stages, true, true, BlockSync, DedicatedAiuProducer, PrefetchedBStages>;
    using Element = cutlass::bfloat16_t;
    using Params = AgGemmParams;
    static constexpr int MaxThreadsPerBlock = Native::MaxThreadsPerBlock;
    static constexpr int LM = M / World;
    static constexpr int ScheduleM =
        Rows == AgGemmRows::Local || Rows == AgGemmRows::Sibling ? LM :
        Rows == AgGemmRows::RemotePairs ? M - 2 * LM :
        Rows == AgGemmRows::Remote ? M - LM : M;
    static constexpr int MT = (ScheduleM + BM - 1) / BM, NT = (ScheduleN + BN - 1) / BN;
    static constexpr Bf16AgRankTailLayout RankTail{M, N, K, World, BM, BN, WM, WN, BK, WK};
    // Full tiles stay within one rank. Strided views fold rank tails without
    // an extra gather or output-scatter kernel.
    static constexpr bool FoldRankTails = Rows == AgGemmRows::All && WaitData && LocalFirst &&
        ScheduleN == N && ColumnOffset == 0 && LM >= BM &&
        (LM % BM == 1 || (RankTail.compact && !DedicatedAiuProducer)) && World <= BM &&
        int64_t(LM) * K <= INT32_MAX && int64_t(LM) * N <= INT32_MAX;
    static constexpr int FullTilesPerRank = LM / BM, FullRowsPerRank = FullTilesPerRank * BM;
    static constexpr bool SmallFoldedTail = FoldRankTails && RankTail.compact && !DedicatedAiuProducer;
    static constexpr int TailBM = SmallFoldedTail ? RankTail.block_m : BM;
    static constexpr int TailWM = SmallFoldedTail ? 16 : WM;
    static constexpr int TailWN = SmallFoldedTail ? RankTail.warp_n : WN;
    using TailNative = BF16GemmCuteFreeKernel<TailBM, BN, BK, TailWM, TailWN, BK, Stages,
        true, true, ScheduleN % BN == 0, true, Tag, cutlass::bfloat16_t, 1>;
    using TailMainloop = mainloop::Bf16GemmCommMainloop<cutlass::bfloat16_t,
        typename TailNative::G2SAtomA, typename TailNative::G2SAtomB,
        typename TailNative::S2RAtomA, typename TailNative::S2RAtomB, typename TailNative::MmaAtom,
        TailBM, BN, BK, TailWM, TailWN, BK, Stages, true, true, BlockSync, false, PrefetchedBStages>;
    static __device__ __forceinline__ typename TailMainloop::Params tail_params(const typename Mainloop::Params& p) {
        return {p.ptr_A, p.ptr_B, p.M, p.N, p.K, p.lda, p.ldb};
    }

    static_assert(Rows == AgGemmRows::All ||
                  (Rows == AgGemmRows::RemotePairs ? World % 2 == 0 && BM == 2 * LM : LM % BM == 0));
    struct LastTileLayout {
        int block_m = BM, warp_n = WN;
        bool enabled = false;
        constexpr LastTileLayout() {
            constexpr int remainder = M % BM;
            constexpr int warps = Native::kWarpsMN;
            if (!remainder || WK != BK || FoldRankTails || DedicatedAiuProducer ||
                Rows != AgGemmRows::All || ScheduleN != N || ColumnOffset != 0) return;
            for (int row_warps = 1; row_warps <= warps; ++row_warps) {
                if (16 * row_warps < remainder || warps % row_warps) continue;
                const int column_warps = warps / row_warps;
                if (BN % (16 * column_warps)) continue;
                const int columns = BN / column_warps;
                if (columns > 128 || 16 * row_warps >= BM) continue;
                block_m = 16 * row_warps;
                warp_n = columns;
                enabled = true;
                break;
            }
        }
    };
    static constexpr LastTileLayout LastTile{};
    static constexpr int LastRow = M / BM * BM;
    using LastNative = AllGatherMath<BF16GemmCuteFreeKernel<LastTile.block_m, BN, BK,
        (LastTile.enabled ? 16 : WM), LastTile.warp_n, WK, Stages, true, true,
        ScheduleN % BN == 0, true, Tag, cutlass::bfloat16_t, (M <= BM ? 3 : 1)>>;
    using LastMainloop = mainloop::Bf16GemmCommMainloop<cutlass::bfloat16_t,
        typename LastNative::G2SAtomA, typename LastNative::G2SAtomB,
        typename LastNative::S2RAtomA, typename LastNative::S2RAtomB, typename LastNative::MmaAtom,
        LastTile.block_m, BN, BK, (LastTile.enabled ? 16 : WM), LastTile.warp_n, WK, Stages,
        true, true, BlockSync, false, PrefetchedBStages>;
    static __device__ __forceinline__ typename LastMainloop::Params last_params(const typename Mainloop::Params& p) {
        return {p.ptr_A, p.ptr_B, p.M, p.N, p.K, p.lda, p.ldb};
    }
    static __device__ __forceinline__ void issue_tile_weights(
            char* smem, int warp, const typename Mainloop::Params& p, int col, int row) {
        if constexpr (LastTile.enabled) {
            if (row == LastRow) {
                LastMainloop::issue_weight_prologue(smem, warp, last_params(p), col);
                return;
            }
        }
        Mainloop::issue_weight_prologue(smem, warp, p, col);
    }
    static __device__ __forceinline__ void issue_tile_stage0(
            char* smem, int warp, const typename Mainloop::Params& p, int input_row, int col, int row) {
        if constexpr (LastTile.enabled) {
            if (row == LastRow) {
                LastMainloop::issue_prologue_stage0(smem, warp, last_params(p), input_row, col);
                return;
            }
        }
        Mainloop::issue_prologue_stage0(smem, warp, p, input_row, col);
    }

    static constexpr bool InlineRetire = WaitData && !DeferredRetire && Rows == AgGemmRows::All;

    __device__ __forceinline__ int swizzle_m(int row, int rank) {
        if constexpr (LM % BM == 0) {
            constexpr int LT = LM / BM, RequestedCT = ChunkRows / BM > 0 ? ChunkRows / BM : 1;
            constexpr int CT = RequestedCT < LT ? RequestedCT : LT;
            if constexpr (LT % CT == 0) {
                if (row < LT)
                    return rank * LT + row;
                const int u = row - LT, chunk = u / ((World - 1) * CT), within = u % ((World - 1) * CT);
                return ((rank + 1 + within / CT) % World) * LT + chunk * CT + within % CT;
            }
            return (row + rank * LT) % MT;
        }
        return row;
    }

    __device__ __forceinline__ void operator()(const Params &p, char *smem, int first = -1, int stride = 0) {
        const auto peers = reinterpret_cast<const int64_t *>(p.state[0]);
        const auto flag_peers = reinterpret_cast<const int64_t *>(p.state[1]);
        auto flags = reinterpret_cast<const int *>(flag_peers[p.rank]);
        auto gathered = reinterpret_cast<const Element *>(peers[p.rank]);
        const int epoch = int(*reinterpret_cast<const unsigned long long *>(p.state[2]));
        const int ready_epoch = DeferredRetire ? 1 : epoch;
        if constexpr (InlineRetire) {
            if (blockIdx.x == 0 && threadIdx.x == 0)
                reinterpret_cast<unsigned long long *>(p.state[2])[1] =
                    (reinterpret_cast<unsigned long long *>(p.state[2])[1] & 0xffffffff00000000ULL) |
                    uint64_t(gridDim.x);
        }
        const int capacity = int(p.state[4]), lane = threadIdx.x % 32;
        const int warp = __shfl_sync(0xffffffffu, int(threadIdx.x / 32), 0);
        const int math_warp = warp - (DedicatedAiuProducer ? 1 : 0);
        const int warp_mn = (DedicatedAiuProducer && warp == 0) ? 0 : math_warp % Native::kWarpsMN;
        const int warp_k = (DedicatedAiuProducer && warp == 0) ? 1 : math_warp / Native::kWarpsMN;
        const int warp_row = warp_mn / Native::kWarpsN, warp_col = warp_mn % Native::kWarpsN;
        // A small column grid with many long-K remote owners benefits from
        // completing each ready owner before moving to the next one.
        constexpr bool RankColumns = LocalFirst && Rows == AgGemmRows::All && LM == BM && ChunkRows < BM &&
            World - 1 >= Stages && NT <= 2 * World && K / BK > Native::kWarpsMN * Stages;
        DenseGemmScheduler<BM, BN, RankColumns ? 1 : 2> scheduler{
            DenseGemmTileSchedulerArguments{ScheduleM, ScheduleN, K}};
        auto prepare_tile = [&](int index, int &row, int &col, typename Mainloop::Params &ml) {
            uint32_t mr = 0, nr = 0;
            int scheduled = index;
            if constexpr (LocalFirst && Rows == AgGemmRows::All && (LM % BM == 0 || FoldRankTails)) {
                constexpr int LocalTilesM = LM / BM;
                constexpr int LocalTiles = LocalTilesM * NT;
                if (scheduled < LocalTiles) {
                    scheduler.get_swizzled_block_idx(LocalTilesM, scheduled, mr, nr);
                } else {
                    scheduler.get_swizzled_block_idx(MT - LocalTilesM, scheduled - LocalTiles, mr, nr);
                    mr += LocalTilesM;
                }
            } else {
                scheduler.get_swizzled_block_idx(MT, scheduled, mr, nr);
            }
            if constexpr (Rows == AgGemmRows::Local) {
                row = p.rank * LM + int(mr) * BM;
            } else if constexpr (Rows == AgGemmRows::Sibling) {
                row = (p.rank ^ 1) * LM + int(mr) * BM;
            } else if constexpr (Rows == AgGemmRows::RemotePairs) {
                row = ((p.rank / 2 + 1 + int(mr)) % (World / 2)) * BM;
            } else if constexpr (Rows == AgGemmRows::Remote) {
                constexpr int TilesPerRank = LM / BM;
                const int source = (p.rank + 1 + int(mr) / TilesPerRank) % World;
                row = source * LM + (int(mr) % TilesPerRank) * BM;
            } else if constexpr (FoldRankTails) {
                row = int(mr) == World * FullTilesPerRank ? FullRowsPerRank :
                    ((p.rank + int(mr) / FullTilesPerRank) % World) * LM +
                    (int(mr) % FullTilesPerRank) * BM;
            } else {
                row = swizzle_m(int(mr), p.rank) * BM;
            }
            col = int(nr) * BN + ColumnOffset;
            const bool own = row >= p.rank * LM && row + BM <= (p.rank + 1) * LM;
            ml = typename Mainloop::Params{own ? static_cast<const Element *>(p.input) : gathered,
                                           static_cast<const Element *>(p.weight),
                                           own ? LM : M,
                                           N,
                                           K,
                                           K,
                                           K};
            if constexpr (FoldRankTails) {
                if (row == FullRowsPerRank)
                    ml = typename Mainloop::Params{gathered + FullRowsPerRank * K,
                        static_cast<const Element *>(p.weight), World, N, K, LM * K, K};
            }
            if constexpr (SmallFoldedTail) {
                if (row == FullRowsPerRank)
                    TailMainloop::issue_weight_prologue(smem, warp, tail_params(ml), col);
                else
                    issue_tile_weights(smem, warp, ml, col, row);
            } else {
                issue_tile_weights(smem, warp, ml, col, row);
            }
            if constexpr (WaitData) {
                if constexpr (FoldRankTails) {
                    if (warp == 0) {
                        if (row == FullRowsPerRank) {
                            for (int source = 0; source < World; ++source)
                                if (source != p.rank)
                                    for (int chunk = FullRowsPerRank / ChunkRows; chunk <= (LM - 1) / ChunkRows; ++chunk)
                                        ag_wait<100>(flags + (source * capacity + chunk) * 32, ready_epoch);
                        } else if (!own) {
                            const int source = row / LM, local = row % LM;
                            for (int chunk = local / ChunkRows; chunk <= (local + BM - 1) / ChunkRows; ++chunk)
                                ag_wait<100>(flags + (source * capacity + chunk) * 32, ready_epoch);
                        }
                    }
                } else if (!own && warp == 0) {
                    const int last = min(row + BM, M);
                    for (int source = row / LM; source <= (last - 1) / LM; ++source) {
                        if (source == p.rank)
                            continue;
                        const int begin = max(row - source * LM, 0) / ChunkRows;
                        const int end = (min(last - source * LM, LM) - 1) / ChunkRows;
                        for (int chunk = begin; chunk <= end; ++chunk)
                            ag_wait<100>(flags + (source * capacity + chunk) * 32, ready_epoch);
                    }
                }
            }
            // Only warp0 issues AIU loads. Other warps join its native first
            // mainloop barrier before reading SMEM; no extra barrier is needed.
            const int input_row = FoldRankTails && row == FullRowsPerRank ? 0 : own ? row - p.rank * LM : row;
            if constexpr (SmallFoldedTail) {
                if (row == FullRowsPerRank)
                    TailMainloop::issue_prologue_stage0(smem, warp, tail_params(ml), 0, col);
                else
                    issue_tile_stage0(smem, warp, ml, input_row, col, row);
            } else {
                issue_tile_stage0(smem, warp, ml, input_row, col, row);
            }
        };
        int tile = first >= 0 ? first : int(blockIdx.x), row = 0, col = 0;
        const int grid_stride = stride > 0 ? stride : int(gridDim.x);
        typename Mainloop::Params ml{};
        if (tile < MT * NT)
            prepare_tile(tile, row, col, ml);
        while (tile < MT * NT) {
            if constexpr (SmallFoldedTail) {
                if (row == FullRowsPerRank) {
                    const int tm = warp / TailNative::kWarpsN;
                    const int tn = warp % TailNative::kWarpsN;
#pragma unroll 1
                    for (int tail = 0; tail < RankTail.rows; ++tail) {
                        auto view = tail_params(ml);
                        view.ptr_A += tail * K;
                        if (tail) {
                            TailMainloop::issue_weight_prologue(smem, warp, view, col);
                            TailMainloop::issue_prologue_stage0(smem, warp, view, 0, col);
                        }
                        float tail_acc[TailNative::kMmasPerWarpM][TailNative::kMmasPerWarpN][8] = {};
                        TailMainloop::run(view, smem, warp, tm, tn, 0, 0, col, tail_acc);
                        TailNative::WarpKReduce::run(tail_acc, reinterpret_cast<float*>(smem), warp, 0, lane);
                        TailNative::Epilogue::store(0, col, tm, tn, lane,
                            static_cast<Element*>(p.output) + (FullRowsPerRank + tail) * N,
                            LM * N, World, N, tail_acc);
                        __syncthreads();
                    }
                    tile += grid_stride;
                    if (tile < MT * NT)
                        prepare_tile(tile, row, col, ml);
                    continue;
                }
            }
            if constexpr (LastTile.enabled) {
                if (row == LastRow) {
                    const int tail_row = warp_mn / LastNative::kWarpsN;
                    const int tail_col = warp_mn % LastNative::kWarpsN;
                    float tail_acc[LastNative::kMmasPerWarpM][LastNative::kMmasPerWarpN][8] = {};
                    LastMainloop::run(last_params(ml), smem, warp, tail_row, tail_col, warp_k, row, col, tail_acc);
                    LastNative::WarpKReduce::run(tail_acc, reinterpret_cast<float*>(smem), warp_mn, warp_k, lane);
                    const int next = tile + grid_stride;
                    int next_row = 0, next_col = 0;
                    typename Mainloop::Params next_ml{};
                    if (next < MT * NT) prepare_tile(next, next_row, next_col, next_ml);
                    if constexpr (VectorStore) {
                        LastNative::Epilogue::template store_vector<true, ScheduleN % BN != 0>(
                            row + tail_row * 16, col + tail_col * LastTile.warp_n, lane,
                            static_cast<Element*>(p.output), N, tail_acc, M, N);
                    } else if (warp_k == 0) {
                        LastNative::Epilogue::store(row, col, tail_row, tail_col, lane,
                            static_cast<Element*>(p.output), N, M, N, tail_acc);
                    }
                    tile = next;
                    row = next_row;
                    col = next_col;
                    ml = next_ml;
                    continue;
                }
            }
            const bool own = row >= p.rank * LM && row + BM <= (p.rank + 1) * LM;
            float acc[Native::kMmasPerWarpM][Native::kMmasPerWarpN][8] = {};
            const int input_row = FoldRankTails && row == FullRowsPerRank ? 0 : own ? row - p.rank * LM : row;
            Mainloop::run(ml, smem, warp, warp_row, warp_col, warp_k, input_row, col, acc);
            Native::WarpKReduce::run(acc, reinterpret_cast<float *>(smem), warp_mn, warp_k, lane);
            const int next = tile + grid_stride;
            int next_row = 0, next_col = 0;
            typename Mainloop::Params next_ml{};
            // The completed mainloop has released input SMEM. Its next AIU
            // stage0 can overlap the current register-only output epilogue.
            if (next < MT * NT)
                prepare_tile(next, next_row, next_col, next_ml);
            if constexpr (VectorStore) {
                static_assert(WaitData && Rows == AgGemmRows::All && WK == BK && N % 8 == 0);
                if constexpr (FoldRankTails) {
                    if (row == FullRowsPerRank) {
                        Native::Epilogue::store(0, col, warp_row, warp_col, lane,
                            static_cast<Element*>(p.output) + FullRowsPerRank * N, LM * N, World, N, acc);
                    } else {
                        Native::Epilogue::template store_vector<false, ScheduleN % BN != 0>(
                            row + warp_row * WM, col + warp_col * WN, lane,
                            static_cast<Element*>(p.output), N, acc, M, N);
                    }
                } else {
                    Native::Epilogue::template store_vector<M % BM != 0, ScheduleN % BN != 0>(
                        row + warp_row * WM, col + warp_col * WN, lane,
                        static_cast<Element*>(p.output), N, acc, M, N);
                }
            } else if (warp_k == 0) {
                if constexpr (FoldRankTails) {
                    if (row == FullRowsPerRank)
                        Native::Epilogue::store(0, col, warp_row, warp_col, lane,
                            static_cast<Element*>(p.output) + FullRowsPerRank * N, LM * N, World, N, acc);
                    else
                        Native::Epilogue::store(row, col, warp_row, warp_col, lane,
                            static_cast<Element*>(p.output), N, M, N, acc);
                } else {
                    Native::Epilogue::store(row, col, warp_row, warp_col, lane, static_cast<Element*>(p.output), N, M, N, acc);
                }
            }
            tile = next;
            row = next_row;
            col = next_col;
            ml = next_ml;
        }
        if constexpr (InlineRetire) {
            // All AIU reads have drained through the native mainloop. Join the
            // block before releasing this CTA's reader grant to every writer.
            __syncthreads();
            __threadfence_system();
            if (threadIdx.x < World) {
                auto done = reinterpret_cast<int *>(flag_peers[threadIdx.x]) +
                    (World * capacity + 1 + p.rank *
                        int(reinterpret_cast<const unsigned long long *>(p.state[2])[1] >> 32)) * 32 + blockIdx.x;
                asm volatile("ppu.st.release.sys.u32 [%0],%1;" ::"l"(done), "r"(epoch) : "memory");
            }
            __threadfence_system();
        }
    }
};

// The CE consumer follows one readiness-aware native GEMM schedule. All
// geometry and publication decisions are made by the host resource planner.
template <int M, int N, int K, int BM, int BN, int BK, int WM, int WN, int WK, int Stages, int World, int ChunkRows,
          bool WaitData, bool LocalFirst = false, bool DeferredRetire = false, bool VectorStore = false, int Sms = 1>
struct AgGemm {
    // Prefetch B while a complete M tile or narrow rank window waits on CE.
    static constexpr int WeightStages = WaitData && DeferredRetire && M <= BM && K / BK >= Stages
        ? (Stages > 2 ? 2 : 1) : WaitData && DeferredRetire && N <= 2 * BN &&
        (M / World) / BM >= Stages && K / BK >= 4 * Stages
        ? (Stages < 2 ? Stages : 2) : 0;
    using Ordinary = Bf16AGGemm<M, N, K, BM, BN, BK, WM, WN, WK, Stages, World, ChunkRows, WaitData,
        N, 0, mainloop::Bf16GemmCommBlockSync, false, AgGemmRows::All, WeightStages, LocalFirst, DeferredRetire, VectorStore>;
    using Params = typename Ordinary::Params;
    static constexpr int MaxThreadsPerBlock = Ordinary::MaxThreadsPerBlock;
    static constexpr int LM = M / World;
    static constexpr Bf16AgWaveLayout Layout{M, N, K, World, Sms, BM, BN, BK, WM, WN, WK, Stages, VectorStore};
    static constexpr int PrefixBN = Layout.prefix_bn, PrefixN = Layout.prefix_n;
    static constexpr int TailBN = Layout.tail_bn, PairBN = Layout.pair_bn, SiblingBN = Layout.sibling_bn;
    // A local CU wave covers every column while independent CEs progress.
    // The remaining CUs consume complete remote rank pairs and the sibling.
    static constexpr bool RankWave = WaitData && DeferredRetire && Layout.enabled;

    __device__ void operator()(const Params& p, char* smem) {
        if constexpr (!RankWave) {
            Ordinary{}(p, smem);
        } else if constexpr (Layout.split_owner) {
            using Local = Bf16AGGemm<M, N, K, BM, Layout.owner_bn, BK, WM, Layout.owner_bn / 4,
                WK, Stages, World, ChunkRows, false, N, 0, mainloop::Bf16GemmCommBlockSync,
                false, AgGemmRows::Local>;
            using Remote = Bf16AGGemm<M, N, K, BM, BN, BK, WM, WN, WK, Stages, World, ChunkRows,
                true, N, 0, mainloop::Bf16GemmCommBlockSync, false, AgGemmRows::Remote,
                0, false, DeferredRetire>;
            static_assert(Local::MaxThreadsPerBlock == MaxThreadsPerBlock);
            // A mostly full local wave pipelines directly into its remote
            // tasks. A small local wave lets every CU start remote work.
            constexpr bool OffsetRemote = 2 * Local::NT >= Sms;
            if constexpr (OffsetRemote) {
                constexpr int Tasks = Local::NT + Remote::MT * Remote::NT;
                int tile = int(blockIdx.x);
                if (tile < Local::NT) {
                    Local{}(p, smem, tile, Tasks);
                    __syncthreads();
                    tile += int(gridDim.x);
                }
                Remote{}(p, smem, tile - Local::NT);
            } else {
                Local{}(p, smem);
                __syncthreads();
                Remote{}(p, smem);
            }
        } else {
            using Prefix = Bf16AGGemm<M, N, K, LM, PrefixBN, BK,
                PrefixBN == 32 ? LM / 8 : LM / 4, PrefixBN == 32 ? 16 : PrefixBN / 4,
                WK, Stages, World, ChunkRows, false, PrefixN, 0, mainloop::Bf16GemmCommBlockSync,
                false, AgGemmRows::Local>;
            using Tail = Bf16AGGemm<M, N, K, LM, TailBN, BK,
                TailBN == 32 ? LM / 8 : LM / 4, TailBN == 32 ? 16 : TailBN / 4,
                WK, Stages, World, ChunkRows, false, N - PrefixN, PrefixN,
                mainloop::Bf16GemmCommBlockSync, false, AgGemmRows::Local>;
            using Pair = Bf16AGGemm<M, N, K, BM, PairBN, BK, WM, PairBN / 4, WK,
                Stages, World, ChunkRows, true, N, 0, mainloop::Bf16GemmCommBlockSync,
                false, AgGemmRows::RemotePairs, 0, false, DeferredRetire>;
            using Sibling = Bf16AGGemm<M, N, K, LM, SiblingBN, BK, LM / 4, SiblingBN / 4,
                WK, Stages, World, ChunkRows, true, N, 0, mainloop::Bf16GemmCommBlockSync,
                false, AgGemmRows::Sibling, 0, false, DeferredRetire>;
            static_assert(Prefix::MaxThreadsPerBlock == MaxThreadsPerBlock &&
                Tail::MaxThreadsPerBlock == MaxThreadsPerBlock && Pair::MaxThreadsPerBlock == MaxThreadsPerBlock &&
                Sibling::MaxThreadsPerBlock == MaxThreadsPerBlock);
            constexpr int LocalTiles = Prefix::NT + Tail::NT;
            constexpr int Tasks = LocalTiles + Pair::MT * Pair::NT + Sibling::NT;
            for (int tile = int(blockIdx.x); tile < Tasks; tile += int(gridDim.x)) {
                if (tile < Prefix::NT) Prefix{}(p, smem, tile, Tasks);
                else if (tile < LocalTiles) Tail{}(p, smem, tile - Prefix::NT, Tasks);
                else if (tile < LocalTiles + Pair::MT * Pair::NT) Pair{}(p, smem, tile - LocalTiles, Tasks);
                else Sibling{}(p, smem, tile - LocalTiles - Pair::MT * Pair::NT, Tasks);
                __syncthreads();
            }
        }
    }
};

template <int RankColumns, int BM, int BN, int BK, int Stages> struct RankMajorBf16Gemm {
    static_assert(RankColumns % BN == 0 && BN % 64 == 0);
    using Element = cutlass::bfloat16_t;
    using Tag = std::integral_constant<GemmType, GemmType::Normal>;
    using Base = BF16GemmCuteFreeKernel<BM, BN, BK, BM / 4, BN / 4, BK, Stages,
                                      true, true, true, true, Tag, Element>;

    struct Epilogue : Base::Epilogue {
        template <typename Accumulator>
        static __device__ void store(int row, int col, int warp_row, int warp_col, int lane, Element* output,
                                     int, int m, int, const Accumulator& accum) {
            auto* shard = output + int64_t(col / RankColumns) * m * RankColumns;
            Base::Epilogue::store(row, col % RankColumns, warp_row, warp_col, lane, shard, RankColumns, m, RankColumns, accum);
        }
    };

    using Kernel = kernel::GemmKernel<Element, typename Base::G2SAtomA, typename Base::G2SAtomB,
                                     typename Base::S2RAtomA, typename Base::S2RAtomB, typename Base::MmaAtom,
                                     Epilogue, BM, BN, BK, BM / 4, BN / 4, BK, Stages,
                                     true, true, Tag, false>;
};

template<int M, int N, int K>
struct ResidentTinyBf16Math {
    using E = cutlass::bfloat16_t;
    static constexpr int Threads = 32 * kTinyBf16Warps;
    static constexpr int TileM = tiny_bf16_rows(M);
    static constexpr int Parts = tiny_bf16_parts(M), PartK = K / Parts;
    static constexpr int SharedK = tiny_bf16_shared_k(M, K);
    static constexpr int Plane = SharedK * TileM, Vals = TileM * TileM / 32;

    static __device__ void stage(uint16_t* dst, const uint16_t* src, int source_rows = TileM) {
        constexpr int RowPacks = PartK / 8;
        const bool aligned = (reinterpret_cast<uintptr_t>(src) & 15u) == 0;
        auto* vector_dst = reinterpret_cast<uint4*>(dst);
        for (int i = threadIdx.x; i < TileM * RowPacks; i += Threads) {
            const auto* p = src + (Parts == 1 ? i * 8 : (i / RowPacks) * K + 8 * (i % RowPacks));
            const int dst = i + (SharedK - PartK) / 8 * (i / RowPacks);
            if (i / RowPacks >= source_rows) {
                vector_dst[dst] = make_uint4(0, 0, 0, 0);
            } else if (aligned) {
                vector_dst[dst] = __ldg(reinterpret_cast<const uint4*>(p));
            } else {
                vector_dst[dst] = make_uint4(p[0] | (uint32_t(p[1]) << 16), p[2] | (uint32_t(p[3]) << 16),
                                           p[4] | (uint32_t(p[5]) << 16), p[6] | (uint32_t(p[7]) << 16));
            }
        }
    }

    static __device__ void stage_weights(char* smem, const void* weight, int col, int part) {
        stage(reinterpret_cast<uint16_t*>(smem + 128), static_cast<const uint16_t*>(weight) + col * K + part * PartK);
    }

    static __device__ void run(char* smem, const E* gathered, E* out, int col, int warp, int lane,
                               int part, float* partials, unsigned* completed) {
        static_assert(0 < M && M <= 16 && K % 128 == 0 && N % TileM == 0);
        static_assert(tiny_bf16_counters_fit(M, N));
        auto* weights = reinterpret_cast<uint16_t*>(smem + 128);
        auto* activation = weights + Plane;
        stage(activation, reinterpret_cast<const uint16_t*>(gathered) + part * PartK, M);
        __syncthreads();

        const int row = lane / 4, word = lane % 4;
        const auto* a = reinterpret_cast<const uint32_t*>(activation + row * SharedK);
        const auto* b = reinterpret_cast<const uint32_t*>(weights + row * SharedK);
        constexpr int WarpSteps = (PartK / kTinyBf16K + kTinyBf16Warps - 1) / kTinyBf16Warps;
        const int begin = warp * WarpSteps * 8, end = min(PartK / 2, begin + WarpSteps * 8);
        float c[8] = {};
        for (int k = begin + word; k < end; k += 8) {
            const uint32_t a1 = TileM == 16 ? a[k + 4 * SharedK] : 0;
            const uint32_t a3 = TileM == 16 ? a[k + 4 + 4 * SharedK] : 0;
            const uint32_t b2 = TileM == 16 ? b[k + 4 * SharedK] : 0;
            const uint32_t b3 = TileM == 16 ? b[k + 4 + 4 * SharedK] : 0;
            cute::PPU0015_16x16x16_F32BF16BF16F32_TN::fma(
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], a[k], a1, a[k + 4], a3, b[k], b[k + 4], b2, b3,
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
        }
        auto* reduced = reinterpret_cast<float*>(activation + Plane);
        if constexpr (TileM == 8) {
            reinterpret_cast<float2*>(reduced)[warp * 32 + lane] = make_float2(c[0], c[1]);
        } else {
#pragma unroll
            for (int v = 0; v < Vals; ++v) {
                const int r = row + 8 * ((v / 2) % 2), n = 2 * word + v % 2 + 8 * (v / 4);
                reduced[warp * TileM * TileM + r * TileM + n] = c[v];
            }
        }
        __syncthreads();
        if constexpr (Parts == 1) {
            if (warp == 0 && row < M) {
                float x = 0, y = 0;
#pragma unroll
                for (int w = 0; w < kTinyBf16Warps; ++w) {
                    const auto values = reinterpret_cast<const float2*>(reduced)[w * 32 + lane];
                    x += values.x;
                    y += values.y;
                }
                out[row * N + col + 2 * word] = E(x);
                out[row * N + col + 2 * word + 1] = E(y);
            }
        } else {
            const int tid = threadIdx.x, item = (tid / TileM) * N + col + tid % TileM;
            if (tid < M * TileM) {
                float sum = 0;
#pragma unroll
                for (int w = 0; w < kTinyBf16Warps; ++w)
                    sum += reduced[w * TileM * TileM + tid];
                partials[part * M * N + item] = sum;
                __threadfence();
            }
            __syncthreads();
            auto* last = reinterpret_cast<bool*>(smem);
            if (threadIdx.x == 0)
                *last = (atomicAdd(completed + col / TileM, 1u) % Parts) == Parts - 1;
            __syncthreads();
            if (*last && tid < M * TileM) {
                const auto* values = static_cast<const volatile float*>(partials);
                out[item] = E(values[item] + values[M * N + item]);
            }
        }
    }
};

template <int M, int N, int K, int World, int BM, int BN, int WM, int WN, int Stages, int CopyCtas, int WeightStages,
          int CuBudget, int BlockK = 64, bool VectorStore = false, int PersistentGrid = 0,
          int WK = resident_bf16_warp_k((BM / WM) * (BN / WN), BlockK, WM, WN)>
struct ResidentSerialAgGemm {
    using Params = AgGemmParams;
    using E = cutlass::bfloat16_t;
    static constexpr int LM = M / World;
    static constexpr bool Tiny = BlockK == kTinyBf16K;
    static constexpr int ColumnTiles = (N + BN - 1) / BN;
    static constexpr int Parts = Tiny ? tiny_bf16_parts(M) : 1;
    static constexpr int RowTiles = (M + BM - 1) / BM;
    static constexpr int Grid = PersistentGrid > 0 ? PersistentGrid : RowTiles * ColumnTiles * Parts;
    static_assert(PersistentGrid == 0 || !Tiny);
    using TinyMath = ResidentTinyBf16Math<M, N, K>;
    using Math = Bf16AGGemm<M, N, K, BM, Tiny ? 16 : BN, Tiny ? 64 : BlockK, WM, WN,
                            Tiny ? 64 : WK, Stages, World, LM, false,
                            N, 0, mainloop::Bf16GemmCommBlockSync, false, AgGemmRows::All, WeightStages>;
    using Native = typename Math::Native;
    using Mainloop = typename Math::Mainloop;
    static constexpr int Threads = Tiny ? 32 * kTinyBf16Warps : Native::MaxThreadsPerBlock;
    // One resident wave aggregates producer completion. A persistent grid
    // publishes directly so its math waves do not contend on that counter.
    // Tiny split-K reserves the counter line for output completions.
    static constexpr bool IndividualFlags = Tiny || PersistentGrid > 0;
    static constexpr bool CooperativeReady = !Tiny && (Native::kWarpsK > 1 || RowTiles == 1);

    static_assert(Grid + (Tiny ? CopyCtas : 0) <= 2 * CuBudget &&
                  CopyCtas > 0 && CopyCtas <= Grid && LM * K * 2 % 512 == 0);
    static_assert(!Tiny || ((0 < M && M <= 16) && RowTiles == 1 && BN == tiny_bf16_rows(M) && WeightStages == 0));

    static __device__ __forceinline__ void drain_flags() {
        // Payloads are fenced before publishing these release stores.
        __ppu_wait_remote_vstcnt(0);
        __ppu_wait_vstcnt(0);
    }

    static __device__ __forceinline__ void drain_writes() {
        drain_flags();
        asm volatile("fence.acq_rel.sys;" ::: "memory");
    }

    static __device__ __forceinline__ void publish(int *flag, uint32_t epoch) {
        asm volatile("ppu.st.release.sys.u32 [%0],%1;" :: "l"(flag), "r"(epoch) : "memory");
    }

    static __device__ void wait_flags(const int *flags, int flag_stride, int skip, uint32_t epoch) {
        const int lane = threadIdx.x % 32;
        unsigned pending;
        do {
            uint32_t value = epoch;
            if (lane < World && lane != skip)
                asm volatile("ppu.ld.acquire.sys.u32 %0,[%1];" : "=r"(value)
                             : "l"(flags + lane * flag_stride) : "memory");
            pending = __ballot_sync(0xffffffffu, int32_t(value - epoch) < 0);
            if (pending)
                asm volatile("ppu.nanosleep.u32 %0;" :: "r"(100));
        } while (pending);
    }

    static __device__ void wait_rows(const int* flags, int capacity, uint32_t epoch, int row) {
        const int lane = threadIdx.x % 32;
        const int first = row / LM;
        const int count = (min(M, row + BM) - 1) / LM - first + 1;
        const int jobs = count * (IndividualFlags ? CopyCtas : 1);
        for (int begin = CooperativeReady ? (threadIdx.x / 32) * 32 : 0;
             begin < jobs; begin += CooperativeReady ? Threads : 32) {
            const int job = begin + lane;
            unsigned pending;
            do {
                uint32_t value = epoch;
                if (job < jobs) {
                    const int source = first + (IndividualFlags ? job / CopyCtas : job);
                    const int producer = IndividualFlags ? job % CopyCtas : 0;
                    asm volatile("ppu.ld.acquire.sys.u32 %0,[%1];" : "=r"(value)
                                 : "l"(flags + source * capacity * 32 + producer) : "memory");
                }
                pending = __ballot_sync(0xffffffffu, int32_t(value - epoch) < 0);
                if (pending)
                    asm volatile("ppu.nanosleep.u32 %0;" :: "r"(100));
            } while (pending);
        }
    }

    static __device__ void fanout(const Params &p, const int64_t *peers, int64_t phase, int worker) {
        const int lane = threadIdx.x % 32;
        constexpr int Packs = LM * K * sizeof(E) / 512, WarpsPerCta = Threads / 32;
        const int first_pack = worker * WarpsPerCta + threadIdx.x / 32;
        const auto source = static_cast<const uint16_t *>(p.input);
        for (int pack = first_pack; pack < Packs; pack += CopyCtas * WarpsPerCta) {
            if ((reinterpret_cast<uintptr_t>(source) & 511u) == 0) {
                const uint4 data = __ppu_global_load_bulk_volatile_b32x4(source + pack * 256);
#pragma unroll
                for (int step = 0; step < World; ++step) {
                    const int peer = (p.rank + step) % World;
                    auto target = reinterpret_cast<uint32_t *>(peers[peer]) +
                        (phase + int64_t(p.rank) * LM * K) / 2 + pack * 128;
                    if (step == 0)
                        __ppu_global_store_bulk_volatile_b32x4(target, data);
                    else
                        __ppu_remote_store_bulk_volatile_b32x4(target, data);
                }
            } else {
                // A contiguous activation may start at a nonzero storage offset.
#pragma unroll
                for (int word = 0; word < 4; ++word) {
                    const int offset = pack * 128 + word * 32;
                    const uint32_t bits = uint32_t(source[2 * (offset + lane)]) |
                        (uint32_t(source[2 * (offset + lane) + 1]) << 16);
#pragma unroll
                    for (int step = 0; step < World; ++step) {
                        const int peer = (p.rank + step) % World;
                        auto target = reinterpret_cast<uint32_t *>(peers[peer]) +
                            (phase + int64_t(p.rank) * LM * K) / 2 + offset;
                        if (step == 0)
                            target[lane] = bits;
                        else
                            __ppu_remote_store_bulk_b32(target, bits);
                    }
                }
            }
        }
    }

    __device__ void operator()(const Params &p, char *smem, float* partials = nullptr) {
        const auto peers = reinterpret_cast<const int64_t *>(p.state[0]);
        const auto flag_peers = reinterpret_cast<const int64_t *>(p.state[1]);
        const auto flags = reinterpret_cast<int *>(flag_peers[p.rank]);
        const int capacity = int(p.state[4]), tid = threadIdx.x, lane = tid % 32;
        const int count_offset = World * capacity * 32, done_offset = count_offset + kTinyBf16Counters;
        const int worker = int(blockIdx.x) - (Tiny ? Grid : Grid - CopyCtas);
        auto ticket = reinterpret_cast<uint64_t *>(p.state[2]) + blockIdx.x;
        auto shared_ticket = reinterpret_cast<volatile uint64_t *>(smem);
        if (tid == 0) {
            const uint64_t next = *ticket + 1;
            *ticket = next;
            *shared_ticket = next;
        }
        __syncthreads();
        const uint64_t iteration = *shared_ticket;
        const uint32_t epoch = uint32_t(iteration);
        const int64_t phase = int64_t((iteration - 1) & 1u) * M * K;

        const auto gathered = reinterpret_cast<const E *>(peers[p.rank]) + phase;
        const typename Mainloop::Params ml{gathered, static_cast<const E *>(p.weight), M, N, K, K, K};
        const int index = int(blockIdx.x);
        const int row = RowTiles == 1 ? 0 : (index / ColumnTiles) * BM;
        const int col = (RowTiles == 1 && Parts == 1 ? index : index % ColumnTiles) * BN;
        const int part = Parts == 1 ? 0 : int(blockIdx.x) / ColumnTiles;
        const int warp = __shfl_sync(0xffffffffu, tid / 32, 0);
        if constexpr (Tiny) {
            if (worker < 0)
                TinyMath::stage_weights(smem, p.weight, col, part);
        } else {
            Mainloop::issue_weight_prologue(smem, warp, ml, col);
        }

        // The preceding call to this plan has finished on the caller stream.
        if (blockIdx.x == 0 && iteration > 1 && tid < 32) {
            if (lane < World && lane != p.rank)
                publish(reinterpret_cast<int *>(flag_peers[lane]) + done_offset + p.rank * 32, epoch - 1);
            __syncwarp();
            drain_flags();
        }
        // Copy CTAs join after reader-grant acquisition below. Other CTAs
        // join after readiness, before any shared operand is consumed.
        if (worker >= 0) {
            if (iteration > 2 && tid < 32)
                wait_flags(flags + done_offset, 32, p.rank, epoch - 2);
            __syncthreads();
            fanout(p, peers, phase, worker);
            drain_writes();
            __syncthreads();
            if (tid < 32) {
                if constexpr (IndividualFlags) {
                    // Each producer releases its own word after all its writes
                    // drain. Consumers acquire every word for the current epoch.
                    if (lane < World)
                        publish(reinterpret_cast<int *>(flag_peers[lane]) + p.rank * capacity * 32 + worker, epoch);
                    __syncwarp();
                    drain_flags();
                } else {
                    int last = 0;
                    if (lane == 0) {
                        auto count = reinterpret_cast<unsigned long long *>(flags + count_offset);
                        last = atomicAdd(count, 1ULL) + 1ULL == iteration * CopyCtas;
                    }
                    last = __shfl_sync(0xffffffffu, last, 0);
                    if (last) {
                        if (lane < World)
                            publish(reinterpret_cast<int *>(flag_peers[lane]) + p.rank * capacity * 32, epoch);
                        __syncwarp();
                        drain_flags();
                    }
                }
            }
            if constexpr (Tiny)
                return;
        }

        if constexpr (PersistentGrid == 0) {
            if (CooperativeReady || tid < 32)
                wait_rows(flags, capacity, epoch, row);
            __syncthreads();
        }

        if constexpr (Tiny) {
            // Individual producer flags leave the aggregate counter line
            // available for this plan's split-K tile completions.
            auto* completed = reinterpret_cast<unsigned*>(flags + count_offset);
            TinyMath::run(smem, gathered, static_cast<E*>(p.output), col, warp, lane, part, partials, completed);
        } else {
            auto run_tile = [&](int tile_row, int tile_col) {
                const int warp_mn = warp % Native::kWarpsMN, warp_k = warp / Native::kWarpsMN;
                const int warp_row = warp_mn / Native::kWarpsN, warp_col = warp_mn % Native::kWarpsN;
                float acc[Native::kMmasPerWarpM][Native::kMmasPerWarpN][8] = {};
                Mainloop::issue_prologue_stage0(smem, warp, ml, tile_row, tile_col);
                Mainloop::run(ml, smem, warp, warp_row, warp_col, warp_k, tile_row, tile_col, acc);
                // Output stores consume registers. A persistent next tile
                // joins every reader before reusing shared memory below.
                Native::WarpKReduce::template run<false>(
                    acc, reinterpret_cast<float *>(smem), warp_mn, warp_k, lane);
                if constexpr (VectorStore) {
                    if (warp_k == 0)
                        Native::Epilogue::template store_vector<M % BM != 0, N % BN != 0>(
                            tile_row + warp_row * WM, tile_col + warp_col * WN, lane,
                            static_cast<E*>(p.output), N, acc, M, N);
                } else if (warp_k == 0) {
                    if ((reinterpret_cast<uintptr_t>(p.output) & 3u) == 0) {
                        Native::Epilogue::store(tile_row, tile_col, warp_row, warp_col, lane, static_cast<E*>(p.output), N, M, N, acc);
                    } else {
                        using ScalarEpilogue = epilogue::Epilogue<E, typename Native::Epilogue::CLayout,
                                                                  WM, WN, N % BN == 0, false>;
                        ScalarEpilogue::store(tile_row, tile_col, warp_row, warp_col, lane, static_cast<E*>(p.output), N, M, N, acc);
                    }
                }
            };
            if constexpr (PersistentGrid == 0) {
                run_tile(row, col);
            } else {
                for (int tile = index; tile < RowTiles * ColumnTiles; tile += Grid) {
                    const int next_row = (tile / ColumnTiles) * BM;
                    const int next_col = (tile % ColumnTiles) * BN;
                    if (tile != index) {
                        // Join all consumers before the next prologue reuses
                        // the shared stages, including arbitrary K tails.
                        __syncthreads();
                        Mainloop::issue_weight_prologue(smem, warp, ml, next_col);
                    }
                    if (CooperativeReady || tid < 32)
                        wait_rows(flags, capacity, epoch, next_row);
                    __syncthreads();
                    run_tile(next_row, next_col);
                }
            }
        }
    }
};

#endif
} // namespace deep_gemm::gemm_comm
