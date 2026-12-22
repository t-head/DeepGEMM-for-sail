#pragma once

#include <cstdint>
#include <type_traits>

#include <cutlass/arch/arch.h>
#include <cutlass/arch/memory_ppu.h>
#include <deep_gemm/cute_free/arch/ppu_common.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/cute_free/epilogue/shared_c_tile.cuh>

namespace deep_gemm {
namespace mainloop {

struct DefaultBlockSync {
  static __device__ __forceinline__ void sync() { __syncthreads(); }
  static __device__ __forceinline__ void join_input_stage() { sync(); }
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

template <typename Element,
          typename G2SAtomA, typename G2SAtomB,
          typename S2RAtomA, typename S2RAtomB,
          typename MmaAtom,
          int BLOCK_M, int BLOCK_N, int BLOCK_K,
          int WARP_M, int WARP_N, int WARP_K, int STAGES,
          bool DenseS2Opt, bool OverlapPrologue, class BlockSync = DefaultBlockSync,
          bool UseCPrefetchPipeline = false, typename COutput = Element,
          bool PrefetchCInPrologue = false, int UnrollLoadWarps = 0>
struct Mainloop {
  static_assert(!PrefetchCInPrologue || UseCPrefetchPipeline, "C prefill requires paired A/B stages");
  static constexpr bool kUnrollRing = UnrollLoadWarps != 0;
  static constexpr int kLoadWarps = kUnrollRing ? UnrollLoadWarps : 1;
  static_assert(!kUnrollRing || (!UseCPrefetchPipeline && !OverlapPrologue));
  static_assert(kLoadWarps <= (BLOCK_M / WARP_M) * (BLOCK_N / WARP_N));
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


  // Non-transposed operands split K into 128-byte swizzle planes.
  static constexpr int kSwzlW = BLOCK_K > 128 / sizeof(Element) ? 128 / sizeof(Element) : BLOCK_K;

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

  struct WarpCoord { int mn, k; };

  template <typename Atom, int MmaMN, int Count>
  static __device__ __forceinline__ void fragment_bases(
      Element const* stage, WarpCoord coord, arch::TsmBase (&bases)[Count]) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
    const arch::TsmCoord offset{Atom::mn_offset(coord.mn), coord.k / kSwzlW};
#else
    // A transposed warp can straddle planes, so include its origin in each MN coordinate.
    const int offset = Atom::k_offset(coord.k) + (Atom::kTrans ? 0 : Atom::mn_offset(coord.mn));
#endif
    const auto base = arch::smem_ptr_to_tsm_base(stage, offset);
    #pragma unroll
    for (int i = 0; i < Count; ++i)
      bases[i] = base + Atom::mn_offset((Atom::kTrans ? coord.mn : 0) + i * MmaMN);
  }

  // Only the with-C specialization rotates adjacent A/B slots so its
  // final live slot sits after a contiguous retired prefix.
  static __device__ __forceinline__ Element* a_slot(char* smem, int slot) {
    constexpr int stride = (UseCPrefetchPipeline ? BLOCK_M + BLOCK_N : BLOCK_M) * BLOCK_K;
    return reinterpret_cast<Element*>(smem) + slot * stride;
  }
  static __device__ __forceinline__ Element* b_slot(char* smem, int slot) {
    if constexpr (UseCPrefetchPipeline) return a_slot(smem, slot) + BLOCK_M * BLOCK_K;
    return reinterpret_cast<Element*>(smem) + STAGES * BLOCK_M * BLOCK_K + slot * BLOCK_N * BLOCK_K;
  }

  struct EmptyCPrefetchParams {};
  struct CPrefetchParams {
    COutput const* source;
    char* shared;
  };

  // C state exists only in the independent-C specialization. The original
  // A/B parameters and every no-C pipeline operation remain unchanged.
  struct Params {
    Element const* ptr_A;
    Element const* ptr_B;
    int M, N, K;
    int lda, ldb;
    cutlass::platform::conditional_t<UseCPrefetchPipeline, CPrefetchParams, EmptyCPrefetchParams> c;
  };

  // Preserve the single-warp predicate on the rolling path.
  static __device__ __forceinline__ bool loads_ab(int warp_id) {
    return kUnrollRing ? warp_id < kLoadWarps : warp_id == 0;
  }

  static __device__ __forceinline__ void load_ab(
      Element* a, Element* b, Params const& p, int m, int n, int k) {
    const auto load_a = [&]() {
      if constexpr (S2RAtomA::kTrans)
        G2SAtomA::load(a, p.ptr_A, p.K, p.lda, k, m);
      else
        G2SAtomA::load(a, p.ptr_A, p.M, p.lda, m, k);
    };
    const auto load_b = [&]() {
      if constexpr (S2RAtomB::kTrans)
        G2SAtomB::load(b, p.ptr_B, p.K, p.ldb, k, n);
      else
        G2SAtomB::load(b, p.ptr_B, p.N, p.ldb, n, k);
    };
    // Both issue warps participate in the same stage fence, wait and block barrier.
    if constexpr (kLoadWarps == 2) {
      if (threadIdx.x < 32) load_a();
      else load_b();
    } else if constexpr (kUnrollRing) {
      load_b();
      load_a();
    } else {
      load_a();
      load_b();
    }
  }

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
  template <int SrcKStep>
  static __device__ __forceinline__ void issue_s2r_pair(
      arch::TsmBase const (&tsm_add_base_a)[kMmasPerWarpM],
      arch::TsmBase const (&tsm_add_base_b)[kMmasPerWarpN],
      uint32_t (&a_dst)[kMmasPerWarpM][4],
      uint32_t (&b_dst)[kMmasPerWarpN][4]) {
    #pragma unroll
    for (int mma_m = 0; mma_m < kMmasPerWarpM; ++mma_m) {
      S2RAtomA::load(tsm_add_base_a[mma_m], SrcKStep, a_dst[mma_m]);
    }
    #pragma unroll
    for (int mma_n = 0; mma_n < kMmasPerWarpN; ++mma_n) {
      S2RAtomB::load(tsm_add_base_b[mma_n], SrcKStep, b_dst[mma_n]);
    }
  }

  // Warp 0 copies C into an unused or retired A/B slot. The caller owns the
  // slot and commits its async group, even when the slot lies beyond C.
  static __device__ __forceinline__ void issue_c_slot(
      Element* slot, Params const& params, int m_offset, int n_offset) {
    constexpr int strip = 128 / sizeof(COutput);
    constexpr int strips_per_slot = (BLOCK_M + BLOCK_N) * BLOCK_K * sizeof(Element) / (BLOCK_M * 128);
    constexpr bool kFullFP32Ring = cutlass::platform::is_same_v<COutput, float> &&
        BLOCK_K == 64 && STAGES == 4 && STAGES * strips_per_slot * strip == BLOCK_N;
    // HGRTC 2.2 crashes on a device-local declaration in the prefetch lambda.
    int first_col;
    if constexpr (PrefetchCInPrologue) {
      const uint32_t offset = arch::smem_ptr_to_uint(slot) - arch::smem_ptr_to_uint(params.c.shared);
      first_col = int(offset / (BLOCK_M * sizeof(COutput)));
    } else {
      first_col = int((reinterpret_cast<char*>(slot) - params.c.shared) / (BLOCK_M * sizeof(COutput)));
    }
    auto* destination = reinterpret_cast<COutput*>(slot);
    #pragma unroll
    for (int i = 0; i < strips_per_slot; ++i) {
      const int col = first_col + i * strip;
      if (kFullFP32Ring || col < BLOCK_N)
        epilogue::SharedCTile<COutput, BLOCK_M, strip>::template load_async<(BLOCK_N % strip != 0)>(
            destination + i * strip * BLOCK_M, params.c.source,
            params.M, params.N, m_offset, n_offset + col, n_offset + BLOCK_N);
    }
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
        BlockSync::join_input_stage();
      } else {
        BlockSync::join_input_stage();
      }
    } else {
      cutlass::arch::cp_async_wait<STAGES - 2>();
      BlockSync::join_input_stage();
    }
    if (issue_g2s) {
      if (loads_ab(warp_id)) {
        load_ab(g2s_smem_a, g2s_smem_b, params, m_offset, n_offset, k_offset_next);
      }
    }
    else if constexpr (UseCPrefetchPipeline) {
      if (params.c.source && warp_id == 0) {
        // This slot's final S2R has completed before the barrier above. Reuse
        // precisely the copy slot that would otherwise receive the next A/B tile.
        issue_c_slot(g2s_smem_a, params, m_offset, n_offset);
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
      BlockSync::join_input_stage();
    }
  }

  template <int KStep>
  static __device__ __forceinline__ void load_next_fragments(
      char* smem,
      int next_stage,
      WarpCoord warp_coord_a,
      WarpCoord warp_coord_b,
      arch::TsmBase const (&tsm_add_base_a)[kMmasPerWarpM],
      arch::TsmBase const (&tsm_add_base_b)[kMmasPerWarpN],
      uint32_t (&a_next)[kMmasPerWarpM][4],
      uint32_t (&b_next)[kMmasPerWarpN][4]) {
    if constexpr (KStep < kKStepsPerWarp - 1) {
      issue_s2r_pair<KStep + 1>(tsm_add_base_a, tsm_add_base_b, a_next, b_next);
    } else {
      // Cross-tile prefetch: load step 0 from the NEXT stage (matches cutlass3's
      // circular (k_block+1) % K_BLOCK_MAX indexing at the last k_block).
      arch::TsmBase next_a[kMmasPerWarpM], next_b[kMmasPerWarpN];
      fragment_bases<S2RAtomA, kMmaM>(a_slot(smem, next_stage), warp_coord_a, next_a);
      fragment_bases<S2RAtomB, kMmaN>(b_slot(smem, next_stage), warp_coord_b, next_b);
      issue_s2r_pair<0>(next_a, next_b, a_next, b_next);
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
      WarpCoord warp_coord_a,
      WarpCoord warp_coord_b,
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
    load_next_fragments<S0>(smem, next_stage, warp_coord_a, warp_coord_b,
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
    load_next_fragments<S1>(smem, next_stage, warp_coord_a, warp_coord_b,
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
      WarpCoord warp_coord_a,
      WarpCoord warp_coord_b,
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
      WarpCoord warp_coord_a,
      WarpCoord warp_coord_b,
      arch::TsmBase const (&tsm_add_base_a)[kMmasPerWarpM],
      arch::TsmBase const (&tsm_add_base_b)[kMmasPerWarpN],
      float (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread],
      uint32_t (&a_curr)[kMmasPerWarpM][4],
      uint32_t (&b_curr)[kMmasPerWarpN][4],
      uint32_t (&a_next)[kMmasPerWarpM][4],
      uint32_t (&b_next)[kMmasPerWarpN][4]) {
    load_next_fragments<KStep>(smem, next_stage, warp_coord_a, warp_coord_b,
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
      WarpCoord warp_coord_a,
      WarpCoord warp_coord_b,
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

    const WarpCoord warp_coord_a{warp_row * WARP_M, warp_k * WARP_K};
    const WarpCoord warp_coord_b{warp_col * WARP_N, warp_k * WARP_K};
    arch::TsmBase tsm_add_base_a[kMmasPerWarpM], tsm_add_base_b[kMmasPerWarpN];
    fragment_bases<S2RAtomA, kMmaM>(a_slot(smem, stage), warp_coord_a, tsm_add_base_a);
    fragment_bases<S2RAtomB, kMmaN>(b_slot(smem, stage), warp_coord_b, tsm_add_base_b);

    if (!skip_preload) {
      issue_s2r_pair<0>(tsm_add_base_a, tsm_add_base_b, a_reg[0], b_reg[0]);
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

  // Issue logical prologue stages in their original order. UseCPrefetchPipeline maps each
  // logical stage to the paired, rotated A/B slot; the caller owns completion.
  static __device__ __forceinline__ int issue_prologue(
      Params const& params, char* smem, int warp_id, int m_offset, int n_offset,
      int total_k_tiles, int first_stage) {
    int k_tile_to_load = 0;
    #pragma unroll
    for (int s = 0; s < STAGES && k_tile_to_load < total_k_tiles; ++s) {
      if (warp_id == 0) {
        const int slot = UseCPrefetchPipeline ? (first_stage + s) % STAGES : s;
        load_ab(a_slot(smem, slot), b_slot(smem, slot), params, m_offset, n_offset, k_tile_to_load * BLOCK_K);
      }
      cutlass::arch::cp_async_fence();
      ++k_tile_to_load;
    }
    if constexpr (PrefetchCInPrologue) {
      // Short K uses the final physical slots. Append one C group for each
      // unused prefix slot so wait<STAGES-1> can release the first A/B tile
      // while these C transfers remain in flight. Keep empty groups as well.
      if (params.c.source && total_k_tiles > 0 && total_k_tiles < STAGES) {
        #pragma unroll
        for (int slot = 0; slot < STAGES - total_k_tiles; ++slot) {
          if (warp_id == 0)
            issue_c_slot(a_slot(smem, slot), params, m_offset, n_offset);
          cutlass::arch::cp_async_fence();
        }
      }
    }
    return k_tile_to_load;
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

    const int first_stage = UseCPrefetchPipeline ? (STAGES - total_k_tiles % STAGES) % STAGES : 0;

    int k_tile_to_load;
    if constexpr (UseCPrefetchPipeline) {
      k_tile_to_load = issue_prologue(params, smem, warp_id, m_offset, n_offset,
                                     total_k_tiles, first_stage);
    } else {
      // Retain the original noC prologue body for executable-byte stability.
      k_tile_to_load = OverlapPrologue ? 1 : 0;
      int s_start = OverlapPrologue ? 1 : 0;
      #pragma unroll
      for (int s = s_start; s < STAGES && k_tile_to_load < total_k_tiles; ++s) {
        if (loads_ab(warp_id)) {
          const int slot = UseCPrefetchPipeline ? (first_stage + s) % STAGES : s;
          load_ab(a_slot(smem, slot), b_slot(smem, slot), params, m_offset, n_offset, k_tile_to_load * BLOCK_K);
        }
        cutlass::arch::cp_async_fence();
        ++k_tile_to_load;
      }
    }
    if constexpr (PrefetchCInPrologue) {
      if (params.c.source || k_tile_to_load >= STAGES)
        cutlass::arch::cp_async_wait<STAGES - 1>();
      else
        cutlass::arch::cp_async_wait<0>();
    } else if (k_tile_to_load >= STAGES) {
      cutlass::arch::cp_async_wait<STAGES - 1>();
    } else {
      cutlass::arch::cp_async_wait<0>();
    }
    BlockSync::sync();

    int read_stage = first_stage;

    uint32_t a_reg[2][kMmasPerWarpM][4];
    uint32_t b_reg[2][kMmasPerWarpN][4];

    const auto step = [&](int stage, int load, int k_iter, bool issue_g2s, int next) {
      mma_tile(stage, warp_row, warp_col, warp_k, smem, accum,
               warp_id, issue_g2s, a_slot(smem, stage), b_slot(smem, stage),
               params, m_offset, n_offset, load * BLOCK_K, k_iter > 0, next, a_reg, b_reg);
      progress.progress();
    };

    // Folding the rolling loop into a one-step unroll increases HGCC
    // spills on wide NT tiles.
    if constexpr (kUnrollRing) {
      for (int base = 0; base < total_k_tiles; base += STAGES) {
        #pragma unroll
        for (int stage = 0; stage < STAGES; ++stage) {
          const int k_iter = base + stage;
          if (k_iter >= total_k_tiles) break;
          const int load = k_iter + STAGES;
          step(stage, load, k_iter, load < total_k_tiles, stage + 1 == STAGES ? 0 : stage + 1);
          // HGCC changes the unrolled schedule if this load update is elided.
          if (load < total_k_tiles) ++k_tile_to_load;
        }
      }
    } else {
      for (int k_iter = 0; k_iter < total_k_tiles; ++k_iter) {
        const bool issue_g2s = k_tile_to_load < total_k_tiles;
        const int next = read_stage + 1 >= STAGES ? 0 : read_stage + 1;
        step(read_stage, k_tile_to_load, k_iter, issue_g2s, next);
        if (issue_g2s) ++k_tile_to_load;
        if (++read_stage >= STAGES) read_stage = 0;
      }
    }

    cutlass::arch::cp_async_wait<0>();
    BlockSync::sync();
  }

  /// Issue stage-0 G2S for a single tile. Called by the kernel's overlap loop.
  /// Only warp 0 issues; all warps observe the fence.
  static __device__ __forceinline__ void issue_prologue_stage0(
      char* smem, int warp_id, Params const& params,
      int m_offset, int n_offset) {
    Element* smem_a = reinterpret_cast<Element*>(smem);
    Element* smem_b = smem_a + STAGES * BLOCK_M * BLOCK_K;
    if (warp_id == 0) {
      load_ab(smem_a, smem_b, params, m_offset, n_offset, 0);
    }
    cutlass::arch::cp_async_fence();
  }
};

} // namespace mainloop
} // namespace deep_gemm
