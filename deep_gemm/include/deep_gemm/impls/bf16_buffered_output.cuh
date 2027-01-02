#pragma once

#include <deep_gemm/impls/ppu0015_bf16_gemm_cute_free.cuh>

namespace deep_gemm {

// A distinct early-producer schedule leaves the legacy mainloop header and
// every fallback JIT dependency untouched. Share its fragment loads, copy/MMA
// atoms and Params; retain only the different producer/wait/carry orchestration.
template <int WarpM, int Stages, bool TN = false, bool PrefixOnly = false, bool CarryReady = false,
          bool ReuseLastStage = false>
struct BufferedBf16Mainloop {
  using Element = cutlass::bfloat16_t;
  using G2S = copy::AiuG2SAtom<Element, TN ? 64 : 256, TN ? 256 : 64>;
  using S2RA = copy::TsmS2RAtom<Element, 256, 64, false, TN>;
  using S2RB = copy::TsmS2RAtom<Element, 256, 64, true, TN>;
  using Legacy = mainloop::Mainloop<Element, G2S, G2S, S2RA, S2RB,
      mma::Bf16MmaAtom, 256, 256, 64, WarpM, 64, 64, Stages, true, true>;
  using WarpCoord = typename Legacy::WarpCoord;
  using Params = typename Legacy::Params;
  static constexpr int R = WarpM / 16;
  static constexpr int Prefetch = Stages - 1;
  static_assert((Stages == 3 || Stages == 4) && (WarpM == 48 || WarpM == 64),
                "buffered pipeline geometry");

  static __device__ __forceinline__ void multiply(
      float (&acc)[R][4][8], uint32_t const (&a)[R][4], uint32_t const (&b)[4][4]) {
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
      #pragma unroll
      for (int m = 0; m < R; ++m) mma::Bf16MmaAtom::mma(acc[m][n], a[m], b[n], acc[m][n]);
    }
  }

  template <int Pair>
  static __device__ __forceinline__ void pairs(char* smem, int next, WarpCoord wa, WarpCoord wb,
      arch::TsmBase const (&ba)[R], arch::TsmBase const (&bb)[4],
      float (&acc)[R][4][8], uint32_t (&ar)[2][R][4], uint32_t (&br)[2][4][4]) {
    Legacy::template load_next_fragments<2 * Pair>(smem, next, wa, wb, ba, bb, ar[1], br[1]);
    multiply(acc, ar[0], br[0]);
    if constexpr (Pair == 1 && !PrefixOnly) {
      // Early G2S already fenced the new group into the spare ring slot.
      cutlass::arch::cp_async_wait<Stages - 2>();
      __syncthreads();
    }
    // The second prefix tile has no successor. Never read the scratch stage.
    if (!PrefixOnly || Pair == 0 || next == 1)
      Legacy::template load_next_fragments<2 * Pair + 1>(smem, next, wa, wb, ba, bb, ar[0], br[0]);
    multiply(acc, ar[1], br[1]);
    if constexpr (Pair == 0) pairs<1>(smem, next, wa, wb, ba, bb, acc, ar, br);
  }

  static __device__ __forceinline__ void tile(char* smem, int stage, int next, int wr, int wc,
      bool skip, float (&acc)[R][4][8], uint32_t (&ar)[2][R][4], uint32_t (&br)[2][4][4]) {
    const WarpCoord wa{wr * WarpM, 0}, wb{wc * 64, 0};
    auto* a = reinterpret_cast<Element*>(smem) + stage * 256 * 64;
    auto* b = reinterpret_cast<Element*>(smem) + (Stages + stage) * 256 * 64;
    arch::TsmBase ba[R], bb[4];
    Legacy::template fragment_bases<S2RA, 16>(a, wa, ba);
    Legacy::template fragment_bases<S2RB, 16>(b, wb, bb);
    if (!skip) Legacy::template issue_s2r_pair<0>(ba, bb, ar[0], br[0]);
    pairs<0>(smem, next, wa, wb, ba, bb, acc, ar, br);
  }

  static __device__ __forceinline__ void issue_buffered_stage(
      char* smem, int warp, Params const& p, int m, int n, int stage, int k) {
    if (warp == 0) {
      auto* a = reinterpret_cast<Element*>(smem);
      auto* b = a + Stages * 256 * 64;
      a += stage * 256 * 64;
      b += stage * 256 * 64;
      if constexpr (TN) {
        // Stagger the transposed strips without changing their shared layout.
        using Strip = copy::AiuG2SAtom<Element, 64, 64>;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int j = (i + 1) % 4;
          Strip::load(a + i * 64 * 64, p.ptr_A, p.K, p.lda, k, m + i * 64);
          Strip::load(b + j * 64 * 64, p.ptr_B, p.K, p.ldb, k, n + j * 64);
        }
      } else {
        Legacy::load_ab(a, b, p, m, n, k);
      }
    }
  }

  static __device__ __forceinline__ void issue_buffered_prefix(
      char* smem, int warp, Params const& p, int m, int n) {
    #pragma unroll
    for (int s = 0; s < Prefetch; ++s) {
      issue_buffered_stage(smem, warp, p, m, n, s, s * 64);
      cutlass::arch::cp_async_fence();
    }
  }

  static __device__ __forceinline__ void run_buffered(
      Params const& p, char* smem, int warp, int wr, int wc, int m, int n,
      float (&acc)[R][4][8], uint32_t (&ar)[2][R][4], uint32_t (&br)[2][4][4],
      bool ready, bool reuse, bool prefetch_next, int next_m, int next_n) {
    if constexpr (PrefixOnly) {
      static_assert(Stages == 3 && Prefetch == 2 && !TN);
      // Both input groups are already committed. Drain them before any S2R.
      cutlass::arch::cp_async_wait<0>();
      __syncthreads();
      tile(smem, 0, 1, wr, wc, false, acc, ar, br);
      tile(smem, 1, 0, wr, wc, true, acc, ar, br);
      __syncthreads();
      return;
    }
    const int tiles = math::ceil_div(p.K, 64);
    // At ring wrap the last step already waited for the next slot zero
    // before its CTA barrier. Even a different warp height can reload it.
    if (!ready || (Stages != 3 && !CarryReady)) {
      cutlass::arch::cp_async_wait<Prefetch - 1>();
      __syncthreads();
    }
    auto step = [&](int iter, int stage) __attribute__((always_inline)) {
      const int load = min(tiles, iter + Prefetch);
      const bool issue = load < tiles;
      const int write = (stage + Prefetch) % Stages;
      if (!issue && prefetch_next) {
        const int prefix = iter - (tiles - Prefetch);
        issue_buffered_stage(smem, warp, p, next_m, next_n, prefix, prefix * 64);
      }
      if (issue) issue_buffered_stage(smem, warp, p, m, n, write, load * 64);
      cutlass::arch::cp_async_fence();
      tile(smem, stage, (stage + 1) % Stages, wr, wc, iter > 0 || reuse, acc, ar, br);
    };
    auto chunk = [&](int base) __attribute__((always_inline)) {
      #pragma unroll
      for (int j = 0; j < Stages; ++j) if (base + j < tiles) step(base + j, j);
    };
    if (tiles > 0) chunk(0);
    // Peel the last full ring and its optional tail so the steady loop only
    // issues loads for the current output tile.
    #pragma unroll 1
    for (int base = Stages; base + 2 * Stages <= tiles; base += Stages) chunk(base);
    if (tiles >= 2 * Stages) chunk((tiles / Stages - 1) * Stages);
    if (tiles > Stages && tiles % Stages) chunk(tiles / Stages * Stages);
    if constexpr (Stages == 3) {
      if (tiles % Stages != 0) {
        cutlass::arch::cp_async_wait<0>();
        __syncthreads();
      }
    } else if constexpr (!ReuseLastStage) {
      __syncthreads();
    }
  }
};

// Warp-local 8x72 BF16 scratch coalesces fragmented MMA output into uint4
// stores. The two-buffer plan alternates spare A/B stages; the single-buffer
// plan synchronizes readers before reusing the same scratch row batch.
template <int WarpM, bool DoubleBuffered>
struct BufferedBf16Epilogue {
  using Element = cutlass::bfloat16_t;
  using Traits = epilogue::EpilogueElementTraits<Element>;
  static constexpr int kWarpBytes = 8 * 72 * sizeof(Element);
  static constexpr int kSlotStride = DoubleBuffered ? 98304 : 0;

  template <bool CheckRows, bool CheckCols>
  static __device__ __forceinline__ void store(
      char* scratch, int m, int n, int wr, int wc, int lane, Element* d, int ldd, int rows, int cols,
      float const (&acc)[WarpM / 16][4][8], const Element* = nullptr) {
    #pragma unroll
    for (int base = 0; base < WarpM; base += 8) {
      const int slot = DoubleBuffered ? (base / 8) & 1 : 0;
      auto* buf = reinterpret_cast<uint16_t*>(scratch) + slot * (kSlotStride / 2);
      const int mi = base / 16, half = (base % 16) / 8;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int offset = (lane / 4) * 72 + j * 16 + (lane % 4) * 2;
        *reinterpret_cast<uint32_t*>(buf + offset) =
            Traits::cvt_pack(acc[mi][j][2 * half + 1], acc[mi][j][2 * half]);
        *reinterpret_cast<uint32_t*>(buf + offset + 8) =
            Traits::cvt_pack(acc[mi][j][2 * half + 5], acc[mi][j][2 * half + 4]);
      }
      __syncwarp();
      #pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int rr = pass * 4 + lane / 8, cc = (lane % 8) * 8;
        const uint4 value = *reinterpret_cast<uint4 const*>(buf + rr * 72 + cc);
        const int r = m + wr * WarpM + base + rr, c = n + wc * 64 + cc;
        if ((!CheckRows || r < rows) && (!CheckCols || c < cols)) {
          auto* dst = reinterpret_cast<uint4*>(d + int64_t(r) * ldd + c);
          if constexpr (DoubleBuffered) __stcg(dst, value);
          else *dst = value;
        }
      }
      if constexpr (!DoubleBuffered) __syncwarp();
    }
  }
};

// Reuse the existing atoms, Params ABI and scheduler for arbitrary M tails
// and vector-aligned N. Incomplete K rings restart instead of carrying a
// prefetched prefix across the epilogue.
template <int N, int K, int Stages, template <int, bool> class BufferedEpilogue = BufferedBf16Epilogue,
          bool TN = false, bool SplitLastPair = false, bool TallPartial = false, bool PairColumns = false, bool CarryReady = false>
struct BufferedBf16Kernel : BF16GemmCuteFreeKernel<
    256, 256, 64, 64, 64, 64, Stages, true, true, true, true,
    cutlass::platform::integral_constant<GemmType, GemmType::Normal>> {
  using Base = BF16GemmCuteFreeKernel<256, 256, 64, 64, 64, 64, Stages,
      true, true, true, true, cutlass::platform::integral_constant<GemmType, GemmType::Normal>>;
  using Element = cutlass::bfloat16_t;
  using Params = typename Base::Params;
  static constexpr bool kPrefixOnly = Stages == 3 && !TN && !SplitLastPair && !PairColumns &&
                                      N % 256 == 0 && K == (Stages - 1) * 64;
  // A complete four-stage ring reads stage 3 before the last pairs<1>
  // barrier. Later reads use stage 0 and the next prefix writes only 0..2.
  // The plain NT epilogue can reuse A[3] without another block barrier.
  // release_output still protects scratch before the next AIU overwrite.
  static constexpr bool kReuseLastStage = Stages == 4 && !TN &&
      cutlass::platform::is_same<BufferedEpilogue<64, false>, BufferedBf16Epilogue<64, false>>::value;
  template <int WarpM>
  using Loop = BufferedBf16Mainloop<WarpM, Stages, TN, kPrefixOnly, CarryReady, kReuseLastStage>;
  static constexpr bool kDouble = Stages == 3;
  static constexpr int kPrefetch = Stages - 1;
  static constexpr int kScratch = kPrefetch * 256 * 64 * sizeof(Element);
  static constexpr bool kCarry = (1 + (K - 1) / 64) % Stages == 0;
  static_assert(!CarryReady || (!TN && Stages == 4 && kCarry));
  static_assert(!kPrefixOnly || (!kCarry && kPrefetch == 2 && K / 64 == kPrefetch),
                "prefix-only reductions must restart after every store");
  static_assert(Stages == 3 || kCarry, "only three-stage rings support a partial fill");
  static_assert(!TN || N % 256 == 0, "TN requires complete output columns");
  static_assert(N > 0 && N % 8 == 0 && (K >= 192 || kPrefixOnly) && (TN || K % 64 == 0),
                "vector-aligned output and whole NT reduction tiles required");
  static_assert(16 * BufferedEpilogue<64, kDouble>::kWarpBytes <= 256 * 64 * sizeof(Element),
                "warp scratch fits one unissued A/B stage");
  static_assert(!kDouble || kScratch + BufferedEpilogue<64, true>::kSlotStride ==
                (Stages + kPrefetch) * 256 * 64 * sizeof(Element), "second buffer is spare B stage");

  static __device__ __forceinline__ void release_output(int warp) {
    // All warps release scratch reads; only warp0 can overwrite it via AIU.
    if (warp == 0) asm volatile("ppu.bar.sync %0, %1;" :: "r"(10), "r"(512) : "memory");
    else asm volatile("ppu.bar.arrive %0, %1;" :: "r"(10), "r"(512) : "memory");
  }

  template <int WarpM, bool CheckRows>
  static __device__ __forceinline__ void write(
      Params const& p, char* smem, int warp, int lane, int m, int n,
      float (&acc)[WarpM / 16][4][8], const Element* c) {
    using Epi = BufferedEpilogue<WarpM, kDouble>;
    Epi::template store<CheckRows, (N % 256 != 0)>(smem + kScratch + warp * Epi::kWarpBytes,
        m, n, warp / 4, warp % 4, lane, p.ptr_D, p.ldd, p.M, p.N, acc, c);
    release_output(warp);
  }

  __device__ void operator()(Params const& p, char* smem, const Element* c = nullptr) {
    static_assert(!TallPartial || (!TN && !SplitLastPair), "incompatible tail layouts");
    static_assert(!SplitLastPair || (!TN && kCarry), "split pairs require a complete NT ring");
    constexpr int group = TN && K >= 4096 ? 7 : 2;
    DenseGemmScheduler<256, 256, group> scheduler(p.scheduler);
    constexpr int paired_columns = (N / 256 + 1) / 2;
    if constexpr (PairColumns) {
      static_assert(!TN && !SplitLastPair && !TallPartial && kCarry && N % 256 == 0);
      // Keep the original full-tile indices and launch only the first half
      // of the linear compact row. Each owner advances to its second column.
      scheduler.num_blocks -= N / 256 - paired_columns;
    }
    auto fetch = [&](uint32_t& mb, uint32_t& nb) __attribute__((always_inline)) {
      if (!scheduler.fetch_next_work(mb, nb)) return false;
      if constexpr (SplitLastPair) {
        if (mb >= scheduler.num_aligned_m_blocks - 2) {
          // Split the last swizzle pair into a full row and a compact row.
          constexpr uint32_t columns = 1 + (N - 1) / 256;
          const uint32_t pos = 2 * nb + (mb & 1);
          mb = scheduler.num_aligned_m_blocks - 2 + (pos >= columns);
          nb = pos >= columns ? pos - columns : pos;
        }
      }
      // Reverse alternate TN groups to reuse lines at the boundary.
      if constexpr (TN && K >= 4096) {
        if ((mb / group) & 1) nb = scheduler.num_n_blocks - 1 - nb;
      }
      return true;
    };
    const int warp = __shfl_sync(0xffffffffU, threadIdx.x / 32, 0), lane = threadIdx.x % 32;
    typename Loop<64>::Params q{p.ptr_A, p.ptr_B, p.M, p.N, p.K, p.lda, p.ldb};
    uint32_t mb = 0, nb = 0;
    bool valid = fetch(mb, nb);
    int m = int(mb) * 256, n = int(nb) * 256;
    if (valid) Loop<64>::issue_buffered_prefix(smem, warp, q, m, n);
    // The final compact row now runs contiguously for either parity.
    // M is a runtime parameter, so this geometry test runs per launch.
    const bool linear_tail = !TN && p.M >= 1024 &&
        (p.M % 256 == 0 || (((p.M + 255) / 256) % 2 == 1 && p.M % 256 <= 192));
    // TN always has full output tiles. Only NT can advance a tail by gridDim.x.
    // Three-stage paired columns are dispatched only for a single compact
    // row after complete row pairs. Drop the unreachable mixed-height loop.
    constexpr bool paired_tail = PairColumns && Stages == 3;
    // Only whole row tiles can enter the untagged ready kernel.
    constexpr bool full_rows = CarryReady && !SplitLastPair && !TallPartial && !PairColumns;
    if (!TallPartial && kCarry && (TN || SplitLastPair || paired_tail || full_rows || linear_tail)) {
      bool ready = false;
      uint32_t ar[2][4][4], br[2][4][4];
      while (valid && (full_rows || m + 256 <= p.M)) {
        const bool next = fetch(mb, nb);
        const int next_m = int(mb) * 256, next_n = int(nb) * 256;
        float acc[4][4][8] = {};
        Loop<64>::run_buffered(q, smem, warp, warp / 4, warp % 4, m, n, acc,
            ar, br, ready, ready, next, next_m, next_n);
        // The loop bound proves all 256 rows valid for either stage count.
        // Column predicates and the separate partial-row loop are unchanged.
        write<64, false>(p, smem, warp, lane, m, n, acc, c);
        valid = next; ready = next; m = next_m; n = next_n;
      }
      if (!TN && !full_rows && valid) {
        // Four physical warp rows compute 48 rows each for the 144-row tail.
        // All 512 threads still participate in every pipeline/release barrier.
        typename Loop<48>::Params tail{p.ptr_A, p.ptr_B, p.M, p.N, p.K, p.lda, p.ldb};
        uint32_t ta[2][3][4], tb[2][4][4];
        bool registers_ready = false;
        while (n < p.N) {
          const int next_n = n + (PairColumns ? paired_columns : int(gridDim.x)) * 256;
          const bool next = next_n < p.N;
          float acc[3][4][8] = {};
          Loop<48>::run_buffered(tail, smem, warp, warp / 4, warp % 4, m, n, acc,
              ta, tb, ready, ready && registers_ready, next, m, next_n);
          write<48, true>(p, smem, warp, lane, m, n, acc, c);
          ready = next; registers_ready = true; n = next_n;
        }
      }
    } else {
      bool ready = false, previous_compact = false;
      uint32_t ar[2][4][4], br[2][4][4];
      uint32_t ta[2][3][4], tb[2][4][4];
      while (valid) {
        // A tall partial block still needs the row predicate on stores.
        const bool compact = !TallPartial && m + 256 > p.M && p.M - m <= 192;
        const bool next = fetch(mb, nb);
        const int next_m = int(mb) * 256, next_n = int(nb) * 256;
        if (compact) {
          typename Loop<48>::Params tail{p.ptr_A, p.ptr_B, p.M, p.N, p.K, p.lda, p.ldb};
          float acc[3][4][8] = {};
          Loop<48>::run_buffered(tail, smem, warp, warp / 4, warp % 4, m, n, acc,
              ta, tb, ready, ready && previous_compact, kCarry && next, next_m, next_n);
          write<48, true>(p, smem, warp, lane, m, n, acc, c);
        } else {
          float acc[4][4][8] = {};
          Loop<64>::run_buffered(q, smem, warp, warp / 4, warp % 4, m, n, acc,
              ar, br, ready, ready && !previous_compact, kCarry && next, next_m, next_n);
          if (m + 256 <= p.M) write<64, !kDouble>(p, smem, warp, lane, m, n, acc, c);
          else write<64, true>(p, smem, warp, lane, m, n, acc, c);
        }
        valid = next;
        ready = kCarry && next;
        previous_compact = compact;
        m = next_m; n = next_n;
        if constexpr (!kCarry) {
          if (valid) Loop<64>::issue_buffered_prefix(smem, warp, q, m, n);
        }
      }
    }
  }
};

template <int N, int K, int Stages, template <int, bool> class Epilogue = BufferedBf16Epilogue,
          bool TN = false, bool Split = false, bool Tall = false, bool Pair = false>
using ReadyBufferedBf16Kernel = BufferedBf16Kernel<N, K, Stages, Epilogue, TN, Split, Tall, Pair, true>;

template <int N, int K, int Stages>
using BufferedBf16TnKernel = BufferedBf16Kernel<N, K, Stages, BufferedBf16Epilogue, true>;

} // namespace deep_gemm
