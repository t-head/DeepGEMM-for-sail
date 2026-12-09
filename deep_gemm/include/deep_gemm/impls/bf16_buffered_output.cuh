#pragma once

#include <deep_gemm/impls/ppu0015_bf16_gemm_cute_free.cuh>

namespace deep_gemm {

// A distinct early-producer schedule leaves the legacy mainloop header and
// every fallback JIT dependency untouched. Share its fragment loads, copy/MMA
// atoms and Params; retain only the different producer/wait/carry orchestration.
template <int WarpM, int Stages>
struct BufferedBf16Mainloop {
  using Element = cutlass::bfloat16_t;
  using G2S = copy::AiuG2SAtom<Element, 256, 64>;
  using S2RA = copy::TsmS2RAtom<Element, 256, 64, false>;
  using S2RB = copy::TsmS2RAtom<Element, 256, 64, true>;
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
    for (int m = 0; m < R; ++m) {
      #pragma unroll
      for (int n = 0; n < 4; ++n) mma::Bf16MmaAtom::mma(acc[m][n], a[m], b[n], acc[m][n]);
    }
  }

  template <int Pair>
  static __device__ __forceinline__ void pairs(char* smem, int next, WarpCoord wa, WarpCoord wb,
      arch::TsmBase const (&ba)[R], arch::TsmBase const (&bb)[4],
      float (&acc)[R][4][8], uint32_t (&ar)[2][R][4], uint32_t (&br)[2][4][4]) {
    Legacy::template load_next_fragments<2 * Pair>(smem, next, wa, wb, ba, bb, ar[1], br[1]);
    multiply(acc, ar[0], br[0]);
    if constexpr (Pair == 1) {
      // Early G2S already fenced the new group into the spare ring slot.
      cutlass::arch::cp_async_wait<Stages - 2>();
      __syncthreads();
    }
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
      G2S::load(a + stage * 256 * 64, p.ptr_A, p.M, p.lda, m, k);
      G2S::load(b + stage * 256 * 64, p.ptr_B, p.N, p.ldb, n, k);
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
    const int tiles = math::ceil_div(p.K, 64);
    if (Stages != 3 || !ready) {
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
    #pragma unroll 1
    for (int base = Stages; base < tiles; base += Stages) chunk(base);
    if constexpr (Stages == 3) {
      if (tiles % Stages != 0) {
        cutlass::arch::cp_async_wait<0>();
        __syncthreads();
      }
    } else {
      __syncthreads();
    }
  }
};

// Warp-local 8x72 BF16 scratch coalesces fragmented MMA output into uint4
// stores. The two-buffer plan alternates spare A/B stages; the single-buffer
// plan synchronizes readers before reusing the same scratch row batch.
template <int WarpM, bool DoubleBuffered, bool RowBias = false>
struct BufferedBf16Epilogue {
  using Element = cutlass::bfloat16_t;
  using Traits = epilogue::EpilogueElementTraits<Element>;
  static constexpr int kWarpBytes = 8 * 72 * sizeof(Element);
  static constexpr int kSlotStride = DoubleBuffered ? 98304 : 0;

  template <bool CheckRows, bool CheckCols>
  static __device__ __forceinline__ void store(
      char* scratch, int m, int n, int wr, int wc, int lane, Element* d, int ldd, int rows, int cols,
      float const (&acc)[WarpM / 16][4][8], const Element* bias = nullptr) {
    uint32_t bias_pairs[4][2];
    if constexpr (RowBias) {
      // Each lane owns the same column pairs in every eight-row batch.
      const int first_col = n + wc * 64 + (lane % 4) * 2;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int lo = first_col + j * 16;
        const int hi = lo + 8;
        bias_pairs[j][0] = (!CheckCols || lo < cols)
            ? *reinterpret_cast<const uint32_t*>(bias + lo) : 0;
        bias_pairs[j][1] = (!CheckCols || hi < cols)
            ? *reinterpret_cast<const uint32_t*>(bias + hi) : 0;
      }
    }
    #pragma unroll
    for (int base = 0; base < WarpM; base += 8) {
      const int slot = DoubleBuffered ? (base / 8) & 1 : 0;
      auto* buf = reinterpret_cast<uint16_t*>(scratch) + slot * (kSlotStride / 2);
      const int mi = base / 16, half = (base % 16) / 8;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int offset = (lane / 4) * 72 + j * 16 + (lane % 4) * 2;
        const int first = 2 * half;
        const auto convert = [&](int i, int pair) {
          float low = acc[mi][j][i];
          float high = acc[mi][j][i + 1];
          if constexpr (RowBias) {
            const uint32_t bits = bias_pairs[j][pair];
            low += __uint_as_float(bits << 16);
            high += __uint_as_float(bits & 0xffff0000u);
          }
          return Traits::cvt_pack(high, low);
        };
        *reinterpret_cast<uint32_t*>(buf + offset) = convert(first, 0);
        *reinterpret_cast<uint32_t*>(buf + offset + 8) = convert(first + 4, 1);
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
template <int N, int K, int Stages, bool RowBias = false>
struct BufferedBf16Kernel : BF16GemmCuteFreeKernel<
    256, 256, 64, 64, 64, 64, Stages, true, true, true, true,
    cutlass::platform::integral_constant<GemmType, GemmType::Normal>> {
  using Base = BF16GemmCuteFreeKernel<256, 256, 64, 64, 64, 64, Stages,
      true, true, true, true, cutlass::platform::integral_constant<GemmType, GemmType::Normal>>;
  using Element = cutlass::bfloat16_t;
  using Params = typename Base::Params;
  template <int WarpM>
  using Loop = BufferedBf16Mainloop<WarpM, Stages>;
  static constexpr bool kDouble = Stages == 3;
  static constexpr int kPrefetch = Stages - 1;
  static constexpr int kScratch = kPrefetch * 256 * 64 * sizeof(Element);
  static constexpr bool kCarry = (K / 64) % Stages == 0;
  static_assert(N > 0 && N % 8 == 0 && K >= 192 && K % 64 == 0,
                "vector-aligned output and whole AIU K tiles required");
  static_assert(16 * BufferedBf16Epilogue<64, kDouble>::kWarpBytes <= 256 * 64 * sizeof(Element),
                "warp scratch fits one unissued A/B stage");
  static_assert(!kDouble || kScratch + BufferedBf16Epilogue<64, true>::kSlotStride ==
                (Stages + kPrefetch) * 256 * 64 * sizeof(Element), "second buffer is spare B stage");

  static __device__ __forceinline__ void release_output(int warp) {
    // All warps release scratch reads; only warp0 can overwrite it via AIU.
    if (warp == 0) asm volatile("ppu.bar.sync %0, %1;" :: "r"(10), "r"(512) : "memory");
    else asm volatile("ppu.bar.arrive %0, %1;" :: "r"(10), "r"(512) : "memory");
  }

  template <int WarpM, bool CheckRows>
  static __device__ __forceinline__ void write(
      Params const& p, char* smem, int warp, int lane, int m, int n,
      float const (&acc)[WarpM / 16][4][8], const Element* bias) {
    using Epi = BufferedBf16Epilogue<WarpM, kDouble, RowBias>;
    Epi::template store<CheckRows, (N % 256 != 0)>(smem + kScratch + warp * Epi::kWarpBytes,
        m, n, warp / 4, warp % 4, lane, p.ptr_D, p.ldd, p.M, p.N, acc, bias);
    release_output(warp);
  }

  __device__ void operator()(Params const& p, char* smem, const Element* bias = nullptr) {
    using Scheduler = DenseGemmScheduler<256, 256>;
    Scheduler scheduler(p.scheduler);
    const int warp = __shfl_sync(0xffffffffU, threadIdx.x / 32, 0), lane = threadIdx.x % 32;
    typename Loop<64>::Params q{p.ptr_A, p.ptr_B, p.M, p.N, p.K, p.lda, p.ldb};
    uint32_t mb = 0, nb = 0;
    bool valid = scheduler.fetch_next_work(mb, nb);
    int m = int(mb) * 256, n = int(nb) * 256;
    if (valid) Loop<64>::issue_buffered_prefix(smem, warp, q, m, n);
    // With a full M tile or an odd number of M tiles, the scheduler's
    // final partial row is a standalone swizzle group. Keep the original
    // full-then-tail loop, avoiding per-tile geometry branches in this case.
    // M is a runtime parameter, so this geometry test runs per launch.
    const bool linear_tail = p.M >= 1024 &&
        (p.M % 256 == 0 || (((p.M + 255) / 256) % 2 == 1 && p.M % 256 <= 192));
    if (kCarry && linear_tail) {
      bool ready = false;
      uint32_t ar[2][4][4], br[2][4][4];
      while (valid && m + 256 <= p.M) {
        const bool next = scheduler.fetch_next_work(mb, nb);
        const int next_m = int(mb) * 256, next_n = int(nb) * 256;
        float acc[4][4][8] = {};
        Loop<64>::run_buffered(q, smem, warp, warp / 4, warp % 4, m, n, acc,
            ar, br, ready, ready, next, next_m, next_n);
        // The loop proves every root row valid. Keep W11d's qualified checked
        // epilogue; only the three-stage plan removes those predicates.
        write<64, !kDouble>(p, smem, warp, lane, m, n, acc, bias);
        valid = next; ready = next; m = next_m; n = next_n;
      }
      if (valid) {
        // Four physical warp rows compute 48 rows each for the 144-row tail.
        // All 512 threads still participate in every pipeline/release barrier.
        typename Loop<48>::Params tail{p.ptr_A, p.ptr_B, p.M, p.N, p.K, p.lda, p.ldb};
        uint32_t ta[2][3][4], tb[2][4][4];
        bool registers_ready = false;
        while (n < p.N) {
          const int next_n = n + int(gridDim.x) * 256;
          const bool next = next_n < p.N;
          float acc[3][4][8] = {};
          Loop<48>::run_buffered(tail, smem, warp, warp / 4, warp % 4, m, n, acc,
              ta, tb, ready, ready && registers_ready, next, m, next_n);
          write<48, true>(p, smem, warp, lane, m, n, acc, bias);
          ready = next; registers_ready = true; n = next_n;
        }
      }
    } else {
      bool ready = false, previous_compact = false;
      uint32_t ar[2][4][4], br[2][4][4];
      uint32_t ta[2][3][4], tb[2][4][4];
      while (valid) {
        const bool compact = m + 256 > p.M && p.M - m <= 192;
        const bool next = scheduler.fetch_next_work(mb, nb);
        const int next_m = int(mb) * 256, next_n = int(nb) * 256;
        if (compact) {
          typename Loop<48>::Params tail{p.ptr_A, p.ptr_B, p.M, p.N, p.K, p.lda, p.ldb};
          float acc[3][4][8] = {};
          Loop<48>::run_buffered(tail, smem, warp, warp / 4, warp % 4, m, n, acc,
              ta, tb, ready, ready && previous_compact, kCarry && next, next_m, next_n);
          if constexpr (!kCarry) { cutlass::arch::cp_async_wait<0>(); __syncthreads(); }
          write<48, true>(p, smem, warp, lane, m, n, acc, bias);
        } else {
          float acc[4][4][8] = {};
          Loop<64>::run_buffered(q, smem, warp, warp / 4, warp % 4, m, n, acc,
              ar, br, ready, ready && !previous_compact, kCarry && next, next_m, next_n);
          if constexpr (!kCarry) { cutlass::arch::cp_async_wait<0>(); __syncthreads(); }
          if (m + 256 <= p.M) write<64, !kDouble>(p, smem, warp, lane, m, n, acc, bias);
          else write<64, true>(p, smem, warp, lane, m, n, acc, bias);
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

} // namespace deep_gemm
