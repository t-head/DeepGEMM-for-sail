#pragma once

#include <deep_gemm/tix/ld_st.cuh>

#include <deep_gemm/impls/bf16_bias_pipeline.cuh>

namespace deep_gemm {

// Issue G2S before the shared K loop. The last pair only waits for that copy.
template <int WarpM, int Stages, bool TN = false, bool NN = false,
          bool LateWait = false, bool PairLoads = false, int TailK = 0, bool PanelRelative = false>
struct BufferedBf16Mainloop {
  static_assert(!(TN && NN));
  using Element = cutlass::bfloat16_t;
  using G2SA = copy::AiuG2SAtom<Element, TN ? 64 : (WarpM == 32 ? 128 : 256), TN ? 256 : 64>;
  using G2SB = copy::AiuG2SAtom<Element, (TN || NN) ? 64 : 256, (TN || NN) ? 256 : 64>;
  using S2RA = copy::TsmS2RAtom<Element, 256, 64, false, TN>;
  using S2RB = copy::TsmS2RAtom<Element, 256, 64, true, TN || NN>;
  using Legacy = mainloop::Mainloop<Element, G2SA, G2SB, S2RA, S2RB,
      mma::Bf16MmaAtom, 256, 256, 64, WarpM, 64, 64, Stages, true, true>;
  using WarpCoord = typename Legacy::WarpCoord;
  using Params = typename Legacy::Params;
  static constexpr int R = WarpM / 16;
  static constexpr int Prefetch = Stages - 1;
  static_assert((Stages == 3 || Stages == 4) && (WarpM == 32 || WarpM == 48 || WarpM == 64),
                "buffered pipeline geometry");

  static __device__ __forceinline__ void tile(char* smem, int stage, int next, int wr, int wc,
      bool skip, bool last, float (&acc)[R][4][8], uint32_t (&ar)[2][R][4], uint32_t (&br)[2][4][4]) {
    const WarpCoord wa{wr * WarpM, 0}, wb{wc * 64, 0};
    auto* a = Legacy::a_slot(smem, stage);
    auto* b = Legacy::b_slot(smem, stage);
    arch::TsmBase ba[R], bb[4];
    Legacy::template fragment_bases<S2RA, 16>(a, wa, ba);
    Legacy::template fragment_bases<S2RB, 16>(b, wb, bb);
    if (!skip) Legacy::template issue_s2r_pair<0>(ba, bb, ar[0], br[0]);
    auto wait = []() {
      cutlass::arch::cp_async_wait<Stages - 2>();
      __syncthreads();
    };
    if constexpr (TailK > 0) {
      constexpr int steps = 1 + (TailK - 1) % 64 / 16;
      if (last) return Legacy::template run_k_pairs<0, steps, true, LateWait>(
          wait, smem, next, wa, wb, ba, bb, acc, ar[0], br[0], ar[1], br[1]);
    }
    Legacy::template run_k_pairs<0, 4, true, LateWait>(
        wait, smem, next, wa, wb, ba, bb, acc, ar[0], br[0], ar[1], br[1]);
  }

  static __device__ __forceinline__ void issue_buffered_stage(
      char* smem, int warp, Params const& p, int m, int n, int stage, int k) {
    if (warp == 0) {
      auto* a = Legacy::a_slot(smem, stage);
      auto* b = Legacy::b_slot(smem, stage);
      if constexpr (TN) {
        using Strip = copy::AiuG2SAtom<Element, 64, 64>;
        // Multi-row groups share B. Issue two B strips before their A strips.
        #pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
          const int i = PairLoads ? (slot / 4 * 2 + slot % 2) : slot / 2;
          if (PairLoads ? slot % 4 >= 2 : slot % 2 == 0) {
            Strip::load(a + i * 64 * 64, PanelRelative ? p.ptr_A + m : p.ptr_A,
                        p.K, p.lda, k, (PanelRelative ? 0 : m) + i * 64);
          } else {
            const int j = (i + 1) % 4;
            Strip::load(b + j * 64 * 64, PanelRelative ? p.ptr_B + n : p.ptr_B,
                        p.K, p.ldb, k, (PanelRelative ? 0 : n) + j * 64);
          }
        }
      } else if constexpr (NN && PanelRelative && WarpM != 32) {
        auto panel = p;
        panel.ptr_B += n;
        Legacy::load_ab(a, b, panel, m, 0, k);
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
    const int tiles = TailK ? 1 + (TailK - 1) / 64 : math::ceil_div(p.K, 64);
    // The last MMA step waits for slot zero before a complete ring wraps.
    if (!ready) {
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
      tile(smem, stage, (stage + 1) % Stages, wr, wc, iter > 0 || reuse, iter + 1 == tiles, acc, ar, br);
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
    }
  }
};

// Warp-local 8x72 BF16 scratch coalesces fragmented MMA output into uint4
// stores. The two-buffer plan alternates spare A/B stages; the single-buffer
// plan synchronizes readers before reusing the same scratch row batch.
template <int WarpM, bool DoubleBuffered, bool WriteThrough>
struct BufferedBf16EpilogueBase {
  using Element = cutlass::bfloat16_t;
  using Traits = epilogue::EpilogueElementTraits<Element>;
  static constexpr int kWarpBytes = 8 * 72 * sizeof(Element);
  static constexpr int kSlotStride = DoubleBuffered ? 98304 : 0;

  template <bool CheckRows, bool CheckCols, bool AnyRows = false>
  static __device__ __forceinline__ void store(
      char* scratch, int m, int n, int wr, int wc, int lane, Element* d, int ldd, int rows, int cols,
      float const (&acc)[WarpM / 16][4][8], const Element* = nullptr,
      const uint32_t (*pairs)[2] = nullptr) {
    auto pack = [&](int j, int group, float hi, float lo) {
      if (AnyRows && pairs) {
        const uint32_t pair = pairs[j][group];
        lo += __uint_as_float(pair << 16);
        hi += __uint_as_float(pair & 0xffff0000u);
      }
      return Traits::cvt_pack(hi, lo);
    };
    #pragma unroll
    for (int base = 0; base < WarpM; base += 8) {
      const int slot = DoubleBuffered ? (base / 8) & 1 : 0;
      auto* buf = reinterpret_cast<uint16_t*>(scratch) + slot * (kSlotStride / 2);
      const int mi = base / 16, half = (base % 16) / 8;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int offset = (lane / 4) * 72 + j * 16 + (lane % 4) * 2;
        *reinterpret_cast<uint32_t*>(buf + offset) =
            pack(j, 0, acc[mi][j][2 * half + 1], acc[mi][j][2 * half]);
        *reinterpret_cast<uint32_t*>(buf + offset + 8) =
            pack(j, 1, acc[mi][j][2 * half + 5], acc[mi][j][2 * half + 4]);
      }
      __syncwarp();
      #pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int rr = pass * 4 + lane / 8, cc = (lane % 8) * 8;
        const uint4 value = *reinterpret_cast<uint4 const*>(buf + rr * 72 + cc);
        const int r = m + wr * WarpM + base + rr, c = n + wc * 64 + cc;
        if ((!CheckRows || r < rows) && (!CheckCols || c < cols)) {
          auto* dst = reinterpret_cast<uint4*>(d + int64_t(r) * ldd + c);
          if constexpr (WriteThrough) {
            tix::st_global_wt_v4(dst, value);
          } else {
            __stcg(dst, value);
          }
        }
      }
      if constexpr (!DoubleBuffered) __syncwarp();
    }
  }
};

template <int WarpM, bool DoubleBuffered>
struct BufferedBf16Epilogue : BufferedBf16EpilogueBase<WarpM, DoubleBuffered, false> {};

template <int WarpM, bool DoubleBuffered>
struct BufferedBf16WriteThroughEpilogue : BufferedBf16EpilogueBase<WarpM, DoubleBuffered, true> {};

// Reuse the existing atoms, Params ABI and scheduler for arbitrary M tails
// and vector-aligned N. Incomplete K rings restart instead of carrying a
// prefetched prefix across the epilogue.
template <int N, int K, int Stages, template <int, bool> class BufferedEpilogue = BufferedBf16Epilogue,
          bool TN = false, bool NN = false, bool SplitTail = false, int SchedulerGroup = 0,
          bool AlignedM = false, bool AnyM = false, bool IdleRow = false>
struct BufferedBf16Kernel : BF16GemmCuteFreeKernel<
    256, 256, 64, 64, 64, 64, Stages, true, true, true, true,
    cutlass::platform::integral_constant<GemmType, GemmType::Normal>> {
  using Base = BF16GemmCuteFreeKernel<256, 256, 64, 64, 64, 64, Stages,
      true, true, true, true, cutlass::platform::integral_constant<GemmType, GemmType::Normal>>;
  using Element = cutlass::bfloat16_t;
  using Params = typename Base::Params;
  static constexpr bool kDouble = Stages == 3;
  static constexpr int kPrefetch = Stages - 1;
  static constexpr int kScratch = kPrefetch * 256 * 64 * sizeof(Element);
  static constexpr bool kCarry = (1 + (K - 1) / 64) % Stages == 0;
  // Short TN reductions can reuse the full-tile loop on complete rings.
  // Four stages hide enough latency to wait before the last MMA.
  static constexpr bool kShortRing = TN && kCarry && K > 3 * 64 &&
      (K <= 16 * 64 || (Stages == 4 && K < 32 * 64));
  // Medium reductions need enough K work to amortize paired loads across a wide B panel.
  static constexpr bool kPairLoads = TN && SchedulerGroup > 1 && K >= 4096 && K <= 65536 &&
                                     (K >= 16384 || 2LL * K >= N);
  static constexpr bool kMidAspect = K > N && K < 2LL * N;
  // Use base addressing for aligned rows and regular mid-aspect NN tiles.
  static constexpr bool kRelativeNn = NN && N % 256 == 0 &&
      (Stages == 3 || (!AlignedM && (SplitTail || AnyM || !kMidAspect)));
  template <int WarpM>
  using Loop = BufferedBf16Mainloop<WarpM, Stages, TN, NN, TN && !(kShortRing && Stages == 4),
                                   kPairLoads, TN && K >= 2048 && (K - 1) % 64 < 48 ? K : 0, (TN || kRelativeNn) && K >= 4096>;
  static_assert(Stages == 3 || kCarry, "only three-stage rings support a partial fill");
  static_assert(!TN || N % 256 == 0, "TN requires complete output columns");
  static_assert(!(AlignedM && AnyM), "aligned and arbitrary-M fast loops are exclusive");
  static_assert(!(TN && NN) && N > 0 && N % 8 == 0 && K >= 192 && (TN || K % 64 == 0) &&
                (!NN || N % 256 == 0),
                "vector-aligned output and whole NT/NN reduction tiles required");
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
    Epi::template store<CheckRows, (N % 256 != 0), AnyM || IdleRow>(smem + kScratch + warp * Epi::kWarpBytes,
        m, n, warp / 4, warp % 4, lane, p.ptr_D, p.ldd, p.M, p.N, acc, c);
    release_output(warp);
  }

  __device__ void operator()(Params const& p, char* smem, const Element* c = nullptr) {
    // Serpentine traversal reuses the boundary operand panel across waves.
    constexpr int group = SchedulerGroup > 0 ? SchedulerGroup : (TN && K >= 4096 ? 7 : 2);
    constexpr bool kNtMidAspect = !TN && !NN && kMidAspect;
    constexpr bool kSerpentine = K >= 4096 && !kNtMidAspect && !(NN && N >= 2LL * K);
    constexpr bool paired = !TN && group == 2 && kCarry && N % 256 == 0;
    DenseGemmScheduler<256, 256, group, paired ? N : 0, paired> scheduler(p.scheduler);
    static_assert(!IdleRow || (!TN && !SplitTail && !AlignedM && !AnyM && kCarry && N % 256 == 0));
    if constexpr (IdleRow) {
      scheduler.num_aligned_m_blocks = p.M / 256;
      scheduler.num_blocks = scheduler.num_aligned_m_blocks * scheduler.num_n_blocks;
    }
    const uint32_t busy = IdleRow ? scheduler.num_blocks % gridDim.x : 0;
    if constexpr (SplitTail) scheduler.num_blocks -= scheduler.num_blocks % gridDim.x;
    auto fetch = [&](uint32_t& mb, uint32_t& nb) __attribute__((always_inline)) {
      if (!scheduler.fetch_next_work(mb, nb)) {
        if constexpr (!IdleRow) return false;
        if (blockIdx.x < busy) return false;
        nb = blockIdx.x - busy;
        return nb < scheduler.num_n_blocks;
      }
      if constexpr (kSerpentine) {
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
    constexpr bool regular = (AlignedM && !kShortRing) || AnyM;
    // Only a standalone final swizzle group can advance its tail by gridDim.x.
    const bool tail_reversed = !IdleRow && kSerpentine &&
        ((((p.M + 255) / 256 - 1) / group) & 1);
    const bool linear_tail = !TN && (!SplitTail || p.M % 256 == 0) && p.M >= 1024 &&
        (p.M % 256 == 0 || (((p.M + 255) / 256) % 2 == 1 && p.M % 256 <= 192));
    if (IdleRow || (!regular && kCarry && (TN || linear_tail))) {
      bool ready = false;
      uint32_t ar[2][4][4], br[2][4][4];
      while (valid && m + 256 <= p.M) {
        const bool next = fetch(mb, nb);
        const int next_m = int(mb) * 256, next_n = int(nb) * 256;
        float acc[4][4][8] = {};
        Loop<64>::run_buffered(q, smem, warp, warp / 4, warp % 4, m, n, acc,
            ar, br, ready, ready, next, next_m, next_n);
        // Only the three-stage epilogue omits row predicates.
        write<64, !kDouble>(p, smem, warp, lane, m, n, acc, c);
        valid = next; ready = next; m = next_m; n = next_n;
      }
      if (!TN && valid) {
        constexpr int Height = IdleRow ? 32 : 48;
        // All 512 threads still participate in every pipeline/release barrier.
        typename Loop<Height>::Params tail{p.ptr_A, p.ptr_B, p.M, p.N, p.K, p.lda, p.ldb};
        uint32_t ta[2][Height / 16][4], tb[2][4][4];
        bool registers_ready = false;
        const int tail_step = (tail_reversed ? -1 : 1) * int(gridDim.x - busy) * 256;
        while (tail_reversed ? n >= 0 : n < p.N) {
          const int next_n = n + tail_step;
          const bool next = tail_reversed ? next_n >= 0 : next_n < p.N;
          float acc[Height / 16][4][8] = {};
          Loop<Height>::run_buffered(tail, smem, warp, warp / 4, warp % 4, m, n, acc,
              ta, tb, ready, ready && registers_ready, next, m, next_n);
          write<Height, true>(p, smem, warp, lane, m, n, acc, c);
          ready = next; registers_ready = true; n = next_n;
        }
      }
    } else {
      bool ready = false, previous_compact = false;
      uint32_t ar[2][4][4], br[2][4][4];
      uint32_t ta[2][3][4], tb[2][4][4];
      while (valid) {
        const bool compact = !regular && m + 256 > p.M && p.M - m <= 192;
        const bool next = fetch(mb, nb);
        const int next_m = int(mb) * 256, next_n = int(nb) * 256;
        if (compact) {
          typename Loop<48>::Params tail{p.ptr_A, p.ptr_B, p.M, p.N, p.K, p.lda, p.ldb};
          float acc[3][4][8] = {};
          Loop<48>::run_buffered(tail, smem, warp, warp / 4, warp % 4, m, n, acc,
              ta, tb, ready, ready && previous_compact, kCarry && next, next_m, next_n);
          if constexpr (!kCarry) {
            if (next) Loop<64>::issue_buffered_prefix(smem, warp, q, next_m, next_n);
          }
          write<48, true>(p, smem, warp, lane, m, n, acc, c);
        } else {
          float acc[4][4][8] = {};
          Loop<64>::run_buffered(q, smem, warp, warp / 4, warp % 4, m, n, acc,
              ar, br, ready, ready && !previous_compact, kCarry && next, next_m, next_n);
          if constexpr (!kCarry) {
            if (next) Loop<64>::issue_buffered_prefix(smem, warp, q, next_m, next_n);
          }
          if (AlignedM || m + 256 <= p.M) write<64, !regular && !kDouble>(p, smem, warp, lane, m, n, acc, c);
          else write<64, true>(p, smem, warp, lane, m, n, acc, c);
        }
        valid = next;
        ready = kCarry && next;
        previous_compact = compact;
        m = next_m; n = next_n;
      }
    }
  }
};

template <int N, int K, int Stages>
using BufferedBf16TnKernel = BufferedBf16Kernel<N, K, Stages, BufferedBf16Epilogue, true>;

template <int Stages>
using BufferedCarryBase = BF16GemmCuteFreeKernel<
    256, 256, 64, 64, 64, 64, Stages, true, true, true, true,
    cutlass::platform::integral_constant<GemmType, GemmType::Normal>,
    cutlass::bfloat16_t, 1, false, false, false, true, true, 2>;

template <int N, int K, int Stages>
using BufferedBf16TnCarryKernel = kernel::TilePipeline<
    BufferedCarryBase<Stages>, 256, 256, 64, Stages>;

// Reuse the dense mainloop and epilogue with offsets from the last partial wave.
template <class Base, int BM, int BN, bool Pack>
struct BufferedTailWave : Base {
  using Params = kernel::DenseGemmTailParams<cutlass::bfloat16_t>;
  struct Scheduler {
    const Params& p;
    uint32_t next;
    __device__ bool fetch_next_work(uint32_t& m, uint32_t& n) {
      const auto splits = p.split_m * p.split_n, total = p.count * splits;
      while (next < total + (Pack ? p.cols * (256 / BN) : 0)) {
        const auto task = next;
        next += gridDim.x;
        if (Pack && task >= total) {
          m = p.rows * 256;
          n = (task - total) * BN;
        } else {
          const auto parent = p.start + task / splits;
          const auto first = parent / (p.cols * p.group) * p.group;
          const auto local = parent % (p.cols * p.group);
          const auto height = min(p.group, p.rows - first);
          const auto col = local / height;
          m = (first + local % height) * 256 + task % splits / p.split_n * BM;
          if constexpr (256 % BM != 0)
            m += min(local % height, parent - p.start) * (p.split_m * BM - 256);
          n = (p.reverse && ((first / p.group) & 1) ? p.cols - 1 - col : col) * 256 + task % p.split_n * BN;
        }
        if (m < p.m && n < p.n) return true;
      }
      return false;
    }
  };

  __device__ void operator()(const Params& p, char* smem, const cutlass::bfloat16_t* bias = nullptr) {
    Scheduler scheduler{p, uint32_t(blockIdx.x)};
    this->run({p.a, p.b, p.d, p.m, p.n, p.k, p.lda, p.ldb, p.ldd, {}},
              smem, bias, &scheduler);
  }
};

} // namespace deep_gemm
