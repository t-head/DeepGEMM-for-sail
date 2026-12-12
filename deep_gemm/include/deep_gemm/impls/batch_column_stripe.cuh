#pragma once
#include <deep_gemm/cute_free/arch/ppu_common.cuh>

namespace deep_gemm {

template <int Height, bool Stream = false>
CUTLASS_DEVICE void load_batch_fp8(uint32_t dst, const void* src, uint64_t stride, int k, int valid, int width, int row = 0) {
  const uint64_t span = stride * valid;
  if constexpr (Stream) {
    asm volatile("ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.LLC::128B.padz.swzl.b8 "
                 "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
                 :: "r"(dst), "l"(src), "r"(width), "r"(valid), "r"(1), "r"(128), "r"(Height ? Height : valid), "r"(1),
                    "l"(stride), "l"(span), "r"(k), "r"(row), "r"(0), "r"(0) : "memory");
  } else {
    asm volatile("ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b8 "
                 "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
                 :: "r"(dst), "l"(src), "r"(width), "r"(valid), "r"(1), "r"(128), "r"(Height ? Height : valid), "r"(1),
                    "l"(stride), "l"(span), "r"(k), "r"(row), "r"(0), "r"(0) : "memory");
  }
}

// Distribute 32-column units across a wave. A stripe can cross one head
// boundary. Charge its second A against the same stage's B capacity.
template <int N, int K, int Groups, int BM, int WM, int WN, class Element, unsigned Grid, bool Partial, int ActiveRows>
struct BatchColumnStripe {
  static constexpr int Unit = 32, BN = 256, BK = 128, WarpsM = BM / WM;
  // Each four-lane group of a full narrow tile writes a 64-byte row.
  static constexpr bool FullNarrow = BM == Unit && WN == Unit && !Partial;
  static constexpr bool VectorA = BM == Unit || (WM > Unit && ActiveRows < BM);
  static_assert(BM % Unit == 0 && BM % WM == 0 && (WN == Unit || WN == 2 * Unit));

  int first, width, warp, rows;
  uint32_t base;
  const Element *a, *b;
  int64_t lda, head_stride;

  CUTLASS_DEVICE static int edge(unsigned i) {
    constexpr unsigned span = N / Unit, extra = BM / Unit;
    const unsigned pos = Groups * (span + extra) * i / Grid;
    if constexpr (extra == 1)
      return Unit * (pos - Groups * i / Grid);
    return Unit * (pos / (span + extra) * span + min(span, pos % (span + extra)));
  }

  CUTLASS_DEVICE int split() const { return N - unsigned(first) % N; }

  // A warp uses only one head. The first warp past a partial fragment
  // starts at the head boundary instead of skipping its first 32 columns.
  CUTLASS_DEVICE int begin() const {
    const int x = warp / WarpsM * WN;
    if constexpr (WN == Unit) return x;
    return x >= split() ? x - split() % WN : x;
  }

  CUTLASS_DEVICE int available() const {
    return (begin() < split() ? min(width, split()) : width) - begin();
  }

  CUTLASS_DEVICE void issue(int stage, int tile, int stages) const {
    const uint32_t dst = base + stage * (BN + BM) * BK;
    if (warp == 0) {
      // Keep the initial prefetch unchanged. Use regular B loads for the
      // last two pipeline windows, where fewer later loads compete for cache.
      const bool tail = tile >= stages && tile >= K / BK - 2 * stages;
      if (!tail && ((blockIdx.x + tile) & 1))
        load_batch_fp8<0, true>(dst, b, K, tile * BK, width, K);
      else
        load_batch_fp8<0>(dst, b, K, tile * BK, width, K);
    }

    // Each warp copies four rows. For a single 32-row slice repeat the last
    // valid row to keep all lanes active. Wider partial tiles skip padding.
    auto load_a = [&](uint32_t addr, const Element* src) {
      if constexpr (!VectorA) {
        load_batch_fp8<BM>(addr, src, lda, tile * BK, rows, K);
        return;
      }
      constexpr int RowsPerCopy = 4 * WarpsM * (BN / WN);
      CUTLASS_PRAGMA_UNROLL
      for (int start = 0; start < BM; start += RowsPerCopy) {
        const int row = start + threadIdx.x / 8;
        if constexpr (BM > Unit) {
          if (row >= rows) continue;
        }
        const int from = BM == Unit && Partial ? min(row, rows - 1) : row;
        const int col = threadIdx.x % 8 * 16;
        const auto sm = addr + row * BK + (col ^ (row % 8 * 16));
        const auto gm = src + from * int(lda) + tile * BK + col;
        asm volatile("ppu.cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(sm), "l"(gm) : "memory");
      }
    };
    if (VectorA || warp == 0) {
      load_a(dst + BN * BK, a);
      if (split() < width) {
        if constexpr (VectorA && BM > Unit) {
          if (warp == 0)
            load_batch_fp8<BM>(dst + (BN - BM) * BK, a + head_stride, lda, tile * BK, rows, K);
        } else
          load_a(dst + (BN - BM) * BK, a + head_stride);
      }
    }
  }

  // Transpose a 4x4 group of BF16 pairs so each lane owns eight adjacent columns.
  template <class D>
  CUTLASS_DEVICE static void store_row(D* dst, unsigned (&v)[4], int lane) {
    auto exchange = [&](unsigned& x, unsigned& y, int bit) {
      const bool high = lane & bit;
      const unsigned peer = __shfl_xor_sync(0xffffffffu, high ? x : y, bit);
      if (high) x = peer;
      else y = peer;
    };
    exchange(v[0], v[2], 2);
    exchange(v[1], v[3], 2);
    exchange(v[0], v[1], 1);
    exchange(v[2], v[3], 1);

    asm volatile("ppu.st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]) : "memory");
  }

  template <class A, class B, class Step>
  CUTLASS_DEVICE void read(A& ra, B& rb, Step step, int stage) const {
    // TSM addresses use 16-byte units. Keep inactive warps within this stage.
    const int col = begin() < width ? begin() : 0;
    const int slot = (base + stage * (BN + BM) * BK) / 16 + int(step) * 2;
    const int ia = slot + ((col >= split() ? BN - BM : BN) + warp % WarpsM * WM) * (BK / 16);
    const int ib = slot + col * (BK / 16);
    CUTLASS_PRAGMA_UNROLL
    for (int f = 0; f < WM / 16; ++f)
      cute::PPU0015_TSM_LD_SWZL_IMPL<Element, false>{}(
          reinterpret_cast<int*>(ra(cute::_, f, step).data()), ia + f * BK, 1, 64, 0);
    CUTLASS_PRAGMA_UNROLL
    for (int f = 0; f < WN / 16; ++f)
      cute::PPU0015_TSM_LD_SWZL_IMPL<Element, false>{}(
          reinterpret_cast<int*>(rb(cute::_, f, step).data()), ib + f * BK, 64, 1, 0);
  }
};

} // namespace deep_gemm
