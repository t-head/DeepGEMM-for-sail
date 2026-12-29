#pragma once

#include <deep_gemm/impls/bf16_buffered_output.cuh>

namespace deep_gemm {

template <int WarpM, bool DoubleBuffered>
struct BufferedBf16BiasEpilogue : BufferedBf16Epilogue<WarpM, DoubleBuffered> {
  using Base = BufferedBf16Epilogue<WarpM, DoubleBuffered>;
  using Element = typename Base::Element;

  template <bool CheckRows, bool CheckCols, bool AnyRows = false>
  static __device__ __forceinline__ void store(
      char* scratch, int m, int n, int wr, int wc, int lane, Element* d, int ldd, int rows, int cols,
      float (&acc)[WarpM / 16][4][8], const Element* bias) {
    // All row fragments owned by this lane share the same pairs of columns.
    uint32_t pairs[4][2];
    constexpr int kWarpCols = 64;
    constexpr int kMmaCols = 16;
    constexpr int kLaneCols = 2;
    constexpr int kHalfCols = kMmaCols / 2;
    const int first = n + wc * kWarpCols + (lane % (kHalfCols / kLaneCols)) * kLaneCols;
    #pragma unroll
    for (int j = 0; j < kWarpCols / kMmaCols; ++j) {
      #pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int col = first + j * kMmaCols + half * kHalfCols;
        const uint32_t pair = !CheckCols || col < cols ? *reinterpret_cast<const uint32_t*>(bias + col) : 0;
        if constexpr (AnyRows) {
          pairs[j][half] = pair;
          continue;
        }
        #pragma unroll
        for (int i = 0; i < WarpM / 16; ++i) {
          #pragma unroll
          for (int row = 0; row < 2; ++row) {
            const int idx = (half * 2 + row) * kLaneCols;
            acc[i][j][idx] += __uint_as_float(pair << 16);
            acc[i][j][idx + 1] += __uint_as_float(pair & 0xffff0000u);
          }
        }
      }
    }
    Base::template store<CheckRows, CheckCols, AnyRows>(
        scratch, m, n, wr, wc, lane, d, ldd, rows, cols, acc, nullptr, pairs);
  }
};

template <int N, int K, int Stages>
using BufferedBf16BiasKernel = BufferedBf16Kernel<N, K, Stages, BufferedBf16BiasEpilogue>;

}  // namespace deep_gemm
