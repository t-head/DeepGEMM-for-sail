#pragma once

#include <cstdint>
#include <type_traits>
#include <cutlass/array.h>
#include <cutlass/bfloat16.h>
#include <deep_gemm/cute_free/epilogue/epilogue_traits.cuh>

namespace deep_gemm {
namespace epilogue {

// =============================================================================
// Epilogue: writes a warp's MMA accumulator tile back to global memory.
//
// Two orthogonal axes:
//   - CLayoutT : the accumulator register->coordinate layout, a property of the
//                MMA instruction SHAPE (shared across element types). Provides
//                kMmaM/kMmaN, the thread decomposition and the half-tile offsets.
//   - Element  : the OUTPUT element type, resolved via EpilogueElementTraits to
//                its storage/packed types and the f32->Element cvt instruction.
//
// The register->coordinate MAPPING below (which d[i] lands on which row/col) is
// specific to the tc02 16x16 CLayout; a genuinely different MMA layout needs its
// own epilogue mapping.
//
//   CLayoutT  : accumulator layout (e.g. mma::Tc02Mma16x16x16CLayout)
//   Element   : output element type (cutlass::bfloat16_t or float)
//   WARP_M    : warp tile M (sets kMmasPerWarpM = WARP_M / kMmaM)
//   WARP_N    : warp tile N (sets kMmasPerWarpN = WARP_N / kMmaN)
//   IsAlignedN: whether N is a multiple of BLOCK_N (eliminates col checks)
// =============================================================================

template <typename Element, typename CLayoutT, int WARP_M, int WARP_N, bool IsAlignedN, bool UsePackedStore>
struct Epilogue {
  using ElementOutput = Element;
  using CLayout = CLayoutT;
  using ElemTraits  = EpilogueElementTraits<Element>;
  using StorageType = typename ElemTraits::StorageType;
  using PackedType  = typename ElemTraits::PackedType;

  static constexpr int kMmaM          = CLayout::kMmaM;
  static constexpr int kMmaN          = CLayout::kMmaN;
  static constexpr int kHalfMmaM      = CLayout::kHalfMmaM;
  static constexpr int kHalfMmaN      = CLayout::kHalfMmaN;
  static constexpr int kThreadsCol    = CLayout::kThreadsCol;
  static constexpr int kColsPerThread = CLayout::kColsPerThread;
  static constexpr int kAccumPerThread = CLayout::kAccumPerThread;
  static constexpr int kVecWidth      = ElemTraits::kVecWidth;
  static constexpr int kMmasPerWarpM  = WARP_M / kMmaM;
  static constexpr int kMmasPerWarpN  = WARP_N / kMmaN;
  static constexpr bool kIsAlignedN   = IsAlignedN;

  // C and D share a contiguous row layout. Only the with-C specialization
  // issues this read, after the caller's row and pair bounds checks.
  template <bool WithC>
  static __device__ __forceinline__ void store_pair(
      StorageType* dst, Element* d, Element const* c, float hi, float lo) {
    if constexpr (WithC) {
      auto offset = dst - reinterpret_cast<StorageType*>(d);
      const auto src = *reinterpret_cast<PackedType const*>(c + offset);
      ElemTraits::add_pair(src, lo, hi);
    }
    *reinterpret_cast<PackedType*>(dst) = ElemTraits::cvt_pack(hi, lo);
  }

  // Called after WarpKReduce, before packing or converting the FP32 fragment.
  // Adds one value per output column from `bias` to every row of the lane's
  // FP32 fragment `accum` in place. The block column origin `n_offset`, warp
  // column `warp_col`, and warp lane `lane` locate the columns; `max_col` is
  // the exclusive matrix bound.
  static __device__ __forceinline__ void add_row_bias(
      int n_offset, int warp_col, int lane, int max_col, Element const* bias,
      float (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread]) {
    const int first = n_offset + warp_col * WARP_N + (lane % kThreadsCol) * kColsPerThread;
    #pragma unroll
    for (int ni = 0; ni < kMmasPerWarpN; ++ni) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col = first + ni * kMmaN + (j / 2) * kHalfMmaN + j % 2;
        const float value = (IsAlignedN || col < max_col) ? float(bias[col]) : 0.f;
        const int idx = (j / 2) * 4 + j % 2;
        #pragma unroll
        for (int mi = 0; mi < kMmasPerWarpM; ++mi) {
          accum[mi][ni][idx] += value;
          accum[mi][ni][idx + 2] += value;
        }
      }
    }
  }

  // Add the previous BF16 residual before the single output conversion.
  // Adds values from `residual` into the lane's FP32 fragment `accum` in place.
  // The block origin (`m_offset`, `n_offset`), warp coordinates (`warp_row`,
  // `warp_col`), and `lane` select elements. `ldd` is the residual row stride
  // in elements; `max_row` and `max_col` are exclusive bounds.
  static __device__ __forceinline__ void add_residual(
      int m_offset, int n_offset, int warp_row, int warp_col, int lane,
      Element const* residual, int ldd, int max_row, int max_col,
      float (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread]) {
    const int first_m = m_offset + warp_row * WARP_M + lane / kThreadsCol;
    const int first_n = n_offset + warp_col * WARP_N + lane % kThreadsCol * kColsPerThread;
    #pragma unroll
    for (int mi = 0; mi < kMmasPerWarpM; ++mi) {
      #pragma unroll
      for (int ni = 0; ni < kMmasPerWarpN; ++ni) {
        #pragma unroll
        for (int r = 0; r < kAccumPerThread; r += 2) {
          const int m = first_m + mi * kMmaM + (r / 2 % 2) * kHalfMmaM;
          const int n = first_n + ni * kMmaN + (r / 4) * kHalfMmaN;
          if (m < max_row && (IsAlignedN || n < max_col)) {
            const Element* ptr = residual + int64_t(m) * ldd + n;
            if constexpr (UsePackedStore) {
              // The packed-store contract guarantees pair alignment and even N.
              using Pair = cutlass::AlignedArray<Element, 2, 2 * sizeof(Element)>;
              const auto pair = *reinterpret_cast<const Pair*>(ptr);
              accum[mi][ni][r] += float(pair[0]);
              accum[mi][ni][r + 1] += float(pair[1]);
            } else {
              accum[mi][ni][r] += float(ptr[0]);
              if (IsAlignedN || n + 1 < max_col) accum[mi][ni][r + 1] += float(ptr[1]);
            }
          }
        }
      }
    }
  }

  /// Store one warp's accumulator tile to global memory D.
  ///   - m_offset/n_offset : tile origin in the output matrix
  ///   - warp_row/warp_col : warp position within the tile
  ///   - lane              : lane id (0..31)
  ///   - ptr_D / ldd       : output base pointer and leading dimension
  ///   - max_row / max_col : output extents (M, N) for boundary checks
  ///   - accum             : per-thread accumulator fragment
  template <bool WithC = false>
  static __device__ __forceinline__ void store(
      int m_offset, int n_offset, int warp_row, int warp_col, int lane,
      Element* ptr_D, int ldd, int max_row, int max_col,
      float const (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread],
      Element const* ptr_C = nullptr) {
    static_assert(!WithC || UsePackedStore, "With-C requires pair-aligned C/D and even N");
    const int t_row = lane / kThreadsCol;  // 0..kThreadsRow-1
    const int t_col = lane % kThreadsCol;  // 0..kThreadsCol-1

    // tc02 16x16 accumulator CLayout (from CuTe PPU0015_16x16_Row CLayout).
    // Register mapping (kHalfMmaM = kMmaM/2, kHalfMmaN = kMmaN/2):
    //   d[0] -> C[t_row         ][t_col*kColsPerThread           ]
    //   d[1] -> C[t_row         ][t_col*kColsPerThread + 1       ]
    //   d[2] -> C[t_row+kHalfMmaM][t_col*kColsPerThread          ]
    //   d[3] -> C[t_row+kHalfMmaM][t_col*kColsPerThread + 1      ]
    //   d[4] -> C[t_row         ][t_col*kColsPerThread + kHalfMmaN]
    //   d[5] -> C[t_row         ][t_col*kColsPerThread + kHalfMmaN + 1]
    //   d[6] -> C[t_row+kHalfMmaM][t_col*kColsPerThread + kHalfMmaN]
    //   d[7] -> C[t_row+kHalfMmaM][t_col*kColsPerThread + kHalfMmaN + 1]
    // Adjacent pairs packed by ElemTraits::cvt_pack: (d0,d1),(d2,d3),(d4,d5),(d6,d7)
    // Pointer-increment mode: only one multiply for base_ptr, rest are additions.

    const int first_row = m_offset + warp_row * WARP_M + t_row;
    const int first_col = n_offset + warp_col * WARP_N + t_col * kColsPerThread;

    StorageType* base_ptr = reinterpret_cast<StorageType*>(ptr_D)
                            + int64_t(first_row) * ldd + first_col;

    const int row_half_stride = kHalfMmaM * ldd;  // row0 -> row(kHalfMmaM) offset (elements)
    const int mma_m_stride    = kMmaM * ldd;      // mma_m inter-row stride

    if constexpr (!UsePackedStore) {
      // Odd row strides or unaligned output cannot use 32-bit stores. Each
      // lane owns two adjacent columns, which are independently bounded.
      #pragma unroll
      for (int mi = 0; mi < kMmasPerWarpM; ++mi) {
        const int rows[2] = {first_row + mi * kMmaM, first_row + mi * kMmaM + kHalfMmaM};
        #pragma unroll
        for (int ni = 0; ni < kMmasPerWarpN; ++ni) {
          const int col = first_col + ni * kMmaN;
          #pragma unroll
          for (int r = 0; r < 2; ++r) {
            if (rows[r] < max_row) {
              #pragma unroll
              for (int h = 0; h < 2; ++h) {
                const int c = col + h * kHalfMmaN;
                const int idx = 2 * r + 4 * h;
                if (c < max_col) {
                  StorageType* dst = reinterpret_cast<StorageType*>(ptr_D) + int64_t(rows[r]) * ldd + c;
                  if constexpr (cutlass::platform::is_same_v<Element, float>) {
                    dst[0] = accum[mi][ni][idx];
                    if (c + 1 < max_col) dst[1] = accum[mi][ni][idx + 1];
                  } else {
                    const PackedType packed = ElemTraits::cvt_pack(accum[mi][ni][idx + 1], accum[mi][ni][idx]);
                    dst[0] = static_cast<StorageType>(packed);
                    if (c + 1 < max_col) dst[1] = static_cast<StorageType>(packed >> 16);
                  }
                }
              }
            }
          }
        }
      }
    } else if constexpr (kIsAlignedN) {
      StorageType* mma_m_base = base_ptr;

      #pragma unroll
      for (int mma_m = 0; mma_m < kMmasPerWarpM; ++mma_m) {
        const int row0    = first_row + mma_m * kMmaM;
        const int rowHalf = row0 + kHalfMmaM;

        // row0 stores: d[0],d[1] and d[4],d[5]
        if (row0 < max_row) {
          StorageType* mma_n_ptr = mma_m_base;
          #pragma unroll
          for (int mma_n = 0; mma_n < kMmasPerWarpN; ++mma_n) {
            store_pair<WithC>(mma_n_ptr, ptr_D, ptr_C, accum[mma_m][mma_n][1], accum[mma_m][mma_n][0]);
            store_pair<WithC>(mma_n_ptr + kHalfMmaN, ptr_D, ptr_C, accum[mma_m][mma_n][5], accum[mma_m][mma_n][4]);
            mma_n_ptr += kMmaN;
          }
        }

        // rowHalf stores: d[2],d[3] and d[6],d[7]
        if (rowHalf < max_row) {
          StorageType* mma_n_ptr = mma_m_base;
          #pragma unroll
          for (int mma_n = 0; mma_n < kMmasPerWarpN; ++mma_n) {
            store_pair<WithC>(mma_n_ptr + row_half_stride, ptr_D, ptr_C, accum[mma_m][mma_n][3], accum[mma_m][mma_n][2]);
            store_pair<WithC>(mma_n_ptr + row_half_stride + kHalfMmaN, ptr_D, ptr_C, accum[mma_m][mma_n][7], accum[mma_m][mma_n][6]);
            mma_n_ptr += kMmaN;
          }
        }

        mma_m_base += mma_m_stride;
      }
    } else {
      bool col0_valid[kMmasPerWarpN];
      bool colHalf_valid[kMmasPerWarpN];
      #pragma unroll
      for (int mma_n = 0; mma_n < kMmasPerWarpN; ++mma_n) {
        const int col0 = first_col + mma_n * kMmaN;
        col0_valid[mma_n]    = col0 + kVecWidth - 1 < max_col;
        colHalf_valid[mma_n] = col0 + kHalfMmaN + kVecWidth - 1 < max_col;
      }

      StorageType* mma_m_base = base_ptr;

      #pragma unroll
      for (int mma_m = 0; mma_m < kMmasPerWarpM; ++mma_m) {
        const int row0    = first_row + mma_m * kMmaM;
        const int rowHalf = row0 + kHalfMmaM;
        const bool row0_valid    = row0 < max_row;
        const bool rowHalf_valid = rowHalf < max_row;
        StorageType* mma_n_ptr = mma_m_base;

        if (row0_valid || rowHalf_valid) {
          #pragma unroll
          for (int mma_n = 0; mma_n < kMmasPerWarpN; ++mma_n) {
            const bool c0 = col0_valid[mma_n];
            const bool ch = colHalf_valid[mma_n];

            // d[0],d[1] -> (row0, col0:col0+kVecWidth-1)  -- packed store
            if (row0_valid && c0) {
              store_pair<WithC>(mma_n_ptr, ptr_D, ptr_C, accum[mma_m][mma_n][1], accum[mma_m][mma_n][0]);
            }

            // d[4],d[5] -> (row0, colHalf:colHalf+kVecWidth-1)
            if (row0_valid && ch) {
              store_pair<WithC>(mma_n_ptr + kHalfMmaN, ptr_D, ptr_C, accum[mma_m][mma_n][5], accum[mma_m][mma_n][4]);
            }

            // d[2],d[3] -> (rowHalf, col0:col0+kVecWidth-1)
            if (rowHalf_valid && c0) {
              store_pair<WithC>(mma_n_ptr + row_half_stride, ptr_D, ptr_C, accum[mma_m][mma_n][3], accum[mma_m][mma_n][2]);
            }

            // d[6],d[7] -> (rowHalf, colHalf:colHalf+kVecWidth-1)
            if (rowHalf_valid && ch) {
              store_pair<WithC>(mma_n_ptr + row_half_stride + kHalfMmaN, ptr_D, ptr_C, accum[mma_m][mma_n][7], accum[mma_m][mma_n][6]);
            }

            mma_n_ptr += kMmaN;  // column increment (kMmaN elements)
          }
        }
        mma_m_base += mma_m_stride;  // row increment
      }
    }
  }

  // ReadGlobalC is false after shared C has already been added to accum.
  // Otherwise the ordinary pair store reads C immediately before writing D.
  template <bool ReadGlobalC>
  static __device__ __forceinline__ void store_with_c(
      int m_offset, int n_offset, int warp_row, int warp_col, int lane,
      Element* ptr_D, int ldd, int max_row, int max_col,
      float const (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread],
      Element const* ptr_C = nullptr) {
    if constexpr (!ReadGlobalC && cutlass::platform::is_same_v<Element, cutlass::bfloat16_t> &&
                  kIsAlignedN && kMmasPerWarpN % 2 == 0) {
      if (reinterpret_cast<uintptr_t>(ptr_D) % 16 == 0 && ldd % 8 == 0) {
        store_bf16_vector(m_offset, n_offset, warp_row, warp_col, lane, ptr_D, ldd, max_row, accum);
        return;
      }
    }
    store<ReadGlobalC>(m_offset, n_offset, warp_row, warp_col, lane,
                      ptr_D, ldd, max_row, max_col, accum, ptr_C);
  }

 private:
  static __device__ __forceinline__ uint2 pack_bf16_quartet(
      float const (&values)[8], int half, int lane) {
    const uint32_t left = ElemTraits::cvt_pack(values[2 * half + 1], values[2 * half]);
    const uint32_t right = ElemTraits::cvt_pack(values[2 * half + 5], values[2 * half + 4]);
    const bool odd = (lane & 1) != 0;
    const uint32_t peer = __shfl_xor_sync(0xffffffffu, odd ? left : right, 1);
    return odd ? uint2{peer, right} : uint2{left, peer};
  }

  // C has been added in FP32. The caller guarantees full N tiles and aligned D rows.
  // Keep all lanes in the exchange, including lanes outside an M tail.
  static __device__ __forceinline__ void store_bf16_vector(
      int m0, int n0, int warp_row, int warp_col, int lane,
      Element* d, int stride, int m,
      float const (&acc)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread]) {
    static_assert(cutlass::platform::is_same_v<Element, cutlass::bfloat16_t>);
    static_assert(kMmaM == 16 && kMmaN == 16 &&
                  kThreadsCol == 4 && kColsPerThread == 2 && kAccumPerThread == 8);
    static_assert(kMmasPerWarpN % 2 == 0);
    const int row_origin = m0 + warp_row * WARP_M + lane / 4;
    const int col_origin = n0 + warp_col * WARP_N;
    #pragma unroll
    for (int i = 0; i < kMmasPerWarpM; ++i) {
      #pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int row = row_origin + i * 16 + half * 8;
        #pragma unroll
        for (int j = 0; j < kMmasPerWarpN; j += 2) {
          const uint2 first = pack_bf16_quartet(acc[i][j], half, lane);
          const uint2 second = pack_bf16_quartet(acc[i][j + 1], half, lane);
          const bool upper_atom = (lane & 2) != 0;
          const uint2 send = upper_atom ? first : second;
          const uint2 peer{__shfl_xor_sync(0xffffffffu, send.x, 2),
                           __shfl_xor_sync(0xffffffffu, send.y, 2)};
          const uint4 value = upper_atom ? uint4{peer.x, peer.y, second.x, second.y}
                                        : uint4{first.x, first.y, peer.x, peer.y};
          const int col = col_origin + j * 16 + (lane & 3) * 8;
          if (row < m)
            *reinterpret_cast<uint4*>(d + int64_t(row) * stride + col) = value;
        }
      }
    }
  }
};

} // namespace epilogue
} // namespace deep_gemm
