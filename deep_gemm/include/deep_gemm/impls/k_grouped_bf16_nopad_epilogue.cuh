#pragma once

#include <cstdint>
#include <cute/tensor.hpp>
#include <cutlass/arch/memory.h>
#include <deep_gemm/tix/cvt.cuh>

namespace deep_gemm {

// Compact K-grouped accumulation can read FP32 C independently of D.
template <typename AccT, typename DstT,
          uint32_t SHAPE_N, uint32_t BLOCK_N, uint32_t STRIDE_CM,
          bool kWithAccumulation = false, bool kZeroOutput = false, bool kSeparateC = false,
          class TAcc, class TCcC, class... Ts>
__device__ __forceinline__ void nopad_epilogue_no_tsm(TAcc& accum, const TCcC& tCcC, void* c_ptr,
                                             uint32_t c_row_base, uint32_t num_valid_rows,
                                             uint32_t blk_n_offset, const void* c_source = nullptr) {
    using namespace cute;
    static_assert((!kWithAccumulation && !kZeroOutput) || cute::is_same_v<DstT, float>,
                  "Accumulation and zero-output modes require FP32 output");
#if __HGGC_ARCH__ == 150
    CUTLASS_PRAGMA_UNROLL
    for (int warp_m = 0; warp_m < size<1>(tCcC); ++warp_m) {
        CUTLASS_PRAGMA_UNROLL
        for (int mma_m = 0; mma_m < size<0,1>(tCcC); ++mma_m) {
            const uint32_t local_row = get<0>(tCcC(make_coord(_0{}, mma_m, _0{}), warp_m, _0{}));
            const uint32_t row = c_row_base + local_row;
            if (local_row < num_valid_rows) {
                const auto offset = static_cast<size_t>(row) * STRIDE_CM + blk_n_offset;
                DstT* cur_c_ptr = reinterpret_cast<DstT*>(c_ptr) + offset;
                const DstT* cur_c_source = cur_c_ptr;
                if constexpr (kSeparateC)
                    cur_c_source = reinterpret_cast<const DstT*>(c_source) + offset;
                // Each fragment owns two adjacent output elements. Keep the
                // fused BF16 store and the FP32 store on the same traversal.
                // For FP32 beta=1, load a row's pairs before consuming any of
                // them so the compiler can overlap the independent C reads.
                if constexpr (cute::is_same_v<AccT, float> && cute::is_same_v<DstT, float> &&
                              STRIDE_CM % 2 == 0 && SHAPE_N % 2 == 0 && BLOCK_N % 2 == 0) {
                    // Contiguous tensors may still have a one-float storage
                    // offset. Keep the scalar path for such unaligned views.
                    auto addresses = reinterpret_cast<uintptr_t>(cur_c_ptr);
                    if constexpr (kSeparateC)
                        addresses |= reinterpret_cast<uintptr_t>(cur_c_source);
                    if ((addresses & (alignof(float2) - 1)) == 0) {
                        constexpr int kPairsPerMma = size<0,2>(TCcC{});
                        constexpr int kPairsPerRow = size<2>(TCcC{}) * kPairsPerMma;
                        float2 previous[kPairsPerRow] = {};
                        if constexpr (kWithAccumulation && !kZeroOutput) {
                            CUTLASS_PRAGMA_UNROLL
                            for (int warp_n = 0; warp_n < size<2>(tCcC); ++warp_n) {
                                CUTLASS_PRAGMA_UNROLL
                                for (int mma_n = 0; mma_n < kPairsPerMma; ++mma_n) {
                                    const size_t n_idx = get<1>(tCcC(make_coord(_0{}, mma_m, mma_n), warp_m, warp_n));
                                    cutlass::arch::global_load<float2, sizeof(float2)>(
                                        previous[warp_n * kPairsPerMma + mma_n], cur_c_source + n_idx,
                                        SHAPE_N % BLOCK_N == 0 || n_idx < SHAPE_N - blk_n_offset);
                                }
                            }
                        }
                        CUTLASS_PRAGMA_UNROLL
                        for (int warp_n = 0; warp_n < size<2>(tCcC); ++warp_n) {
                            CUTLASS_PRAGMA_UNROLL
                            for (int mma_n = 0; mma_n < kPairsPerMma; ++mma_n) {
                                const size_t n_idx = get<1>(tCcC(make_coord(_0{}, mma_m, mma_n), warp_m, warp_n));
                                float2 value = {};
                                if constexpr (!kZeroOutput) {
                                    const AccT* acc_ptr = cute::raw_pointer_cast(
                                        accum(make_coord(_, mma_m, mma_n), warp_m, warp_n).data());
                                    value = {acc_ptr[0], acc_ptr[1]};
                                    if constexpr (kWithAccumulation) {
                                        const auto old = previous[warp_n * kPairsPerMma + mma_n];
                                        value.x += old.x;
                                        value.y += old.y;
                                    }
                                }
                                cutlass::arch::global_store<float2, sizeof(float2)>(
                                    value, cur_c_ptr + n_idx,
                                    SHAPE_N % BLOCK_N == 0 || n_idx < SHAPE_N - blk_n_offset);
                            }
                        }
                        continue;
                    }
                }
                CUTLASS_PRAGMA_UNROLL
                for (int warp_n = 0; warp_n < size<2>(tCcC); ++warp_n) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int mma_n = 0; mma_n < size<0,2>(tCcC); ++mma_n) {
                        AccT* acc_ptr = cute::raw_pointer_cast(accum(make_coord(_, mma_m, mma_n), warp_m, warp_n).data());
                        const size_t n_idx = get<1>(tCcC(make_coord(_0{}, mma_m, mma_n), warp_m, warp_n));
                        if (SHAPE_N % BLOCK_N == 0 || n_idx < (SHAPE_N - blk_n_offset)) {
                            DstT* dst_ptr = cur_c_ptr + n_idx;
                            if constexpr (!cute::is_same_v<DstT, float>) {
                                // Preserve the existing fused BF16 conversion and packed store.
                                const uint32_t value = tix::cvt_rte_bf16x2_f32(acc_ptr[1], acc_ptr[0]);
                                *reinterpret_cast<uint32_t*>(dst_ptr) = value;
                            } else if constexpr (kZeroOutput) {
                                dst_ptr[0] = DstT(0);
                                if ((SHAPE_N % BLOCK_N == 0 && BLOCK_N % 2 == 0) || n_idx + 1 < SHAPE_N - blk_n_offset)
                                    dst_ptr[1] = DstT(0);
                            } else if constexpr (kWithAccumulation) {
                                if constexpr (kSeparateC)
                                    dst_ptr[0] = cur_c_source[n_idx] + acc_ptr[0];
                                else
                                    dst_ptr[0] += acc_ptr[0];
                                if ((SHAPE_N % BLOCK_N == 0 && BLOCK_N % 2 == 0) || n_idx + 1 < SHAPE_N - blk_n_offset) {
                                    if constexpr (kSeparateC)
                                        dst_ptr[1] = cur_c_source[n_idx + 1] + acc_ptr[1];
                                    else
                                        dst_ptr[1] += acc_ptr[1];
                                }
                            } else {
                                dst_ptr[0] = acc_ptr[0];
                                if ((SHAPE_N % BLOCK_N == 0 && BLOCK_N % 2 == 0) || n_idx + 1 < SHAPE_N - blk_n_offset)
                                    dst_ptr[1] = acc_ptr[1];
                            }
                        }
                    }
                }
            }
        }
    }
#else
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size(tCcC); ++i) {
        const size_t local_row = cute::get<0>(tCcC(i));
        if (local_row < num_valid_rows) {
            const size_t n_idx = cute::get<1>(tCcC(i));
            if (n_idx < (SHAPE_N - blk_n_offset)) {
                AccT* acc_ptr = cute::raw_pointer_cast(accum.data()) + accum.layout()(i);
                const auto offset = (static_cast<size_t>(c_row_base) + local_row) * STRIDE_CM + blk_n_offset + n_idx;
                DstT* dst_ptr = reinterpret_cast<DstT*>(c_ptr) + offset;
                if constexpr (kZeroOutput) {
                    *dst_ptr = DstT(0);
                } else if constexpr (kWithAccumulation) {
                    if constexpr (kSeparateC)
                        *dst_ptr = reinterpret_cast<const DstT*>(c_source)[offset] + *acc_ptr;
                    else
                        *dst_ptr += *acc_ptr;
                } else {
                    *dst_ptr = DstT(*acc_ptr);
                }
            }
        }
    }
#endif
}

// Full-CTA bounds and float4 alignment of D and the optional C source are
// checked by the caller.
// Adjacent N fragments permit pairing two MMA rows for contiguous C requests.
template <uint32_t STRIDE_CM, bool kSeparateC = false, bool kRollingC = false, class TAcc, class TCcC>
__device__ __forceinline__ void nopad_epilogue_no_tsm_float4(
        TAcc& accum, const TCcC& tCcC, float* c_ptr, uint32_t row_base,
        uint32_t n_offset, const float* c_source = nullptr) {
    using namespace cute;
    const float* c_load_ptr = c_ptr;
    if constexpr (kSeparateC)
        c_load_ptr = c_source;
    constexpr int kVectors = size<2>(TCcC{});
    constexpr bool kPairRows =
#if __HGGC_ARCH__ == 150
        is_same_v<decltype(stride<2>(TCcC{})), ScaledBasis<_16, 1>> && kVectors % 2 == 0;
#else
        false;
#endif
    constexpr int kRows = kPairRows ? 2 : 1;
    const bool odd_lane = (threadIdx.x & 1) != 0;
    const int lane_column = (threadIdx.x >> 2) & (kRows - 1);
    if constexpr (kRollingC && kPairRows && !kSeparateC) {
        constexpr int kMmaRows = size<0,1>(TCcC{});
        constexpr int kColumnPairs = kVectors / 2;
        constexpr int kPairs = size<1>(TCcC{}) * kMmaRows * kColumnPairs;
        const bool upper = (threadIdx.x & 4) != 0;
        const auto addresses = [&](auto index) {
            constexpr int pair = decltype(index)::value;
            constexpr int wm = pair / (kMmaRows * kColumnPairs);
            constexpr int mm = pair / kColumnPairs % kMmaRows;
            constexpr int wn = pair % kColumnPairs * 2;
            const uint32_t row = get<0>(tCcC(make_coord(_0{}, mm, _0{}), wm, _0{}));
            const uint32_t first_row = row_base + (row & ~1u);
            const auto col = get<1>(tCcC(make_coord(_0{}, mm, _0{}), wm, wn + lane_column)) +
                (odd_lane ? 6 : 0);
            return c_ptr + static_cast<size_t>(first_row) * STRIDE_CM + n_offset + col;
        };
        struct CPair {
            float4 values[2];
        };
        const auto load_pair = [&](auto index) {
            const auto* address = addresses(index);
            CPair c;
            CUTLASS_PRAGMA_UNROLL
            for (int row = 0; row < 2; ++row) {
                uint4 raw;
                asm volatile("ppu.ld.global.bl.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                             : "l"(address + row * STRIDE_CM));
                c.values[row] = {__uint_as_float(raw.x), __uint_as_float(raw.y),
                                 __uint_as_float(raw.z), __uint_as_float(raw.w)};
            }
            return c;
        };
        const auto store_pair = [&](auto index, const CPair& c) {
            constexpr int pair = decltype(index)::value;
            constexpr int wm = pair / (kMmaRows * kColumnPairs);
            constexpr int mm = pair / kColumnPairs % kMmaRows;
            constexpr int wn = pair % kColumnPairs * 2;
            float4 fragment[2];
            for_each(make_int_sequence<2>{}, [&](auto i) {
                const auto* a = raw_pointer_cast(accum(make_coord(_, mm, _0{}), wm, wn + i).data());
                const auto* b = raw_pointer_cast(accum(make_coord(_, mm, _1{}), wm, wn + i).data());
                const float x = __shfl_xor_sync(0xffffffffu, odd_lane ? a[0] : b[0], 1);
                const float y = __shfl_xor_sync(0xffffffffu, odd_lane ? a[1] : b[1], 1);
                fragment[i] = odd_lane ? float4{x, y, b[0], b[1]} : float4{a[0], a[1], x, y};
            });
            const auto send = upper ? fragment[0] : fragment[1];
            const float4 peer{__shfl_xor_sync(0xffffffffu, send.x, 4),
                              __shfl_xor_sync(0xffffffffu, send.y, 4),
                              __shfl_xor_sync(0xffffffffu, send.z, 4),
                              __shfl_xor_sync(0xffffffffu, send.w, 4)};
            if (upper) fragment[0] = peer;
            else fragment[1] = peer;
            auto* address = addresses(index);
            CUTLASS_PRAGMA_UNROLL
            for (int row = 0; row < 2; ++row) {
                const auto old = c.values[row];
                const auto data = fragment[row];
                const float4 value{old.x + data.x, old.y + data.y, old.z + data.z, old.w + data.w};
                asm volatile("ppu.st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
                             :: "l"(address + row * STRIDE_CM), "r"(__float_as_uint(value.x)),
                                "r"(__float_as_uint(value.y)), "r"(__float_as_uint(value.z)),
                                "r"(__float_as_uint(value.w)));
            }
        };
        // Each pair owns disjoint C/D vectors. Start the next demand reads
        // before writing the current pair, including across MMA rows.
        auto previous = load_pair(Int<0>{});
        for_each(make_int_sequence<kPairs>{}, [&](auto index) {
            constexpr int next_index = decltype(index)::value + 1;
            if constexpr (next_index < kPairs) {
                const auto next = load_pair(Int<next_index>{});
                store_pair(index, previous);
                previous = next;
            } else {
                store_pair(index, previous);
            }
        });
        return;
    }
    CUTLASS_PRAGMA_UNROLL
    for (int wm = 0; wm < size<1>(tCcC); ++wm) {
        CUTLASS_PRAGMA_UNROLL
        for (int mm = 0; mm < size<0,1>(tCcC); ++mm) {
            const uint32_t row = get<0>(tCcC(make_coord(_0{}, mm, _0{}), wm, _0{}));
            const uint32_t first_row = row_base + (row & ~(kRows - 1));
            auto address = [&](auto* base, int wn, int r) {
                const auto col = get<1>(tCcC(make_coord(_0{}, mm, _0{}), wm, wn + lane_column)) +
                    (odd_lane ? 6 : 0);
                return base + static_cast<size_t>(first_row + r) * STRIDE_CM + n_offset + col;
            };
            // Load the complete batch of old C before packing and storing.
            float4 previous[kVectors];
            CUTLASS_PRAGMA_UNROLL
            for (int wn = 0; wn < kVectors; wn += kRows) {
                CUTLASS_PRAGMA_UNROLL
                for (int r = 0; r < kRows; ++r) {
                    if constexpr (kPairRows) {
                        uint4 raw;
                        asm volatile("ppu.ld.global.bl.v4.u32 {%0, %1, %2, %3}, [%4];"
                                     : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                                     : "l"(address(c_load_ptr, wn, r)));
                        previous[wn + r] = {__uint_as_float(raw.x), __uint_as_float(raw.y),
                                            __uint_as_float(raw.z), __uint_as_float(raw.w)};
                    } else {
                        cutlass::arch::global_load<float4, sizeof(float4)>(
                            previous[wn + r], address(c_load_ptr, wn, r), true);
                    }
                }
            }
            CUTLASS_PRAGMA_UNROLL
            for (int wn = 0; wn < kVectors; wn += kRows) {
                float4 fragment[kRows];
                for_each(make_int_sequence<kRows>{}, [&](auto i) {
                    const auto* a = raw_pointer_cast(accum(make_coord(_, mm, _0{}), wm, wn + i).data());
                    const auto* b = raw_pointer_cast(accum(make_coord(_, mm, _1{}), wm, wn + i).data());
                    const float x = __shfl_xor_sync(0xffffffffu, odd_lane ? a[0] : b[0], 1);
                    const float y = __shfl_xor_sync(0xffffffffu, odd_lane ? a[1] : b[1], 1);
                    fragment[i] = odd_lane ? float4{x, y, b[0], b[1]} : float4{a[0], a[1], x, y};
                });
                if constexpr (kPairRows) {
                    // Lane bit 2 owns the adjacent row; exchange one float4.
                    const bool upper = (threadIdx.x & 4) != 0;
                    const auto send = upper ? fragment[0] : fragment[1];
                    const float4 peer{__shfl_xor_sync(0xffffffffu, send.x, 4),
                                      __shfl_xor_sync(0xffffffffu, send.y, 4),
                                      __shfl_xor_sync(0xffffffffu, send.z, 4),
                                      __shfl_xor_sync(0xffffffffu, send.w, 4)};
                    if (upper) fragment[0] = peer;
                    else fragment[1] = peer;
                }
                CUTLASS_PRAGMA_UNROLL
                for (int r = 0; r < kRows; ++r) {
                    const auto old = previous[wn + r];
                    const auto data = fragment[r];
                    const float4 value{old.x + data.x, old.y + data.y, old.z + data.z, old.w + data.w};
                    if constexpr (kPairRows) {
                        asm volatile("ppu.st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
                                     :: "l"(address(c_ptr, wn, r)), "r"(__float_as_uint(value.x)), "r"(__float_as_uint(value.y)),
                                        "r"(__float_as_uint(value.z)), "r"(__float_as_uint(value.w)));
                    } else {
                        cutlass::arch::global_store<float4, sizeof(float4)>(value, address(c_ptr, wn, r), true);
                    }
                }
            }
        }
    }
}

}  // namespace deep_gemm

// K-grouped BF16 wgrad: each expert reduces a distinct interval of token rows.
#include <cstdint>
#include <cute/numeric/integral_constant.hpp>
#include <cutlass/bfloat16.h>
#include <cutlass/arch/memory_ppu.h>
#include <deep_gemm/common/k_grouped_bf16_nopad_args.cuh>

namespace deep_gemm::k_grouped_nopad_wgrad {

using bf16w = cutlass::bfloat16_t;

// Two adjacent tc02 accumulator lanes cooperate on a contiguous FP32 vector.
struct WgradPairLaneLayout {
  static __device__ __forceinline__ constexpr int odd(int lane) { return lane & 1; }
  static __device__ __forceinline__ constexpr int local_base(int lane, int half) {
    return 2 * half + (odd(lane) ? 4 : 0);
  }
  static __device__ __forceinline__ constexpr int row(int lane, int half) {
    return (lane >> 2) + half * 8;
  }
  static __device__ __forceinline__ constexpr int col(int lane, int mma_n) {
    return mma_n * 16 + (lane & 2) * 2 + odd(lane) * 8;
  }
};

template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int STAGES, bool Accumulate, bool Indirect,
          PackedWgradRows Route = PackedWgradRows::Any, bool AddBF16 = false, bool OverwriteFP32 = false>
struct WgradEpilogue {
  static constexpr bool kDirectStore = OverwriteFP32;
  static constexpr bool kSupportsTail = Accumulate && !OverwriteFP32 && Route == PackedWgradRows::Long;
  static constexpr int WM = 64, WN = 64;
  static constexpr int kWarpsM = BLOCK_M / WM, kWarpsN = BLOCK_N / WN;
  static constexpr int kThreads = 32 * kWarpsM * kWarpsN;
  static constexpr int kMM = WM / 16, kMN = WN / 16;
  static constexpr int kRingBytes = STAGES * (BLOCK_M + BLOCK_N) * BLOCK_K * sizeof(bf16w);
  static constexpr int kStageRow = WN + 8;                                   // padded fp32 row (conflict-free)
  static constexpr int kStageWarpBytes = 8 * kStageRow * 4;                  // 8 rows per chunk per warp
  static constexpr int kStageOff = (kRingBytes + 1023) / 1024 * 1024;
  static_assert(BLOCK_M % 64 == 0 && BLOCK_N % 64 == 0 && STAGES >= 3, "wgrad tile layout");

  template <typename Output>
  static __device__ __forceinline__ Output* destination(KGroupedNopadGemmArgs const& p, int e) {
    if constexpr (Indirect)
      return static_cast<Output* const*>(p.source_c_ptr)[e];
    return static_cast<Output*>(p.c_ptr) + int64_t(e) * p.shape_m * p.shape_n;
  }

  static __device__ __forceinline__ uint32_t add_pair(uint32_t a, uint32_t b) {
    using Pair = __ppu_bfloat162;
    const auto sum = __hadd2(*reinterpret_cast<const Pair*>(&a), *reinterpret_cast<const Pair*>(&b));
    return *reinterpret_cast<const uint32_t*>(&sum);
  }

  static __device__ __forceinline__ void store_staged(KGroupedNopadGemmArgs const& p, char* smem, int e, int m0, int n0,
                                                      int warp_id, int warp_row, int warp_col, int lane,
                                                      float (&acc)[kMM][kMN][8]) {
    auto* dst = destination<bf16w>(p, e);
    float* buf = reinterpret_cast<float*>(smem + kStageOff + warp_id * kStageWarpBytes);
    const int t_row = lane >> 2, t_col = lane & 3;
    const int rr = lane >> 4, c4 = (lane & 15) * 4;
    #pragma unroll
    for (int i = 0; i < kMM; ++i) {
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int gr0 = m0 + warp_row * WM + i * 16 + h * 8;
        const int gc = n0 + warp_col * WN + c4;
        #pragma unroll
        for (int j = 0; j < kMN; ++j) {
          float* w = buf + t_row * kStageRow + j * 16 + 2 * t_col;
          *reinterpret_cast<float2*>(w) = make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
          *reinterpret_cast<float2*>(w + 8) = make_float2(acc[i][j][2 * (h + 2)], acc[i][j][2 * (h + 2) + 1]);
        }
        __syncwarp();
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
          const int row = v * 2 + rr;
          float4 x = *reinterpret_cast<const float4*>(buf + row * kStageRow + c4);
          uint32_t lo, hi;
          asm("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;\n" : "=r"(lo) : "f"(x.y), "f"(x.x));
          asm("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;\n" : "=r"(hi) : "f"(x.w), "f"(x.z));
          const int64_t off = int64_t(gr0 + row) * p.shape_n + gc;
          if constexpr (AddBF16) {
            // Round the update before addition to match BF16 overwrite followed by add.
            const auto* src = Indirect ? dst : static_cast<const bf16w*>(p.source_c_ptr) + int64_t(e) * p.shape_m * p.shape_n;
            const uint2 old = *reinterpret_cast<const uint2*>(src + off);
            lo = add_pair(lo, old.x);
            hi = add_pair(hi, old.y);
          }
          *reinterpret_cast<uint2*>(dst + off) = make_uint2(lo, hi);
        }
        __syncwarp();
      }
    }
  }

  // Raw FP32 AIU transfer, matching actlize_v1.0.0's linear.b32 form.
  static __device__ __forceinline__ void load_old_chunk(KGroupedNopadGemmArgs const& p, char* smem,
                                                        float const* D, int m0, int n0, int chunk) {
    constexpr int Rows = 16;
    constexpr int StageFloats = (BLOCK_M / WM) * Rows * BLOCK_N;
    float* dst = reinterpret_cast<float*>(smem) + (chunk & 1) * StageFloats;
    const uint64_t stride_w = uint64_t(p.shape_n) * 4, stride_n = stride_w * p.shape_m;
    #pragma unroll
    for (int wr = 0; wr < kWarpsM; ++wr) {
      uint32_t shared = static_cast<uint32_t>(__cvta_generic_to_shared(dst + wr * Rows * BLOCK_N));
      asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b32 "
        "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
        :: "r"(shared), "l"(D), "r"(p.shape_n), "r"(p.shape_m), "r"(1),
           "r"(BLOCK_N), "r"(Rows), "r"(1), "l"(stride_w), "l"(stride_n),
           "r"(n0), "r"(m0 + wr * WM + chunk * Rows), "r"(0), "r"(1));
    }
  }

  // Two old-gradient stages occupy the dead operand ring. Each stage contains
  // 16 rows from every warp-row stripe, with full block-N width. All warps keep
  // their original output ownership and FP32 accumulation order.
  static __device__ __forceinline__ void store_staged_aiu(KGroupedNopadGemmArgs const& p, char* smem,
                                                         int e, int m0, int n0, int warp_id,
                                                         int warp_row, int warp_col, int lane,
                                                         float (&acc)[kMM][kMN][8]) {
    constexpr int StageFloats = (BLOCK_M / WM) * 16 * BLOCK_N;
    static_assert(2 * StageFloats * 4 <= kRingBytes, "old-gradient stage capacity");
    auto* D = destination<float>(p, e);
    #pragma unroll
    for (int slot = 0; slot < 2; ++slot) {
      if (warp_id == 0) load_old_chunk(p, smem, D, m0, n0, slot);
      cutlass::arch::cp_async_fence();
    }
    #pragma unroll
    for (int i = 0; i < kMM; ++i) {
      cutlass::arch::cp_async_wait<1>();
      __syncthreads();
      float const* old = reinterpret_cast<float const*>(smem) + (i & 1) * StageFloats
                          + warp_row * 16 * BLOCK_N + warp_col * WN;
      // Pair lanes exchange the two values needed to assemble a contiguous
      // float4. No accumulator shared-memory repack or warp scratch is used.
      // Every warp instruction covers eight aligned 64-byte output row spans.
      using L = WgradPairLaneLayout;
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        if constexpr (Route == PackedWgradRows::Long) {
          if (n0 + warp_col * WN >= p.shape_n) continue;
        }
        #pragma unroll
        for (int j = 0; j < kMN; ++j) {
          // Select scalar values, not a runtime register-array index: dynamic
          // accumulator indexing could force the fragments into private memory.
          const int low = L::local_base(0, h), high = L::local_base(1, h);
          const float send0 = L::odd(lane) ? acc[i][j][low] : acc[i][j][high];
          const float send1 = L::odd(lane) ? acc[i][j][low + 1] : acc[i][j][high + 1];
          const float peer0 = __shfl_xor_sync(0xFFFFFFFFU, send0, 1);
          const float peer1 = __shfl_xor_sync(0xFFFFFFFFU, send1, 1);
          const float local0 = L::odd(lane) ? acc[i][j][high] : acc[i][j][low];
          const float local1 = L::odd(lane) ? acc[i][j][high + 1] : acc[i][j][low + 1];
          float4 x = L::odd(lane) ? make_float4(peer0, peer1, local0, local1)
                                   : make_float4(local0, local1, peer0, peer1);
          const int r = L::row(lane, h), c = L::col(lane, j);
          const float4 o = *reinterpret_cast<float4 const*>(old + r * BLOCK_N + c);
          x.x += o.x; x.y += o.y; x.z += o.z; x.w += o.w;
          const int gr = m0 + warp_row * WM + i * 16 + r;
          const int gc = n0 + warp_col * WN + c;
          __stcs(reinterpret_cast<float4*>(D + int64_t(gr) * p.shape_n + gc), x);
        }
      }
      __syncthreads(); // Every old-stage reader finishes before this slot is reused.
      if (warp_id == 0 && i + 2 < kMM) load_old_chunk(p, smem, D, m0, n0, i + 2);
      cutlass::arch::cp_async_fence();
    }
    cutlass::arch::cp_async_wait<0>();
    __syncthreads(); // Protect the next tile's operand-ring writes.
  }

  // Empty overwrite tiles need no MMA accumulator registers or shared staging.
  // Cover every element in the output tile, including empty experts.
  template <typename Output>
  static __device__ __forceinline__ void zero_output_tile(KGroupedNopadGemmArgs const& p, int e, int m0, int n0) {
    auto* dst = destination<Output>(p, e);
    constexpr int vector_size = sizeof(float4) / sizeof(Output);
    #pragma unroll
    for (int i = threadIdx.x; i < BLOCK_M * BLOCK_N / vector_size; i += kThreads) {
      const int row = i * vector_size / BLOCK_N;
      const int col = i * vector_size % BLOCK_N;
      __stcs(reinterpret_cast<float4*>(dst + int64_t(m0 + row) * p.shape_n + n0 + col),
             make_float4(0, 0, 0, 0));
    }
  }

  static __device__ __forceinline__ bool active(KGroupedNopadGemmArgs const& p) {
    if constexpr (Route != PackedWgradRows::Any) {
      const auto rows = __ldg(p.grouped_layout + p.num_groups - 1);
      const bool long_reduction = rows >= int64_t{kPackedWgradMinRowsPerExpert} * p.num_groups;
      return long_reduction == (Route == PackedWgradRows::Long);
    }
    return true;
  }

  static __device__ __forceinline__ void empty(KGroupedNopadGemmArgs const& p, int expert, int m0, int n0) {
    if constexpr (OverwriteFP32) {
      zero_output_tile<float>(p, expert, m0, n0);
    } else if constexpr (AddBF16) {
      if (!Indirect && p.source_c_ptr != p.c_ptr) {
        const int64_t base = int64_t(expert) * p.shape_m * p.shape_n;
        auto* dst = static_cast<bf16w*>(p.c_ptr) + base;
        auto* src = static_cast<const bf16w*>(p.source_c_ptr) + base;
        for (int i = threadIdx.x; i < BLOCK_M * BLOCK_N; i += kThreads) {
          const int off = (m0 + i / BLOCK_N) * p.shape_n + n0 + i % BLOCK_N;
          dst[off] = src[off];
        }
      }
    } else if constexpr (!Accumulate) zero_output_tile<bf16w>(p, expert, m0, n0);
  }

  template <class Tensor>
  static __device__ __forceinline__ void store(KGroupedNopadGemmArgs const& p, char* smem, int expert,
                                               int m0, int n0, int warp_id, Tensor const& accum) {
    // CuTe assigns consecutive warps along M. Each MMA fragment owns eight FP32 values.
    const int warp_row = warp_id % kWarpsM, warp_col = warp_id / kWarpsM;
    const int lane = threadIdx.x % 32;
    float acc[kMM][kMN][8];
    #pragma unroll
    for (int i = 0; i < kMM; ++i)
      #pragma unroll
      for (int j = 0; j < kMN; ++j)
        #pragma unroll
        for (int t = 0; t < 8; ++t)
          acc[i][j][t] = accum(t, i, j);
    if constexpr (Accumulate)
      store_staged_aiu(p, smem, expert, m0, n0, warp_id, warp_row, warp_col, lane, acc);
    else
      store_staged(p, smem, expert, m0, n0, warp_id, warp_row, warp_col, lane, acc);
  }
};

}  // namespace deep_gemm::k_grouped_nopad_wgrad
