#pragma once
// K-grouped BF16 wgrad: each expert reduces a distinct interval of token rows.
#include <cstdint>
#include <cute/numeric/integral_constant.hpp>
#include <cutlass/bfloat16.h>
#include <cutlass/arch/memory_ppu.h>
#include <deep_gemm/common/k_grouped_bf16_nopad_args.cuh>
#include <deep_gemm/scheduler/k_grouped_nopad_scheduler.cuh>
#include <deep_gemm/impls/ppu0015_bf16_gemm_cute_free.cuh>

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
struct WgradKernel {
  static constexpr int WM = 64, WN = 64;
  // dY [rows, M] and X [rows, N] both have unit stride in the output
  // dimension. The shared dense mainloop transposes both fragments on load.
  using Tag = cutlass::platform::integral_constant<GemmType, GemmType::Normal>;
  using Kernel = BF16GemmCuteFreeKernel<BLOCK_M, BLOCK_N, BLOCK_K, WM, WN, BLOCK_K, STAGES,
                                        true, false, true, true, Tag, bf16w,
                                        1, true, false, false, /*AMajorM=*/true, /*BMajorN=*/true>;
  using Loop = typename Kernel::Mainloop;
  static constexpr int kWarpsM = Kernel::kWarpsM, kWarpsN = Kernel::kWarpsN;
  static constexpr int kThreads = Kernel::kThreads;
  static constexpr int kMM = Kernel::kMmasPerWarpM, kMN = Kernel::kMmasPerWarpN;
  static constexpr int kRingBytes = Kernel::SharedStorageSize;
  static constexpr int kStageRow = WN + 8;                                   // padded fp32 row (conflict-free)
  static constexpr int kStageWarpBytes = 8 * kStageRow * 4;                  // 8 rows per chunk per warp
  static constexpr int kStageOff = (kRingBytes + 1023) / 1024 * 1024;
  static_assert(BLOCK_M % 64 == 0 && BLOCK_N % 64 == 0 && STAGES >= 3, "wgrad tile layout");

  static __device__ __forceinline__ bf16w* bf16_destination(KGroupedNopadGemmArgs const& p, int e) {
    if constexpr (Indirect)
      return static_cast<bf16w* const*>(p.source_c_ptr)[e];
    return static_cast<bf16w*>(p.c_ptr) + int64_t(e) * p.shape_m * p.shape_n;
  }

  static __device__ __forceinline__ uint32_t add_pair(uint32_t a, uint32_t b) {
    using Pair = __ppu_bfloat162;
    const auto sum = __hadd2(*reinterpret_cast<const Pair*>(&a), *reinterpret_cast<const Pair*>(&b));
    return *reinterpret_cast<const uint32_t*>(&sum);
  }

  static __device__ __forceinline__ void store_staged(KGroupedNopadGemmArgs const& p, char* smem, int e, int m0, int n0,
                                                      int warp_id, int warp_row, int warp_col, int lane,
                                                      float (&acc)[kMM][kMN][8]) {
    auto* dst = bf16_destination(p, e);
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
      uint32_t shared = deep_gemm::arch::smem_ptr_to_uint(dst + wr * Rows * BLOCK_N);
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
    float* D;
    if constexpr (Indirect)
      D = static_cast<float* const*>(p.source_c_ptr)[e];
    else
      D = static_cast<float*>(p.c_ptr) + int64_t(e) * p.shape_m * p.shape_n;
    #pragma unroll
    for (int slot = 0; slot < 2; ++slot) {
      if (!OverwriteFP32 && warp_id == 0) load_old_chunk(p, smem, D, m0, n0, slot);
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
          if constexpr (!OverwriteFP32) {
            const float4 o = *reinterpret_cast<float4 const*>(old + r * BLOCK_N + c);
            x.x += o.x; x.y += o.y; x.z += o.z; x.w += o.w;
          }
          const int gr = m0 + warp_row * WM + i * 16 + r;
          const int gc = n0 + warp_col * WN + c;
          __stcs(reinterpret_cast<float4*>(D + int64_t(gr) * p.shape_n + gc), x);
        }
      }
      __syncthreads(); // Every old-stage reader finishes before this slot is reused.
      if (!OverwriteFP32 && warp_id == 0 && i + 2 < kMM) load_old_chunk(p, smem, D, m0, n0, i + 2);
      cutlass::arch::cp_async_fence();
    }
    cutlass::arch::cp_async_wait<0>();
    __syncthreads(); // Protect the next tile's operand-ring writes.
  }

  // Empty overwrite tiles need no MMA accumulator registers or shared staging.
  // Cover every element in the output tile, including empty experts.
  static __device__ __forceinline__ void zero_output_tile(KGroupedNopadGemmArgs const& p, int e, int m0, int n0) {
    auto* dst = bf16_destination(p, e);
    constexpr int vector_size = 8;
    #pragma unroll
    for (int i = threadIdx.x; i < BLOCK_M * BLOCK_N / vector_size; i += kThreads) {
      const int row = i * vector_size / BLOCK_N;
      const int col = i * vector_size % BLOCK_N;
      __stcs(reinterpret_cast<float4*>(dst + int64_t(m0 + row) * p.shape_n + n0 + col),
             make_float4(0, 0, 0, 0));
    }
  }

  static __device__ __forceinline__ void run(KGroupedNopadGemmArgs const& p, char* smem) {
    if constexpr (Route != PackedWgradRows::Any) {
      const auto rows = __ldg(p.grouped_layout + p.num_groups - 1);
      const bool long_reduction = rows >= int64_t{kPackedWgradMinRowsPerExpert} * p.num_groups;
      if (long_reduction != (Route == PackedWgradRows::Long)) return;
    }
    const int warp_id = __shfl_sync(0xFFFFFFFFU, threadIdx.x / 32, 0);
    const int lane = threadIdx.x % 32;
    const int warp_row = warp_id / kWarpsN, warp_col = warp_id % kWarpsN;
    // One M tile per swizzle group preserves row-major order. Visit empty
    // experts for overwrite, separate C and bounds validation.
    using Scheduler = KGroupedNopadScheduler<0, BLOCK_M, BLOCK_N, 0, 0, 1, true>;
    Scheduler scheduler(p.grouped_layout, p.shape_m, p.num_groups, math::ceil_div(p.shape_n, BLOCK_N));
    uint32_t expert, tile_m, tile_n;
    while (scheduler.fetch_next_work(expert, tile_m, tile_n)) {
      const int m0 = tile_m * BLOCK_M;
      const int n0 = tile_n * BLOCK_N;
      const int begin = scheduler.current_k_start;
      const int end = scheduler.current_k_start + scheduler.current_shape_k;
      if (begin < 0 || end < begin || end > p.k_capacity) {
        asm("ppu.trap;");
        return;
      }
      if (begin == end) {
        if constexpr (OverwriteFP32) {
          auto* gradient = static_cast<float* const*>(p.source_c_ptr)[expert];
          for (int i = threadIdx.x; i < BLOCK_M * BLOCK_N / 4; i += kThreads) {
            const int64_t off = int64_t(m0 + i * 4 / BLOCK_N) * p.shape_n + n0 + i * 4 % BLOCK_N;
            __stcs(reinterpret_cast<float4*>(gradient + off), make_float4(0, 0, 0, 0));
          }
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
        } else if constexpr (!Accumulate) zero_output_tile(p, expert, m0, n0);
        continue;
      }

      const int rows = end - begin;
      // Bound both loads to this expert so a partial K tile cannot read
      // the next expert, even when the input buffers have spare capacity.
      typename Loop::Params operands{
          static_cast<const bf16w*>(p.a_ptr) + int64_t(begin) * p.shape_m,
          static_cast<const bf16w*>(p.b_ptr) + int64_t(begin) * p.shape_n,
          p.shape_m, p.shape_n, rows, p.shape_m, p.shape_n};
      typename Kernel::Accumulator acc = {};
      Loop::run(operands, smem, warp_id, warp_row, warp_col, 0, m0, n0, acc);
      if constexpr (Accumulate)
        store_staged_aiu(p, smem, expert, m0, n0, warp_id, warp_row, warp_col, lane, acc);
      else
        store_staged(p, smem, expert, m0, n0, warp_id, warp_row, warp_col, lane, acc);
    }
  }
};

}  // namespace deep_gemm::k_grouped_nopad_wgrad
