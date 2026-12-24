#pragma once
// K-grouped (MoE wgrad) BF16 GEMM on PPU1.5, CuteFree-style mainloop with MN-major operands.
//
// Both operands are MN-major (contiguous along the output dimension), so each pipeline stage holds, per operand,
// BLOCK/64 AIU sub-tiles of [BLOCK_K x 64] (128-byte swizzled rows along M/N; the AIU zero-pads rows past the
// expert's K range), read back with the transposing fragment load ldmatrix...m8n8.x4.b16.trans
// (lbo/sbo as actlize's PPU0015_TSM_LD_SWZL with Trans=true: A lbo=row_stride, sbo=1; B lbo=1, sbo=row_stride).
// Warp tiles are 64x64, so each warp's M (N) range is exactly one sub-tile.
#include <cstdint>
#include <cute/numeric/integral_constant.hpp>
#include <cutlass/bfloat16.h>
#include <cutlass/arch/memory_ppu.h>
#include <deep_gemm/common/k_grouped_bf16_nopad_args.cuh>
#include <deep_gemm/cute_free/arch/ppu_common.cuh>
#include <deep_gemm/cute_free/arch/ppu_tc02_copy.cuh>
#include <deep_gemm/cute_free/mma/mma_atom.cuh>
namespace deep_gemm::k_grouped_nopad_wgrad {

using bf16w = cutlass::bfloat16_t;

__device__ __forceinline__ void ldsm_x4_trans(int tsm_add, int lbo, int sbo, uint32_t (&f)[4]) {
  asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16.trans {%0, %1, %2, %3}, [%4], %5, %6, %7;"
               : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3])
               : "l"(tsm_add), "r"(lbo), "r"(sbo), "r"(0));
}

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
  static constexpr int kWarpsM = BLOCK_M / WM, kWarpsN = BLOCK_N / WN;
  static constexpr int kThreads = kWarpsM * kWarpsN * 32;
  static constexpr int kMM = WM / 16, kMN = WN / 16, kKS = BLOCK_K / 16;
  static constexpr int kSubElems = BLOCK_K * 64;       // one [BLOCK_K x 64] sub-tile
  static constexpr int kSub16 = kSubElems * 2 / 16;    // ... in 16-byte units
  static constexpr int kStageA = BLOCK_M * BLOCK_K, kStageB = BLOCK_N * BLOCK_K;
  static constexpr int kRingBytes = STAGES * (kStageA + kStageB) * 2;
  static constexpr int kStageRow = WN + 8;                                   // padded fp32 row (conflict-free)
  static constexpr int kStageWarpBytes = 8 * kStageRow * 4;                  // 8 rows per chunk per warp
  static constexpr int kStageOff = (kRingBytes + 1023) / 1024 * 1024;
  static constexpr int kRowStride = 8 * 64 * 2 / 16;   // 8 rows of 128 B, in 16-byte units
  static_assert(BLOCK_M % 64 == 0 && BLOCK_N % 64 == 0 && kKS >= 2 && kKS % 2 == 0 && STAGES >= 3, "config");
  using Mma = deep_gemm::mma::Bf16MmaAtom;

  static __device__ __forceinline__ void load_stage(bf16w* sA, bf16w* sB, bf16w const* A, bf16w const* B, int rows,
                                                    int Mo, int No, int m0, int n0, int k0) {
    #pragma unroll
    for (int j = 0; j < BLOCK_M / 64; ++j)
      deep_gemm::arch::aiu_bulk_tensor_load_bf16<BLOCK_K, 64>(sA + j * kSubElems, A, rows, Mo, k0, m0 + j * 64);
    #pragma unroll
    for (int j = 0; j < BLOCK_N / 64; ++j)
      deep_gemm::arch::aiu_bulk_tensor_load_bf16<BLOCK_K, 64>(sB + j * kSubElems, B, rows, No, k0, n0 + j * 64);
  }

  static __device__ __forceinline__ void load_frags(int tA, int tB, int ks, uint32_t (&a)[kMM][4], uint32_t (&b)[kMN][4]) {
    #pragma unroll
    for (int i = 0; i < kMM; ++i) ldsm_x4_trans(tA + ks * 16 * 8 + i * 2, kRowStride, 1, a[i]);
    #pragma unroll
    for (int j = 0; j < kMN; ++j) ldsm_x4_trans(tB + ks * 16 * 8 + j * 2, 1, kRowStride, b[j]);
  }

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

  // Pipelined mainloop over the expert reduction tiles.
  static __device__ __forceinline__ void mainloop(KGroupedNopadGemmArgs const& p, char* smem, bf16w const* A, bf16w const* B,
                                                  int rows, int m0, int n0, int KT, int warp_id, int warp_row,
                                                  int warp_col, float (&acc)[kMM][kMN][8]) {
    bf16w* smA = reinterpret_cast<bf16w*>(smem);
    bf16w* smB = smA + STAGES * kStageA;
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      if (warp_id == 0 && s < KT)
        load_stage(smA + s * kStageA, smB + s * kStageB, A, B, rows, p.shape_m, p.shape_n, m0, n0, s * BLOCK_K);
      cutlass::arch::cp_async_fence();
    }
    cutlass::arch::cp_async_wait<STAGES - 1>();
    __syncthreads();
    uint32_t a[2][kMM][4], b[2][kMN][4];
    int rs = 0;
    int tA = deep_gemm::arch::smem_ptr_to_tsm_base(smA, warp_row * kSub16);
    int tB = deep_gemm::arch::smem_ptr_to_tsm_base(smB, warp_col * kSub16);
    load_frags(tA, tB, 0, a[0], b[0]);
    auto k_step = [&](int kt, auto first, auto last) __attribute__((always_inline)) {
      const int nx = (rs + 1 >= STAGES) ? 0 : rs + 1;
      const int nA = deep_gemm::arch::smem_ptr_to_tsm_base(smA + nx * kStageA, warp_row * kSub16);
      const int nB = deep_gemm::arch::smem_ptr_to_tsm_base(smB + nx * kStageB, warp_col * kSub16);
      #pragma unroll
      for (int ks = 0; ks < kKS; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < kKS) load_frags(tA, tB, ks + 1, a[cur ^ 1], b[cur ^ 1]);
        else if constexpr (!decltype(last)::value)
          load_frags(nA, nB, 0, a[cur ^ 1], b[cur ^ 1]);  // next stage (landed: see wait below)
        #pragma unroll
        for (int i = 0; i < kMM; ++i)
          #pragma unroll
          for (int j = 0; j < kMN; ++j) {
            if constexpr (decltype(first)::value) {
              if (ks == 0) {
                const float zero[8] = {};
                Mma::mma(acc[i][j], a[cur][i], b[cur][j], zero);
              } else {
                Mma::mma(acc[i][j], a[cur][i], b[cur][j], acc[i][j]);
              }
            } else {
              Mma::mma(acc[i][j], a[cur][i], b[cur][j], acc[i][j]);
            }
          }
        if constexpr (!decltype(last)::value) {
          if (ks == kKS - 2) {
            cutlass::arch::cp_async_wait<STAGES - 2>();
            __syncthreads();
            if (warp_id == 0 && kt + STAGES < KT)
              load_stage(smA + rs * kStageA, smB + rs * kStageB, A, B, rows, p.shape_m, p.shape_n, m0, n0,
                         (kt + STAGES) * BLOCK_K);
            cutlass::arch::cp_async_fence();
          }
        }
      }
      rs = nx; tA = nA; tB = nB;
    };
    if constexpr (!Accumulate) {
      for (int kt = 0; kt < KT; ++kt)
        k_step(kt, cute::false_type{}, cute::false_type{});
    } else if (KT == 1) {
      k_step(0, cute::true_type{}, cute::true_type{});
    } else {
      k_step(0, cute::true_type{}, cute::false_type{});
      for (int kt = 1; kt < KT - 1; ++kt)
        k_step(kt, cute::false_type{}, cute::false_type{});
      k_step(KT - 1, cute::false_type{}, cute::true_type{});
    }
    cutlass::arch::cp_async_wait<0>();
    __syncthreads();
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
    const int m_blocks = p.shape_m / BLOCK_M;
    const int n_blocks = Route == PackedWgradRows::Long
        ? (p.shape_n + BLOCK_N - 1) / BLOCK_N
        : p.shape_n / BLOCK_N;
    const int tiles_per_e = m_blocks * n_blocks;
    const int total = p.num_groups * tiles_per_e;
    for (int t = blockIdx.x; t < total; t += gridDim.x) {
      const int expert = t / tiles_per_e;
      const int tile = t % tiles_per_e;
      const int m0 = tile / n_blocks * BLOCK_M;
      const int n0 = tile % n_blocks * BLOCK_N;
      const int begin = expert == 0 ? 0 : __ldg(p.grouped_layout + expert - 1);
      const int end = __ldg(p.grouped_layout + expert);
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
      const int kt = rows / BLOCK_K + (rows % BLOCK_K != 0);
      float acc[kMM][kMN][8];
      if constexpr (!Accumulate) {
        #pragma unroll
        for (int i = 0; i < kMM; ++i)
          #pragma unroll
          for (int j = 0; j < kMN; ++j)
            #pragma unroll
            for (int q = 0; q < 8; ++q) acc[i][j][q] = 0;
      }
      mainloop(p, smem, static_cast<const bf16w*>(p.a_ptr) + int64_t(begin) * p.shape_m, static_cast<const bf16w*>(p.b_ptr) + int64_t(begin) * p.shape_n,
               rows, m0, n0, kt, warp_id, warp_row, warp_col, acc);
      if constexpr (Accumulate)
        store_staged_aiu(p, smem, expert, m0, n0, warp_id, warp_row, warp_col, lane, acc);
      else
        store_staged(p, smem, expert, m0, n0, warp_id, warp_row, warp_col, lane, acc);
    }
  }

};

}  // namespace deep_gemm::k_grouped_nopad_wgrad
