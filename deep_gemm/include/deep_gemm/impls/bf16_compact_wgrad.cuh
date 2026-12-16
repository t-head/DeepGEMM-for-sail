#pragma once
// K-grouped (MoE wgrad) BF16 GEMM on PPU1.5, CuteFree-style mainloop with MN-major operands.
//
// Both operands are MN-major (contiguous along the output dimension), so each pipeline stage holds, per operand,
// BLOCK/64 AIU sub-tiles of [BLOCK_K x 64] (128-byte swizzled rows along M/N; the AIU zero-pads rows past the
// expert's K range), read back with the transposing fragment load ldmatrix...m8n8.x4.b16.trans
// (lbo/sbo as actlize's PPU0015_TSM_LD_SWZL with Trans=true: A lbo=row_stride, sbo=1; B lbo=1, sbo=row_stride).
// Warp tiles are 64x64, so each warp's M (N) range is exactly one sub-tile.
#include <cstdint>
#include <cutlass/bfloat16.h>
#include <cutlass/arch/memory_ppu.h>
#include <deep_gemm/cute_free/arch/ppu_common.cuh>
#include <deep_gemm/cute_free/arch/ppu_tc02_copy.cuh>
#include <deep_gemm/cute_free/mma/mma_atom.cuh>
namespace deep_gemm::compact_wgrad {

using bf16w = cutlass::bfloat16_t;

struct WgradParams {
  bf16w const* dY;
  bf16w const* X;
  bf16w* D;
  int const* expert_ends;
  int G, Mo, No, total_rows;
};

__device__ __forceinline__ void ldsm_x4_trans(int tsm_add, int lbo, int sbo, uint32_t (&f)[4]) {
  asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16.trans {%0, %1, %2, %3}, [%4], %5, %6, %7;"
               : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3])
               : "l"(tsm_add), "r"(lbo), "r"(sbo), "r"(0));
}

template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int STAGES>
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

  static __device__ __forceinline__ void store_staged(WgradParams const& p, char* smem, int e, int m0, int n0,
                                                      int warp_id, int warp_row, int warp_col, int lane,
                                                      float (&acc)[kMM][kMN][8]) {
    auto* dst = p.D + int64_t(e) * p.Mo * p.No;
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
          const int64_t off = int64_t(gr0 + row) * p.No + gc;
          *reinterpret_cast<uint2*>(dst + off) = make_uint2(lo, hi);
        }
        __syncwarp();
      }
    }
  }

  // Pipelined mainloop over the expert reduction tiles.
  static __device__ __forceinline__ void mainloop(WgradParams const& p, char* smem, bf16w const* A, bf16w const* B,
                                                  int rows, int m0, int n0, int KT, int warp_id, int warp_row,
                                                  int warp_col, float (&acc)[kMM][kMN][8]) {
    bf16w* smA = reinterpret_cast<bf16w*>(smem);
    bf16w* smB = smA + STAGES * kStageA;
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      if (warp_id == 0 && s < KT)
        load_stage(smA + s * kStageA, smB + s * kStageB, A, B, rows, p.Mo, p.No, m0, n0, s * BLOCK_K);
      cutlass::arch::cp_async_fence();
    }
    cutlass::arch::cp_async_wait<STAGES - 1>();
    __syncthreads();
    uint32_t a[2][kMM][4], b[2][kMN][4];
    int rs = 0;
    int tA = deep_gemm::arch::smem_ptr_to_tsm_base(smA, warp_row * kSub16);
    int tB = deep_gemm::arch::smem_ptr_to_tsm_base(smB, warp_col * kSub16);
    load_frags(tA, tB, 0, a[0], b[0]);
    auto k_step = [&](int kt) __attribute__((always_inline)) {
      const int nx = (rs + 1 >= STAGES) ? 0 : rs + 1;
      const int nA = deep_gemm::arch::smem_ptr_to_tsm_base(smA + nx * kStageA, warp_row * kSub16);
      const int nB = deep_gemm::arch::smem_ptr_to_tsm_base(smB + nx * kStageB, warp_col * kSub16);
      #pragma unroll
      for (int ks = 0; ks < kKS; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < kKS) load_frags(tA, tB, ks + 1, a[cur ^ 1], b[cur ^ 1]);
        else
          load_frags(nA, nB, 0, a[cur ^ 1], b[cur ^ 1]);  // next stage (landed: see wait below)
        #pragma unroll
        for (int i = 0; i < kMM; ++i)
          #pragma unroll
          for (int j = 0; j < kMN; ++j) {
            Mma::mma(acc[i][j], a[cur][i], b[cur][j], acc[i][j]);
          }
        if (ks == kKS - 2) {
          cutlass::arch::cp_async_wait<STAGES - 2>();
          __syncthreads();
          if (warp_id == 0 && kt + STAGES < KT)
            load_stage(smA + rs * kStageA, smB + rs * kStageB, A, B, rows, p.Mo, p.No, m0, n0,
                       (kt + STAGES) * BLOCK_K);
          cutlass::arch::cp_async_fence();
        }
      }
      rs = nx; tA = nA; tB = nB;
    };
    for (int kt = 0; kt < KT; ++kt)
      k_step(kt);
    cutlass::arch::cp_async_wait<0>();
    __syncthreads();
  }

  // Empty overwrite tiles need no MMA accumulator registers or shared staging.
  // Cover every element in the output tile, including empty experts.
  static __device__ __forceinline__ void zero_output_tile(WgradParams const& p, int e, int m0, int n0) {
    auto* dst = p.D + int64_t(e) * p.Mo * p.No;
    constexpr int vector_size = 8;
    #pragma unroll
    for (int i = threadIdx.x; i < BLOCK_M * BLOCK_N / vector_size; i += kThreads) {
      const int row = i * vector_size / BLOCK_N;
      const int col = i * vector_size % BLOCK_N;
      __stcs(reinterpret_cast<float4*>(dst + int64_t(m0 + row) * p.No + n0 + col),
             make_float4(0, 0, 0, 0));
    }
  }

  static __device__ __forceinline__ void run(WgradParams const& p, char* smem) {
    const int warp_id = __shfl_sync(0xFFFFFFFFU, threadIdx.x / 32, 0);
    const int lane = threadIdx.x % 32;
    const int warp_row = warp_id / kWarpsN, warp_col = warp_id % kWarpsN;
    const int m_blocks = p.Mo / BLOCK_M, n_blocks = p.No / BLOCK_N;
    const int tiles_per_e = m_blocks * n_blocks;
    const int total = p.G * tiles_per_e;
    for (int t = blockIdx.x; t < total; t += gridDim.x) {
      const int expert = t / tiles_per_e;
      const int tile = t % tiles_per_e;
      const int m0 = tile / n_blocks * BLOCK_M;
      const int n0 = tile % n_blocks * BLOCK_N;
      const int begin = expert == 0 ? 0 : __ldg(p.expert_ends + expert - 1);
      const int end = __ldg(p.expert_ends + expert);
      if (begin < 0 || end < begin || end > p.total_rows) {
        asm("ppu.trap;");
        return;
      }
      if (begin == end) {
        zero_output_tile(p, expert, m0, n0);
        continue;
      }

      const int rows = end - begin;
      const int kt = rows / BLOCK_K + (rows % BLOCK_K != 0);
      float acc[kMM][kMN][8] = {};
      mainloop(p, smem, p.dY + int64_t(begin) * p.Mo, p.X + int64_t(begin) * p.No,
               rows, m0, n0, kt, warp_id, warp_row, warp_col, acc);
      store_staged(p, smem, expert, m0, n0, warp_id, warp_row, warp_col, lane, acc);
    }
  }

};

}  // namespace deep_gemm::compact_wgrad
