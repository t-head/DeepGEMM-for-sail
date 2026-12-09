#pragma once

#include <cute/tensor.hpp>
#include <cutlass/bfloat16.h>
#include <cstdint>
#include <type_traits>

namespace deep_gemm::experiment {

// Four lanes own a 16-column MMA row. Exchange a lane bit with a register
// index bit so that each subsequent store owns adjacent columns. Every lane
// executes the shuffle, including lanes outside M/N in the last tile.
template <int LaneMask> __device__ __forceinline__ void transpose_pair(float &a, float &b, int lane) {
    bool upper = (lane & LaneMask) != 0;
    float peer = __shfl_xor_sync(0xffffffffu, upper ? a : b, LaneMask);
    if (upper)
        a = peer;
    else
        b = peer;
}

template <typename Output, int Width, bool Checked> struct NTailStore {
    static_assert(Width == 1 || Width == 2 || Width == 4 || Width == 8);
    static_assert(Width * sizeof(Output) <= 16);
    using ElementOutput = Output;

    // Explicit store sizes keep the compiler from silently re-vectorizing
    // the scalar fallback or splitting the vector control into scalar writes.
    __device__ static void scalar(Output *dst, float x) {
        if constexpr (std::is_same_v<Output, float>)
            asm volatile("ppu.st.global.u32 [%0], %1;" ::"l"(dst), "r"(__float_as_uint(x)) : "memory");
        else
            asm volatile("ppu.st.global.u16 [%0], %1;" ::"l"(dst), "h"(cutlass::bfloat16_t(x).raw())
                         : "memory");
    }

    __device__ static void vector_store(Output *dst, float const (&v)[Width]) {
        if constexpr (Width == 1) {
            scalar(dst, v[0]);
        } else {
            constexpr int words = sizeof(Output) * Width / 4;
            uint32_t data[words];
#pragma unroll
            for (int i = 0; i < words; ++i) {
                if constexpr (std::is_same_v<Output, float>)
                    data[i] = __float_as_uint(v[i]);
                else
                    asm("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;"
                        : "=r"(data[i])
                        : "f"(v[2 * i + 1]), "f"(v[2 * i]));
            }
            if constexpr (words == 4)
                asm volatile("ppu.st.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(dst), "r"(data[0]),
                             "r"(data[1]), "r"(data[2]), "r"(data[3])
                             : "memory");
            else if constexpr (words == 2)
                asm volatile("ppu.st.global.v2.u32 [%0], {%1,%2};" ::"l"(dst), "r"(data[0]), "r"(data[1])
                             : "memory");
            else
                asm volatile("ppu.st.global.u32 [%0], %1;" ::"l"(dst), "r"(data[0]) : "memory");
        }
    }

    __device__ static void write(Output *d, int m, int n, int row, int col, float const (&v)[Width]) {
        // Both arms skip groups entirely outside the output. Only the 16 B
        // checked arm tests the address and residual width of an active group.
        if (row >= m || col >= n)
            return;
        Output *dst = d + int64_t(row) * n + col;
        if constexpr (Checked) {
            if ((reinterpret_cast<uintptr_t>(dst) % 16) || n - col < Width) {
#pragma unroll
                for (int i = 0; i < Width; ++i)
                    if (i < n - col)
                        scalar(dst + i, v[i]);
                return;
            }
        }
        vector_store(dst, v);
    }

    template <bool TC01>
    __device__ static void row_store(Output *d, int m, int n, int row, int col0, int lane, float (&v)[4]) {
        const int t = lane & 3;
        // TC01 owns c={t,t+4,t+8,t+12}, TC02 owns {2t,2t+1,2t+8,2t+9}.
        if constexpr (TC01 && Width >= 2) {
            transpose_pair<1>(v[0], v[1], lane);
            transpose_pair<1>(v[2], v[3], lane);
        }
        if constexpr (Width >= 4) {
            constexpr int mask = TC01 ? 2 : 1;
            transpose_pair<mask>(v[0], v[2], lane);
            transpose_pair<mask>(v[1], v[3], lane);
        }
        if constexpr (Width == 8) {
            constexpr int peer = TC01 ? 1 : 2;
            float group[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                group[j] = v[j];
                group[4 + j] = __shfl_xor_sync(0xffffffffu, v[j], peer);
            }
            if (!(t & peer))
                write(d, m, n, row, col0 + (TC01 ? (t >> 1) : (t & 1)) * 8, group);
        } else {
#pragma unroll
            for (int j = 0; j < 4; j += Width) {
                int col;
                if constexpr (Width == 4)
                    col = TC01 ? 4 * t : 8 * (t & 1) + 2 * (t & 2);
                else if constexpr (Width == 2 && TC01)
                    col = 4 * (t & 1) + (t & 2) + 4 * j;
                else if constexpr (TC01)
                    col = t + 4 * j;
                else
                    col = 2 * t + (j & 1) + 4 * (j & 2);
                float group[Width];
#pragma unroll
                for (int i = 0; i < Width; ++i)
                    group[i] = v[j + i];
                write(d, m, n, row, col0 + col, group);
            }
        }
    }

    template <class Fragment, class Coords>
    __device__ static void store_tc01(Output *d, int m, int n, int bm, int bn, Fragment const &accum,
                                      Coords const &coords) {
        const int lane = threadIdx.x & 31;
#pragma unroll
        for (int i = 0; i < cute::size<1>(accum); ++i)
#pragma unroll
            for (int j = 0; j < cute::size<2>(accum); ++j)
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    auto coord = coords(4 * r, i, j);
                    float v[4];
#pragma unroll
                    for (int p = 0; p < 4; ++p)
                        v[p] = accum(4 * r + p, i, j);
                    row_store<true>(d, m, n, bm + cute::get<0>(coord), bn + cute::get<1>(coord) - (lane & 3),
                                    lane, v);
                }
    }
};

template <typename Output, int Width, bool Checked, int WM, int WN>
struct NTailStoreTC02 : NTailStore<Output, Width, Checked> {
    // The experimental launcher accepts contiguous D, with ldd equal to n.
    __device__ static void store(int bm, int bn, int warp_m, int warp_n, int lane, Output *d, int /*ldd*/,
                                 int m, int n, float const (&accum)[WM / 16][WN / 16][8]) {
#pragma unroll
        for (int i = 0; i < WM / 16; ++i)
#pragma unroll
            for (int j = 0; j < WN / 16; ++j)
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const auto &a = accum[i][j];
                    float v[4] = {a[2 * r], a[2 * r + 1], a[4 + 2 * r], a[5 + 2 * r]};
                    NTailStore<Output, Width, Checked>::template row_store<false>(
                        d, m, n, bm + warp_m * WM + i * 16 + lane / 4 + 8 * r, bn + warp_n * WN + j * 16,
                        lane, v);
                }
    }
};
} // namespace deep_gemm::experiment
