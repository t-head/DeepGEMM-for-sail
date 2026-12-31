#pragma once

#include <deep_gemm/impls/ppu0015_mqa_moba_topk.cuh>

#define DG_MOBA_DEVICE __device__ __forceinline__

namespace deep_gemm::paged_mqa_moba_logits {

namespace compact {
// Resolve each K64 pair in K32 order. Consume each projected operand
// immediately, then retain it for the remaining queries of this panel.
template <class Save>
DG_MOBA_DEVICE void prime_vector(const Q* q, const K* k, int m0, int n0, int l, F8 (&acc)[4], Save save) {
#pragma unroll
    for (int f = 0; f < 4; f++) {
        U4 lo = *reinterpret_cast<const U4*>(q[m0].data[2 * f][l]);
        U4 hi = *reinterpret_cast<const U4*>(q[m0].data[2 * f + 1][l]);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int page = l / 8, lane = j * 8 + l % 8;
            const auto& p = k[n0 + page];
            auto v = __ldg(reinterpret_cast<const uint4*>(p.data[2 * f + lane / 16]) + lane % 16);
            U4 a = {v.x, v.y, v.z, v.w};
            unsigned e = __ldg(reinterpret_cast<const unsigned*>(p.exp[2 * f + lane / 16]) + lane / 4 % 4);
            U4 x = mx_unfold<0>(a, l, e);
            acc[j] = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(lo, x, acc[j], 0);
            U4 y = mx_unfold<1>(a, l, e);
            acc[j] = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(hi, y, acc[j], 0);
            save(2 * f, j, x);
            save(2 * f + 1, j, y);
        }
    }
}

DG_MOBA_DEVICE void pack_prefixes(const F8 (&acc)[4], unsigned (&held)[2][8]) {
#pragma unroll
    for (int y = 0; y < 2; y++) {
        unsigned* w = held[y];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const F8& a = acc[j];
            w[2 * j] = __byte_perm(__float_as_uint(a[2 * y]), __float_as_uint(a[2 * y + 1]), 0x7632);
            w[2 * j + 1] = __byte_perm(__float_as_uint(a[2 * y + 4]), __float_as_uint(a[2 * y + 5]), 0x7632);
        }
    }
}

// All outputs use the four-row stripe layout. The per-thread bases
// already include the lane, page and intra-stripe displacements.
template <bool RowMajor, bool Relative = false, class Peak>
DG_MOBA_DEVICE void flush_vector(const unsigned (&held)[2][8], uint4* data, Peak* peaks, int m0, int width) {
    unsigned parts[2], prev[2][4];
#pragma unroll
    for (int y = 0; y < 2; y++) {
        const unsigned* w = held[y];
        unsigned a = __vmaxs2(__vmaxs2(w[0], w[2]), __vmaxs2(w[4], w[6]));
        unsigned b = __vmaxs2(__vmaxs2(w[1], w[3]), __vmaxs2(w[5], w[7]));
        parts[y] = __vmaxs2(a, b);
        unsigned tmp = __vmaxs2(parts[y], __byte_perm(parts[y], 0, 0x1032));
        // Clamp both halves before subtracting to prevent a borrow.
        unsigned bound = RowMajor ? __vsubus2(tmp, 0x00ff00ffu) : __vmaxs2(tmp, 0x00ff00ffu) - 0x00ff00ffu;
        parts[y] = tmp;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            if constexpr (Relative) {
                prev[y][j] = distance_bytes(w[2 * j], w[2 * j + 1], tmp);
            } else {
                unsigned x = __vmaxs2(w[2 * j], bound), z = __vmaxs2(w[2 * j + 1], bound);
                prev[y][j] = __byte_perm(x, z, 0x6420);
            }
        }
    }
    unsigned tile = m0 * width;
#pragma unroll
    for (int y = 0; y < 2; y++)
        data[tile + y * width / 2] = make_uint4(prev[y][0], prev[y][1], prev[y][2], prev[y][3]);
    if constexpr (RowMajor) {
        // Each query owns a contiguous uint16 stream. No transpose kernel.
        peaks[tile] = parts[0];
        peaks[tile + width / 2] = parts[1];
    } else {
        peaks[tile / 2] = __byte_perm(parts[0], parts[1], 0x5410);
    }
}

// Layout 4 stores one 16-bit peak per page in query order. Layout 0
// interleaves two queries for tiles with a longer padded suffix.
template <int Reuse, int Cap, int Summary, int Pieces = 1, int Unroll = 2>
__global__ __maxnreg__(Cap) void vector_interior(const Q* __restrict__ q, const K* __restrict__ k, float* scores,
                                                 float* maxima, int rows, int start, int width) {
    if (*reinterpret_cast<const unsigned*>(k + width / 16)) return;
    int l = threadIdx.x % 32, h = l / 4, t = l % 4;
    int x = blockIdx.x, y = blockIdx.y;
    int count = rows / 16, first = 0;
    int rounds = Reuse ? Reuse : (count - 1 - blockIdx.y) / gridDim.y + 1;
    if constexpr (Pieces > 1) {
        // The balanced launch uses the otherwise unused start argument
        // for the number of full tiles to split at the end of the grid.
        // _rewrite strips the optional high mask bits before this code.
        static_assert(Summary == 4 && Pieces == 3 && Reuse >= 32 && Reuse % 4 == 0);
        // Adjacent warps own distinct tiles, with no cross-warp state.
        // In the scheduled build _group_warps emits this mapping in
        // scalar registers and restores the lane mask. The assembler checks
        // the selected specialization before it is cached.
#ifndef DG_MOBA_SCHEDULE
        // Broadcasting the warp number keeps the tile arithmetic uniform.
        x = x * (blockDim.x / 32) + __shfl_sync(FULL, threadIdx.x / 32, 0);
#endif
        int nx = width / 64, whole = nx * (count / Reuse) - start;
        int tail = x - whole;
        if (tail >= 0) {
            // Visit every K tile in this part before starting the
            // next part. For example, 256 panels become 88 + 84 + 84.
            constexpr int shorter = Reuse / 12 * 4, longer = Reuse / 4 % 3;
            int slice = (tail >= start) + (tail >= 2 * start);
            x = whole + tail - slice * start;
            first = slice * shorter + min(slice, longer) * 4;
            rounds = shorter + (slice < longer ? 4 : 0);
        }
        y = x / nx;
        x = x % nx;
    }
    int n0 = x * 4;
    // XOR only in the largest aligned power-of-two subrange. A 1536
    // row tile has three 32-panel ranges, each permuted independently.
    auto index = [&](int i) {
#ifndef DG_MOBA_SCHEDULE
        if constexpr (Pieces > 1) {
            constexpr int lo = Reuse == 256 ? 3 : 2;
            constexpr int hi = Reuse == 256 ? 8 : Reuse == 128 ? 3 : 5;
            return y * Reuse + ((((x >> lo) ^ (x >> hi)) & ((Reuse & -Reuse) - 1)) ^ (first + i));
        }
#endif
        if constexpr (Reuse > 0)
            return y * Reuse + (((x / (Summary == 4 ? 8 : 4)) & ((Reuse & -Reuse) - 1)) ^ (first + i));
        int p = blockIdx.y + (blockIdx.x / (Summary == 4 ? 8 : 4)) % count + i * gridDim.y;
        return p >= count ? p - count : p;
    };
    constexpr int R = 4;
    int pitch = width / 16;
    auto* data = reinterpret_cast<uint4*>(scores) + (h / R * R) * pitch + n0 * R + (h % R) * 4 + t;
    using Peak = std::conditional_t<Summary == 4, unsigned short, unsigned>;
    auto* peaks = reinterpret_cast<Peak*>(maxima) + h * pitch + n0 + t;
    // The assembler replaces the whole three-piece producer, including
    // its drain. Ragged grids use the matching CUDA encoding here.
    constexpr bool Relative = RelativePages && Summary == 4 && Pieces != 3;
    unsigned held[2][8];
    U4 cache[8][4];
    auto compute = [&](auto prime, int m0, int last) {
        F8 acc[4] = {};
        if constexpr (decltype(prime)::value) {
            prime_vector(q, k, m0, n0, l, acc, [&](int g, int j, U4 v) { cache[g][j] = v; });
        } else {
#pragma unroll
            for (int g = 0; g < 8; g++) {
                U4 a = *reinterpret_cast<const U4*>(q[m0].data[g][l]);
#pragma unroll
                for (int j = 0; j < 4; j++)
                    acc[j] = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(a, cache[g][j], acc[j], 0);
                if (g == (Summary == 4 ? 6 : 3))
                    flush_vector<Summary == 4, Relative>(held, data, peaks, last, width);
            }
        }
        pack_prefixes(acc, held);
    };
    compute(std::true_type{}, index(0), 0);
#pragma unroll Unroll
    for (int i = 1; i < rounds; i++) compute(std::false_type{}, index(i), index(i - 1));
    flush_vector<Summary == 4, Relative>(held, data, peaks, index(rounds - 1), width);
}

DG_MOBA_DEVICE void store_raw(const Q* q, unsigned short* output, const F8 (&acc)[4], int m0, int n0, int h, int t,
                      int width) {
#pragma unroll
    for (int z = 0; z < 2; z++) {
        const float scale = q[m0].scales[0][h + z * 8];
        int row = m0 * 16 + h + z * 8;
        auto* dst = reinterpret_cast<uint4*>(output + row * width + 16 * (n0 + t));
        unsigned a[8];
#pragma unroll
        for (int j = 0; j < 4; j++) {
#pragma unroll
            for (int f = 0; f < 2; f++) {
                int loc = 2 * z + 4 * f;
                a[2 * j + f] = __byte_perm(__float_as_uint(acc[j][loc] * scale),
                                           __float_as_uint(acc[j][loc + 1] * scale), 0x7632);
            }
        }
        dst[0] = make_uint4(a[0], a[1], a[2], a[3]);
        dst[1] = make_uint4(a[4], a[5], a[6], a[7]);
    }
}

#ifdef DG_MOBA_SCHEDULE
// Each CTA owns a 64-key tile. Four warps project one column each,
// publish it once and reuse all four columns for disjoint Q intervals.
template <int = 0>
__global__ __maxnreg__(232) void shared_rows(const Q* __restrict__ q, const K* __restrict__ k,
                                             unsigned short* output, int span, int layout, int width) {
    if (*reinterpret_cast<const unsigned*>(k + width / 16)) return;
    constexpr int Warps = 4;
    const int x = blockIdx.x, n0 = x * 4;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int y = blockIdx.y * Warps + warp;
    const int base = span & 4095, longer = (span >> 12) & 255;
    const int visible = (layout >> 16) + 16 * x;
    const int cutoff = width == 1024 ? max(visible, 128) : visible;
    if (width == 1024 && (blockIdx.y + 1) * Warps * 4 <= cutoff) return;
    const int begin = y * base + min(y, longer) * 4;
    const int end = begin + base + (y < longer ? 4 : 0);
    const int first = max(begin, cutoff);
    const int rotation = (x >> (span >> 20)) & (layout & 255);
    __shared__ U4 stage[8][4][32];
#pragma unroll
    for (int f = 0; f < 4; f++) {
        const auto& panel = k[n0 + lane / 8];
        const int pos = warp * 8 + lane % 8;
        auto v = __ldg(reinterpret_cast<const uint4*>(panel.data[2 * f + pos / 16]) + pos % 16);
        const U4 a = {v.x, v.y, v.z, v.w};
        unsigned e = __ldg(reinterpret_cast<const unsigned*>(panel.exp[2 * f + pos / 16]) + pos / 4 % 4);
        stage[2 * f][warp][lane] = mx_unfold<0>(a, lane, e);
        stage[2 * f + 1][warp][lane] = mx_unfold<1>(a, lane, e);
    }
    __syncthreads();
    // Empty intervals still supply their K column before leaving.
    if (y >= ((layout >> 8) & 255) || first >= end) return;
    U4 cache[8][4];
#pragma unroll
    for (int g = 0; g < 8; g++) {
#pragma unroll
        for (int j = 0; j < 4; j++) cache[g][j] = stage[g][j][lane];
    }
#pragma unroll 1
    for (int i = first; i < end; i++) {
        int m0 = i ^ rotation;
        F8 acc[4] = {};
#pragma unroll
        for (int g = 0; g < 8; g++) {
            U4 a = *reinterpret_cast<const U4*>(q[m0].data[g][lane]);
#pragma unroll
            for (int j = 0; j < 4; j++) acc[j] = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(a, cache[g][j], acc[j], 0);
        }
        store_raw(q, output, acc, m0, n0, lane / 4, lane % 4, width);
    }
}
#endif

// Short rows use the original 16-bit prefix layout. Each lane owns
// a complete page. The medium selector masks the final partial page.
template <int Reuse, int Reg, int Shift, bool Ldg, int Warps = 1, bool Interleave = false>
__global__ __maxnreg__(Reg) void raw_rows(const Q* __restrict__ q, const K* __restrict__ k, unsigned short* output,
                                          int rows, int start, int width) {
    if (*reinterpret_cast<const unsigned*>(k + width / 16)) return;
    int l = threadIdx.x % 32, h = l / 4, t = l % 4;
    int x = blockIdx.x, y = blockIdx.y;
    if constexpr (Warps > 1) {
        int warp = threadIdx.x / 32;
        if constexpr (Interleave)
            x += warp * gridDim.x;
        else
            x = x * Warps + __shfl_sync(FULL, warp, 0);
    }
    int first = 0, last = Reuse, rotate = 0;
    if constexpr (Reuse == 0) {
        // For Reuse==0 rows and start carry span and layout from
        // launch_row_short_score. One warp owns 64 keys. Divide the 256 Q panels into
        // four-panel units and spread the remainder over the first CTAs.
        const int span = rows, layout = start;
        const int base = span & 4095, longer = (span >> 12) & 255;
        x = x * ((layout >> 8) & 255) + __shfl_sync(FULL, threadIdx.x / 32, 0);
        first = y * base + min(y, longer) * 4;
        last = first + base + (y < longer ? 4 : 0);
        const int visible = (layout >> 16) + 16 * x;
        first = max(first, width == 1024 ? max(visible, 128) : visible);
        if (first >= last) return;
        rotate = (x >> (span >> 20)) & (layout & 255);
    } else {
        // medium emits all IDs directly when 511 keys suffice.
        int end = (start + (y + 1) * 16 * Reuse - 1) / 4;
        if (end <= 511 || x * 64 >= end) return;
    }
    int n0 = x * 4;
    U4 cache[8][4];
    auto tile = [&](auto prime, int i) {
        int m0 = Reuse ? y * Reuse + ((x / Shift & (Reuse - 1)) ^ i) : (i ^ rotate);
        F8 acc[4] = {};
        if constexpr (decltype(prime)::value) {
            prime_vector(q, k, m0, n0, l, acc, [&](int g, int j, U4 v) { cache[g][j] = v; });
        } else {
#pragma unroll
            for (int g = 0; g < 8; g++) {
                U4 a;
                if constexpr (Ldg) {
                    auto v = __ldg(reinterpret_cast<const uint4*>(q[m0].data[g][l]));
                    a = U4{v.x, v.y, v.z, v.w};
                } else
                    a = *reinterpret_cast<const U4*>(q[m0].data[g][l]);
#pragma unroll
                for (int j = 0; j < 4; j++)
                    acc[j] = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(a, cache[g][j], acc[j], 0);
            }
        }
        store_raw(q, output, acc, m0, n0, h, t, width);
    };
    tile(std::true_type{}, first);
#pragma unroll 2
    for (int i = first + 1; i < last; i++) tile(std::false_type{}, i);
}

// 64 threads. Warp 0 issues FP4/FP8 MMA and publishes packed high
// halfwords. Warp 1 masks the causal edge, clips, compresses and writes.
// Each slot has a single writer and reader. Only a ready barrier is needed.
template <int Summary>
__global__ __maxnreg__(208) void vector_writers(const Q* __restrict__ q, const K* __restrict__ k, float* scores,
                                                float* maxima, int rows, int start, int width) {
    constexpr int Reuse = 8;
    if (*reinterpret_cast<const unsigned*>(k + width / 16)) return;
    int l = threadIdx.x % 32, h = l / 4, t = l % 4, warp = threadIdx.x / 32;
    int n0 = (start / 256 + blockIdx.x) * 4, base = blockIdx.y * Reuse;
    if (n0 * 16 >= (start + min(rows, (base + Reuse) * 16) - 1) / 4) return;
    __shared__ U4 stage[Reuse][4][32];
    U4 cache[8][4];
    auto produce = [&](auto prime, int i) {
        int m0 = min(base + i, rows / 16 - 1);
        F8 acc[4] = {};
        if constexpr (decltype(prime)::value) {
            prime_vector(q, k, m0, n0, l, acc, [&](int g, int j, U4 v) { cache[g][j] = v; });
        } else {
#pragma unroll
            for (int g = 0; g < 8; g++) {
                U4 a = *reinterpret_cast<const U4*>(q[m0].data[g][l]);
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    U4 b = cache[g][j];
                    acc[j] = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(a, b, acc[j], 0);
                }
            }
        }
        unsigned held[2][8];
        pack_prefixes(acc, held);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            auto* x = held[j / 2] + 4 * (j % 2);
            stage[i][j][l] = U4{x[0], x[1], x[2], x[3]};
        }
    };
    auto consume = [&](int i) {
        int m0 = base + i;
        if (m0 * 16 >= rows) return;
        unsigned held[2][8];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            U4 u = stage[i][j][l];
            int visible = (start + m0 * 16 + h + j / 2 * 8) / 4 - (n0 + t) * 16;
#pragma unroll
            for (int z = 0; z < 4; z++) {
                int idx = j % 2 * 4 + z;
                unsigned mask = (idx * 2 < visible ? 0 : 65535) | (idx * 2 + 1 < visible ? 0 : 0xffff0000u);
                held[j / 2][idx] = (u[z] & ~mask) | (0xff80ff80u & mask);
            }
        }
        auto* data = reinterpret_cast<uint4*>(scores) + (h / 4 * 4) * (width / 16) + n0 * 4 + (h % 4) * 4 + t;
        using Peak = std::conditional_t<Summary == 4, unsigned short, unsigned>;
        auto* peaks = reinterpret_cast<Peak*>(maxima) + h * (width / 16) + n0 + t;
        flush_vector<Summary == 4, RelativePages && Summary == 4>(held, data, peaks, m0, width);
    };
    if (!warp) {
        produce(std::true_type{}, 0);
        asm volatile("ppu.bar.arrive %0, %1;" ::"r"(1), "r"(64) : "memory");
#pragma unroll 1
        for (int i = 1; i < Reuse; i++) {
            produce(std::false_type{}, i);
            asm volatile("ppu.bar.arrive %0, %1;" ::"r"(i + 1), "r"(64) : "memory");
        }
    } else {
#pragma unroll 1
        for (int i = 0; i < Reuse; i++) {
            asm volatile("ppu.bar.sync %0, %1;" ::"r"(i + 1), "r"(64) : "memory");
            consume(i);
        }
    }
}

} // namespace compact

} // namespace deep_gemm::paged_mqa_moba_logits

#undef DG_MOBA_DEVICE
