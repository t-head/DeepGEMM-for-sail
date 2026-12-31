#pragma once

#include <deep_gemm/impls/mqa_moba_logits_types.cuh>
#include <deep_gemm/impls/ppu0015_mqa_moba_mxfp4.cuh>
#include <hggc_bf16.h>
#include <hggc_fp8.h>
#include <hggc_fp16.h>
#include <stdint.h>
#include <type_traits>

#define DG_MOBA_DEVICE __device__ __forceinline__

namespace deep_gemm::paged_mqa_moba_logits {

using U4 = unsigned __attribute__((ext_vector_type(4)));
using F8 = float __attribute__((ext_vector_type(8)));
extern "C" __device__ F8 __ppu_mma_m16n16k16_mma_f32_bf16(U4, U4, F8, int);

constexpr unsigned FULL = 0xffffffffu;

using BF = __ppu_bfloat16;
using Byte = unsigned char;

// Each fragment is stored in the order required by the tc02 16x16x16 MMA.
// A and B differ in the order of the row and K half-tile registers.
template <bool A> DG_MOBA_DEVICE int offset(int row, int pair) {
    int lane = (row & 7) * 4 + (pair & 3);
    int reg = A ? ((row & 8) / 8 + (pair & 4) / 2) : ((row & 8) / 4 + (pair & 4) / 4);
    return (((row / 16 * 16 + pair / 8) * 32 + lane) * 4 + reg);
}

// E8M0 exponent of ceil_pow2(amax / 448). Comparing the mantissa
// with 1.75 avoids underflow on small groups. Keep the scale and
// its reciprocal normal, including for all-zero groups.
DG_MOBA_DEVICE unsigned query_exponent(float amax) {
    unsigned bits = __float_as_uint(amax);
    int e = int(bits >> 23) - 8 + ((bits & 0x7fffffu) > 0x600000u);
    return unsigned(min(253, max(1, e)));
}

DG_MOBA_DEVICE DynamicRequest query_row(DynamicTile tile, int row) {
    if (tile.first < 0) return tile.requests[row];
    auto r = tile.requests[0];
    int i = tile.first + row;
    if (i >= r.count) return {};
    return {r.offset + i, r.count, r.start + i, r.slot};
}

template <class Span = int>
__global__ void pool(const BF* q, unsigned* packed, int* positions, Span span, bool single) {
    int r = blockIdx.x, d = threadIdx.x;
    int start;
    if constexpr (std::is_same_v<Span, DynamicTile>) {
        auto row = query_row(span, r);
        if (!row.count || row.count > 4) return;
        q += int64_t(row.offset) * 32 * 256;
        packed += r * DecodeBatch::Words;
        positions += row.offset;
        start = row.start;
        r = 0;
    } else if constexpr (std::is_same_v<Span, DecodeBatch>) {
        auto row = span.rows[r];
        q += row.offset * 32 * 256;
        packed += r * DecodeBatch::Words;
        positions += row.offset;
        start = row.position;
        r = 0;
    } else {
        start = span;
    }
    if (d == 0) positions[r] = start + r;
    float x = 0;
#pragma unroll
    for (int h = 0; h < 32; ++h) x += __bfloat162float(q[(int64_t(r) * 32 + h) * 256 + d]);
    x *= 0.03125f;
    float m = fabsf(x);
#pragma unroll
    for (int delta = 16; delta; delta /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, delta));
    unsigned exp = query_exponent(m);
    float scaled = x * __uint_as_float((254u - exp) << 23);
    float quant = float(__hg_fp8_e4m3(scaled));
    unsigned bits;
    if (single) {
        // Normalized E4M3 x E2M1 is exactly representable in FP16.
        // Small batches have at least 64 rows of padded query workspace.
        __half_raw v = __float2half_rn(quant);
        bits = v.x;
        if (!(d & 31)) packed[512 + r * 8 + d / 32] = exp << 23;
    } else
        bits = __float_as_uint(quant * __uint_as_float(exp << 23)) >> 16;
    unsigned hi = __shfl_xor_sync(0xffffffff, bits, 1);
    if (!(d & 1))
        packed[single ? r * 128 + (d % 8) / 2 + (d / 32) * 4 + (d / 8 % 4) * 32 : offset<true>(r, d / 2)] =
            bits | (hi << 16);
}

// E2M1 x E8M0 -> BF16, normal values are exact. Clamp only the underflow edge.
DG_MOBA_DEVICE unsigned kbits(unsigned x, unsigned scale) {
    unsigned a = x & 7;
    unsigned sign = (x & 8) << 12;
    if (!a) return sign;
    int value = a == 1 ? int(scale) * 128 - 128 : int(scale) * 128 + int(a) * 64 - 128;
    if (scale <= 1 || scale >= 253) {
        float base = a == 1 ? 0.5f : __uint_as_float((a + 252) << 22);
        float sf = scale ? __uint_as_float(scale << 23) : __uint_as_float(0x400000);
        value = __float_as_uint(base * sf) >> 16;
    }
    return sign | value;
}

template <int = 0>
__global__ void pack_keys(const Byte* cache, const int* table, unsigned* keys, int cols, int64_t pitch) {
    int page = blockIdx.x, t = threadIdx.x;
    int row = page * 16 + t / 16;
    const Byte* p = cache + int64_t(page * 16 < cols ? table[page] : 0) * pitch + (row % 16) * 136;
    int i = (t % 16) * 8;
    uint2 x = row < cols ? *reinterpret_cast<const uint2*>(p + i) : uint2{};
    unsigned scale = row < cols ? p[128 + i / 16] : 127;
    // Reorder lane-local pairs into the exact K operand layout in shared
    // memory first. Publish each panel as consecutive aligned vectors.
    alignas(16) __shared__ unsigned panel[2048];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        unsigned b = (j < 4 ? x.x : x.y) >> (8 * (j & 3));
        unsigned v = kbits(b, scale) | (kbits(b >> 4, scale) << 16);
        // Put four consecutive keys in the two column pairs of each MMA lane.
        int perm = (row & 1) + ((row & 2) << 2) + ((row & 12) >> 1);
        panel[offset<false>(perm, i + j)] = row < cols ? v : 0;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 2; j++)
        reinterpret_cast<U4*>(keys)[page * 512 + 256 * j + t] = reinterpret_cast<U4*>(panel)[256 * j + t];
}

DG_MOBA_DEVICE unsigned expand_scaled4(unsigned p, uint2 lut) {
    // For the sign PRMT, even bytes are 0 and odd bytes are 0x80.
    // Sign replication by selector bit 3 preserves the selected high bit.
    // The ordinary byte selector uses only the magnitude of each E2M1 code.
    unsigned sign = __prmt(0x80008000, 0x80008000, p >> 3);
    return __byte_perm(lut.x, lut.y, p) | (sign & 0x80808080u);
}

// A warp processes four keys per pass. Vector words keep the K reads
// aligned on the packed 136-byte pitch; apply each E8M0 scale once per lane.
template <int Pages, int Repeat, class Span = int>
__global__ void decode_score(const unsigned* q, const Byte* cache, const int* table, float* scores, float* maxima,
                             Span span, int width, int64_t pitch, bool grouped) {
    constexpr int Lanes = 8;
    static_assert(Pages % Repeat == 0 && Pages % 2 == 0);
    constexpr int Words = 32 / Lanes;
    int r = blockIdx.y, t = threadIdx.x;
    int start;
    if constexpr (std::is_same_v<Span, DynamicTile>) {
        auto row = query_row(span, r);
        int n = min(width, row.start / 4 - span.base);
        if (!row.count || row.count > 4 || int(blockIdx.x) * Pages * 16 >= n) return;
        q += r * DecodeBatch::Words;
        table += row.slot * span.stride + span.base / 16;
        scores += r * width;
        maxima += r * (width / 16);
        start = n * 4;
        r = 0;
    } else if constexpr (std::is_same_v<Span, DecodeBatch>) {
        auto row = span.rows[r];
        int n = min(width, row.position / 4 - span.base);
        if (int(blockIdx.x) * 32 >= n) return;
        q += r * DecodeBatch::Words;
        table += row.batch * span.table_stride + span.base / 16;
        scores += r * width;
        maxima += r * (width / 16);
        start = n * 4;
        r = 0;
    } else {
        start = span;
    }
    int key = t / Lanes, lane = t % Lanes;
    // On short standalone rows keep one page live at a time. Batched
    // decode has enough independent tiles to prefetch both pages and
    // defer the stores until both dot products have finished.
    constexpr bool Prefetch = Repeat > 1 && !std::is_same_v<Span, int>;
    unsigned packed[Repeat][Words], exp[Repeat];
    int physical[Repeat];
    int end = (start + r) / 4;
    auto column = [&](int i) { return blockIdx.x * Pages + key / 16 + i * (Pages / Repeat); };
    auto lookup = [&](int i) {
        int page = column(i);
        // A padded second page can reuse the first page. Its scores are masked.
        if constexpr (Repeat == 1) return page * 16 < end ? table[page] : 0;
        return table[min(page, max(0, (end - 1) / 16))];
    };
    auto load = [&](int i) {
        const Byte* p = cache + int64_t(physical[i]) * pitch + (key & 15) * 136;
        exp[i] = p[128 + lane];
#pragma unroll
        for (int w = 0; w < Words / 2; w++) {
            uint2 v = reinterpret_cast<const uint2*>(p)[lane * (Words / 2) + w];
            packed[i][w * 2] = v.x;
            packed[i][w * 2 + 1] = v.y;
        }
    };
    if constexpr (Prefetch) {
#pragma unroll
        for (int i = 0; i < Repeat; ++i) physical[i] = lookup(i);
    }
    U4 b[Words];
    float qscale;
    if constexpr (Repeat > 1) {
#pragma unroll
        for (int w = 0; w < Words; w++) b[w] = reinterpret_cast<const U4*>(q + r * 128)[lane + 8 * w];
        qscale = __uint_as_float(q[512 + r * 8 + lane]);
    }
    if constexpr (Prefetch) {
#pragma unroll
        for (int i = 0; i < Repeat; ++i) load(i);
    }
    __shared__ float partial[Pages * 16];
    float values[Repeat];
    auto store = [&](int rep, float sum) {
        int n = column(rep) * 16 + (key & 15);
        if (!lane) scores[r * width + n] = sum;
        if (grouped && !lane) partial[key + rep * 16 * (Pages / Repeat)] = sum;
    };
#pragma unroll
    for (int rep = 0; rep < Repeat; rep++) {
        int n = column(rep) * 16 + (key & 15);
        if constexpr (!Prefetch) {
            physical[rep] = lookup(rep);
            load(rep);
        }
        unsigned e = exp[rep];
        float scale = __uint_as_float(e ? e << 23 : 0x400000);
        const auto& x = packed[rep];
        if constexpr (Repeat == 1) {
#pragma unroll
            for (int w = 0; w < Words; w++) b[w] = reinterpret_cast<const U4*>(q + r * 128)[lane + 8 * w];
        }
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < 4; w++) {
#pragma unroll
            for (int j = 0; j < 2; j++) {
                unsigned v = x[w] >> (16 * j);
                // E2M1 magnitudes map to the high byte of FP16. All low bytes are zero.
                unsigned hi;
                if constexpr (Repeat > 1 && !Prefetch) {
                    // Selector bit 3 sign-extends 0x80 to 0xff. Bit 6
                    // therefore carries the FP4 sign in each output byte.
                    unsigned sign = __prmt(0x80808080u, 0x80808080u, v);
                    hi = __byte_perm(0x3e3c3800u, 0x46444240u, v) | ((sign << 1) & 0x80808080u);
                } else
                    hi = expand_scaled4(v, make_uint2(0x3e3c3800u, 0x46444240u));
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    unsigned k = __byte_perm(0, hi, i ? 0x7060 : 0x5040);
                    unsigned uq = b[w][j * 2 + i];
                    __half2 a = __builtin_bit_cast(__half2_raw, uq);
                    __half2 b2 = __builtin_bit_cast(__half2_raw, k);
                    float2 z = __half22float2(__hmul2(a, b2));
                    sum += z.x;
                    sum += z.y;
                }
            }
        }
        sum *= Repeat == 1 ? __uint_as_float(q[512 + r * 8 + lane]) : qscale;
        sum *= scale;
#pragma unroll
        for (int d = Lanes / 2; d; d /= 2) sum += __shfl_xor_sync(0xffffffff, sum, d);
        if (n >= end) sum = -__int_as_float(0x7f800000);
        if constexpr (Prefetch)
            values[rep] = sum;
        else
            store(rep, sum);
    }
    if constexpr (Prefetch) {
#pragma unroll
        for (int rep = 0; rep < Repeat; rep++) store(rep, values[rep]);
    }
    if (grouped) {
        __syncthreads();
        if (t < Pages * 16) {
            float v = partial[t];
#pragma unroll
            for (int d = 8; d; d /= 2) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, d));
            if (!(t & 15)) maxima[r * (width / 16) + blockIdx.x * Pages + t / 16] = v;
        }
    }
}

// Pair rows h and h+8 in a 32-bit word. Only the sign and the positive
// prefix participate in the peak filter. The all-sign radix path reads
// the original 16-bit keys, including negative and signed zero values.
template <int H> DG_MOBA_DEVICE int peak_offset(int row, int group, int width) {
    int h = row % 8;
    return (row / 16) * (width / 2) + (h / H) * H * (width / 16) + (group / 4) * H * 4 + (h % H) * 4 + group % 4;
}

template <int H>
DG_MOBA_DEVICE void emit_paired(const F8 (&acc)[1][4], float* scores, float* maxima, int width, int m0, int n0, int h,
                        int t) {
    unsigned parts[2];
#pragma unroll
    for (int y = 0; y < 2; y++) {
        int row = m0 * 16 + h + 8 * y;
        unsigned words[8];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const F8& a = acc[0][j];
            words[2 * j] = __byte_perm(__float_as_uint(a[2 * y]), __float_as_uint(a[2 * y + 1]), 0x7632);
            words[2 * j + 1] = __byte_perm(__float_as_uint(a[2 * y + 4]), __float_as_uint(a[2 * y + 5]), 0x7632);
        }
        auto* dst =
            reinterpret_cast<uint4*>(reinterpret_cast<unsigned short*>(scores) + row * width + (n0 + t) * 16);
#pragma unroll
        for (int j = 0; j < 2; j++)
            dst[j] = make_uint4(words[4 * j], words[4 * j + 1], words[4 * j + 2], words[4 * j + 3]);
#pragma unroll
        for (int j = 0; j < 4; j++) words[j] = __vmaxs2(words[j], words[j + 4]);
        parts[y] = __vmaxs2(__vmaxs2(words[0], words[1]), __vmaxs2(words[2], words[3]));
    }
    unsigned peaks = __vmaxs2(__byte_perm(parts[0], parts[1], 0x5410), __byte_perm(parts[0], parts[1], 0x7632));
    reinterpret_cast<unsigned*>(maxima)[peak_offset<H>(m0 * 16 + h, n0 + t, width)] = peaks;
}

// Keep the four adjacent 16-key vectors of each row together. Interleave
// four rows of payload on long contexts, independently of peak layout.
template <int R> DG_MOBA_DEVICE int detail_offset(int row, int group, int width) {
    return (row / R * R) * (width / 16) + (group / 4 * R + row % R) * 4 + group % 4;
}


// The scheduled row kernels store the complement of the clipped distance
// from the signed page peak. Other selectors use the original low bytes.
#ifdef DG_MOBA_SCHEDULE
constexpr bool RelativePages = true;
#else
constexpr bool RelativePages = false;
#endif

DG_MOBA_DEVICE unsigned distance_bytes(unsigned a, unsigned b, unsigned peak) {
    // peak >= each signed prefix. The unsigned difference fits 16 bits.
    unsigned x = __vminu2(__vsub2(peak, a), 0x00ff00ffu);
    unsigned y = __vminu2(__vsub2(peak, b), 0x00ff00ffu);
    return ~__byte_perm(x, y, 0x6420);
}

// For partial panels and explicit-scale replay use the same local byte
// window as vector_interior. A negative layout parameter selects this path.
template <int H, bool Edge, int M>
DG_MOBA_DEVICE void emit_byte_edge(F8 (&acc)[M][4], float* scores, float* peaks, int rows, int start, int width, int m0,
                           int n0, int h, int t) {
#pragma unroll
    for (int i = 0; i < M; i++) {
#pragma unroll
        for (int y = 0; y < 2; y++) {
            int row = (m0 + i) * 16 + h + 8 * y;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                auto& f = acc[i][j];
                float v[4] = {f[2 * y], f[2 * y + 1], f[2 * y + 4], f[2 * y + 5]};
                if constexpr (Edge) {
                    int col = (n0 + j) * 16 + t * 4, n = (start + row) / 4;
#pragma unroll
                    for (int z = 0; z < 4; z++)
                        if (col + z >= n) v[z] = -__uint_as_float(0x7f800000u);
                }
                unsigned a = __byte_perm(__float_as_uint(v[0]), __float_as_uint(v[1]), 0x7632);
                unsigned b = __byte_perm(__float_as_uint(v[2]), __float_as_uint(v[3]), 0x7632);
                unsigned c = __vmaxs2(a, b);
                c = __vmaxs2(c, __shfl_xor_sync(0xffffffffu, c, 1));
                c = __vmaxs2(c, __shfl_xor_sync(0xffffffffu, c, 2));
                int high = max(int(short(c)), int(short(c >> 16)));
                unsigned payload;
                if constexpr (RelativePages && H == fp8::RowWindow) {
                    payload = distance_bytes(a, b, (unsigned(high) & 65535) * 0x10001u);
                } else {
                    unsigned floor = unsigned(max(0, high - 255)) * 0x10001u;
                    payload = __byte_perm(__vmaxs2(a, floor), __vmaxs2(b, floor), 0x6420);
                }
                if (!Edge || row < rows) {
                    constexpr int R = H == fp8::StripedWindow || H == fp8::RowWindow ? 4 : 1;
                    constexpr int PH = H == fp8::StripedWindow ? 1 : H;
                    int page = detail_offset<R>(row, n0 + j, width);
                    reinterpret_cast<unsigned*>(scores)[page * 4 + t] = payload;
                    if (t == 0) {
                        int p = H == fp8::RowWindow ? row * (width / 16) + n0 + j
                                               : 2 * peak_offset<PH>(row, n0 + j, width) + row / 8 % 2;
                        reinterpret_cast<unsigned short*>(peaks)[p] = high;
                    }
                }
            }
        }
    }
}

template <bool Edge, bool Grouped, int M, bool Compact = false, int H = 0>
DG_MOBA_DEVICE void emit_scores(F8 (&acc)[M][4], float* scores, float* maxima, int rows, int start, int width, int m0,
                        int n0, int h, int t) {
    if constexpr (H < 0) return emit_byte_edge<-H, Edge>(acc, scores, maxima, rows, start, width, m0, n0, h, t);
#pragma unroll
    for (int i = 0; i < M; i++)
#pragma unroll
        for (int y = 0; y < 2; y++) {
            int row = (m0 + i) * 16 + h + y * 8;
            float peak[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int col = (n0 + j) * 16 + 4 * t;
                float4 v =
                    make_float4(acc[i][j][2 * y], acc[i][j][2 * y + 1], acc[i][j][2 * y + 4], acc[i][j][2 * y + 5]);
                if constexpr (Edge) {
                    int n = (start + row) / 4;
                    float neg = -__int_as_float(0x7f800000);
                    if (col >= n) v.x = neg;
                    if (col + 1 >= n) v.y = neg;
                    if (col + 2 >= n) v.z = neg;
                    if (col + 3 >= n) v.w = neg;
                }
                if (!Edge || row < rows) {
                    int dst = row * width + col;
                    if constexpr (Compact) {
                        // Preserve the upper 16 bits, without rounding. This
                        // partitions positive and negative logits monotonically.
                        auto bits = *reinterpret_cast<const uint4*>(&v);
                        auto v16 =
                            make_uint2(__byte_perm(bits.x, bits.y, 0x7632), __byte_perm(bits.z, bits.w, 0x7632));
                        *reinterpret_cast<uint2*>(reinterpret_cast<unsigned short*>(scores) + dst) = v16;
                    } else
                        *reinterpret_cast<float4*>(scores + dst) = v;
                }
                if (Grouped) peak[j] = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
            }
            if (Grouped) {
                // Four lanes exchange partial maxima in two butterfly steps.
                // Lane t writes the maximum for the t-th 16-key group.
                float a = (t & 1) ? peak[1] : peak[0], b = (t & 1) ? peak[3] : peak[2];
                a = fmaxf(a, __shfl_xor_sync(0xffffffff, (t & 1) ? peak[0] : peak[1], 1));
                b = fmaxf(b, __shfl_xor_sync(0xffffffff, (t & 1) ? peak[2] : peak[3], 1));
                float val = fmaxf((t & 2) ? b : a, __shfl_xor_sync(0xffffffff, (t & 2) ? a : b, 2));
                if (!Edge || row < rows) {
                    if constexpr (H > 0)
                        reinterpret_cast<unsigned short*>(
                            maxima)[2 * peak_offset<H>(row, n0 + t, width) + row / 8 % 2] =
                            __float_as_uint(val) >> 16;
                    else
                        maxima[row * (width / 16) + n0 + t] = val;
                }
            }
        }
}

template <int M, int N, bool Grouped>
__global__ void score_mma(const void* qptr, const void* kptr, float* scores, float* maxima, int rows, int start,
                          int width) {
    const U4* q = (const U4*)qptr;
    const U4* k = (const U4*)kptr;
    int lane = threadIdx.x & 31, t = lane & 3, h = lane / 4;
    int m0 = blockIdx.x * M, n0 = (blockIdx.y * (blockDim.x / 32) + threadIdx.x / 32) * N;
    __shared__ U4 qs[Grouped ? 2048 : 1];
    if constexpr (Grouped) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int j = threadIdx.x + i * 256;
            qs[j] = q[m0 * 512 + j];
        }
        __syncthreads();
    }
    if (n0 * 16 >= width) return;
    F8 acc[M][N] = {};
#pragma unroll 4
    for (int step = 0; step < 16; ++step) {
        U4 a[M], b[N];
#pragma unroll
        for (int i = 0; i < M; i++)
            a[i] = Grouped ? qs[(i * 16 + step) * 32 + lane] : q[((m0 + i) * 16 + step) * 32 + lane];
#pragma unroll
        for (int j = 0; j < N; j++) b[j] = k[((n0 + j) * 16 + step) * 32 + lane];
#pragma unroll
        for (int i = 0; i < M; i++)
#pragma unroll
            for (int j = 0; j < N; j++) acc[i][j] = __ppu_mma_m16n16k16_mma_f32_bf16(a[i], b[j], acc[i][j], 0);
    }
    static_assert(N == 4);
    if (Grouped && (m0 + M) * 16 <= rows && (n0 + N) * 16 <= start / 4)
        emit_scores<false, Grouped>(acc, scores, maxima, rows, start, width, m0, n0, h, t);
    else
        emit_scores<true, Grouped>(acc, scores, maxima, rows, start, width, m0, n0, h, t);
}

extern "C" __device__ F8 __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(U4, U4, F8, int);

namespace fp8 {
template <bool One, class Span = int>
__global__ void pool8(const BF* q, QPanel<One>* packed, int* positions, Span span, unsigned* slow,
                      bool force_group) {
    int r = blockIdx.x, d = threadIdx.x, g = d / 32;
    int start;
    if constexpr (std::is_same_v<Span, DynamicTile>) {
        auto req = span.requests[0];
        if (req.count <= 4 || r >= req.count) return;
        start = req.start;
        q += int64_t(req.offset) * 32 * 256;
        positions += req.offset;
    } else {
        start = span;
    }
    if (!d) positions[r] = start + r;
    float x = 0;
#pragma unroll
    for (int h = 0; h < 32; h++) x += __bfloat162float(q[(int64_t(r) * 32 + h) * 256 + d]);
    x *= 0.03125f;
    float m = fabsf(x);
#pragma unroll
    for (int k = 16; k; k /= 2) m = fmaxf(m, __shfl_xor_sync(FULL, m, k));
    unsigned exp = query_exponent(m);
    float scaled = x * __uint_as_float((254u - exp) << 23);
    float v = float(__hg_fp8_e4m3(scaled));
    __shared__ unsigned exps[8];
    if (!(d & 31)) exps[g] = exp;
    __syncthreads();
    unsigned anchor = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) anchor = max(anchor, exps[i]);
    // The compensated path can protect E4M3 subnormals over six shifts.
    // The single path rounds rebased Q to one E4M3, including tiny values.
    if (force_group) anchor = exp;
    if (m == 0) exp = anchor;
    if (anchor - exp > 6) {
        if (!(d & 31)) atomicExch(slow, 1u);
        anchor = exp;
    }
    v *= __uint_as_float((127 + exp - anchor) << 23);
    exp = anchor;
    unsigned b;
    if constexpr (One) {
        b = __hg_fp8_e4m3(v).__x;
    } else {
        // tc02 can discard small products inside a single FP8 dot even with
        // FP32 output. Keep independent accumulators for the two exact pieces.
        float high = rintf(v * .125f) * 8.f;
        unsigned small = __hg_fp8_e4m3((v - high) * 64.f).__x;
        b = __hg_fp8_e4m3(high).__x;
        small |= __shfl_xor_sync(FULL, small, 1) << 8;
        small |= __shfl_xor_sync(FULL, small, 2) << 16;
        if (!(d & 3)) packed[r / 16].small[g][(r % 8) * 4 + d % 32 / 8][r % 16 / 8 + d % 8 / 4 * 2] = small;
    }
    b |= __shfl_xor_sync(FULL, b, 1) << 8;
    b |= __shfl_xor_sync(FULL, b, 2) << 16;
    if (!(d & 3)) packed[r / 16].data[g][(r % 8) * 4 + d % 32 / 8][r % 16 / 8 + d % 8 / 4 * 2] = b;
    if (!(d & 31)) packed[r / 16].scales[g][r % 16] = __uint_as_float(exp << 23);
}

// Scheduled tiles already test the panel flag before loading Q or K.
// 0 = normal, 1 = explicit scales for this request, 2 = inactive slab.
// A later Q tile can start at shard zero again. Preserve a real scale
// exception even when another CTA discovers it during this transition.
DG_MOBA_DEVICE bool skip_panel(DynamicTile tile, DynamicRequest r, int cols, unsigned* slow) {
    bool skip = r.count <= 4 || tile.first >= r.count || cols <= 0;
    if (!blockIdx.x && !threadIdx.x) {
        if (skip) atomicCAS(slow, 0u, 2u);
        else if (tile.first && !tile.base) atomicCAS(slow, 2u, 0u);
    }
    return skip;
}

// Only gather and swizzle here. Each key stays packed at 4 bits per element.
template <bool One, bool MX = false, class Span = int>
__global__ void pack4(const Byte* cache, const int* pages, KPanel<One>* k, Span span, int64_t pitch,
                      unsigned* slow) {
    int cols;
    if constexpr (std::is_same_v<Span, DynamicTile>) {
        auto req = span.requests[0];
        cols = (req.start + req.count - 1) / 4 - span.base;
        if (skip_panel(span, req, cols, slow)) return;
        pages += req.slot * span.stride + span.base / 16;
    } else {
        cols = span;
    }
    static_assert(!MX || One, "K64 packing is for single-MMA panels");
    int pg = blockIdx.x, t = threadIdx.x, row = t / 16, v = t % 16;
    bool valid = pg * 16 + row < cols;
    const Byte* p = cache + int64_t(pg * 16 < cols ? pages[pg] : 0) * pitch + row * 136;
    uint2 words = valid ? reinterpret_cast<const uint2*>(p)[v] : uint2{};
    unsigned e = valid ? p[128 + v / 2] : 127;
    __shared__ KPanel<One> sm;
    int h = row / 4 * 2 + row % 2;
    if constexpr (MX) {
        // Four consecutive registers contain two K32 groups for two rows.
        int lane = h * 4 + (v % 2) * 2;
        auto w = reinterpret_cast<unsigned*>(sm.data[v / 4 * 2 + lane / 16]) + (lane % 16) * 4 + (v / 2 % 2) * 2 +
                 row / 2 % 2;
        w[0] = words.x;
        w[4] = words.y;
    } else {
        auto w = reinterpret_cast<unsigned*>(sm.data[v / 2]) + h * 8 + (v % 2) * 4 + (row / 2 % 2);
        w[0] = words.x;
        w[2] = words.y;
    }
    if (!(v % 2)) {
        // 0.5 * 2^-5 through 6 * 2^6 are normal finite E4M3.
        // Outside that window use a separate FP32 scale for every group.
        // Pair the two key exponents consumed by each lane in single mode.
        if constexpr (MX)
            sm.exp[v / 4 * 2 + h / 4][(h % 4) * 4 + (row / 2 % 2) * 2 + v / 2 % 2] = e;
        else
            sm.exp[v / 2][One ? h * 2 + (row / 2 % 2) : row] = e;
        bool direct = e >= 122 && e <= 133;
        if (!direct) atomicExch(slow, 1u);
        int adj = direct ? (int(e) - 127) * 8 : 0;
        uint2 table;
        table.x = 0x3c383000u + unsigned(adj) * 0x01010100u;
        table.y = 0x4c484440u + unsigned(adj) * 0x01010101u;
        if constexpr (!One) sm.lut[v / 2][h][row / 2 % 2] = table;
    }
    __syncthreads();
    if (t < sizeof(sm) / 16) reinterpret_cast<U4*>(k + pg)[t] = reinterpret_cast<U4*>(&sm)[t];
}

// One warp transfers a full page with contiguous 16-byte loads. Each
// pair of stores writes two K32 groups in the register order of mx_unfold.
template <bool ReadOnly, int Warps, bool Verified = false>
DG_MOBA_DEVICE void gather_pages(const Byte* cache, const int* pages, KPanel<true>* k, int cols, int64_t pitch,
                         unsigned* slow, int group) {
    int t = threadIdx.x % 32, pg = group * Warps + threadIdx.x / 32;
    int m = cols - pg * 16;
    const Byte* p = cache + int64_t(m > 0 ? pages[pg] : 0) * pitch;
    __shared__ U4 tiles[Warps][136];
    auto tile = tiles[threadIdx.x / 32];
#pragma unroll
    for (int i = t; i < 136; i += 32) {
        if constexpr (ReadOnly) {
            uint4 v = __ldg(reinterpret_cast<const uint4*>(p) + i);
            tile[i] = U4{v.x, v.y, v.z, v.w};
        } else
            tile[i] = reinterpret_cast<const U4*>(p)[i];
    }
    __syncwarp();
    p = reinterpret_cast<const Byte*>(tile);
#pragma unroll
    for (int i = 0; i < 2; i++) {
        int index = t + i * 32;
        int h = index / 2 % 8, j = index % 2, f = index / 16;
        int x = h / 2 * 4 + h % 2;
        // The paired row x+2 starts 34 uint2 later.
        auto a = reinterpret_cast<const uint2*>(p + x * 136) + 4 * f + j;
        uint2 u = x < m ? a[0] : uint2{}, w = x < m ? a[2] : uint2{};
        uint2 b = x + 2 < m ? a[34] : uint2{}, d = x + 2 < m ? a[36] : uint2{};
        auto out = reinterpret_cast<U4*>(k[pg].data) + f * 32 + h * 4 + j * 2;
        out[0] = U4{u.x, b.x, w.x, d.x};
        out[1] = U4{u.y, b.y, w.y, d.y};
    }
    int x = t % 8 / 2 * 4 + t % 2;
    auto p0 = p + x * 136 + 128 + t / 8 * 2;
    unsigned a = x < m ? *reinterpret_cast<const unsigned short*>(p0) : 0x7f7f;
    unsigned b = x + 2 < m ? *reinterpret_cast<const unsigned short*>(p0 + 272) : 0x7f7f;
    unsigned exp = a | (b << 16);
    reinterpret_cast<unsigned*>(k[pg].exp)[t] = exp;
    if constexpr (!Verified)
        if (__vminu4(exp, 0x85858585u) != exp || __vmaxu4(exp, 0x7a7a7a7au) != exp) atomicExch(slow, 1u);
}

// check_page_scales has covered the whole request. Publish its common
// scale policy with the panel instead of copying a flag on every slab.
template <int Warps>
__global__ void gather_shard(const Byte* cache, const int* pages, KPanel<true>* k, int cols, int64_t pitch,
                             unsigned* slow) {
    gather_pages<true, Warps, true>(cache, pages, k, cols, pitch, slow, blockIdx.x);
    if (!blockIdx.x && !threadIdx.x) *reinterpret_cast<unsigned*>(k + gridDim.x * Warps) = *slow;
}

template <bool ReadOnly = false>
__global__ void gather_mx_page(const Byte* cache, const int* pages, KPanel<true>* k, int cols, int64_t pitch,
                               unsigned* slow) {
    gather_pages<ReadOnly, 1>(cache, pages, k, cols, pitch, slow, blockIdx.x);
}

// One or four queries per CTA. Each lane loads four adjacent BF16 channels,
// preserving the head sum order and both E4M3 rounding steps of pool8.
template <int Rows, bool Vector, bool Shuffle = false>
DG_MOBA_DEVICE void pool_rows(const BF* q, QPanel<true>* packed, int* positions, int start, unsigned* slow, int rows,
                      int group) {
    int local = threadIdx.x / 64, d = threadIdx.x % 64 * 4, g = d / 32;
    int r = group * Rows + local;
    if (!d && r < rows) positions[r] = start + r;
    float a[4] = {};
#pragma unroll
    for (int head = 0; head < 32; head++) {
        // Keep the tail CTA converged through the shared exponent reduction.
        auto p = q + ((int64_t(min(r, rows - 1)) * 32 + head) * 256 + d);
        auto ptr = reinterpret_cast<const uint2*>(p);
        auto v = Shuffle ? __ldg(ptr) : *ptr;
        a[0] += __uint_as_float(v.x << 16);
        a[1] += __uint_as_float(v.x & 0xffff0000u);
        a[2] += __uint_as_float(v.y << 16);
        a[3] += __uint_as_float(v.y & 0xffff0000u);
    }
    float m = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        a[i] *= 0.03125f;
        m = fmaxf(m, fabsf(a[i]));
    }
#pragma unroll
    for (int k = 4; k; k /= 2) m = fmaxf(m, __shfl_xor_sync(FULL, m, k));
    unsigned e = query_exponent(m);
    unsigned anchor = 0;
    if constexpr (Shuffle) {
        __shared__ unsigned exps[Rows][2];
        unsigned best = max(e, __shfl_xor_sync(FULL, e, 8));
        best = max(best, __shfl_xor_sync(FULL, best, 16));
        if (!(d & 127)) exps[local][g / 4] = best;
        __syncthreads();
        anchor = max(best, exps[local][g / 4 ^ 1]);
    } else {
        __shared__ unsigned exps[Rows][8];
        if (!(d & 31)) exps[local][g] = e;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; i++) anchor = max(anchor, exps[local][i]);
    }
    if (r >= rows) return;
    if (m == 0) e = anchor;
    if (anchor - e > 6) {
        if (!(d & 31)) atomicExch(slow, 1u);
        anchor = e;
    }
    float factor = __uint_as_float((254u - e) << 23);
    float scale = __uint_as_float((127 + e - anchor) << 23);
    unsigned b = 0;
    if constexpr (Vector) {
#pragma unroll
        for (int i = 0; i < 4; i++) a[i] = float(__hg_fp8_e4m3(a[i] * factor)) * scale;
        b = pack_fp8(a[0], a[1], a[2], a[3]);
    } else {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            __hg_fp8_e4m3 v(a[i] * factor);
            unsigned u = __hg_fp8_e4m3(float(v) * scale).__x;
            b |= u << (8 * i);
        }
    }
    packed[r / 16].data[g][(r % 8) * 4 + d % 32 / 8][r % 16 / 8 + d % 8 / 4 * 2] = b;
    if (!(d & 31)) packed[r / 16].scales[g][r % 16] = __uint_as_float(anchor << 23);
}

template <bool Single = false>
__global__ void pool_vec(const BF* q, QPanel<true>* packed, int* positions, int start, unsigned* slow, int rows) {
    pool_rows<Single ? 1 : 4, Single>(q, packed, positions, start, slow, rows, blockIdx.x);
}

// Use the same CTA for one or two Q rows, or one K page per warp.
// Alternate Q and K work on long caches. The last unpaired CTAs use the
// original ordering. Width is padded to 128 keys by MobaRouter.
template <bool Long>
__global__ void prepare_joint(const BF* inp, QPanel<true>* q, int* pos, const Byte* data, const int* pages,
                              KPanel<true>* k, int rows, int width, int64_t pitch, int start) {
    constexpr int R = Long ? 2 : 1;
    int iq = (rows + R - 1) / R, tile = blockIdx.x;
    auto* slow = reinterpret_cast<unsigned*>(k + width / 16);
    if constexpr (Long) {
        int paired = min(iq, width / (64 * R));
        if (tile < paired * 3) {
            int col = tile % 3;
            tile = col ? iq + tile / 3 * 2 + col - 1 : tile / 3;
        } else if (tile < 2 * paired + iq)
            tile -= 2 * paired;
    }
    if (tile < iq)
        pool_rows<R, true, Long>(inp, q, pos, start, slow, rows, tile);
    else
        gather_pages<true, 2 * R>(data, pages, k, (start + rows - 1) / 4, pitch, slow, tile - iq);
}

// Same 2176-byte panel as K32. Each pair of K32 groups is interleaved
// by MMA lane. Scale byte order is [row0.lo,row0.hi,row1.lo,row1.hi].
template <bool MX> DG_MOBA_DEVICE uint2 key_words(const KPanel<true>& p, int g, int l) {
    if constexpr (MX) return p.data[(g & ~1) + l / 16][(l % 16) * 2 + g % 2];
    return p.data[g][l];
}

template <bool MX> DG_MOBA_DEVICE unsigned key_exp(const KPanel<true>& p, int g, int z) {
    if constexpr (MX) return p.exp[(g & ~1) + z / 8][(z % 8) * 2 + g % 2];
    return p.exp[g][z];
}

// The first 16 rows consume fragments as they are decoded. The next
// rounds (up to 31 for paired peaks) reuse the E4M3 operands
// for 64 fully visible columns without a CTA exchange.
template <int Warps, bool Variable, int Reuse, class Span = int>
__global__ void score_interleaved(const QPanel<true>* __restrict__ q, const KPanel<true>* __restrict__ k,
                                  float* scores, float* maxima, Span span, int width) {
    if (*reinterpret_cast<const unsigned*>(k + width / 16)) return;
    int start = 0, rows;
    if constexpr (std::is_same_v<Span, DynamicTile>) {
        auto r = span.requests[0];
        rows = min(span.rows, r.count - span.first);
        start = r.start + span.first - 4 * span.base;
        if (r.count <= 4 || int(blockIdx.y) * Reuse * Warps * 16 >= rows ||
            int(blockIdx.x) * 64 >= (start + rows - 1) / 4) return;
    } else {
        rows = span;
    }
    int l = threadIdx.x % 32, h = l / 4, t = l % 4;
    int first = blockIdx.y * (Variable ? 1 : Reuse) * Warps + threadIdx.x / 32, n0 = blockIdx.x * 4;
    U4 cache[8][4];
    auto compute = [&](auto prime, int m0) {
        F8 acc[1][4] = {};
        auto dot = [&](int g) {
            U4 a = *reinterpret_cast<const U4*>(q[m0].data[g][l]);
#pragma unroll
            for (int j = 0; j < 4; j++)
                acc[0][j] = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(a, cache[g][j], acc[0][j], 0);
        };
        if constexpr (decltype(prime)::value) {
// K64 contains two independently scaled K32 groups. Decode
// the next low half before issuing dots on the prior high
// half. Preserve the original g=0..7 accumulation order.
#pragma unroll
            for (int f = 0; f < 4; f++) {
                U4 packed[4];
                unsigned exp[4];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    // Transpose the two four-way indices during the K64 load.
                    // In the paired path lane t owns all 16 keys on page n0+t.
                    int page = l / 8, lane = j * 8 + l % 8;
                    const auto& p = k[n0 + page];
                    auto v = __ldg(reinterpret_cast<const uint4*>(p.data[2 * f + lane / 16]) + lane % 16);
                    packed[j] = U4{v.x, v.y, v.z, v.w};
                    exp[j] = __ldg(reinterpret_cast<const unsigned*>(p.exp[2 * f + lane / 16]) + lane / 4 % 4);
                    cache[2 * f][j] = mx_unfold<0>(packed[j], l, exp[j]);
                }
                if (f) dot(2 * f - 1);
#pragma unroll
                for (int j = 0; j < 4; j++) cache[2 * f + 1][j] = mx_unfold<1>(packed[j], l, exp[j]);
                dot(2 * f);
            }
            dot(7);
        } else {
#pragma unroll
            for (int g = 0; g < 8; g++) dot(g);
        }
        // A common positive Q scale preserves ordering, including ties
        // at the cutoff. Keep raw dot prefixes for both keys and peaks.
        if constexpr (std::is_same_v<Span, DynamicTile>) {
            // Each lane owns a 16-key page. The high words feed the
            // histogram. Read the next byte only for admitted buckets.
#pragma unroll
            for (int y = 0; y < 2; ++y) {
                int row = m0 * 16 + h + y * 8;
                if (row >= rows) continue;
                int page = n0 + t;
                float scale = q[m0].scales[0][h + 8 * y];
                uint4 high[2], low;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    F8 a = acc[0][j];
                    unsigned v0 = __float_as_uint(a[2 * y] * scale), v1 = __float_as_uint(a[2 * y + 1] * scale);
                    unsigned v2 = __float_as_uint(a[2 * y + 4] * scale), v3 = __float_as_uint(a[2 * y + 5] * scale);
                    reinterpret_cast<unsigned*>(high)[j * 2] = __byte_perm(v0, v1, 0x7632);
                    reinterpret_cast<unsigned*>(high)[j * 2 + 1] = __byte_perm(v2, v3, 0x7632);
                    reinterpret_cast<unsigned*>(&low)[j] =
                        __byte_perm(__byte_perm(v0, v1, 0x51), __byte_perm(v2, v3, 0x51), 0x5410);
                }
                auto* dst = reinterpret_cast<uint4*>(scores) + row * (width / 16) * 3;
                dst[page * 2] = high[0];
                dst[page * 2 + 1] = high[1];
                dst[width / 8 + page] = low;
            }
        } else {
            emit_paired<4>(acc, scores, maxima, width, m0, n0, h, t);
        }
    };
    // Stagger the Q traversal across adjacent groups of four K panels.
    // XOR permutes the fixed-size loop within a warp. For uneven tiles,
    // rotate the full grid-stride index space modulo the panel count.
    // Both maps are bijections, so every output still has one writer.
    int offset = 0;
    if constexpr (Variable) offset = (blockIdx.x / 4) % (rows / 16);
    auto query_panel = [&](int i) {
        if constexpr (!Variable) {
            static_assert((Reuse & (Reuse - 1)) == 0);
            int phase = (blockIdx.x / 4) & (Reuse - 1);
            return first + (phase ^ i) * Warps;
        } else {
            int panel = first + i + offset;
            return panel < rows / 16 ? panel : panel - rows / 16;
        }
    };
    compute(std::true_type{}, query_panel(0));
    if constexpr (Variable) {
        int step = Warps * gridDim.y;
#pragma unroll 1
        for (int i = step; i + first < rows / 16; i += step) compute(std::false_type{}, query_panel(i));
    } else {
#pragma unroll 1
        for (int rep = 1; rep < Reuse; rep++) compute(std::false_type{}, query_panel(rep));
    }
}

// Separate the register and instruction budgets of the rebased and
// explicit-scale paths. Both inspect the same device flag on every replay.
template <bool Grouped, bool Compact = false, bool MX = false, bool Suffix = false, int H = 0>
__global__ void score_pipe(const QPanel<true>* __restrict__ q, const KPanel<true>* __restrict__ k,
                           float* __restrict__ scores, float* __restrict__ maxima, int rows, int start, int width) {
    if (*reinterpret_cast<const unsigned*>(k + width / 16)) return;
    int l = threadIdx.x % 32, h = l / 4, t = l % 4;
    int br = blockIdx.y, bc = blockIdx.x + (Suffix ? start / 256 : 0);
    int m0 = (br * 8 + threadIdx.x / 32) * 2, n0 = bc * 4;
    if (!Compact && !Grouped && n0 * 16 >= (start + min(rows, (br + 1) * 256) - 1) / 4) {
        float neg = -__int_as_float(0x7f800000);
        for (int i = threadIdx.x; i < 256 * 16; i += 256) {
            int row = br * 256 + i / 16;
            if (row < rows)
                *reinterpret_cast<float4*>(scores + row * width + n0 * 16 + (i % 16) * 4) =
                    make_float4(neg, neg, neg, neg);
        }
        return;
    }
    if constexpr (Compact)
        if (n0 * 16 >= (start + min(rows, (br + 1) * 256) - 1) / 4) return;
    F8 acc[2][4] = {};
    __shared__ U4 tile[8][4][32];
    if constexpr (MX) {
// Four FP4 projections recover both sets of 32 columns. The
// expanded fragments are reused by all eight query warps.
#pragma unroll
        for (int f = 0; f < 2; f++) {
            int g = 4 * f + 2 * (threadIdx.x / 128), j = threadIdx.x / 32 % 4;
            auto& p = k[n0 + j];
            auto v = __ldg(reinterpret_cast<const uint4*>(p.data[g + l / 16]) + l % 16);
            unsigned e = __ldg(reinterpret_cast<const unsigned*>(p.exp[g + h / 4]) + h % 4);
            U4 a = {v.x, v.y, v.z, v.w};
            U4 x = mx_unfold<0>(a, l, e), y = mx_unfold<1>(a, l, e);
            tile[g][j][l] = x;
            tile[g + 1][j][l] = y;
        }
    } else {
// Each warp decodes half the K32 groups for one of four pages.
// K stays at 4 bits per element in global memory.
#pragma unroll
        for (int f = 0; f < 4; f++) {
            int g = 2 * f + threadIdx.x / 128, j = threadIdx.x / 32 % 4;
            auto& panel = k[n0 + j];
            uint2 x = __ldg(&panel.data[g][l]);
            unsigned pair = __ldg(reinterpret_cast<const unsigned short*>(panel.exp[g]) + h);
            uint2 u = scale_lut(pair & 255), v = scale_lut(pair >> 8);
            tile[g][j][l] = U4{expand_scaled4(x.x, u), expand_scaled4(x.x >> 16, u), expand_scaled4(x.y, v),
                               expand_scaled4(x.y >> 16, v)};
        }
    }
    float scale[2][2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        auto& a = q[min(m0 + i, (rows - 1) / 16)];
        scale[i][0] = a.scales[0][h];
        scale[i][1] = a.scales[0][h + 8];
    }
    __syncthreads();
    if (m0 * 16 >= rows) return;
// Eight independent accumulator chains per warp, in the original K order.
#pragma unroll 8
    for (int g = 0; g < 8; g++) {
        U4 a[2], b[4];
#pragma unroll
        for (int i = 0; i < 2; i++) a[i] = *reinterpret_cast<const U4*>(q[m0 + i].data[g][l]);
#pragma unroll
        for (int j = 0; j < 4; j++) b[j] = tile[g][j][l];
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int j = 0; j < 4; j++) acc[i][j] = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(a[i], b[j], acc[i][j], 0);
    }
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int z = 0; z < 8; z++)
                if constexpr (H == 0) acc[i][j][z] *= scale[i][z / 2 % 2];
    // Aligned float4 stores without any per-element causal predicates on
    // interior tiles. The edge path preserves -inf and the same group maxima.
    if ((m0 + 2) * 16 <= rows && (n0 + 4) * 16 <= start / 4)
        emit_scores<false, Grouped, 2, Compact, H>(acc, scores, maxima, rows, start, width, m0, n0, h, t);
    else
        emit_scores<true, Grouped, 2, Compact, H>(acc, scores, maxima, rows, start, width, m0, n0, h, t);
}

template <int M, bool Grouped, bool One, bool Separate, bool ExplicitOnly, bool Compact, bool MX, int H>
DG_MOBA_DEVICE void score8_tile(const QPanel<One>* __restrict__ q, const KPanel<One>* __restrict__ k, float* scores,
                        float* maxima, int rows, int start, int width, int n0) {
    int l = threadIdx.x % 32, h = l / 4, t = l % 4;
    int m0 = (blockIdx.x * 8 + threadIdx.x / 32) * M;
    if (n0 * 16 >= width) return;
    // Entirely future tiles need only the causal fill. All warps take
    // the same branch, including the final partial query tile.
    if (!Compact && !Grouped && n0 * 16 >= (start + min(rows, int((blockIdx.x + 1) * 8 * M * 16)) - 1) / 4) {
        float neg = -__int_as_float(0x7f800000);
        for (int i = threadIdx.x; i < 8 * M * 16 * 16; i += 256) {
            int row = blockIdx.x * 8 * M * 16 + i / 16;
            if (row < rows)
                *reinterpret_cast<float4*>(scores + row * width + n0 * 16 + (i % 16) * 4) =
                    make_float4(neg, neg, neg, neg);
        }
        return;
    }
    if constexpr (Compact)
        if (n0 * 16 >= (start + min(rows, int((blockIdx.x + 1) * 8 * M * 16)) - 1) / 4) return;
    F8 acc[M][4] = {}, low[M][4] = {};
    bool explicit_scales = ExplicitOnly || *reinterpret_cast<const unsigned*>(k + width / 16) != 0;
    // Four 16-key pages per CTA. Expand each packed fragment in registers
    // once, then broadcast on chip to eight query warps. No expanded K in HBM.
    __shared__ U4 shared_k[8][4][32];
#pragma unroll
    for (int f = 0; f < 4; f++) {
        int g = f * 2 + threadIdx.x / 128, j = threadIdx.x / 32 % 4;
        auto& panel = k[n0 + j];
        uint2 x;
        if constexpr (MX)
            x = key_words<true>(panel, g, l);
        else
            x = panel.data[g][l];
        uint2 u, v;
        if constexpr (One) {
            unsigned packed = reinterpret_cast<const unsigned short*>(panel.exp[g])[h];
            auto table = [&](unsigned e) {
                unsigned adj = explicit_scales ? 0u : (e - 127u) * 8u;
                return make_uint2(0x3c383000u + adj * 0x01010100u, 0x4c484440u + adj * 0x01010101u);
            };
            u = table(packed & 255);
            v = table(packed >> 8);
        } else {
            U4 pairs = *reinterpret_cast<const U4*>(panel.lut[g][h]);
            u = make_uint2(pairs[0], pairs[1]);
            v = make_uint2(pairs[2], pairs[3]);
            if (explicit_scales) u = v = make_uint2(0x3c383000u, 0x4c484440u);
        }
        shared_k[g][j][l] = U4{e4m3(x.x, u), e4m3(x.x >> 16, u), e4m3(x.y, v), e4m3(x.y >> 16, v)};
    }
    __syncthreads();
    if (m0 * 16 >= rows) return;
    if (explicit_scales) {
#pragma unroll 1
        for (int g = 0; g < 8; g++) {
            U4 b[4];
            float coeff[4][4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                auto& panel = k[n0 + j];
                b[j] = shared_k[g][j][l];
#pragma unroll
                for (int z = 0; z < 4; z++) {
                    unsigned e;
                    int idx = 4 * t + (One ? z / 2 + 2 * (z % 2) : z);
                    if constexpr (MX)
                        e = key_exp<true>(panel, g, idx);
                    else
                        e = panel.exp[g][idx];
                    coeff[j][z] = __uint_as_float(e ? e << 23 : 0x400000);
                }
            }
#pragma unroll
            for (int i = 0; i < M; i++) {
                auto& panel = q[m0 + i];
                U4 a = *reinterpret_cast<const U4*>(panel.data[g][l]);
                U4 r;
                if constexpr (!One) r = *reinterpret_cast<const U4*>(panel.small[g][l]);
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    F8 hi = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(a, b[j], F8{}, 0);
                    F8 lo;
                    if constexpr (!One) lo = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(r, b[j], F8{}, 0);
#pragma unroll
                    for (int z = 0; z < 8; z++) {
                        float qs = panel.scales[g][h + z / 2 % 2 * 8];
                        acc[i][j][z] +=
                            ((One ? hi[z] : hi[z] + lo[z] * (1.f / 64)) * qs) * coeff[j][z / 4 * 2 + z % 2];
                    }
                }
            }
        }
    } else {
#pragma unroll 8
        for (int g = 0; g < 8; g++) {
            U4 a[M], lo[M], b[4];
#pragma unroll
            for (int i = 0; i < M; i++) {
                auto& panel = q[m0 + i];
                a[i] = *reinterpret_cast<const U4*>(panel.data[g][l]);
                if constexpr (!One) lo[i] = *reinterpret_cast<const U4*>(panel.small[g][l]);
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                b[j] = shared_k[g][j][l];
            }
#pragma unroll
            for (int i = 0; i < M; i++) {
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    // One MMA per K32 in both single paths. Separating groups
                    // avoids bringing a large C operand into the next dot.
                    if constexpr (Separate)
                        acc[i][j] += __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(a[i], b[j], F8{}, 0);
                    else
                        acc[i][j] = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(a[i], b[j], acc[i][j], 0);
                    if constexpr (!One)
                        low[i][j] = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(lo[i], b[j], low[i][j], 0);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < M; i++)
#pragma unroll
            for (int j = 0; j < 4; j++)
#pragma unroll
                for (int z = 0; z < 8; z++)
                    acc[i][j][z] = (One ? acc[i][j][z] : acc[i][j][z] + low[i][j][z] * (1.f / 64)) *
                                   q[m0 + i].scales[0][h + z / 2 % 2 * 8];
    }
    if (Grouped && (m0 + M) * 16 <= rows && (n0 + 4) * 16 <= start / 4)
        emit_scores<false, Grouped, M, Compact, H>(acc, scores, maxima, rows, start, width, m0, n0, h, t);
    else
        emit_scores<true, Grouped, M, Compact, H>(acc, scores, maxima, rows, start, width, m0, n0, h, t);
}

template <int M, bool Grouped, bool One, bool Separate = false, bool ExplicitOnly = false, bool Compact = false,
          bool MX = false, int H = 0>
__global__ void score8(const QPanel<One>* __restrict__ q, const KPanel<One>* __restrict__ k, float* scores,
                       float* maxima, int rows, int start, int width) {
    if constexpr (ExplicitOnly) {
        // A graph replay usually has no explicit groups. Bound the number
        // of CTAs that read the flag, then cover all pages on the slow path.
        if (!*reinterpret_cast<const unsigned*>(k + width / 16)) return;
        for (int n0 = blockIdx.y * 4; n0 * 16 < width; n0 += gridDim.y * 4) {
            score8_tile<M, Grouped, One, Separate, true, Compact, MX, H>(q, k, scores, maxima, rows, start, width,
                                                                         n0);
            // Inactive query warps also rejoin before the next shared K fill.
            __syncthreads();
        }
    } else {
        score8_tile<M, Grouped, One, Separate, false, Compact, MX, H>(q, k, scores, maxima, rows, start, width,
                                                                      blockIdx.y * 4);
    }
}
} // namespace fp8

} // namespace deep_gemm::paged_mqa_moba_logits

#undef DG_MOBA_DEVICE
