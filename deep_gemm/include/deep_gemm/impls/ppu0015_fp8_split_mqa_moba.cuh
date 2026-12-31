#pragma once

#include <deep_gemm/impls/ppu0015_mqa_moba_mxfp4.cuh>
#include <hggc_fp8.h>
#include <type_traits>
#include <stdint.h>

namespace deep_gemm::paged_mqa_moba_logits::split {

using U4 = unsigned __attribute__((ext_vector_type(4)));
using F8 = float __attribute__((ext_vector_type(8)));
extern "C" __device__ F8 __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(U4, U4, F8, int);
constexpr unsigned Full = 0xffffffffu;
constexpr int Take = 511;
constexpr int Threads = 1024;

// A quartet occupies all 16 MMA rows: each query contributes four E4M3
// residuals with weights 1, 1/16, 1/256 and 1/4096, sharing one exponent.
template <int Groups, bool Strided>
__global__ void pack(const uint2* queries, unsigned* fragments, float* scales,
                     int64_t row_stride, int64_t head_stride) {
    int d = threadIdx.x % 64, b = blockIdx.x, row = b % 4;
    // Match the FP32 four-accumulator reduction of the head mean, so
    // fusing the reduction and residual pack preserves near-ties.
    static_assert(Groups == 1 || Groups == 4);
    float4 sum[4] = {};
#pragma unroll
    for (int h = 0; h < 32 / Groups; ++h) {
        int head = h * Groups + threadIdx.x / 64;
        uint2 x = queries[Strided ? b * row_stride + head * head_stride + d : (b * 32 + head) * 64 + d];
        float4& v = sum[h % (4 / Groups)];
        v.x = __fadd_rn(v.x, __uint_as_float(x.x << 16));
        v.y = __fadd_rn(v.y, __uint_as_float(x.x & 0xffff0000u));
        v.z = __fadd_rn(v.z, __uint_as_float(x.y << 16));
        v.w = __fadd_rn(v.w, __uint_as_float(x.y & 0xffff0000u));
    }
    // Four groups independently reduce the four interleaved head streams.
    // The final fold below keeps the reference order even for exact ties.
    __shared__ float4 partial[4][64];
    if constexpr (Groups == 4) {
        partial[threadIdx.x / 64][d] = sum[0];
        __syncthreads();
        if (threadIdx.x >= 64) return;
    }
    float4 v = sum[0];
#pragma unroll
    for (int i = 1; i < 4; ++i) {
        float4 a = Groups == 4 ? partial[i][d] : sum[i];
        v.x = __fadd_rn(v.x, a.x);
        v.y = __fadd_rn(v.y, a.y);
        v.z = __fadd_rn(v.z, a.z);
        v.w = __fadd_rn(v.w, a.w);
    }
    v = make_float4(v.x / 32, v.y / 32, v.z / 32, v.w / 32);
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int delta = 16; delta; delta /= 2) m = fmaxf(m, __shfl_xor_sync(Full, m, delta));
    __shared__ float warp_max[2];
    if (!(d % 32)) warp_max[d / 32] = m;
    __syncthreads();
    m = fmaxf(m, warp_max[d / 32 ^ 1]);
    unsigned e = min(253u, (__float_as_uint(fmaxf(m, 1.e-20f) / 448.f) + 0x7fffffu) >> 23);
    if (!d) scales[b] = __uint_as_float(e << 23);
    float inv = __uint_as_float((254u - e) << 23);
    v = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
    unsigned* p = fragments + (b / 4) * 1024 + d / 8 * 128 + row * 16 + (d % 8 / 2) * 4 + d % 2 * 2;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __hg_fp8x4_e4m3 r(v);
        p[i / 2 * 64 + i % 2] = r.__x;
        float4 a = static_cast<float4>(r);
        v = make_float4((v.x - a.x) * 16, (v.y - a.y) * 16, (v.z - a.z) * 16, (v.w - a.w) * 16);
    }
}

// Normalize signed zero before the monotone transform. Zero is reserved
// for masked columns, strictly below even negative infinity.
__device__ __forceinline__ unsigned sortable(float x) {
    unsigned u = __float_as_uint(x);
    if (!(u & 0x7fffffffu)) u = 0;
    return u ^ (u >> 31 ? Full : 0x80000000u);
}

template <bool MX>
struct Input {
    using Meta = std::conditional_t<MX, int64_t, const float*>;
    const U4* q;
    const float* qscale;
    const uint2* keys;
    Meta key_meta;  // MXFP4 page pitch in uint2 words, or the FP8 scale pointer.
    const int* table;
    int key_rows;
};

// Lanes 0..15 supply one logical block each. Both score and boundary
// replay use this identical MMA and FP32 reduction tree.
template <bool Project = false, bool MX>
__device__ __forceinline__ void dot(Input<MX> in, int id, float (&values)[4]) {
    int lane = threadIdx.x % 32, col = lane % 4;
    int token = -1;
    if (id >= 0) token = MX && Project ? __ldg(in.table + id * 4 + 3) : in.table[id * 4 + 3];
    unsigned index = token >= 0 ? unsigned(token) >> 2 : Full;
    bool valid = index < unsigned(in.key_rows);
    unsigned safe = valid ? index : 0;
    int left = (lane / 8) * 4 + (lane / 4) % 2;
    float scale;
    bool direct = true;
    uint2 exps;
    F8 acc[8];
    if constexpr (MX) {
        // Page pitch is expressed in uint2 words. A contiguous row is
        // 16 words of E2M1 pairs followed by a word of E8M0 exponents.
        auto offset = [&](unsigned i) { return int64_t(i) * 17 + (i / 16) * (in.key_meta - 16 * 17); };
        U4 data[4];
        scale = valid ? 1.f : -1.f;
        // Load Q independently of the page lookup. Read K in the lane
        // order consumed by mx_unfold, without a shared page transpose.
        U4 q[8];
        if constexpr (Project) {
#pragma unroll
            for (int g = 0; g < 8; ++g) q[g] = in.q[g * 32 + lane];
        }
        exps = __ldg(in.keys + offset(safe) + 16);
        auto* a = reinterpret_cast<const unsigned*>(in.keys + offset(__shfl_sync(Full, safe, left))) + col;
        auto* b = reinterpret_cast<const unsigned*>(in.keys + offset(__shfl_sync(Full, safe, left + 2))) + col;
#pragma unroll
        for (int f = 0; f < 4; ++f)
            data[f] = U4{__ldg(a + f * 8), __ldg(b + f * 8), __ldg(a + f * 8 + 4), __ldg(b + f * 8 + 4)};
        // The first out-of-window exponent sets a high bit. A borrow
        // affects only higher bytes, after a violation has been found.
        auto outside = [](unsigned v) { return (v - 0x7a7a7a7au) | (0x85858585u - v); };
        direct = !__any_sync(Full, valid && ((outside(exps.x) | outside(exps.y)) & 0x80808080u));
        if (!valid) exps = make_uint2(0x7f7f7f7f, 0x7f7f7f7f);
        uint2 sa = make_uint2(__shfl_sync(Full, exps.x, left), __shfl_sync(Full, exps.y, left));
        uint2 sb = make_uint2(__shfl_sync(Full, exps.x, left + 2), __shfl_sync(Full, exps.y, left + 2));
        if constexpr (!Project) {
            // Boundary replay gathers sparse IDs. Byte permutations
            // recover the same E4M3 nibbles without a whole page projection.
            auto unpack = [](unsigned x, unsigned e) {
                uint2 lut = fp8::scale_lut(e);
                return make_uint2(fp8::e4m3(x, lut), fp8::e4m3(x >> 16, lut));
            };
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                unsigned u = ((g < 4 ? sa.x : sa.y) >> (g % 4 * 8)) & 255;
                unsigned v = ((g < 4 ? sb.x : sb.y) >> (g % 4 * 8)) & 255;
                uint2 x = unpack(data[g / 2][2 * (g % 2)], direct ? u : 127);
                uint2 y = unpack(data[g / 2][2 * (g % 2) + 1], direct ? v : 127);
                acc[g] = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(in.q[g * 32 + lane], U4{x.x, x.y, y.x, y.y}, F8{}, 0);
            }
        } else {
            // Interleave the two K32 halves of each K64 fragment with
            // the preceding FP8 dot. No expanded K panel in global memory.
            auto dot32 = [&](int g, U4 b) {
                return __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(q[g], b, F8{}, 0);
            };
            U4 high;
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                U4 packed = data[f];
                unsigned e = __byte_perm(f < 2 ? sa.x : sa.y, f < 2 ? sb.x : sb.y, f % 2 ? 0x7632 : 0x5410);
                if (!direct) e = 0x7f7f7f7fu;
                U4 low = fp8::mx_unfold<0>(packed, lane, e);
                if (f) acc[2 * f - 1] = dot32(2 * f - 1, high);
                high = fp8::mx_unfold<1>(packed, lane, e);
                acc[2 * f] = dot32(2 * f, low);
            }
            acc[7] = dot32(7, high);
        }
    } else {
        scale = valid ? in.key_meta[index] : -1.f;
        auto* a = in.keys + int64_t(__shfl_sync(Full, safe, left)) * 32 + col;
        auto* b = in.keys + int64_t(__shfl_sync(Full, safe, left + 2)) * 32 + col;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint2 x = __ldg(a + g * 4), y = __ldg(b + g * 4);
            acc[g] = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(in.q[g * 32 + lane], U4{x.x, x.y, y.x, y.y}, F8{}, 0);
        }
    }
    float qs = MX && Project ? __ldg(in.qscale + (lane / 4) % 4) : in.qscale[(lane / 4) % 4];
    // In the common MXFP4 projection, the K scale is already part of
    // the MMA operand. Exchange validity bits instead of shuffling a
    // redundant scale. Keep the residual fold identical in both paths.
    auto finish = [&](auto prescaled) {
        constexpr bool Prescaled = decltype(prescaled)::value;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float sf = Prescaled ? 1.f : __shfl_sync(Full, scale, col * 4 + j);
            int k = j / 2 * 4 + j % 2;
            float v[8], high = 0;
#pragma unroll
            for (int g = 0; g < 8; g++) v[g] = __fmaf_rn(acc[g][k + 2], 0.0625f, acc[g][k]);
            if constexpr (MX && !Prescaled) {
                // A row outside the normal E4M3 window uses unscaled
                // projections and an explicit FP32 factor on every K32 dot.
                if (__builtin_expect(!direct, false)) {
                    unsigned x = __shfl_sync(Full, exps.x, col * 4 + j);
                    unsigned y = __shfl_sync(Full, exps.y, col * 4 + j);
#pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        unsigned e = ((g < 4 ? x : y) >> (g % 4 * 8)) & 255;
                        // Reserve headroom for up to 256 products of 448 by 6.
                        // Keep smaller terms separate until large ones cancel.
                        float factor = __uint_as_float(e ? e << 23 : 0x400000);
                        float term = v[g] * (e >= 224 ? factor * 0x1p-32f : factor);
                        high += e >= 224 ? term : 0.f;
                        v[g] = e >= 224 ? 0.f : term;
                    }
                }
            }
#pragma unroll
            for (int d = 4; d; d /= 2)
#pragma unroll
                for (int g = 0; g < d; g++) v[g] += v[g + d];
            float result = __fmaf_rn(__shfl_xor_sync(Full, v[0], 16), 1.f / 256.f, v[0]);
            if constexpr (MX && !Prescaled) {
                if (!direct) {
                    high = __fmaf_rn(__shfl_xor_sync(Full, high, 16), 1.f / 256.f, high);
                    if (high != 0.f) {
                        result = __fmaf_rn(result, 0x1p-32f, high);
                        sf = 0x1p32f;
                    }
                }
            }
            bool ok = Prescaled ? __shfl_sync(Full, int(valid), col * 4 + j) : sf >= 0;
            values[j] = ok ? result * qs * sf : -__int_as_float(0x7f800000);
        }
    };
    if constexpr (MX && Project) {
        if (direct) {
            finish(std::true_type{});
            return;
        }
    }
    finish(std::false_type{});
}

__device__ __forceinline__ int visible(int length, int width) {
    return length > 2048 ? min(width, (length - 1) / 4) : 0;
}

// Both kernels use the last row of the quartet. Reserve an entire final
// MMA tile even when only its first column is visible.
__device__ __forceinline__ int suffix_offset(int stop, int width) {
    // Cache as many complete 32-column bitmap words as fit. Crossing
    // half capacity now evicts only the last word, not the whole row.
    return width - (min(width / 2, width - ((stop + 15) & ~15)) & ~31);
}

template <bool Compact, bool MX = false>
__global__ void score(const U4* queries, const float* qscale, const uint2* keys, typename Input<MX>::Meta key_meta,
                      const int* table, const int64_t* slots, const int* lengths, float* out, int width,
                      int64_t stride, int requests, int key_rows, int capacity) {
    int group = (MX ? blockIdx.x : blockIdx.y) * 4;
    int tile = (MX ? blockIdx.y : blockIdx.x) * 64;
    int last = __ldg(lengths + group + 3);
    int stop = visible(min(capacity, last), width);
    if (tile >= stop) return;
    int64_t slot = MX ? __ldg(slots + group) : slots[group];
    if (slot < 0 || slot >= requests) return;
    int t = threadIdx.x % 32, start = tile + (threadIdx.x / 32) * 16;
    int row = group + t / 4 % 4, first = start + t % 4 * 4;
    __shared__ U4 panel[256];
    if constexpr (!MX) {
#pragma unroll
        for (int i = threadIdx.x; i < 256; i += 128) panel[i] = queries[group * 64 + i];
        __syncthreads();
    }
    if (start >= stop) return;
    Input<MX> in{MX ? queries + group * 64 : panel, qscale + group, keys, key_meta, table + slot * stride, key_rows};
    float vals[4];
    dot<true>(in, t < 16 && start + t < stop ? start + t : -1, vals);
    // The high half of the sortable key is a monotone prefix, with no
    // rounding. All strict winners can be accepted without revisiting K.
    // The selector masks the exact causal end of each query, so no stores
    // are needed for future-only tiles in a large captured graph.
    if (t < 16) {
        int64_t pos = int64_t(row) * width + first;
        if constexpr (Compact) {
            auto* dst = reinterpret_cast<uint2*>(reinterpret_cast<unsigned short*>(out) + pos);
            unsigned a = sortable(vals[0]), b = sortable(vals[1]);
            unsigned c = sortable(vals[2]), d = sortable(vals[3]);
            *dst = make_uint2(__byte_perm(a, b, 0x7632), __byte_perm(c, d, 0x7632));
            // Spare columns can carry the low half of the key. Only the
            // boundary bucket reads it. The workspace size is unchanged.
            int offset = suffix_offset(stop, width);
            if (MX && first < width - offset)
                dst[offset / 4] = make_uint2(__byte_perm(a, b, 0x5410), __byte_perm(c, d, 0x5410));
        } else {
            *reinterpret_cast<float4*>(out + pos) = make_float4(vals[0], vals[1], vals[2], vals[3]);
        }
    }
}

// Each CTA owns a complete logical row. Reuse the digit counters for the
// two bitmaps once the final cutoff is known.
struct Scratch {
    unsigned bins[4096], partial[32], digit, remaining, ties;
    unsigned ids[512], exact[512], used;
};

__device__ __forceinline__ unsigned scan(unsigned x) {
    unsigned lane = threadIdx.x % 32;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        unsigned a = __shfl_up_sync(Full, x, d);
        if (lane >= d) x += a;
    }
    return x;
}

__device__ __forceinline__ unsigned before(Scratch& s, unsigned x) {
    int t = threadIdx.x;
    unsigned inclusive = scan(x);
    if (t % 32 == 31) s.partial[t / 32] = inclusive;
    __syncthreads();
    if (t < 32) {
        unsigned a = s.partial[t];
        s.partial[t] = scan(a) - a;
    }
    __syncthreads();
    return s.partial[t / 32] + inclusive - x;
}

// Compact keys use 10+6 bits. A warp scans the second digit, two
// counters per lane. The FP32 path uses 12+10+10.
template <int Bits>
__device__ __forceinline__ unsigned cutoff(Scratch& s, unsigned need) {
    __syncthreads();
    constexpr int N = 1 << Bits, Items = Bits == 6 ? 2 : N > Threads ? N / Threads : 1;
    int t = threadIdx.x;
    unsigned a[Items], total = 0;
#pragma unroll
    for (int i = 0; i < Items; i++) {
        int pos = N - 1 - t * Items - i;
        a[i] = pos >= 0 ? s.bins[pos] : 0;
        total += a[i];
        if constexpr (Bits > 6) s.bins[pos] = 0;
    }
    unsigned prev = Bits <= 6 ? scan(total) - total : before(s, total);
    if ((Bits > 6 || t < N / Items) && need > prev && need <= prev + total) {
#pragma unroll
        for (int i = 0; i < Items; i++) {
            if (need > prev && need <= prev + a[i]) {
                s.digit = N - 1 - t * Items - i;
                s.remaining = need - prev;
                s.ties = a[i];
            }
            prev += a[i];
        }
    }
    __syncthreads();
    return s.digit;
}

// The normal case gathers only boundary IDs. Restore the other three
// query rows from the same Q fragment to keep the MMA layout unchanged.
template <bool MX>
__device__ __forceinline__ unsigned refine_list(Input<MX> in, int row, Scratch& s, int words,
                                                  int count, int need, const unsigned short* suffix) {
    int t = threadIdx.x, lane = t % 32, offset = t / 32 * 16;
    // Compare complete groups of 16. The MMA already supplies -inf
    // for inactive IDs. Pad cached low halves with the smallest key.
    // Extra minima never increase the higher rank. If the candidate
    // itself is minimal the real tie already covers the cutoff.
    if (MX && suffix) {
        if (t < count) s.exact[t] = suffix[s.ids[t]];
        else if (t < ((count + 15) & ~15)) s.exact[t] = 0;
    } else if (offset < count) {
        float vals[4];
        dot(in, lane < 16 && offset + lane < count ? int(s.ids[offset + lane]) : -1, vals);
        if (lane / 4 == row) {
#pragma unroll
            for (int j = 0; j < 4; ++j) s.exact[offset + lane % 4 * 4 + j] = sortable(vals[j]);
        }
    }
    __syncthreads();
    if (t < count) {
        unsigned x = s.exact[t], id = s.ids[t];
        int higher = 0, equal = 0;
        for (int i = 0; i < count; i += 16) {
#pragma unroll
            for (int j = 0; j < 16; j++) {
                unsigned v = s.exact[i + j];
                higher += v > x;
                equal += v == x;
            }
        }
        if (higher < need) {
            bool tied = higher + equal >= need;
            atomicOr(s.bins + id / 32 + (tied ? words : 0), 1u << (id % 32));
            if (tied) atomicExch(&s.remaining, unsigned(need - higher));
        }
    }
    __syncthreads();
    return s.remaining;
}

// One warp replays 16 consecutive columns. The four lanes holding
// the requested row replace consumed high keys with packed low bits.
template <bool MX>
__device__ __noinline__ void replay(Input<MX> in, int row, const unsigned* masks, int cached,
                                    int n, unsigned short* scratch) {
    int t = threadIdx.x, lane = t % 32;
    for (int base = cached + t / 32 * 16; base < n; base += Threads / 2) {
        unsigned active = (masks[base / 32] >> (base % 32)) & 65535;
        if (!active) continue;
        float v[4];
        dot(in, active & (1u << lane) ? base + lane : -1, v);
        if (lane / 4 == row) {
            // Unmarked high bits in this word are dead as well.
            auto* dst = reinterpret_cast<uint2*>(scratch + base);
            dst[lane % 4] = make_uint2(__byte_perm(sortable(v[0]), sortable(v[1]), 0x5410),
                                       __byte_perm(sortable(v[2]), sortable(v[3]), 0x5410));
        }
    }
}

// Compact the two boundary bitmap words owned by each thread. The
// reservations are unordered. The bitmap still defines logical order.
template <bool MX>
__device__ __noinline__ bool replay_batches(Input<MX> in, int row, Scratch& s, int words,
                                             int n, unsigned short* scratch, int offset, int cached) {
    // A pair of 49,152-bit maps leaves 1,024 words in bins.
    auto* list = reinterpret_cast<unsigned short*>(s.bins + 4096 - Threads);
    constexpr int Batch = 2 * Threads;
    int t = threadIdx.x, lane = t % 32;
    int count = s.ties;
    // For a single 1,024-entry batch, split the shared list into
    // IDs and low halves and keep global score memory untouched.
    bool local = count <= Threads;
    unsigned a = 32 * t < n ? s.bins[words + t] : 0;
    unsigned b = 32 * (t + Threads) < n ? s.bins[words + t + Threads] : 0;
    // Count both words independently. A thread with two nonempty
    // words represents 64 columns, not 32. Dense runs already occupy
    // nearly full MMA tiles and can be replayed in place.
    if (count >= 4096) {
        int words_used = __syncthreads_count(a != 0);
        if (n > Threads * 32) words_used += __syncthreads_count(b != 0);
        if (count >= 20 * words_used) {
            if (cached < n) replay(in, row, s.bins + words, cached, n, scratch);
            __syncthreads();
            return true;
        }
    }
    // A packed ID and low half use two slots. If the consumed prefix
    // is too small, store the lows in place and refine via the bitmap.
    bool pairs = count * 2 <= n;
    // Reserve once per nonempty thread. Carry an unfinished word and
    // its next slot into the following batch.
    int pos = (a || b) ? atomicAdd(&s.used, __popc(a) + __popc(b)) : 0;
    if (!t) s.digit = 0;
    unsigned seen = 0;
    for (int start = 0; start < count; start += Batch) {
        int size = min(Batch, count - start);
        while (a && pos < Batch) {
            list[pos++] = t * 32 + __ffs(a) - 1;
            a &= a - 1;
        }
        while (b && pos < Batch) {
            list[pos++] = (t + Threads) * 32 + __ffs(b) - 1;
            b &= b - 1;
        }
        pos -= Batch;
        __syncthreads();
        if (MX && n <= cached) {
            for (int i = t; i < size; i += Threads) {
                unsigned col = list[i], low = scratch[offset + col];
                if (local) list[Threads + i] = low;
                else reinterpret_cast<unsigned*>(scratch)[start + i] = (low << 16) | col;
                seen |= low | (~low << 16);
            }
            __syncthreads();
            continue;
        }
        for (int base = t / 32 * 16; base < size; base += Threads / 2) {
            int id = lane < 16 && base + lane < size ? int(list[base + lane]) : -1;
            float v[4];
            if (!MX || __any_sync(Full, id >= cached)) dot(in, id >= cached ? id : -1, v);
            if (lane / 4 == row) {
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    int i = base + lane % 4 * 4 + j;
                    if (i < size) {
                        int col = list[i];
                        unsigned low = MX && col < cached ? scratch[offset + col] : sortable(v[j]) & 65535;
                        if (local) list[Threads + i] = low;
                        else if (pairs) reinterpret_cast<unsigned*>(scratch)[start + i] = (low << 16) | col;
                        else if (col >= cached) scratch[col] = low;
                        seen |= low | (~low << 16);
                    }
                }
            }
        }
        __syncthreads();
    }
    // One bit per value bit and its complement. A plateau has exactly
    // 16 bits set in the union and needs no additional radix passes.
    if (seen) atomicOr(&s.digit, seen);
    __syncthreads();
    return __popc(s.digit) != 16;
}

// An arbitrarily wide plateau needs no larger buffer. Revisit only
// flagged columns, refining the two low bytes in separate passes.
__device__ __noinline__ unsigned refine_large(Scratch& s, int words, int n, unsigned need, const unsigned short* scratch,
                                              int offset, int cached, bool indirect) {
    const auto* list = reinterpret_cast<const unsigned short*>(s.bins + 4096 - Threads);
    int t = threadIdx.x;
    unsigned high = 0, boundary = 0;
    for (int pass = 0; pass < 3; pass++) {
        if (t < 256) s.ids[t] = 0;
        __syncthreads();
        // A packed batch reserves one slot per candidate. In-place
        // replay and fully cached bitmap scans leave used at zero.
        if (indirect && s.used) {
            for (int i = t; i < s.ties; i += Threads) {
                unsigned id, v;
                if (s.ties <= Threads) {
                    id = list[i];
                    v = list[Threads + i];
                } else {
                    unsigned pair = reinterpret_cast<const unsigned*>(scratch)[i];
                    id = pair & 65535;
                    v = pair >> 16;
                }
                if (pass == 2) {
                    unsigned bit = 1u << (id % 32);
                    if (v != boundary) atomicAnd(s.bins + words + id / 32, ~bit);
                    if (v > boundary) atomicOr(s.bins + id / 32, bit);
                } else if (!pass || (v >> 8) == high) {
                    atomicAdd(s.ids + (pass ? v & 255 : v >> 8), 1u);
                }
            }
        } else {
            for (int i = t; i - t % 32 < n; i += Threads) {
                unsigned mask = s.bins[words + i / 32];
                if (!mask) continue;
                bool active = (mask >> (t % 32)) & 1;
                unsigned v = active ? scratch[i < cached ? offset + i : i] : 0;
                if (pass == 2) {
                    unsigned more = __ballot_sync(Full, active && v > boundary);
                    unsigned same = __ballot_sync(Full, active && v == boundary);
                    if (!(t % 32)) {
                        s.bins[i / 32] |= more;
                        s.bins[words + i / 32] = same;
                    }
                } else if (active && (!pass || (v >> 8) == high)) {
                    atomicAdd(s.ids + (pass ? v & 255 : v >> 8), 1u);
                }
            }
        }
        __syncthreads();
        if (pass < 2) {
            int k = 255 - t;
            unsigned x = t < 256 ? s.ids[k] : 0;
            unsigned prev = before(s, x);
            if (prev < need && need <= prev + x) {
                s.digit = k;
                s.remaining = need - prev;
            }
            __syncthreads();
            need = s.remaining;
            if (pass == 0) high = s.digit;
            else boundary = high * 256 + s.digit;
        }
    }
    return need;
}

// Keep candidate expansion out of the unrolled ballot loop. Each
// nonempty word makes one reservation, regardless of its population.
template <int Words>
__device__ __forceinline__ void gather_boundary(Scratch& s, int n) {
#pragma unroll
    for (int j = threadIdx.x; j < Words; j += Threads) {
        if (j * 32 >= n) continue;
        unsigned tied = s.bins[Words + j];
        if (!tied) continue;
        s.bins[Words + j] = 0;
        unsigned pos = atomicAdd(&s.used, __popc(tied));
        while (tied) {
            s.ids[pos++] = j * 32 + __ffs(tied) - 1;
            tied &= tied - 1;
        }
    }
    __syncthreads();
}

template <int Items, bool Compact, int Words>
__device__ __forceinline__ void mark(const float* scores, int row, int width, int n, Scratch& s) {
    int t = threadIdx.x;
    // Read adjacent 16-bit keys together. At ballot time the shuffle
    // restores consecutive logical columns in each 32-bit bitmap.
    constexpr int Pairs = Compact ? 2 : 1;
    // The preceding compact size class was too small for n. Its
    // complete pairs can be read without per-element tail checks.
    constexpr int FullPairs = !Compact ? 0 : Items <= 8 ? Items / 4 : Items / 2 - 4;
    unsigned code[Items / Pairs];
    if (Compact && !t) s.used = 0;
#pragma unroll
    for (int i = 0; i < (Compact ? 1 : 4); i++) s.bins[t + Threads * i] = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Items / Pairs; i++) {
        int j = (i * Threads + t) * Pairs;
        unsigned v = 0;
        if (i < FullPairs || j < n) {
            // The element index fits in 32 bits (65532 rows x 49152 columns).
            unsigned p = unsigned(row) * width + j;
            if constexpr (Compact) {
                v = reinterpret_cast<const unsigned*>(scores)[p / 2];
                if (i >= FullPairs && j + 1 >= n) v &= 65535;
                atomicAdd(s.bins + ((v >> 6) & 1023), 1u);
                if (i < FullPairs || j + 1 < n) atomicAdd(s.bins + (v >> 22), 1u);
            } else {
                v = sortable(scores[p]);
                atomicAdd(s.bins + (v >> 20), 1u);
            }
        }
        code[i] = v;
    }
    unsigned prefix = cutoff<Compact ? 10 : 12>(s, Take);
    if constexpr (Compact) {
#pragma unroll
        for (int i = 0; i < Items / 2; i++) {
            unsigned v = code[i];
            if (((v >> 6) & 1023) == prefix) atomicAdd(s.bins + (v & 63), 1u);
            if ((v >> 22) == prefix) atomicAdd(s.bins + ((v >> 16) & 63), 1u);
        }
        prefix = (prefix << 6) | cutoff<6>(s, s.remaining);
    } else {
#pragma unroll
        for (int bits = 10; bits >= 0; bits -= 10) {
#pragma unroll
            for (int i = 0; i < Items; i++)
                if ((code[i] >> (bits + 10)) == prefix)
                    atomicAdd(s.bins + ((code[i] >> bits) & 1023), 1u);
            prefix = (prefix << 10) | cutoff<10>(s, s.remaining);
        }
    }
#pragma unroll
    for (int i = 0; i < Items; i++) {
        unsigned v;
        if constexpr (Compact) {
            unsigned x = __shfl_sync(Full, code[i / 2], t % 32 / 2 + i % 2 * 16);
            v = (x >> ((t % 2) * 16)) & 65535;
        } else v = code[i];
        unsigned above = __ballot_sync(Full, v > prefix);
        unsigned tied = __ballot_sync(Full, v == prefix);
        if (!(t % 32)) {
            int j = (i / Pairs * Threads + t) / 32 * Pairs + i % Pairs;
            s.bins[j] = above;
            s.bins[Words + j] = tied;
        }
    }
    __syncthreads();
}

template <int Items, bool Compact, bool MX = false>
__global__ __launch_bounds__(Threads) void select(
    float* scores, const int* order, int* out, const U4* queries, const float* qscale, const uint2* keys,
    typename Input<MX>::Meta key_meta, const int* table, const int64_t* slots, const int* lengths, int width, int64_t stride,
    int requests, int key_rows, int capacity) {
    int row = blockIdx.x, t = threadIdx.x;
    int group = row & ~3;
    int64_t slot = __ldg(slots + row);
    int length = __ldg(lengths + row);
    int last = __ldg(lengths + group + 3);
    int n = visible(length, width);
    out += row * Take;
    if (n <= Take || slot < 0 || slot >= requests || slot != __ldg(slots + group) ||
        length > capacity || length > last) {
        if (t < Take) out[t] = 0;
        return;
    }

    __shared__ Scratch s;
    constexpr int Words = Items * Threads / 32;
    static_assert(2 * Words + Threads <= 4096, "boundary IDs must fit after the bitmaps");
    // Only the causal prefix participates in the scan, even when
    // graph capacity is much larger than the active context.
    // Keep the lower bounds in mark in sync with these size classes.
    if ((MX || Compact) && n <= 2048) {
        mark<2, Compact, Words>(scores, row, width, n, s);
    } else if (Compact && Items > 4 && n <= 4096) {
        mark<4, Compact, Words>(scores, row, width, n, s);
    } else if (Items > 8 && n <= 8192) {
        mark<8, Compact, Words>(scores, row, width, n, s);
    } else if (Compact && Items > 16 && n <= 16384) {
        mark<16, Compact, Words>(scores, row, width, n, s);
    } else if (Items > 24 && n <= 24576) {
        mark<24, Compact, Words>(scores, row, width, n, s);
    } else if (Compact && Items > 32 && n <= 32768) {
        mark<32, Compact, Words>(scores, row, width, n, s);
    } else if (Compact && Items > 40 && n <= 40960) {
        mark<40, Compact, Words>(scores, row, width, n, s);
    } else {
        mark<Items, Compact, Words>(scores, row, width, n, s);
    }
    unsigned need = s.remaining, count = s.ties;
    bool refine = Compact && count > need;
    if constexpr (Compact) {
        if (refine) {
            Input<MX> in{queries + group * 64, qscale + group, keys, key_meta, table + slot * stride, key_rows};
            auto* scratch = reinterpret_cast<unsigned short*>(scores) + int64_t(row) * width;
            int offset = MX ? suffix_offset(visible(min(capacity, last), width), width) : width;
            int cached = width - offset;
            if (count <= 512) {
                gather_boundary<Words>(s, n);
                need = refine_list(in, row % 4, s, Words, count, need, n <= cached ? scratch + offset : nullptr);
            } else {
                // On a fully cached row a dense run needs no gather.
                // The low halves can be read in bitmap order.
                bool cached_row = MX && n <= cached;
                bool indirect = count <= Threads || count * 2 <= n;
                if (cached_row && indirect) {
                    bool live = t * 32 < n && s.bins[Words + t] != 0;
                    indirect = n > 8192 && count < 8 * __syncthreads_count(live);
                }
                if ((cached_row && !indirect) ||
                    replay_batches(in, row % 4, s, Words, n, scratch, offset, cached)) {
                    need = refine_large(s, Words, n, need, scratch, offset, cached, indirect);
                }
            }
        }
    }
    // Order is a precomputed permutation of logical 512-column tiles.
    // Pack two independent exclusive scans; neither count can reach 65536.
    int tile = t / 8;
    tile = tile * 512 < width ? order[tile] : -1;
    if (unsigned(tile) >= unsigned((width + 511) / 512)) tile = -1;
    int first = tile * 512 + (t % 8) * 64;
    unsigned above[2], tied[2], sizes[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        int col = first + i * 32;
        bool valid = unsigned(col) < unsigned(n);
        above[i] = valid ? s.bins[col / 32] : 0;
        tied[i] = valid ? s.bins[Words + col / 32] : 0;
        sizes[i] = (__popc(above[i]) << 16) + __popc(tied[i]);
    }
    unsigned offset = before(s, sizes[0] + sizes[1]);
#pragma unroll
    for (int i = 0; i < 2; i++) {
        int keep = int(need) - int(offset & 65535);
        int pos = (offset >> 16) + min(need, offset & 65535);
        unsigned mask = above[i];
        if (keep >= __popc(tied[i])) mask |= tied[i];
        else while (keep-- > 0) { mask |= tied[i] & -tied[i]; tied[i] &= tied[i] - 1; }
        while (mask && pos < Take) {
            out[pos++] = first + i * 32 + __ffs(mask) - 1;
            mask &= mask - 1;
        }
        offset += sizes[i];
    }
}

} // namespace deep_gemm::paged_mqa_moba_logits::split
