#pragma once

#include <deep_gemm/impls/mqa_moba_logits_types.cuh>
#include <deep_gemm/impls/ppu0015_mqa_moba_mxfp4.cuh>
#include <hggc_bf16.h>
#include <hggc_fp8.h>
#include <hggc_fp16.h>
#include <hggc_pipeline_primitives.h>
#include <stdint.h>
#include <type_traits>

namespace deep_gemm::paged_mqa_moba_logits::decode_fused {
#define DG_DECODE_DEVICE __device__ __forceinline__
using Byte = unsigned char;
using BF = __ppu_bfloat16;
using fp8::F8;
using fp8::U4;
extern "C" __device__ U4 __ppu_ldmatrix_sync_m8n8_x4_shared_b16(const int *);
extern "C" __device__ F8 __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(U4, U4, F8, int);
// Packed row: 128 words of FP16 query pairs, eight K32 scales, 64
// E4M3 words, folded scale, accepted count, discarded bound, replay flag.
// The flag is zero for a certified row, one for streaming replay, two
// when the candidate-only radix selector can still certify the row.
// Between a sparse scan and merge, the upper bits identify regions
// containing exceptional K pages. For a queued scan of up to 4096 pages,
// bits 2..17 hold a region mask, bits 18..29 a page ID, bit 30 marks
// a direct hit and bit 31 invalidates it on collision. All writers
// retain their regions so merge can always fall back to the mask.
constexpr int Keep = 511, Pack = 136, QWords = FusedDecodeArgs::Words;
constexpr unsigned Full = 0xffffffffu;
DG_DECODE_DEVICE void pool(const BF *q, unsigned *packed) {
    int d = threadIdx.x;
    if (d >= 256) return;
    float x = 0;
#pragma unroll
    for (int h = 0; h < 32; ++h)
        x += __bfloat162float(q[h * 256 + d]);
    x *= 0.03125f;
    float m = fabsf(x);
#pragma unroll
    for (int delta = 16; delta; delta /= 2)
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, delta));
    unsigned bits = __float_as_uint(m);
    unsigned e = unsigned(min(253, max(1, int(bits >> 23) - 8 + int((bits & 0x7fffff) > 0x600000u))));
    float scaled = x * __uint_as_float((254u - e) << 23);
    float value = float(__hg_fp8_e4m3(scaled));
    __half_raw v = __float2half_rn(value);
    if (!(d & 31)) packed[128 + d / 32] = e << 23;
    unsigned hi = __shfl_xor_sync(0xffffffff, unsigned(v.x), 1);
    if (!(d & 1)) packed[(d % 8) / 2 + (d / 32) * 4 + (d / 8 % 4) * 32] = unsigned(v.x) | (hi << 16);
}

DG_DECODE_DEVICE unsigned nibble(unsigned word, int index) {
    unsigned code;
    asm("ppu.bfe.u32 %0, %1, %2, 4;" : "=r"(code) : "r"(word), "r"(4 * index));
    return code;
}

DG_DECODE_DEVICE unsigned ordered(float sum) {
    unsigned u = sum == 0.f ? 0u : __float_as_uint(sum);
    return (u & 0x80000000u) ? ~u : u ^ 0x80000000u;
}

// The scan uses full warps. Each scalar repair keeps all eight lanes
// of its butterfly subgroup active, including in a partially filled warp.
extern "C" __device__ unsigned __ppustub_shfl_bfly_b32(unsigned, int, int);
DG_DECODE_DEVICE unsigned exchange(unsigned value, int mask) {
    return __ppustub_shfl_bfly_b32(value, mask, 0x3e0);
}

struct Query {
    float b[32];
    float scale;
    DG_DECODE_DEVICE void load(const unsigned *packed) {
        int lane = threadIdx.x & 7;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            U4 val = reinterpret_cast<const U4 *>(packed)[lane + 8 * w];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned pair = val[j];
                __half2 h = __builtin_bit_cast(__half2_raw, pair);
                float2 f = __half22float2(h);
                b[w * 8 + j * 2] = f.x;
                b[w * 8 + j * 2 + 1] = f.y;
            }
        }
        scale = __uint_as_float(packed[128 + lane]);
    }

    template <bool Permute = false>
    DG_DECODE_DEVICE unsigned score(const Byte *p, const float *table) const {
        int lane = threadIdx.x & 7;
        unsigned e = p[128 + lane];
        float restore = __uint_as_float(e ? e << 23 : 0x400000);
        unsigned x[4];
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            uint2 v = reinterpret_cast<const uint2 *>(p)[lane * 2 + w];
            x[w * 2] = v.x;
            x[w * 2 + 1] = v.y;
        }
        float sum = 0;
        if constexpr (Permute) {
            // E2M1 has a zero low byte in FP16. Decode the signed
            // upper bytes in parallel, then consume each pair in order.
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                unsigned raw = x[k / 2] >> (16 * (k & 1));
                unsigned hi = __byte_perm(0x3e3c3800u, 0x46444240u, raw & 0x7777u);
                hi |= __byte_perm(0x8000u, 0, (raw >> 3) & 0x1111u);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    unsigned kv = __byte_perm(0, hi, j ? 0x7060 : 0x5040);
                    float2 v = __half22float2(__builtin_bit_cast(__half2_raw, kv));
                    sum = __fmaf_rn(v.x, b[4 * k + 2 * j], sum);
                    sum = __fmaf_rn(v.y, b[4 * k + 2 * j + 1], sum);
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                float f = table[nibble(x[i / 8], i % 8)];
                sum = __fmaf_rn(f, b[i], sum);
            }
        }
        sum *= scale;
        sum *= restore;
#pragma unroll
        for (int d = 4; d; d /= 2)
            sum += __uint_as_float(exchange(__float_as_uint(sum), d));
        return ordered(sum);
    }
};

// The first 136 words retain the exact per-K32 query for boundary repair.
// The suffix carries the FP8 A fragment and the common power of two.
// A zero common scale selects per-K32 FP32 rescaling of FP8 dots.
DG_DECODE_DEVICE void fold_query(unsigned *packed) {
    int d = threadIdx.x;
    unsigned base = 0;
    bool loss = false;
    float value = 0.f, folded = 0.f;
    if (d < 256) {
        int g = d / 32;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            base = max(base, packed[128 + i] >> 23);
        unsigned shift = base - (packed[128 + g] >> 23);
        unsigned pair = packed[(d % 8) / 2 + g * 4 + (d / 8 % 4) * 32];
        float2 x = __half22float2(__builtin_bit_cast(__half2_raw, pair));
        value = (d & 1) ? x.y : x.x;
        float y = value * __uint_as_float((127 - min(shift, 30u)) << 23);
        __hg_fp8_e4m3 a(y);
        loss = shift > 30 || float(a) != y;
        folded = y;
    }
    bool failed = __syncthreads_or(loss);
    if (d < 256) {
        unsigned bytes = __hg_fp8_e4m3(failed ? value : folded).__x;
        bytes |= __shfl_xor_sync(0xffffffffu, bytes, 1) << 8;
        bytes |= __shfl_xor_sync(0xffffffffu, bytes, 2) << 16;
        if (!(d & 3)) packed[Pack + d / 4] = bytes;
    }
    if (!d) packed[Pack + 64] = failed ? 0 : base << 23;
}

DG_DECODE_DEVICE void init_table(float *lut, unsigned t) {
    if (t < 16) {
        unsigned hi = __byte_perm(0x3e3c3800, 0x46444240, t & 7);
        unsigned pair = ((hi & 255) | ((t & 8) << 4)) << 8;
        __half2 h = __builtin_bit_cast(__half2_raw, pair);
        lut[t] = __half22float2(h).x;
    }
}

DG_DECODE_DEVICE int key_row(int h) {
    return h / 2 * 4 + h % 2;
}

using Vec = float __attribute__((ext_vector_type(4)));

struct Folded {
    using Storage = U4[136];
    uint2 q[8];
    float restore;
    const unsigned *exponents;

    DG_DECODE_DEVICE void load(const unsigned *raw, float scale) {
        restore = scale;
        exponents = raw + 128;
#pragma unroll
        for (int g = 0; g < 8; ++g)
            q[g] = reinterpret_cast<const uint2 *>(raw + Pack)[g * 4 + threadIdx.x % 4];
    }

    DG_DECODE_DEVICE static void fetch(U4 *tile, const Byte *page) {
        int lane = threadIdx.x % 32;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int v = i * 32 + lane;
            __ppu_pipeline_memcpy_async_zfill(tile + v, page + v * 16, 16, 0, 2);
        }
        __ppu_pipeline_memcpy_async_zfill(reinterpret_cast<unsigned *>(tile + 128) + lane, page + 2048 + lane * 4,
                                          4, 0, 2);
        __pipeline_commit();
    }

    DG_DECODE_DEVICE static Vec dot(uint2 a, U4 k) {
        F8 d = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(U4{a.x, 0, a.y, 0}, k, F8{}, 0);
        return Vec{d[0], d[1], d[4], d[5]};
    }

    // A four-lane subgroup owns four adjacent results per lane, for one
    // query. The two matrix rows at each h are separated by two keys.
    DG_DECODE_DEVICE bool scores(U4 *tile, const Byte *next, Vec &scores) const {
        int lane = threadIdx.x % 32, h = lane / 4;
        __pipeline_wait_prior(0);
        __syncwarp();
        const Byte *base = reinterpret_cast<const Byte *>(tile);
        int row = key_row(lane % 8) + (lane / 8 % 2) * 2;
        const Byte *addr = base + row * Pack + lane / 16 * 64;
        U4 keys[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            keys[i] = __ppu_ldmatrix_sync_m8n8_x4_shared_b16(reinterpret_cast<const int *>(addr + i * 16));
        const Byte *p = base + key_row(h) * Pack + 128;
        uint2 a = *reinterpret_cast<const uint2 *>(p);
        uint2 b = *reinterpret_cast<const uint2 *>(p + 2 * Pack);
        // All four lanes use the same two rows. Together they check every
        // exponent. The folded extrema are 0.5 / 32 and 6 * 64.
        unsigned check = (lane & 2) ? ((lane & 1) ? b.y : b.x) : ((lane & 1) ? a.y : a.x);
        unsigned delta = check - 0x7a7a7a7au;
        bool ok = __all_sync(0xffffffffu, ((delta | (delta + 0x04040404u)) & 0xf0f0f0f0u) == 0);
        __syncwarp();
        if (__builtin_ppu_to_uniform_b32(next != nullptr)) {
            __ppu_wait_tsmcnt(0);
            fetch(tile, next);
        }
        if (!ok) return false;
        Vec partial[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            // Pair groups i and i+4 to match the reference reduction tree.
            unsigned lo = __byte_perm(a.x, a.y, 0x40 + i * 0x11);
            unsigned hi = __byte_perm(b.x, b.y, 0x40 + i * 0x11);
            unsigned e = __byte_perm(lo, hi, 0x5410);
            U4 k0 = fp8::mx_unfold<0>(keys[i], lane, e);
            Vec x = dot(q[i], k0);
            U4 k1 = fp8::mx_unfold<1>(keys[i], lane, e);
            Vec y = dot(q[i + 4], k1);
            if (restore == 0.f) {
                x *= __uint_as_float(exponents[i]);
                y *= __uint_as_float(exponents[i + 4]);
            }
            partial[i] = x + y;
        }
        scores = ((partial[0] + partial[2]) + (partial[1] + partial[3])) * (restore == 0.f ? 1.f : restore);
        return true;
    }
};

// Single-request CTA for up to eight consecutive queries. Each query group
// owns a private histogram. No floating-point score matrix escapes the CTA.
constexpr int Cap = FusedDecodeArgs::MaxCandidates;
constexpr int MaxRepairPages = 32;
struct Args : FusedDecodeArgs {
    DG_DECODE_DEVICE const BF *query_input(int r) const {
        return static_cast<const BF *>(input) + int64_t(r) * 8192;
    }
    DG_DECODE_DEVICE const Byte *page(int b, int p) const {
        unsigned id = __ldg(pages + int64_t(b) * stride + p);
        return cache + int64_t(id < unsigned(physical) ? id : 0u) * pitch;
    }
    DG_DECODE_DEVICE unsigned *query(int r) const { return packed + int64_t(r) * QWords; }
    DG_DECODE_DEVICE uint2 *entries(int r) const { return candidates + int64_t(r) * capacity; }
    DG_DECODE_DEVICE int *dst(int r) const { return blocks + int64_t(r) * Keep; }
};

static_assert(sizeof(Args) == sizeof(FusedDecodeArgs));
template <int = 0> __global__ void prepare(Args a) {
    __shared__ unsigned temp[QWords];
    int r = blockIdx.x, t = threadIdx.x;
    pool(a.query_input(r), temp);
    __syncthreads();
    fold_query(temp);
    __syncthreads();
    if (t < QWords) a.query(r)[t] = t <= Pack + 64 ? temp[t] : 0;
    if (!t) a.positions[r] = a.start + r % a.queries;
}

// Each thread pools two adjacent BF16 coordinates in head order. Exponents
// and the lossless-fold decision match prepare. No Q staging is needed.
template <bool Normalize, bool Estimate, bool Subgroup = false, int Groups = 1, bool Probe = false>
DG_DECODE_DEVICE void pool_pair(Args a, int row, unsigned *p) {
    static_assert(!(Normalize && Estimate));
    static_assert(Groups == 1 || (Subgroup && !Normalize && !Estimate));
    int t = Groups == 1 ? threadIdx.x : threadIdx.x & 127;
    int part = Groups == 1 ? 0 : __builtin_ppu_to_uniform_b32(threadIdx.x / 128);
    auto q = reinterpret_cast<const unsigned *>(a.query_input(row));
    // Sample 16 keys during pooling. In the first multi-query scan
    // range a single page near the middle can miss a change of scale.
    // Use two keys from each of eight regions, as in long Q1 scans.
    const bool stratified = Estimate && a.queries > 1 && a.start + a.queries <= 262144;
    // Each thread owns 32 K coordinates, sharing a single E8M0 scale.
    uint2 k0, k1, probe;
    unsigned exp, probe_exp;
    if constexpr (Probe) {
        // Keep the central sample for stationary histories. Probe four
        // spaced pages to detect a large change in the score variance.
        static_assert(Normalize && !Subgroup);
        // Offset the low page bits as well. Otherwise power-of-two
        // histories can sample the same phase of a striped allocation.
        int warp = t / 32;
        int page = ((2 * warp + 1) * a.start / 512) ^ (5 * warp);
        auto key = a.page(row / a.queries, page) + (t / 8) * Pack;
        probe = reinterpret_cast<const uint2 *>(key)[2 * (t & 7)];
        probe_exp = key[128 + (t & 7)];
    }
    if constexpr (Normalize || Estimate) {
        int page = (stratified || (Estimate && a.queries == 1))
                       ? (2 * (t / 16) + 1) * a.start / 1024
                       : a.start / 128;
        auto key = a.page(row / a.queries, page) + (t / 8) * Pack;
        k0 = reinterpret_cast<const uint2 *>(key)[2 * (t & 7)];
        k1 = reinterpret_cast<const uint2 *>(key)[2 * (t & 7) + 1];
        exp = key[128 + (t & 7)];
    }
    float x = 0, y = 0;
    // Keep all Q loads independent of the sampled K page walk.
#pragma unroll
    for (int h = 0; h < 32; h++) {
        unsigned v = q[h * 128 + t];
        x += __uint_as_float(v << 16);
        y += __uint_as_float(v & 0xffff0000u);
    }
    x *= 0.03125f;
    y *= 0.03125f;
    float m = fmaxf(fabsf(x), fabsf(y));
#pragma unroll
    for (int d = 8; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(Full, m, d));
    unsigned bits = __float_as_uint(m);
    unsigned e = unsigned(min(253, max(1, int(bits >> 23) - 8 + int((bits & 0x7fffff) > 0x600000u))));
    __shared__ unsigned all_maxima[Groups][4];
    auto &maxima = all_maxima[part];
    __shared__ float norm[4];
    __shared__ float energy[4];
    __shared__ float regions[4];
    if constexpr (Normalize || Estimate) {
        float ss = x * x + y * y;
#pragma unroll
        for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(Full, ss, d);
        if (!(t & 31)) norm[t / 32] = ss;

        // Magnitudes of 2 * E2M1 fit in a byte. Two permutations and
        // DP4A accumulate the squares of eight FP4 samples per word.
        auto square = [](unsigned v, unsigned sum) {
            unsigned l = __byte_perm(0x03020100u, 0x0c080604u, v & 0x7777u);
            unsigned h = __byte_perm(0x03020100u, 0x0c080604u, (v >> 16) & 0x7777u);
            sum = __dp4a(l, l, sum);
            return __dp4a(h, h, sum);
        };
        if constexpr (Probe) {
            float scale = __uint_as_float(probe_exp ? probe_exp << 23 : 0x400000u);
            float e = float(square(probe.y, square(probe.x, 0))) * (scale * scale);
#pragma unroll
            for (int d = 16; d; d >>= 1) e += __shfl_xor_sync(Full, e, d);
            if (!(t & 31)) regions[t / 32] = e * (1.f / (4 * 32 * 16));
        }
        unsigned sum = square(k1.y, square(k1.x, square(k0.y, square(k0.x, 0))));
        float sf = __uint_as_float(exp ? exp << 23 : 0x400000u);
        ss = float(sum) * (sf * sf);
#pragma unroll
        for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(Full, ss, d);
        if (!(t & 31)) energy[t / 32] = ss;
    }
    unsigned top = max(e, __shfl_xor_sync(Full, e, 16));
    if (!(t & 31)) maxima[t / 32] = top;
    if (!(t & 15)) p[128 + t / 16] = e << 23;
    float scale = __uint_as_float((254u - e) << 23);
    // Convert in pairs and reuse the original E4M3 bits on a failed
    // fold. Decode each pair once for the K32 reference and loss check.
    auto quantize = [](float a, float b) {
        unsigned short bits;
        asm("ppu.cvt.rtte.satfinite.e4m3x2.f32 %0,%2,%1;" : "=h"(bits) : "f"(a), "f"(b));
        return bits;
    };
    auto expand = [](unsigned short pair) {
        unsigned value;
        asm("ppu.cvt.rtte.f16x2.e4m3x2 %0,%1;" : "=r"(value) : "h"(pair));
        return value;
    };
    auto unpack = [](unsigned word) {
        __half_raw lo, hi;
        lo.x = word;
        hi.x = word >> 16;
        return make_float2(float(__half(lo)), float(__half(hi)));
    };
    unsigned original = quantize(x * scale, y * scale);
    unsigned halves = expand(original);
    p[(t % 4) + (t / 16) * 4 + (t / 4 % 4) * 32] = halves;
    if constexpr (Subgroup)
        __ppu_barrier_sync(4 + part, 128, 1u);
    else
        __syncthreads();
#pragma unroll
    for (int k = 0; k < 4; k++) top = max(top, maxima[k]);
    float shift = __uint_as_float((127 - min(30u, top - e)) << 23);
    float2 v = unpack(halves);
    float a0 = v.x * shift, a1 = v.y * shift;
    unsigned folded = quantize(a0, a1);
    float2 test = unpack(expand(folded));
    bool loss = top - e > 30 || test.x != a0 || test.y != a1;
    if constexpr (Subgroup) {
        // The other warps have issued their page transfers and will
        // join the CTA only after the four pooling warps finish.
        __shared__ unsigned all_flags[Groups][4];
        auto &flags = all_flags[part];
        unsigned mask = __ballot_sync(Full, loss);
        if (!(t & 31)) flags[t / 32] = mask;
        __ppu_barrier_sync(4 + part, 128, 1u);
        loss = flags[0] | flags[1] | flags[2] | flags[3];
    } else
        loss = __syncthreads_or(loss);
    unsigned pair = loss ? original : folded;
    pair |= __shfl_xor_sync(Full, pair, 1) << 16;
    if (!(t & 1)) p[Pack + t / 2] = pair;
    if (!t) {
        p[200] = loss ? 0u : top << 23;
        p[201] = p[202] = p[203] = 0;
        if constexpr (Normalize || Estimate) {
            float k2 = (energy[0] + energy[1] + energy[2] + energy[3]) * (1.f / (4 * 16 * 256));
            float q2 = norm[0] + norm[1] + norm[2] + norm[3];
            if constexpr (Normalize) {
                bool mixed = Probe && !(k2 > 0.f);
                if constexpr (Probe) {
                    float peak = fmaxf(fmaxf(regions[0], regions[1]), fmaxf(regions[2], regions[3]));
                    float low = fminf(fminf(regions[0], regions[1]), fminf(regions[2], regions[3]));
                    if (low > 0 && peak > 2.f * low) {
                        mixed = true;
                        // Longer histories select a smaller upper tail.
                        // Blend at most one quarter toward its higher variance.
                        float mean = (regions[0] + regions[1] + regions[2] + regions[3]) * .25f;
                        float weight = fmaxf(0.f, (a.start - 32768) * (.25f / 98304));
                        k2 = mean + weight * (fminf(peak, 2.f * mean) - mean);
                    }
                }
                // Map the score deviation to 1/sqrt(2) in the bin coordinate
                // system. For an empty sample use the query-only hint.
                float inv = rsqrtf(q2 * (k2 > 0.f ? 2.f * k2 : .125f));
                // The norm is positive. Borrow its sign until select_bins
                // to widen the histogram window only for uneven histories.
                unsigned norm_bits = __float_as_uint(fmaxf(0x1p-16f, fminf(0x1p16f, inv)));
                p[202] = norm_bits | (mixed ? 0x80000000u : 0u);
            } else {
                // Each warp covers two neighbouring regions. Give the
                // high-energy part of a mixed history some extra weight,
                // limiting the increase in variance to one quarter.
                if (stratified) {
                    float peak = fmaxf(fmaxf(energy[0], energy[1]), fmaxf(energy[2], energy[3])) * (1.f / (16 * 256));
                    k2 += .25f * (fminf(peak, 2.f * k2) - k2);
                }
                // The scan still covers every key, including the sample.
                // Merge verifies the discard bound before accepting the row.
                p[202] = ordered(a.z * sqrtf(k2 * q2));
            }
        }
    }
}

template <bool Normalize = false, bool Estimate = false, bool Probe = false>
__global__ void prepare_pair(Args a) {
    int row = blockIdx.x;
    pool_pair<Normalize, Estimate, false, 1, Probe>(a, row, a.query(row));
    if (!threadIdx.x) a.positions[row] = a.start + row % a.queries;
}

struct Select {
    unsigned bins[256];
    unsigned threshold, need, equal;
    unsigned gt[16], eq[16];
};

// Groups execute in lockstep at the CTA barriers. Within each group the
// input is in increasing block order, including in the streaming fallback.
template <int NT> DG_DECODE_DEVICE unsigned choose(Select &s, const unsigned *keys, int n, int lane) {
    unsigned prefix = 0, need = Keep;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += NT)
            s.bins[i] = 0;
        __syncthreads();
        for (int i = lane; i < n; i += NT) {
            unsigned key = keys[i];
            if ((key & (0xffffff00u << shift)) == prefix) atomicAdd(s.bins + ((key >> shift) & 255), 1u);
        }
        __syncthreads();
        if (lane < 32) {
            unsigned hits[8], count = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                count += (hits[j] = s.bins[255 - 8 * lane - j]);
            unsigned sum = count;
#pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                unsigned x = __shfl_up_sync(Full, sum, d);
                if (lane >= d) sum += x;
            }
            unsigned k = need - (sum - count);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (k && k <= hits[j]) {
                    s.threshold = prefix | (unsigned(255 - lane * 8 - j) << shift);
                    s.need = k;
                    s.equal = hits[j];
                }
                k -= hits[j];
            }
        }
        __syncthreads();
        prefix = s.threshold;
        need = s.need;
    }
    return prefix;
}

// Two ballots per warp keep equal scores in logical order. The merge also
// uses this primitive after resolving cutoff ties by block number.
template <int NT>
DG_DECODE_DEVICE void emit(Select &s, const unsigned *keys, const unsigned *ids, int n, int lane, unsigned cut,
                           int *dst, unsigned *retained) {
    int warp = lane >> 5, l = lane & 31;
    int span = (n + NT - 1) / NT * 32;
    int first = span * warp, end = min(n, first + span);
    unsigned ng = 0, ne = 0;
    for (int i = first; i < end; i += 32) {
        unsigned v = i + l < end ? keys[i + l] : 0;
        ng += __popc(__ballot_sync(Full, v > cut));
        ne += __popc(__ballot_sync(Full, v == cut));
    }
    if (!l) {
        s.gt[warp] = ng;
        s.eq[warp] = ne;
    }
    __syncthreads();
    unsigned offset = 0, prior = 0;
#pragma unroll
    for (int i = 0; i < NT / 32; ++i)
        if (i < warp) {
            offset += s.gt[i];
            prior += s.eq[i];
        }
    unsigned need = s.need;
    offset += min(prior, need);
    for (int i = first; i < end; i += 32) {
        unsigned v = i + l < end ? keys[i + l] : 0;
        unsigned mask = (1u << l) - 1;
        unsigned eq = __ballot_sync(Full, v == cut);
        unsigned yes = __ballot_sync(Full, v > cut || (v == cut && prior + __popc(eq & mask) < need));
        if (yes & (1u << l)) {
            unsigned at = offset + __popc(yes & mask);
            dst[at] = int(ids[i + l]);
            retained[at] = v;
        }
        prior += __popc(eq);
        offset += __popc(yes);
    }
}

struct Local {
    unsigned bins[256], threshold, need, equal;
    unsigned used, tail;
    unsigned ids[512], edge[128], ordered_keys[128], exchange[512];
    float lut[16];
};

DG_DECODE_DEVICE void rank_hist(Local &m, int lane) {
    if (lane < 32) {
        unsigned hits[8], count = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            count += (hits[i] = m.bins[255 - lane * 8 - i]);
        unsigned sum = count;
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            unsigned v = __shfl_up_sync(Full, sum, d);
            if (lane >= d) sum += v;
        }
        unsigned rank = Keep - (sum - count);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (rank && rank <= hits[i]) {
                m.threshold = 255 - 8 * lane - i;
                m.need = rank;
                m.equal = hits[i];
            }
            rank -= hits[i];
        }
    }
}

// An MMA rounding difference can move a near tie across a bucket
// edge. Extend only toward a nearby rank boundary when there is room
// for the complete neighbouring bin. Never sample within a bin.
DG_DECODE_DEVICE void include_adjacent(Local &m, bool chained = false) {
    unsigned lo = m.threshold, hi = lo;
    if ((chained || m.need <= 2) && hi < 255 && m.equal + m.bins[hi + 1] <= 128) {
        ++hi;
        m.equal += m.bins[hi];
        m.need += m.bins[hi];
    }
    if ((chained || m.equal - m.need <= 2) && lo && m.equal + m.bins[lo - 1] <= 128) {
        --lo;
        m.equal += m.bins[lo];
    }
    m.threshold = lo | (hi << 8);
}

template <int NT, int Rows, int Width, class Panel> struct Tile {
    union {
        typename Panel::Storage raw[NT / 32];
        Local sel[Rows];
    };
    Byte keys[Rows][Width];
    int unsafe;
};

// K is fetched once for every group of up to 8 queries. AIU is rearmed
// after consuming the matrix fragments, before the two MMA projections.
template <int NT, int Rows, int Width, class Panel = Folded> __global__ void resident(Args a) {
    static_assert(NT >= (Width == 4096 ? 128 : 256) && NT % (Rows * 32) == 0);
    __shared__ Tile<NT, Rows, Width, Panel> s;
    int b = blockIdx.x, t = threadIdx.x;
    int h = (t & 31) / 4, warp = __builtin_ppu_to_uniform_b32(t / 32);
    int base = b * a.queries;
    int end = (a.start + a.queries - 1) / 4;
    if (end > Width || a.queries > Rows) return;
    constexpr bool Pool = Rows > 1 && Rows <= 4 && Width == 4096 && NT >= Rows * 128;
    __shared__ unsigned temp[Pool ? Rows * QWords : QWords];
    if (!t) s.unsafe = 0;
    __syncthreads();
    int r = base + min(h, a.queries - 1);
    auto packed = a.query(r);
    Panel panel;
    auto &tile = s.raw[warp];
    if (warp * 16 < end) Panel::fetch(tile, a.page(b, warp));
    if constexpr (Pool) {
        // Each four-warp subgroup reduces one Q while the AIU fills
        // the first K page. Give each subgroup its own shared flags.
        int query = __builtin_ppu_to_uniform_b32(t / 128);
        if (query < a.queries)
            pool_pair<false, false, true, Rows>(a, base + query, temp + query * QWords);
        __syncthreads();
        packed = temp + (r - base) * QWords;
        if (t < a.queries) {
            a.positions[base + t] = a.start + t;
            auto p = a.query(base + t);
            p[201] = p[202] = p[203] = 0;
        }
    } else if constexpr (Rows == 1) {
        // For Q1 use a single producer/consumer CTA. Cache Q only if an
        // exceptional row needs replay outside the resident path.
        if constexpr (Width == 4096) {
            if (t < 128) pool_pair<false, false, true>(a, b, temp);
        } else {
            pool(a.query_input(b), temp);
            __syncthreads();
            fold_query(temp);
        }
        __syncthreads();
        packed = temp;
        if (!t) {
            a.positions[b] = a.start;
            a.query(b)[201] = 0;
            a.query(b)[202] = 0;
            a.query(b)[203] = 0;
        }
    }
    panel.load(packed, __uint_as_float(packed[Pack + 64]));
    bool good = true;
    unsigned invalid = 0;
    auto scan = [&](auto simple) {
#pragma unroll 1
        for (int page = warp; page * 16 < end; page += NT / 32) {
            int next = page + NT / 32;
            Vec result{};
            auto refill = next * 16 < end ? a.page(b, next) : nullptr;
            if constexpr (Rows == 1 && Width == 4096) {
                __pipeline_wait_prior(0);
                bool ok;
                result = panel.template project<true, decltype(simple)::value>(tile, ok, refill);
                good &= ok;
                if (panel.restore != 0.f) result *= panel.restore;
            } else {
                bool ok = panel.scores(tile, refill, result);
                if constexpr (Pool) {
                    static_assert(Width <= (NT / 32) * 16 * 32);
                    invalid |= unsigned(!ok) << (page / (NT / 32));
                } else {
                    good &= ok;
                }
            }
            if (h < a.queries) {
                unsigned val = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float x = result[i];
                    int bin = end < 1536 ? int(fmaxf(1.f, fminf(254.f, 128.f + 64.f * x)))
                                         : min(254, max(1, int(ordered(x) >> 18) - int(0xbf800000u >> 18) + 192));
                    val |= unsigned(bin) << (8 * i);
                }
                *reinterpret_cast<unsigned *>(s.keys[h] + page * 16 + (t & 3) * 4) = val;
            }
        }
    };
    if constexpr (Rows == 1 && Width == 4096) {
        // Keep the scale fallback outside the page loop on the common path.
        if (__builtin_ppu_to_uniform_b32(__all_sync(Full, panel.restore != 0.f)))
            scan(std::true_type{});
        else
            scan(std::false_type{});
    } else {
        scan(std::false_type{});
    }
    // One warp vote after the last refill covers all K32 scale words.
    if constexpr (Pool) {
        // Each bit identifies one step of this warp's interleaved walk.
        // Correct an isolated bad page before the CTA reads its bins.
        if (!__all_sync(Full, invalid == 0)) {
#pragma unroll
            for (int d = 16; d; d >>= 1) invalid |= __shfl_xor_sync(Full, invalid, d);
            int page = warp + (__ffs(invalid) - 1) * (NT / 32);
            auto key = a.page(b, page);
            int lane = t % 32;
            unsigned e = *reinterpret_cast<const unsigned *>(key + (lane / 2) * Pack + 128 + (lane % 2) * 4);
            good = __popc(invalid) == 1 && __all_sync(Full, !(__vsetgtu4(0x68686868u, e) | __vsetgtu4(e, 0x96969696u)));
            if (good) {
                __syncwarp();
                Query q;
                q.load(temp + min(lane / 8, Rows - 1) * QWords);
#pragma unroll 1
                for (int j = 0; j < 16; ++j) {
                    unsigned score = q.score<true>(key + j * Pack, nullptr);
                    int bin = min(254, max(1, int(score >> 18) - int(0xbf800000u >> 18) + 192));
                    if (!(lane & 7) && lane / 8 < a.queries) s.keys[lane / 8][page * 16 + j] = Byte(bin);
                }
            }
        }
    } else {
        good = __all_sync(Full, good);
    }
    if (!good && !(t & 31)) atomicOr(&s.unsafe, 1);
    __syncthreads();
    // Publish the pooled queries only on the exceptional path. The
    // separate repair kernel consumes the same packed layout as prepare.
    auto replay = [&]() {
        if constexpr (Pool) {
            static_assert(QWords == 204);
            for (int i = t; i < a.queries * QWords; i += NT)
                a.query(base)[i] = i % QWords == 203 ? 1u : temp[i];
        } else {
            if constexpr (Rows == 1)
                for (int i = t; i <= Pack + 64; i += NT) a.query(b)[i] = temp[i];
            if (t < a.queries) a.query(base + t)[203] = 1;
        }
    };
    if (s.unsafe) {
        replay();
        return;
    }

    constexpr int G = NT / Rows;
    int group = t / G, lane = t % G, l = t & 31;
    int query = min(group, a.queries - 1);
    int n = (a.start + query) / 4;
    auto keys = s.keys[query];
    auto &m = s.sel[group];
    if (!lane) m.tail = 0;
    for (int i = lane; i < 256; i += G)
        m.bins[i] = 0;
    init_table(m.lut, lane);
    __syncthreads();
    for (int i = lane * 4; i < n; i += G * 4) {
        unsigned bins = *reinterpret_cast<const unsigned *>(keys + i);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (i + j < n) atomicAdd(m.bins + ((bins >> (8 * j)) & 255u), 1u);
    }
    __syncthreads();
    rank_hist(m, lane);
    __syncthreads();
    if (!lane) include_adjacent(m);
    if (__syncthreads_or(!lane && m.equal > 128)) {
        replay();
        return;
    }
    unsigned low = max(1u, m.threshold & 255u), cut = m.threshold >> 8;
    int nw = lane / 32, span = ((n + G - 1) / G) * 32, first = nw * span, last = min(n, first + span);
    // One lane per ballot is enough for the short tile. Reuse the
    // winning masks after refinement instead of rereading every bin.
    constexpr bool SaveMasks = Width == 4096;
    static_assert(!SaveMasks || Width <= G * 32);
    unsigned cnt = 0, winners = 0;
    for (int i = first, step = 0; i < last; i += 32, ++step) {
        unsigned v = i + l < last ? keys[i + l] : 0;
        unsigned mask = __ballot_sync(Full, v > cut);
        cnt += __popc(mask);
        if constexpr (SaveMasks)
            if (l == step) winners = mask;
        if (v >= low && v <= cut) m.edge[atomicAdd(&m.tail, 1u)] = i + l;
    }
    if (!l) m.exchange[nw] = cnt;
    __syncthreads();
    // Re-evaluate just the boundary in full K32 precision. High bins are
    // emitted in increasing ID order, boundary winners in exact rank order.
    int count = m.equal;
    if ((lane / 32) * 4 < count) {
        Query q;
        q.load((Pool || Rows == 1) ? temp + query * QWords : a.query(base + query));
        for (int i = lane / 8; i < ((count + 3) & ~3); i += G / 8) {
            unsigned id = m.edge[min(i, count - 1)];
            auto p = a.page(b, id / 16) + (id % 16) * Pack;
            unsigned v = q.score(p, m.lut);
            if (!(lane & 7) && i < count) m.ordered_keys[i] = v;
        }
    }
    __syncthreads();
    if (group >= a.queries) return;
    int *dst = a.dst(base + group);
    unsigned before = 0;
#pragma unroll
    for (int j = 0; j < G / 32; ++j)
        if (j < nw) before += m.exchange[j];
    for (int i = first, step = 0; i < last; i += 32, ++step) {
        unsigned yes;
        if constexpr (SaveMasks)
            yes = __shfl_sync(Full, winners, step);
        else
            yes = __ballot_sync(Full, i + l < last && keys[i + l] > cut);
        if (yes & (1u << l)) dst[before + __popc(yes & ((1u << l) - 1))] = i + l;
        before += __popc(yes);
    }
    // Four lanes cooperate on the exact rank, with logical ID as
    // the secondary key. Every lane executes the subgroup exchanges.
    constexpr int Lanes = Width == 4096 ? 4 : 1;
    for (int i = 0; i < count; i += G / Lanes) {
        int idx = i + lane / Lanes;
        int at = min(idx, count - 1);
        unsigned key = m.ordered_keys[at], id = m.edge[at], rank = 0;
#pragma unroll 4
        for (int j = lane % Lanes; j < count; j += Lanes)
            rank += m.ordered_keys[j] > key || (m.ordered_keys[j] == key && m.edge[j] < id);
#pragma unroll
        for (int d = Lanes / 2; d; d /= 2)
            rank += __shfl_xor_sync(Full, rank, d);
        if (idx < count && lane % Lanes == 0 && rank < m.need) dst[Keep - m.need + rank] = id;
    }
}

// The moment estimate is a performance hint only. Every rejected score
// is <= the published bound. An uncertified row goes through exact replay.
template <int NT, int Steps> __global__ void grouped(Args a) {
    constexpr int W = NT / 32, Width = 16 * W * Steps, L = NT / 8;
    static_assert(NT >= 256 && Steps <= 8);
    int t = threadIdx.x, warp = __builtin_ppu_to_uniform_b32(t / 32), h = (t & 31) / 4;
    int b = blockIdx.y, base = b * a.queries;
    int offset = blockIdx.x * Width, limit = (a.start + a.queries - 1) / 4;
    __shared__ U4 raw[W][136];
    __shared__ float scores[8][Width];
    __shared__ unsigned count[8], write[8], unsafe;
    __shared__ float local[8][L / 32][2], cut[8];
    if (t < 8) count[t] = 0;
    if (!t) unsafe = 0;
    __syncthreads();
    int r = base + min(h, a.queries - 1);
    const unsigned *packed = a.query(r);
    auto tile = raw[warp];
    int start = offset / 16 + warp;
    if (start * 16 < limit) Folded::fetch(tile, a.page(b, start));
    Folded panel;
    panel.load(packed, __uint_as_float(packed[Pack + 64]));
#pragma unroll 1
    for (int j = 0; j < Steps && (start + j * W) * 16 < limit; ++j) {
        int next = start + (j + 1) * W;
        Vec val{};
        if (!panel.scores(tile, next * 16 < limit && j + 1 < Steps ? a.page(b, next) : nullptr, val)) {
            if (!(t & 31)) atomicOr(&unsafe, 1);
        }
        *reinterpret_cast<Vec *>(scores[h] + (j * W + warp) * 16 + (t & 3) * 4) = val;
    }
    __syncthreads();
    int g = t / L, l = t % L, lane = t & 31;
    int n = g < a.queries ? max(0, min(Width, (a.start + g) / 4 - offset)) : 0;
    unsigned *meta = a.query(base + min(g, a.queries - 1));
    if (unsafe) {
        if (n && !l) atomicOr(meta + 203, 1u);
        return;
    }
    float sum = 0.f, sq = 0.f;
#pragma unroll
    for (int i = 0; i < Width / L; ++i) {
        float x = l + i * L < n ? scores[g][l + i * L] : 0.f;
        sum += x;
        sq = fmaf(x, x, sq);
    }
#pragma unroll
    for (int i = 16; i; i >>= 1) {
        sum += __shfl_xor_sync(Full, sum, i);
        sq += __shfl_xor_sync(Full, sq, i);
    }
    if (!lane) {
        local[g][l / 32][0] = sum;
        local[g][l / 32][1] = sq;
    }
    __syncthreads();
    if (!l && n) {
        float mean = 0, ms = 0;
#pragma unroll
        for (int i = 0; i < L / 32; ++i) {
            mean += local[g][i][0];
            ms += local[g][i][1];
        }
        float inv = n == Width ? (1.f / Width) : __frcp_rn(float(n));
        mean *= inv;
        float x = mean + a.z * sqrtf(fmaxf(ms * inv - mean * mean, 0.f));
        cut[g] = n >= Width / 2 && isfinite(x) ? x : -__uint_as_float(0x7f800000);
        atomicMax(meta + 202, ordered(cut[g]));
    }
    __syncthreads();
    unsigned mask = 0;
    if (n) {
        float floor = cut[g];
#pragma unroll
        for (int i = 0; i < Width / L; ++i) {
            int k = l + i * L;
            if (k < n && scores[g][k] > floor) mask |= 1u << i;
        }
    }
    int first = mask ? atomicAdd(count + g, __popc(mask)) : 0;
    __syncthreads();
    if (n && !l) write[g] = atomicAdd(meta + 201, count[g]);
    __syncthreads();
    if (!mask) return;
    int at = write[g] + first;
    auto out = a.entries(base + g);
    while (mask) {
        int k = l + (__ffs(mask) - 1) * L;
        if (at < a.capacity) out[at] = make_uint2(ordered(scores[g][k]), offset + k);
        ++at;
        mask &= mask - 1;
    }
}

struct Merge {
    unsigned keys[Cap], ids[Cap], kept[512];
    int winners[512];
    float lut[16];
    Select s;
};

DG_DECODE_DEVICE void stream_exact(Args a, int row, Merge &m) {
    int t = threadIdx.x, n = a.positions[row] / 4;
    Query q;
    q.load(a.query(row));
    init_table(m.lut, t);
    __syncthreads();
    // At most 3584 new records plus the previous best 511, never a full
    // score matrix. Incoming IDs always follow all retained IDs.
    for (int base = 0; base < n; base += 3584) {
        int old = base ? Keep : 0, size = min(3584, n - base);
        if (t < old) {
            m.keys[t] = m.kept[t];
            m.ids[t] = m.winners[t];
        }
        for (int k = t / 8; k < ((size + 3) & ~3); k += 64) {
            int id = base + min(k, size - 1);
            auto p = a.page(row / a.queries, id / 16) + (id % 16) * Pack;
            unsigned key = q.score(p, m.lut);
            if (!(t & 7) && k < size) {
                m.keys[old + k] = key;
                m.ids[old + k] = id;
            }
        }
        __syncthreads();
        auto cut = choose<512>(m.s, m.keys, size + old, t);
        emit<512>(m.s, m.keys, m.ids, size + old, t, cut, m.winners, m.kept);
        __syncthreads();
    }
    if (t < Keep) a.dst(row)[t] = m.winners[t];
}

DG_DECODE_DEVICE float raw_score(unsigned key) {
    return __uint_as_float(key & 0x80000000u ? key ^ 0x80000000u : ~key);
}
// Warp-private ping/pong buffers. Each AIU request is the whole 16-key page.
struct alignas(128) Page {
    U4 data[136];
    template <bool Stream = false> DG_DECODE_DEVICE void issue(const Byte *src) {
        unsigned addr = unsigned(__cvta_generic_to_shared(data));
        if constexpr (Stream) {
            asm volatile("ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.padz.linear.b8 "
                         "[%0], [%1], {%2,%3,%4}, {%2,%3,%4}, {%5,%6}, {%7,%7,%7}, %7;" ::"r"(addr),
                         "l"(src), "r"(128), "r"(17), "r"(1), "l"(uint64_t(128)), "l"(uint64_t(sizeof(data))), "r"(0)
                         : "memory");
        } else {
            asm volatile("ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b8 "
                         "[%0], [%1], {%2,%3,%4}, {%2,%3,%4}, {%5,%6}, {%7,%7,%7}, %7;" ::"r"(addr),
                         "l"(src), "r"(128), "r"(17), "r"(1), "l"(uint64_t(128)), "l"(uint64_t(sizeof(data))), "r"(0)
                         : "memory");
        }
        __pipeline_commit();
    }
};

// Preload up to 128 scattered page IDs per warp. No load may cross the
// logical tail, even in warps that only participate in the barriers.
template <int Count = 64, bool Sort = false> struct PageMap {
    static_assert(Count <= 128 && (!Sort || Count == 96 || Count == 128));
    unsigned id, id1, id2, id3;
    bool ordered = false;
    DG_DECODE_DEVICE static void exchange(unsigned &x, unsigned &y) {
        unsigned lo = min(x, y);
        y = max(x, y);
        x = lo;
    }
    DG_DECODE_DEVICE static unsigned split(unsigned x, int lane, int d) {
        unsigned y = __shfl_xor_sync(Full, x, d);
        return (lane & d) ? max(x, y) : min(x, y);
    }
    DG_DECODE_DEVICE void sort_pages(int lane) {
        // Lane-local keys form ascending runs. Merge adjacent runs
        // by reflecting their first comparison, then halving the stride.
        // Intra-lane strides need no shuffle.
        exchange(id, id1);
        if constexpr (Count == 128) {
            exchange(id2, id3);
            exchange(id, id2);
            exchange(id1, id3);
            exchange(id1, id2);
        } else {
            exchange(id1, id2);
            exchange(id, id1);
        }
#pragma unroll
        for (int span = 2; span <= 32; span *= 2) {
            unsigned p = __shfl_xor_sync(Full, id, span - 1);
            unsigned q = __shfl_xor_sync(Full, id1, span - 1);
            unsigned r = __shfl_xor_sync(Full, id2, span - 1);
            bool hi = lane & (span / 2);
            if constexpr (Count == 128) {
                unsigned t = __shfl_xor_sync(Full, id3, span - 1);
                id = hi ? max(id, t) : min(id, t);
                id1 = hi ? max(id1, r) : min(id1, r);
                id2 = hi ? max(id2, q) : min(id2, q);
                id3 = hi ? max(id3, p) : min(id3, p);
            } else {
                id = hi ? max(id, r) : min(id, r);
                id1 = hi ? max(id1, q) : min(id1, q);
                id2 = hi ? max(id2, p) : min(id2, p);
            }
#pragma unroll
            for (int d = span / 4; d; d >>= 1) {
                id = split(id, lane, d);
                id1 = split(id1, lane, d);
                id2 = split(id2, lane, d);
                if constexpr (Count == 128) id3 = split(id3, lane, d);
            }
            if constexpr (Count == 128) {
                exchange(id, id2);
                exchange(id1, id3);
                exchange(id, id1);
                exchange(id2, id3);
            } else {
                exchange(id, id1);
                exchange(id1, id2);
                exchange(id, id1);
            }
        }
    }

    DG_DECODE_DEVICE void load(Args a, int b, int start, int last, int stride) {
        const int *page = a.pages + int64_t(b) * a.stride;
        int lane = threadIdx.x % 32;
        int i = start + lane * stride;
        id = __ldg(page + min(i, last));
        if constexpr (Count > 32) id1 = __ldg(page + min(i + 32 * stride, last));
        if constexpr (Count > 64) id2 = __ldg(page + min(i + 64 * stride, last));
        if constexpr (Count > 96) id3 = __ldg(page + min(i + 96 * stride, last));
        if constexpr (Sort) {
            // The low seven bits carry the logical slot. The host limits
            // the sorted specialization to page numbers fitting 25 bits.
            id = ((id < unsigned(a.physical) ? id : 0u) << 7) | lane;
            id1 = ((id1 < unsigned(a.physical) ? id1 : 0u) << 7) | (lane + 32);
            id2 = ((id2 < unsigned(a.physical) ? id2 : 0u) << 7) | (lane + 64);
            if constexpr (Count == 128) id3 = ((id3 < unsigned(a.physical) ? id3 : 0u) << 7) | (lane + 96);
            // Keep the last two pages in order for the causal mask.
            if (start + (Count - 1) * stride + 1 < last) {
                sort_pages(lane);
                ordered = true;
            }
        }
    }
    DG_DECODE_DEVICE void publish(unsigned *dst, int lane) const {
        static_assert(Sort);
        if (!ordered) {
            // The unsorted tail retains its original logical positions.
            dst[lane] = id;
            dst[lane + 32] = id1;
            dst[lane + 64] = id2;
            if constexpr (Count == 128) dst[lane + 96] = id3;
        } else if constexpr (Count == 128) {
            reinterpret_cast<uint4*>(dst)[lane] = make_uint4(id, id1, id2, id3);
        } else {
            dst[3 * lane] = id;
            dst[3 * lane + 1] = id1;
            dst[3 * lane + 2] = id2;
        }
        __syncwarp();
    }
    DG_DECODE_DEVICE const Byte *get(Args a, int i) const {
        unsigned word = id;
        if constexpr (Count > 32)
            if (i >= 32) word = id1;
        if constexpr (Count > 64)
            if (i >= 64) word = id2;
        if constexpr (Count > 96)
            if (i >= 96) word = id3;
        unsigned phys = __builtin_ppu_to_uniform_b32(__shfl_sync(Full, word, i & 31));
        return a.cache + a.pitch * int64_t(phys < unsigned(a.physical) ? phys : 0u);
    }
};
// Either use a second buffer or refill in place once all the shared
// reads have retired. Scale words are shared in four-lane groups.
struct Scan : Folded {
    using Storage = Page;
    DG_DECODE_DEVICE static void fetch(Page &tile, const Byte *src) { tile.issue<true>(src); }

    DG_DECODE_DEVICE bool scores(Page &tile, const Byte *next, Vec &result) const {
        __pipeline_wait_prior(0);
        bool valid;
        result = project<true>(tile, valid, next);
        result *= restore == 0.f ? 1.f : restore;
        return valid;
    }

    template <bool Defer = false, bool Fold = false, bool Sequential = false, bool Refill = false>
    DG_DECODE_DEVICE Vec project(Page &page, bool &valid, const Byte *refill = nullptr) const {
        int lane = threadIdx.x & 31, h = lane / 4, j = lane & 3;
        const Byte *raw = reinterpret_cast<const Byte *>(page.data);
        const Byte *r = raw + key_row(h) * Pack;
        U4 keys[4];
        {
            int ix = key_row(lane & 7) + ((lane >> 3) & 1) * 2;
            auto base = raw + ix * Pack + (lane >> 4) * 64;
#pragma unroll
            for (int i = 0; i < 4; i++)
                keys[i] = __ppu_ldmatrix_sync_m8n8_x4_shared_b16(reinterpret_cast<const int *>(base + 16 * i));
        }
        unsigned u = *reinterpret_cast<const unsigned *>(r + 128 + (j / 2) * 2 * Pack + (j & 1) * 4);
        unsigned d = u - 0x7a7a7a7au;
        valid = !((d | (d + 0x04040404u)) & 0xf0f0f0f0u);
        if constexpr (!Defer) valid = __all_sync(Full, valid);
        uint2 a = make_uint2(__shfl_sync(Full, u, 0, 4), __shfl_sync(Full, u, 1, 4));
        uint2 b = make_uint2(__shfl_sync(Full, u, 2, 4), __shfl_sync(Full, u, 3, 4));
        // Transpose the four exponent words in two levels. The two
        // K32 expansions in a pair share the transposed exponent.
        unsigned x0 = __byte_perm(a.x, a.y, 0x5140), x1 = __byte_perm(a.x, a.y, 0x7362);
        unsigned y0 = __byte_perm(b.x, b.y, 0x5140), y1 = __byte_perm(b.x, b.y, 0x7362);
        Vec part[4];
        F8 accum{};
#pragma unroll
        for (int step = 0; step < 4; step++) {
            // Keep adjacent K fragments together for grouped CTAs.
            int i = Fold && !Sequential ? step / 2 + step % 2 * 2 : step;
            U4 k0, k1;
            {
                unsigned e = __byte_perm(i < 2 ? x0 : x1, i < 2 ? y0 : y1, i & 1 ? 0x7632 : 0x5410);
                k0 = fp8::mx_unfold<0>(keys[i], lane, e);
                // Schedule the first K32 expansion before draining the
                // shared reads. Its FP4 MMAs are independent of the last
                // three fragments. Start the next AIU copy before the
                // high K32 expansion and both FP8 dots.
                if (step == 0 && (Refill || refill)) {
                    // Include the exponent load. A warp barrier alone
                    // cannot protect an in-place refill from pending reads.
                    __ppu_wait_tsmcnt(0);
                    page.issue<true>(refill);
                }
                k1 = fp8::mx_unfold<1>(keys[i], lane, e);
            }
            if constexpr (Fold) {
                // Keep all eight FP32 registers live across K32 dots. Only
                // extract the four useful scores after the last FP8 MMA.
                auto lo = q[i], hi = q[i + 4];
                accum = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(U4{lo.x, 0, lo.y, 0}, k0, accum, 0);
                accum = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(U4{hi.x, 0, hi.y, 0}, k1, accum, 0);
            } else {
                // Mixed-scale warps retain the original reduction tree.
                Vec x = dot(q[i], k0), y = dot(q[i + 4], k1);
                if (restore == 0.f) {
                    x *= __uint_as_float(exponents[i]);
                    y *= __uint_as_float(exponents[i + 4]);
                }
                part[i] = x + y;
            }
        }
        Vec sum;
        if constexpr (Fold)
            sum = Vec{accum[0], accum[1], accum[4], accum[5]};
        else
            sum = (part[0] + part[2]) + (part[1] + part[3]);
        if constexpr (Defer) return sum;
        return sum * (restore == 0.f ? 1.f : restore);
    }
};

// One warp reduction, with a single reservation per tile. The
// maximum rejected score is a conservative bound for merge.
template <int Width, bool Sparse>
DG_DECODE_DEVICE void emit_filtered(Args a, int row, int base, int n, const float *v, float cut) {
    constexpr int Items = Width / 32;
    int l = threadIdx.x & 31;
    unsigned *meta = a.query(row);
    unsigned mask = 0;
#pragma unroll
    for (int i = 0; i < Items; i++) mask |= unsigned(32 * i + l < n && v[i] > cut) << i;
    if constexpr (Sparse) {
        static_assert(Width == 1024);
        // Full 32-bit masks are sparse on long walks. Reserve only the
        // active lanes and emit their set bits in increasing order.
        unsigned slot = mask ? atomicAdd(meta + 201, __popc(mask)) : 0;
        auto dst = a.entries(row);
        while (mask) {
            int i = __ffs(mask) - 1;
            mask &= mask - 1;
            float score = v[0];
#pragma unroll
            for (int k = 1; k < Items; ++k)
                if (i == k) score = v[k];
            if (slot < unsigned(a.capacity)) dst[slot] = make_uint2(ordered(score), base + 32 * i + l);
            ++slot;
        }
        return;
    }
    unsigned upto = __popc(mask);
#pragma unroll
    for (int i = 1; i < 32; i *= 2) {
        unsigned x = __shfl_up_sync(Full, upto, i);
        if (l >= i) upto += x;
    }
    unsigned off = l == 31 && upto ? atomicAdd(meta + 201, upto) : 0u;
    unsigned start = __shfl_sync(Full, off, 31) + upto - __popc(mask);
    auto dst = a.entries(row);
#pragma unroll
    for (int i = 0; i < Items; i++) {
        if (mask & (1u << i)) {
            if (start < unsigned(a.capacity)) dst[start] = make_uint2(ordered(v[i]), base + 32 * i + l);
            ++start;
        }
    }
}

template <int Width, bool Estimate = false, bool Sparse = false>
DG_DECODE_DEVICE void filter(Args a, int row, int base, int n, const float *v) {
    constexpr int Items = Width / 32;
    int l = threadIdx.x & 31;
    static_assert(!Sparse || Estimate);
    if constexpr (Estimate) {
        // Merge checks this shared bound against the selected boundary.
        auto meta = a.query(row);
        emit_filtered<Width, Sparse>(a, row, base, n, v, raw_score(meta[202]));
        return;
    }
    float sum = 0, sq = 0;
#pragma unroll
    for (int i = 0; i < Items; i++) {
        float x = 32 * i + l < n ? v[i] : 0.f;
        sum += x;
        sq = fmaf(x, x, sq);
    }
#pragma unroll
    for (int i = 16; i; i >>= 1) {
        sum += __shfl_xor_sync(Full, sum, i);
        sq += __shfl_xor_sync(Full, sq, i);
    }
    unsigned *meta = a.query(row);
    if (!isfinite(sq)) {
        if (!l) atomicOr(meta + 203, 1u);
        return;
    }
    float inv = n == Width ? 1.f / Width : __frcp_rn(float(n));
    float mean = sum * inv;
    float z = Width != 512 ? a.z : fminf(a.z, 2.39f);
    float cut = mean + z * sqrtf(fmaxf(sq * inv - mean * mean, 0.f));
    cut = __shfl_sync(Full, cut, 0);
    if (n < Width / 2) cut = -__uint_as_float(0x7f800000u);
    if (!l) atomicMax(meta + 202, ordered(cut));
    emit_filtered<Width, Sparse>(a, row, base, n, v, cut);
}

// Q1: one warp owns a contiguous key range. Broadcast the folded A
// vector and use just the four lanes holding the first output row.
// The score tile and moment estimates stay local to this warp.
template <int Steps> __global__ void gemv(Args a) {
    __shared__ Page tile;
    __shared__ float tmp[Steps * 16];
    int l = threadIdx.x & 31, b = blockIdx.y;
    int start = blockIdx.x * Steps;
    int n = min(Steps * 16, a.start / 4 - start * 16);
    if (n <= 0) return;
    PageMap<Steps> map;
    map.load(a, b, start, (a.start / 4 - 1) / 16, 1);
    tile.issue<true>(map.get(a, 0));
    Scan panel;
    unsigned *p = a.query(b);
    panel.load(p, __uint_as_float(p[200]));
    bool good = true;
    auto scan = [&](auto folded) {
#pragma unroll 1
        for (int i = 0; i < Steps && i * 16 < n; i++) {
            // Capture the complete page in registers, then refill its
            // slot while the current FP4 expansion and FP8 dots issue.
            auto next = i + 1 < Steps && (i + 1) * 16 < n ? map.get(a, i + 1) : nullptr;
            __pipeline_wait_prior(0);
            bool ok;
            Vec val = panel.project<true, decltype(folded)::value>(tile, ok, next);
            good &= ok;
            if (l < 4) *reinterpret_cast<Vec *>(tmp + i * 16 + l * 4) = val;
        }
    };
    if (panel.restore != 0.f)
        scan(std::true_type{});
    else
        scan(std::false_type{});
    __syncwarp();
    good = __all_sync(Full, good);
    if (!good) {
        if (a.start / 4 > 65536) {
            if (!l) atomicOr(p + 203, 1u);
            return;
        }
        if (!l) atomicOr(p + 203, 4u << (start / 256));
    }
    float v[Steps / 2];
    float scale = panel.restore != 0.f ? panel.restore : 1.f;
#pragma unroll
    for (int i = 0; i < Steps / 2; i++) v[i] = i * 32 + l < n ? tmp[i * 32 + l] * scale : 0.f;
    filter<Steps * 16>(a, b, start * 16, n, v);
}

// Assign consecutive requests in each physical range to adjacent producers.
// The score ring is available to the whole CTA until the map is published.
// Short walks pack a ten-bit slot. Compact walks pack eleven bits.
// Otherwise long walks use a separate 16-bit slot for the consumer.
template <int Threads, int Bits, bool Compact = false, int Warps, int Steps>
DG_DECODE_DEVICE void group_pages(Args a, int b, int start, int last, unsigned (&seq)[Warps][Steps],
                                  unsigned *hist, unsigned short *logical = nullptr) {
    constexpr int N = Warps * Steps, Items = (N + Threads - 1) / Threads;
    constexpr int Bins = 1 << Bits, Segment = Bins / 32;
    static_assert(Bits >= 5 && Bits <= 7 && Threads >= Bins && N <= 65536);
    const int *pages = a.pages + int64_t(b) * a.stride;
    int t = threadIdx.x;
    // The two pages that can contain a causal boundary keep their original
    // slots, so a producer can apply the tail mask before publishing hits.
    int sortable = min(N, last - start - 1);
    // Use the ticket from the histogram update as the in-bin rank.
    // The scatter needs only a prefix load, with no second atomic.
    unsigned page[Items], rank[Items];
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        int x = t + i * Threads;
        if (x < N) {
            unsigned p = __ldg(pages + min(start + x, last));
            page[i] = p < unsigned(a.physical) ? p : 0u;
        }
    }
    int shift = max(0, 32 - Bits - __clz(max(1, a.physical - 1)));
    if (sortable > 0) {
        if (t < Bins) hist[t] = 0;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < Items; ++i)
            if (t + i * Threads < sortable) rank[i] = atomicAdd(hist + (page[i] >> shift), 1u);
        __syncthreads();
        if (t < 32) {
            unsigned count[Segment], end = 0;
#pragma unroll
            for (int i = 0; i < Segment; ++i) {
                count[i] = hist[t * Segment + i];
                end += count[i];
            }
            unsigned n = end;
#pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                unsigned other = __shfl_up_sync(Full, end, d);
                if (t >= d) end += other;
            }
            end -= n;
#pragma unroll
            for (int i = 0; i < Segment; ++i) {
                hist[t * Segment + i] = end;
                end += count[i];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        int x = t + i * Threads;
        if (x < N) {
            unsigned dst = x < sortable ? hist[page[i] >> shift] + rank[i] : x;
            if constexpr (Compact) {
                static_assert(N <= 2048);
                seq[dst % Warps][dst / Warps] = (page[i] << 11) | x;
            } else if constexpr (N > 1024) {
                seq[dst % Warps][dst / Warps] = page[i];
                logical[(dst % Warps) * Steps + dst / Warps] = x;
            } else {
                seq[dst % Warps][dst / Warps] = (page[i] << 10) | x;
            }
        }
    }
    __syncthreads();
}

// Give each CTA whole physical bins in a request-wide histogram. The
// endpoints depend on counts, never on the order of the scatter atomics.
// If a bin would overflow a CTA, all CTAs fall back to disjoint logical ranges.
template <int Warps, int Steps>
DG_DECODE_DEVICE int partition_pages(Args a, int b, int limit, unsigned (&seq)[Warps][Steps],
                                     unsigned *hist, unsigned short *logical) {
    constexpr int Threads = (Warps + 1) * 32, N = Warps * Steps;
    // The host limits this plan to four CTAs and at most 16384
    // logical pages. A skewed request uses at most 4096 + 2 slots.
    static_assert(Threads == 512 && N >= 4096 + 2);
    const int *pages = a.pages + int64_t(b) * a.stride;
    const int t = threadIdx.x, lane = t & 31, warp = t / 32;
    const int part = blockIdx.y, grid = gridDim.y;
    const int n = (limit + 15) / 16 - 2;
    const int chunk = (n + grid - 1) / grid;
    const int lo = min(n, part * chunk), hi = min(n, lo + chunk);
    constexpr int BinBits = 9;
    const int shift = max(0, 32 - BinBits - __clz(max(1, a.physical - 1)));
    auto read = [&](int i) {
        unsigned p = __ldg(pages + i);
        return p < unsigned(a.physical) ? p : 0u;
    };
    // Probe the same two runs in every warp. A local mapping skips
    // the histogram. A wrong locality prediction only changes the order.
    int p0 = read(lane), p1 = read((n >> 1) + lane);
    bool near = __all_sync(Full, max(abs(p0 - __shfl_sync(Full, p0, 0)),
                                     abs(p1 - __shfl_sync(Full, p1, 0))) < (a.physical >> 7));
    if (__builtin_ppu_to_uniform_b32(near)) {
        int end = hi + (part + 1 == grid ? 2 : 0);
        for (int i = lo + t; i < end; i += Threads) {
            int slot = i - lo;
            seq[slot % Warps][slot / Warps] = read(i);
            logical[(slot % Warps) * Steps + slot / Warps] = i;
        }
        __syncthreads();
        return (hi - lo) * 16 + (part + 1 == grid ? limit - n * 16 : 0);
    }
    unsigned *scan = hist + Threads, *bounds = scan + Threads / 32;
    hist[t] = 0;
    if (t < 3) bounds[t] = t == 0 ? lo : t == 1 ? hi : 0;
    __syncthreads();
    // Retain the page numbers across the histogram scan. This storage
    // is dead before the first AIU request and its MMA fragments go live.
    constexpr int Items = 16384 / Threads;
    unsigned pages_in_lane[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        int i = t + j * Threads;
        unsigned p = read(min(i, n - 1));
        pages_in_lane[j] = p;
        if (i < n) atomicAdd(hist + (p >> shift), 1u);
    }
    __syncthreads();
    // Rounding both ends up to bin boundaries adds at most one bin.
    // Preserve two slots for the causal tail of the last partition.
    unsigned count = hist[t], end = count;
    if (count + chunk + 2 > N) atomicOr(bounds + 2, 1u);
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        unsigned v = __shfl_up_sync(Full, end, d);
        if (lane >= d) end += v;
    }
    if (lane == 31) scan[warp] = end;
    __syncthreads();
    if (t < 32) {
        unsigned v = t < Threads / 32 ? scan[t] : 0, sum = v;
#pragma unroll
        for (int d = 1; d < Threads / 32; d *= 2) {
            unsigned other = __shfl_up_sync(Full, sum, d);
            if (lane >= d) sum += other;
        }
        if (t < Threads / 32) scan[t] = sum - v;
    }
    __syncthreads();
    end += scan[warp];
    unsigned begin = end - count;
    if (begin < lo && end > lo) bounds[0] = end;
    if (begin < hi && end > hi) bounds[1] = end;
    // Out-of-range bins keep a counter above the largest logical page.
    hist[t] = begin >= lo && begin < hi ? begin : 65536u;
    __syncthreads();
    bool skew = __builtin_ppu_to_uniform_b32(bounds[2]);
    int first = skew ? lo : __builtin_ppu_to_uniform_b32(bounds[0]);
    int size = (skew ? hi : int(__builtin_ppu_to_uniform_b32(bounds[1]))) - first;
    auto publish = [&](int dst, unsigned p, int i) {
        seq[dst % Warps][dst / Warps] = p;
        logical[(dst % Warps) * Steps + dst / Warps] = i;
    };
    if (skew) {
        for (int i = lo + t; i < hi; i += Threads) publish(i - lo, read(i), i);
    } else {
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            int i = t + j * Threads;
            unsigned p = pages_in_lane[j];
            if (i < n) {
                unsigned dst = atomicAdd(hist + (p >> shift), 1u) - first;
                if (dst < N) publish(dst, p, i);
            }
        }
    }
    if (part + 1 == grid && t < 2) publish(size + t, read(n + t), n + t);
    __syncthreads();
    return size * 16 + (part + 1 == grid ? limit - n * 16 : 0);
}

// Scatter scores back to their logical slots. Multi-warp grids share
// the floor from Q preparation. A lone warp keeps the local 512-key cutoff.
template <int Steps, int Warps = 1, int Rows = 0, bool Prefetch = false, bool RegisterMap = false>
__global__ __maxnreg__(128) void sorted_gemv(Args a) {
    static_assert(Rows == 0 || (Warps == 2 && (Rows == 1 || Rows == 2)));
    static_assert(!Prefetch || Rows);
    constexpr bool Estimate = Warps > 1;
    constexpr int Width = Warps == 2 && Rows != 2 && Steps >= 32 ? 1024 : 512;
    static_assert(Steps * Warps * 16 % Width == 0);
    static_assert((Steps * Warps) % 32 == 0);
    __shared__ Page tiles[Warps];
    alignas(16) __shared__ float scores[Rows == 2 ? 2 : 1][Warps * Steps * 16];
    alignas(16) __shared__ unsigned seq[Warps][Steps];
    int l = threadIdx.x & 31, b = Estimate ? blockIdx.x : blockIdx.y;
    int w = __builtin_ppu_to_uniform_b32(threadIdx.x / 32);
    auto &tile = tiles[w];
    int start = (Estimate ? blockIdx.y : blockIdx.x) * Steps * Warps;
    int limit = (a.start + (Rows == 2 ? 1 : 0)) / 4;
    int n = min(Steps * Warps * 16, limit - start * 16);
    if (n <= 0) return;
    int pages = ((n + 15) / 16 + Warps - 1 - w) / Warps;
    constexpr int Bits = Warps == 1 ? 7 : 10;
    if constexpr (Warps == 1) {
        PageMap<Steps, true> map;
        map.load(a, b, start, (limit - 1) / 16, 1);
        map.publish(seq[0], l);
    } else {
        group_pages<Warps * 32, 6>(a, b, start, (limit - 1) / 16, seq,
                                    reinterpret_cast<unsigned *>(scores));
    }
    // For very large page pools, take the two map words per lane out
    // of shared memory before the stream of AIU requests starts.
    static_assert(!RegisterMap || (Steps == 64 && Rows == 1));
    unsigned page0 = 0, page1 = 0;
    if constexpr (RegisterMap) {
        page0 = seq[w][l];
        page1 = seq[w][l + 32];
    }
    auto read = [&](int k) {
        if constexpr (RegisterMap)
            return __builtin_ppu_to_uniform_b32(__shfl_sync(Full, k < 32 ? page0 : page1, k & 31));
        return __builtin_ppu_to_uniform_b32(seq[w][k]);
    };
    auto address = [&](int k) { return a.cache + int64_t(read(k) >> Bits) * a.pitch; };
    if (pages) tile.template issue<true>(address(0));
    Scan panel;
    int first = Rows == 2 ? 2 * b : b;
    auto p = a.query(first + (Rows == 2 ? min(l / 4, 1) : 0));
    panel.load(p, __uint_as_float(p[200]));
    bool good = true;
    auto scan = [&](auto folded) {
#pragma unroll 1
        for (int k = 0; k < pages; k++) {
            unsigned slot = read(k) & ((1u << Bits) - 1);
            auto next = k + 1 < pages ? address(k + 1) : nullptr;
            if constexpr (Prefetch) {
                if (!(k & 1) && k + 2 < pages) __ppu_prefetch_LLC(const_cast<Byte *>(address(k + 2)));
            }
            __pipeline_wait_prior(0);
            bool ok;
            Vec val = panel.project<true, decltype(folded)::value>(tile, ok, next);
            good &= ok;
            if (l < (Rows == 2 ? 8 : 4))
                *reinterpret_cast<Vec *>(scores[l / 4] + slot * 16 + (l % 4) * 4) = val;
        }
    };
    bool folded = panel.restore != 0.f;
    if constexpr (Rows == 2) folded = __builtin_ppu_to_uniform_b32(__all_sync(Full, folded));
    if (folded)
        scan(std::true_type{});
    else
        scan(std::false_type{});
    __syncthreads();
    if (!__all_sync(Full, good)) {
        if (limit > 65536) {
            if (l < (Rows == 2 ? 2 : 1)) atomicOr(a.query(first + l) + 203, 1u);
            return;
        }
        if (l < (Rows == 2 ? 2 : 1)) {
            int hi = (start + (n - 1) / 16) / 256;
            unsigned regions = (2u << hi) - (1u << (start / 256));
            atomicOr(a.query(first + l) + 203, regions << 2);
        }
    }
    if constexpr (Rows) {
        // One row stripes the scores across both warps. For two rows each
        // warp owns one query after the common walk. No other warp needs
        // the slot once the logical scatter above has completed.
        const int q = Rows == 2 ? w : 0;
        const int row = first + q;
        auto meta = a.query(row);
        auto dst = a.entries(row);
        float scale = meta[200] ? __uint_as_float(meta[200]) : 1.f;
        float cut = raw_score(meta[202]);
        n = min(n, (a.start + q) / 4 - start * 16);
        constexpr int Stride = Rows == 2 ? Width : Warps * Width;
#pragma unroll 1
        for (int offset = Rows == 2 ? 0 : w * Width; offset < n; offset += Stride) {
            // A single bit per score survives the reservation. Reload
            // only set bits from shared memory instead of selecting among
            // 32 live values or rereading the physical K page.
            unsigned mask = 0;
            auto tile_scores = scores[q] + offset;
            int count = min(n - offset, Width);
#pragma unroll
            for (int i = 0; i < Width / 128; ++i) {
                int ix = 128 * i + 4 * l;
                Vec v = ix < count ? *reinterpret_cast<Vec *>(tile_scores + ix) : Vec{};
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    mask |= unsigned(ix + j < count && v[j] * scale > cut) << (4 * i + j);
            }
            unsigned at = mask ? atomicAdd(meta + 201, __popc(mask)) : 0;
            while (mask) {
                int bit = __ffs(mask) - 1;
                mask &= mask - 1;
                int ix = (bit / 4) * 128 + 4 * l + bit % 4;
                if (at < unsigned(a.capacity))
                    dst[at] = make_uint2(ordered(tile_scores[ix] * scale), start * 16 + offset + ix);
                ++at;
            }
        }
        return;
    }
    auto tmp = scores[0];
    float scale = panel.restore == 0.f ? 1.f : panel.restore;
#pragma unroll 1
    for (int offset = w * Width; offset < n; offset += Warps * Width) {
        float v[Width / 32];
        int count = min(n - offset, Width);
#pragma unroll
        for (int i = 0; i < Width / 32; i++)
            v[i] = i * 32 + l < count ? tmp[offset + i * 32 + l] * scale : 0.f;
        filter<Width, Estimate, Warps == 2 && Rows == 0>(a, b, start * 16 + offset, count, v);
    }
}

// Each producer refills its page while issuing FP4 expansion and FP8
// dots. All warps in the CTA share the physical/logical request map.
// Barriers 0/1 publish the two score planes. A queued producer only
// waits for the consumer on its own pair of release barriers (2..15).
template <int Stages, bool Sort, int Bits = 0, int P = 7, bool Queued = false, bool Compact = false>
__global__ __maxnreg__(128) void pipeline(Args a) {
    constexpr int Steps = 4, Width = Steps * P * 16, Threads = 32 * (P + 1);
    constexpr int Pages = Stages * Steps, N = P * Pages;
    constexpr bool Group = Bits != 0, Wide = N > 1024 && !Compact, Partition = Bits == 9;
    static_assert(P < 32 && (Group ? Sort : Pages <= 128 && !Wide));
    static_assert(!Queued || (Group && !Partition && P == 7 && Steps == 4));
    static_assert(!Compact || (Queued && N <= 2048));
    constexpr int SlotBits = Compact ? 11 : 10;
    __shared__ Page raw[P];
    __shared__ Vec ring[2][P][Steps][32];
    // The scan and the compactor share an immutable physical/logical map.
    // Finish the map in the idle ring before loading Q. The map stays
    // immutable until the last consumer has restored the logical IDs.
    alignas(16) __shared__ unsigned seq[Sort ? P : 1][Sort ? Stages * Steps : 1];
    __shared__ unsigned short logical[Wide ? N : 1];
    __shared__ unsigned bits[2][P][32];
    int w = __builtin_ppu_to_uniform_b32(threadIdx.x / 32), l = threadIdx.x & 31;
    int b = Group ? blockIdx.x : blockIdx.y;
    // Q preparation estimates the cutoff. Every CTA scans from its first page.
    int base = (Group ? blockIdx.y : blockIdx.x) * (Width * Stages);
    int limit = (a.start + a.queries - 1) / 4;
    int first = b * a.queries;
    int visible = limit;
    if constexpr (Partition) {
        static_assert(sizeof(ring) >= (Threads + Threads / 32 + 3) * sizeof(unsigned));
        base = 0;
        limit = partition_pages(a, b, limit, seq, reinterpret_cast<unsigned *>(ring), logical);
    } else if constexpr (Group) {
        static_assert(sizeof(ring) >= (1 << Bits) * sizeof(unsigned));
        group_pages<Threads, Bits, Compact>(a, b, base / 16, (limit - 1) / 16, seq,
                                  reinterpret_cast<unsigned *>(ring), logical);
    }
    int stages = min(Stages, (limit - base + Width - 1) / Width);
    if (__builtin_ppu_to_uniform_b32(w < P)) {
        auto &tile = raw[w];
        int h = l / 4, j = l % 4;
        int start = base / 16 + w;
        PageMap<Group ? 32 : Pages, Sort && !Group> map;
        if constexpr (!Group) map.load(a, b, start, (limit - 1) / 16, P);
        int iters = min(stages * Steps, max(0, (limit - 16 * start + 16 * P - 1) / (16 * P)));
        if constexpr (Sort && !Group) map.publish(seq[w], l);
        auto address = [&](int k) {
            if constexpr (Sort) {
                unsigned word = __builtin_ppu_to_uniform_b32(seq[w][k]);
                return a.cache + int64_t(word >> (Wide ? 0 : Group ? SlotBits : 7)) * a.pitch;
            } else {
                return map.get(a, k);
            }
        };
        if (iters) tile.template issue<true>(address(0));
        auto packed = a.query(first + min(h, a.queries - 1));
        unsigned bound = packed[202];
        float cut = raw_score(bound);
        int n = h < a.queries ? (a.start + h) / 4 : 0;
        if constexpr (Partition) {
            if (n)
                n = limit - (blockIdx.y + 1 == gridDim.y ? visible - n : 0);
        }
        if (!n) cut = __uint_as_float(0x7f800000);
        bool good = true;
        Scan panel;
        panel.load(packed, __uint_as_float(packed[200]));
        // The folded scale is a power of two. Compare in dot-product
        // units and restore only the candidates copied by the consumer.
        if (panel.restore != 0.f) cut *= __frcp_rn(panel.restore);
        auto scan = [&](auto folded) {
            // The transpose in group_pages stripes adjacent requests over
            // producers. Fetch one vector of requests per stage, keeping
            // the next four addresses independent of the current MMA.
            U4 current{};
            if constexpr (Queued) current = *reinterpret_cast<const U4 *>(seq[w]);
#pragma unroll 1
            for (int step = 0; step < stages; step++) {
                int ping = step & 1;
                unsigned hits = 0, dirty = 0;
                U4 ahead{};
                if constexpr (Queued) {
                    auto ptr = seq[w] + step * Steps;
                    ahead = *reinterpret_cast<const U4 *>(ptr + (step + 1 < stages ? Steps : 0));
                }
                auto request = [&](int i) {
                    if constexpr (Queued) {
                        unsigned page = __builtin_ppu_to_uniform_b32(i < Steps ? current[i & 3] : ahead[i & 3]);
                        return a.cache + int64_t(page >> (Wide ? 0 : SlotBits)) * a.pitch;
                    } else {
                        return address(step * Steps + i);
                    }
                };
                // A full stage also refills the first page of its successor.
                // A tail can have zero pages in some warps, but it still
                // participates in both the release and publish barriers.
                auto wait_free = [&]() {
                    if constexpr (Queued)
                        __ppu_barrier_sync(2 + ping + 2 * w, 64, 0);
                    else
                        __ppu_barrier_sync(2 + ping, Threads, 0);
                };
                auto project = [&](int i, const Byte *next, auto full) {
                    __pipeline_wait_prior(0);
                    bool ok;
                    Vec value = panel.project<true, decltype(folded)::value, Group, decltype(full)::value>(
                        tile, ok, next);
                    if constexpr (Queued)
                        dirty |= unsigned(!ok) << i;
                    else
                        good &= ok;
                    unsigned mask = 0;
#pragma unroll
                    for (int m = 0; m < 4; m++) mask |= unsigned(value[m] > cut) << m;
                    if (!i && step >= 2) wait_free();
                    ring[ping][w][i][l] = value;
                    hits |= mask << (4 * i);
                };
                if (Queued && (step + 1) * Steps < iters) {
                    // Hint every second page while the AIU refills the
                    // intervening page. The last hint uses the next stage.
#pragma unroll
                    for (int i = 0; i < Steps; ++i) {
                        if (!(i & 1)) __ppu_prefetch_LLC(const_cast<Byte *>(request(i + 2)));
                        project(i, request(i + 1), std::true_type{});
                    }
                } else {
                    if (step >= 2 && step * Steps >= iters) wait_free();
#pragma unroll
                    for (int i = 0; i < Steps; i++) {
                        int k = step * Steps + i;
                        if (k >= iters) break;
                        auto next = k + 1 < iters ? request(i + 1) : nullptr;
                        if constexpr (Partition || (P == 15 && Stages == 67)) {
                            if (k + 2 < iters) __ppu_prefetch_LLC(const_cast<Byte *>(request(i + 2)));
                        }
                        project(i, next, std::false_type{});
                    }
                }
                if constexpr (Queued) current = ahead;

                int at = base + (step * Steps * P + w) * 16 + j * 4;
                // The earliest query can trail the final query by two keys.
                if (base + (step + 1) * Width + 2 >= limit) {
#pragma unroll
                    for (int i = 0; i < Steps * 4; i++)
                        if (at + i / 4 * P * 16 + i % 4 >= n) hits &= ~(1u << i);
                }
                // Carry four scale checks in the unused half of the hit
                // word. No producer ballot or extra shared store.
                bits[ping][w][l] = hits | (dirty << 16);
                __ppu_barrier_arrive(ping, Threads, 1);
            }
        };
        // A single exceptional row requires the original per-group scales.
        // All lanes must agree before entering a loop with warp collectives.
        if (__builtin_ppu_to_uniform_b32(__all_sync(Full, panel.restore != 0.f)))
            scan(std::true_type{});
        else
            scan(std::false_type{});
        good = __all_sync(Full, good);
        if (!good && j == 0 && h < a.queries) {
            // Mark the logical region only after draining the producer.
            // Within 256K there are at most 16 regions of 256 pages.
            unsigned flags = 1;
            if constexpr (!Partition && P == 7) {
                if (limit <= 65536) {
                    int lo = base / 4096;
                    int hi = (min(limit, base + Stages * Width) - 1) / 4096;
                    flags = ((2u << hi) - (1u << lo)) << 2;
                }
            }
            atomicOr(a.query(first + h) + 203, flags);
        }
    } else {
        int g = l / 4, j = l & 3, row = first + min(a.queries - 1, g);
        auto p = a.query(row);
        auto out = a.entries(row);
        float restore = p[200] ? __uint_as_float(p[200]) : 1.f;
#pragma unroll 1
        for (int step = 0; step < stages; step++) {
            int ping = step & 1;
            __ppu_barrier_sync(ping, Threads, 0);
            // Each producer contributes sixteen bits. Pair them before
            // the atomic so the seven-producer consumer keeps four words
            // in registers and does not reread the individual hit masks.
            constexpr int PerMask = Queued ? 2 : 1;
            unsigned masks[Queued ? (P + 1) / 2 : 1];
            unsigned active = 0, count = 0, dirty = 0;
#pragma unroll
            for (int k = 0; k < P; k += PerMask) {
                unsigned m = bits[ping][k][l];
                if constexpr (Queued) {
                    dirty |= (m >> 16) << (k * Steps);
                    m &= 0xffffu;
                    if (k + 1 < P) {
                        unsigned hi = bits[ping][k + 1][l];
                        dirty |= (hi >> 16) << ((k + 1) * Steps);
                        m |= hi << 16;
                    }
                    masks[k / 2] = m;
                }
                active |= unsigned(m != 0) << (k / PerMask);
                count += __popc(m);
            }
            // Reserve once per four-lane query. Each lane keeps its own
            // increasing run, including an empty run at the causal tail.
            unsigned end = count;
#pragma unroll
            for (int d = 1; d <= 2; d *= 2) {
                unsigned add = __shfl_up_sync(Full, end, d, 4);
                if (j >= d) end += add;
            }
            unsigned dst = j == 3 && end ? atomicAdd(p + 201, end) : 0;
            unsigned slot = __shfl_sync(Full, dst, 3, 4) + end - count;
            while (active) {
                int group = __ffs(active) - 1;
                active &= active - 1;
                unsigned mask = 0;
                if constexpr (Queued) {
#pragma unroll
                    for (int k = 0; k < (P + 1) / 2; ++k)
                        if (k == group) mask = masks[k];
                } else {
                    mask = bits[ping][group][l];
                }
                while (mask) {
                    int bit = __ffs(mask) - 1;
                    mask &= mask - 1;
                    int producer = Queued ? group * 2 + (bit >> 4) : group;
                    int at = base + (Group ? 0 : producer * 16) + j * 4;
                    int i = bit & 15;
                    auto v = reinterpret_cast<float *>(&ring[ping][producer][i / 4][l]);
                    float score = v[i % 4] * restore;
                    int page = step * Steps + i / 4;
                    if constexpr (Wide)
                        page = logical[producer * Pages + page];
                    else if constexpr (Group)
                        page = seq[producer][page] & ((1u << SlotBits) - 1);
                    else if constexpr (Sort)
                        page = seq[producer][page] & 127;
                    if (slot < unsigned(a.capacity))
                        out[slot] = make_uint2(ordered(score), at + page * (Group ? 16 : P * 16) + i % 4);
                    slot++;
                }
            }
            if (step + 2 < stages) {
                if constexpr (Queued) {
#pragma unroll
                    for (int k = 0; k < P; k++)
                        __ppu_barrier_arrive(2 + ping + 2 * k, 64, 1);
                } else {
                    __ppu_barrier_arrive(2 + ping, Threads, 1);
                }
            }
            if constexpr (Queued) {
                // Combine the 7 x 4 page checks from all lanes, including
                // lanes without a query. Only exceptional pages need a
                // second lookup in the immutable logical slot map.
                if (__any_sync(Full, dirty != 0)) {
#pragma unroll
                    for (int d = 16; d; d >>= 1) dirty |= __shfl_xor_sync(Full, dirty, d);
                    if (l < a.queries) {
                        // One slot per exceptional page. The merge consumes
                        // this prefix before writing the final 511 IDs.
                        // Reserve even on overflow so repair sees the count.
                        unsigned slot = atomicAdd(a.query(first + l) + 203, 4u * __popc(dirty)) >> 2;
                        while (dirty && slot < MaxRepairPages) {
                            int k = __ffs(dirty) - 1;
                            dirty &= dirty - 1;
                            int owner = k / Steps, at = step * Steps + k % Steps;
                            int id = Wide ? logical[owner * Pages + at] : seq[owner][at] & ((1u << SlotBits) - 1);
                            a.dst(first + l)[slot++] = base / 16 + id;
                        }
                    }
                }
            }
        }
    }
}

DG_DECODE_DEVICE int bucket(unsigned key, float scale) {
    return int(fminf(255.f, fmaxf(0.f, fmaf(raw_score(key), scale, 24.f))));
}

// Sort two IDs per lane. Only distances >= warpSize use shared memory.
DG_DECODE_DEVICE void scatter(Local &m, int *dst, int lane) {
    unsigned x = m.ids[lane], y = lane < 255 ? m.ids[lane + 256] : ~0u;
#pragma unroll
    for (int span = 2; span <= 512; span *= 2) {
#pragma unroll
        for (int d = span / 2; d; d >>= 1) {
            if (d == 256) {
                unsigned tmp = x;
                x = min(x, y);
                y = max(tmp, y);
            } else {
                unsigned a, b;
                if (d >= 32) {
                    m.exchange[lane] = x;
                    m.exchange[lane + 256] = y;
                    __syncthreads();
                    a = m.exchange[lane ^ d];
                    b = m.exchange[(lane ^ d) + 256];
                    __syncthreads();
                } else {
                    a = __shfl_xor_sync(Full, x, d);
                    b = __shfl_xor_sync(Full, y, d);
                }
                bool low = ((lane & span) != 0) == ((lane & d) != 0);
                x = low ? min(x, a) : max(x, a);
                y = (low != (span == 256)) ? min(y, b) : max(y, b);
            }
        }
    }
    dst[lane] = x;
    if (lane < 255) dst[lane + 256] = y;
}

// Up to 65536 logical keys fit in an 8 KiB CTA map. Swizzle the
// eight words owned by each lane across the shared memory banks.
DG_DECODE_DEVICE void mark_block(unsigned *bits, unsigned id) {
    unsigned j = id >> 5;
    atomicOr(bits + (j ^ ((j >> 3) & 7)), 1u << (id & 31));
}

// A disjoint range of 256 logical blocks per thread. The scan and
// low-to-high bit extraction emit the same order as sorting 511 IDs.
DG_DECODE_DEVICE void emit_map(unsigned *bits, unsigned *exchange, int *dst, int t) {
    unsigned part[8], sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        part[i] = bits[t * 8 + (i ^ (t & 7))];
        sum += __popc(part[i]);
    }
    unsigned scan = sum, lane = t % 32;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        unsigned x = __shfl_up_sync(Full, scan, d);
        if (lane >= d) scan += x;
    }
    if (lane == 31) exchange[t / 32] = scan;
    __syncthreads();
    unsigned offset = scan - sum;
#pragma unroll
    for (int w = 0; w < 8; ++w)
        if (w < t / 32) offset += exchange[w];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned x = part[i];
        while (x) {
            dst[offset++] = t * 256 + i * 32 + __ffs(x) - 1;
            x &= x - 1;
        }
    }
}

// The slot number, not the arrival order of two CTAs, breaks a tie.
template <bool Short = false, bool Direct = false, bool Bitmap = false>
DG_DECODE_DEVICE void resolve(Args a, int row, Local &m, int t, unsigned *bits = nullptr) {
    static_assert(!Bitmap || (!Short && !Direct));
    int count = m.equal;
    if constexpr (Direct && Short) {
        // Up to four K32 reductions fit in one warp. Use the same
        // scalar dot and (score, -ID) order as the larger boundary.
        if (count <= 4) {
            if (t < 32) {
                int i = t / 8;
                unsigned id = m.edge[min(i, count - 1)];
                auto p = a.page(row / a.queries, id / 16) + (id % 16) * Pack;
                Query q;
                q.load(a.query(row));
                unsigned key = q.score<true>(p, m.lut), rank = 0;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    unsigned peer = __shfl_sync(Full, key, j * 8);
                    unsigned slot = __shfl_sync(Full, id, j * 8);
                    rank += j < count && (peer > key || (peer == key && slot < id));
                }
                if (!(t & 7) && i < count && rank < m.need) a.dst(row)[Keep - m.need + rank] = id;
            }
            return;
        }
    }
    if ((t >> 5) * 4 < count) {
        Query q;
        q.load(a.query(row));
        for (int i = t / 8; i < ((count + 3) & ~3); i += blockDim.x / 8) {
            unsigned id = m.edge[min(i, count - 1)];
            auto p = a.page(row / a.queries, id / 16) + (id % 16) * Pack;
            unsigned v = q.score<Direct>(p, m.lut);
            if (!(t & 7) && i < count) m.ordered_keys[i] = v;
        }
    }
    __syncthreads();
    if constexpr (Short) {
        // Four lanes share the rank comparisons for one boundary key.
        // Round to full warps for the butterfly exchange.
        if ((t / 32) * 8 < count) {
            int i = min(t / 4, count - 1);
            unsigned key = m.ordered_keys[i], id = m.edge[i], rank = 0;
#pragma unroll 4
            for (int j = t % 4; j < count; j += 4)
                rank += m.ordered_keys[j] > key || (m.ordered_keys[j] == key && m.edge[j] < id);
            rank += __shfl_xor_sync(Full, rank, 1);
            rank += __shfl_xor_sync(Full, rank, 2);
            if (!(t & 3) && t / 4 < count && rank < m.need) {
                if constexpr (Direct)
                    a.dst(row)[Keep - m.need + rank] = id;
                else
                    m.ids[Keep - m.need + rank] = id;
            }
        }
    } else if (t < count) {
        unsigned key = m.ordered_keys[t], id = m.edge[t], rank = 0;
#pragma unroll 4
        for (int j = 0; j < count; ++j) rank += m.ordered_keys[j] > key || (m.ordered_keys[j] == key && m.edge[j] < id);
        if (rank < m.need) {
            if constexpr (Direct)
                a.dst(row)[Keep - m.need + rank] = id;
            else if constexpr (Bitmap)
                mark_block(bits, id);
            else
                m.ids[Keep - m.need + rank] = id;
        }
    }
    if constexpr (!Direct) __syncthreads();
}

DG_DECODE_DEVICE float bin_factor(const unsigned *p, int limit) {
    // Sparse or empty samples can leave the cutoff in the clamped tail.
    if (int(p[202]) < 0) return limit < 8191 ? 224.f : 384.f;
    return limit < 8191 ? 896.f : 1024.f;
}

// A single out-of-range exponent makes the MMA projection unsafe for
// that page only. Recompute its keys with the original K32 scales, keeping
// the same bin coordinates as the rest of the query. All lanes take part.
DG_DECODE_DEVICE void fix_page(Args a, int first, const Byte *key, int start, float center, bool folded) {
    int lane = threadIdx.x & 31;
    unsigned e = *reinterpret_cast<const unsigned *>(key + (lane / 2) * Pack + 128 + (lane % 2) * 4);
    if (__any_sync(Full, __vsetgtu4(0x68686868u, e) | __vsetgtu4(e, 0x96969696u))) {
        if (lane < a.queries) atomicOr(a.query(first + lane) + 203, 1u);
        return;
    }
    for (int base = 0; base < a.queries; base += 4) {
        int query = base + lane / 8;
        int row = first + min(query, a.queries - 1);
        auto p = a.query(row);
        float factor = folded ? bin_factor(p, (a.start + a.queries - 1) / 4) : 768.f;
        float slope = fabsf(__uint_as_float(p[202])) * factor;
        float bias = 128.f - center * factor;
        Query q;
        q.load(p);
#pragma unroll 1
        for (int j = 0; j < 16; ++j) {
            float score = raw_score(q.score<true>(key + j * Pack, nullptr));
            float scaled = fmaf(score, slope, bias);
            if (!(lane & 7) && query < a.queries)
                reinterpret_cast<Byte *>(a.entries(row))[start + j] = Byte(fmaxf(1.f, fminf(254.f, scaled)));
        }
    }
}

// The 2048-byte case uses 511 output words and one spare metadata word.
// For larger rows store one-byte bins in the existing candidate storage.
// These bins only restrict the set sent to scalar K32 boundary resolution.
// Short Q1 scans can overlap Q pooling with the first page transfer.
// A zero word is reserved for an unsafe page in the pooled variant.
template <int Steps, bool Normalize = false, bool Half = false, bool Pool = false, int Warps = Pool ? 4 : 1,
          bool Refill = false, bool Prefetch = false>
__global__ __maxnreg__(Refill && !Normalize ? 136 : 128) void write_bins(Args a) {
    // A long multi-query walk reuses one 2176-byte page per warp.
    // Keep ping-pong storage for the short and CTA-pooled schedules.
    constexpr bool Group = Refill && Warps == 2;
    static_assert(!Refill || (!Pool && !Half && (Warps == 1 || Group)));
    static_assert(!Prefetch || Refill);
    constexpr int D = Refill ? 1 : 2;
    static_assert(Steps <= 32);
    constexpr bool Share = Warps > 4;
    static_assert(!Share || (Steps == 1 && Normalize && !Half && Pool));
    __shared__ Page pages[Warps][Share ? 1 : D];
    __shared__ __align__(16) unsigned shared_q[Pool ? QWords : 1];
    int w = __builtin_ppu_to_uniform_b32(threadIdx.x / 32), l = threadIdx.x % 32;
    int h = l / 4, j = l % 4, b = blockIdx.y;
    auto &tile = pages[w];
    int limit = (a.start + a.queries - 1) / 4;
    int start = (blockIdx.x * Warps + w) * Steps;
    int last = (limit - 1) / 16;
    int iters = min(Steps, last + 1 - start);
    int first = b * a.queries;
    int row = first + min(h, a.queries - 1);
    // A grouped walk keeps the low ten bits for the original page.
    // The byte keys and any K32 repairs must use that same logical slot.
    __shared__ unsigned seq[Group ? Warps : 1][Group ? Steps : 1];
    __shared__ unsigned histogram[Group ? 32 : 1];
    int base = start - w * Steps;
    unsigned id = 0;
    if constexpr (Group) {
        iters = min(Steps, (last - base + Warps - w) / Warps);
        group_pages<Warps * 32, 5>(a, b, base, last, seq, histogram);
    } else {
        id = __ldg(a.pages + int64_t(b) * a.stride + min(start + (Share ? 0 : l), last));
        // Validate the whole warp's request list once, before sharing IDs.
        if constexpr (Refill && Steps > 8)
            if (id >= unsigned(a.physical)) id = 0;
    }
    auto logical = [&](int k) {
        if constexpr (Group) return base + int(seq[w][k] & 1023);
        return start + k;
    };
    auto address = [&](int k) {
        if constexpr (Group) {
            unsigned ix = __builtin_ppu_to_uniform_b32(seq[w][k]);
            return a.cache + a.pitch * int64_t(ix >> 10);
        }
        unsigned ix = Share ? __builtin_ppu_to_uniform_b32(id) : __shfl_sync(Full, id, k);
        if constexpr (Refill) ix = __builtin_ppu_to_uniform_b32(ix);
        if constexpr (Refill && Steps > 8) return a.cache + a.pitch * int64_t(ix);
        return a.cache + a.pitch * int64_t(ix < unsigned(a.physical) ? ix : 0u);
    };
    if (iters > 0) tile[0].template issue<true>(address(0));
    auto p = a.query(row);
    if constexpr (Pool) {
        if (!Share || threadIdx.x < 128) pool_pair<Normalize, false, Share>(a, b, shared_q);
        __syncthreads();
        if (!blockIdx.x) {
            // Only one CTA publishes Q for the exact K32 recheck. Keep
            // the word borrowed by the last packed bin free of races.
            int t = threadIdx.x;
            if (!Share || t < 128) p[t] = shared_q[t];
            if (t < 8) p[128 + t] = shared_q[128 + t];
            if (!t) {
                a.positions[b] = a.start;
                p[203] = 0;
                if constexpr (!Half) p[201] = 0;
                if constexpr (Normalize) p[202] = 0;
            }
        }
        p = shared_q;
    }
    Scan panel;
    panel.load(p, __uint_as_float(p[200]));
    // Normalized refill walks always own a candidate arena. Address the
    // whole request from one uniform base instead of keeping a 64-bit
    // output pointer per lane across the MMA loop.
    constexpr bool RequestBase = Refill && Normalize;
    auto dst = RequestBase ? reinterpret_cast<unsigned *>(a.entries(first))
                           : a.capacity ? reinterpret_cast<unsigned *>(a.entries(row))
                                        : reinterpret_cast<unsigned *>(a.dst(row));
    int word_offset = RequestBase ? h * (2 * a.capacity) : 0;
    // Position the dense part of the histogram around the expected
    // cutoff. Errors in this hint change work, never the causal mask.
    float slope = limit <= 2048 ? 512.f : limit <= 4096 ? 384.f : 256.f;
    float center = limit <= 1536    ? 0.f
                   : limit <= 3072  ? .5f
                   : limit <= 6144  ? .75f
                   : limit <= 12288 ? 1.f
                   : limit <= 24576 ? 1.25f
                                    : 1.5f;
    if constexpr (Normalize) {
        // Interpolate between 8K, 16K and 32K keys. The norm is
        // positive and shared by every key in this query.
        center = limit <= 16384 ? 1.09375f + (limit - 8192) * (.234375f / 8192)
                                : 1.328125f + (limit - 16384) * (.203125f / 16384);
        slope = (Share ? 3072.f : 768.f) * fabsf(__uint_as_float(p[202]));
    }
    if constexpr (Half) {
        // Interpolate the normalized 511th score between 2K and 4K
        // keys. Saturation may cause a replay, never a truncated list.
        float u = (limit - 2048) * (1.f / 2048);
        center = .48f + u * (.47f - u * .1375f);
        slope = 104.f * __uint_as_float(p[202]);
    } else if constexpr (Normalize) {
        if (limit < 8192) center = .8125f + (limit - 4096) * (.28125f / 4096);
    }
    auto refill_page = [&](int k) {
        if constexpr (Prefetch) {
            // Match the two-page lead of the grouped producer.
            if ((!Group || !(k & 1)) && k + 2 < iters)
                __ppu_prefetch_LLC(const_cast<Byte *>(address(k + 2)));
        }
        return k + 1 < iters ? address(k + 1) : nullptr;
    };
    bool folded = false;
    unsigned invalid = 0;
    if constexpr (RequestBase) {
        // One power-of-two factor per query. Restrict the exponent so
        // moving it into the bin slope keeps both products in range.
        // Mixed-scale warps use the original K32 path below.
        folded = panel.restore >= 0x1p-64f && panel.restore <= 0x1p64f;
        folded = __builtin_ppu_to_uniform_b32(__all_sync(Full, folded));
    }
    if (folded) {
        // A finer central window cuts the number of K32 comparisons.
        // Widen it if the sampled variance changes across the history.
        float factor = bin_factor(p, limit);
        float gain = fabsf(__uint_as_float(p[202])) * factor * panel.restore;
        float bias = 128.f - center * factor;
#pragma unroll 1
        for (int k = 0; k < iters; k++) {
            auto next = refill_page(k);
            __pipeline_wait_prior(0);
            bool ok;
            Vec v = panel.project<true, true>(tile[0], ok, next);
            invalid = (invalid << 1) | unsigned(!ok);
            if (h < a.queries) {
                unsigned digit[4];
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    float scaled = fmaf(v[r], gain, bias);
                    digit[r] = unsigned(fmaxf(1.f, fminf(254.f, scaled)));
                }
                // Pack the four low bytes without changing truncation.
                unsigned lo = __byte_perm(digit[0], digit[1], 0x0040);
                unsigned hi = __byte_perm(digit[2], digit[3], 0x0040);
                unsigned val = __byte_perm(lo, hi, 0x5410);
                dst[word_offset + logical(k) * 4 + j] = val;
            }
        }
    } else {
#pragma unroll 1
        for (int k = 0; k < iters; k++) {
            bool ok;
            Vec v;
            if constexpr (Refill) {
                // Scan::project waits for both K and the scale word to leave
                // shared memory, then issues the next AIU copy before the MMAs.
                auto next = refill_page(k);
                __pipeline_wait_prior(0);
                v = panel.project(tile[0], ok, next);
            } else {
                if (k + 1 < iters) {
                    tile[(k + 1) % D].template issue<true>(address(k + 1));
                    __pipeline_wait_prior(1);
                } else {
                    __pipeline_wait_prior(0);
                }
                v = panel.project(tile[k % D], ok);
            }
            invalid = (invalid << 1) | unsigned(!ok);
            if (Share ? h == 0 : h < a.queries) {
                unsigned val = 0;
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    float x = v[r];
                    float scaled;
                    if constexpr (Half)
                        scaled = fmaf(x, slope, 8.f - center * 104.f);
                    else if constexpr (Share) {
                        // Finer bins near the estimated cutoff. Both tails
                        // retain an eighth of the central slope. A saturated
                        // cutoff still takes the ordinary exact replay.
                        float z = fmaf(x, slope, -center * 3072.f);
                        scaled = 128.f + fminf(88.f + z * .125f, fmaxf(-88.f + z * .125f, z));
                    } else if constexpr (Normalize)
                        scaled = fmaf(x, slope, 128.f - center * 768.f);
                    else
                        scaled = fmaf(x - center, slope, 128.f);
                    int bin = int(fmaxf(1.f, fminf(Half ? 15.f : 254.f, scaled)));
                    val |= unsigned(bin) << (8 * r);
                }
                int word = logical(k) * 4 + j;
                if constexpr (Half) {
                    auto high = __shfl_xor_sync(15u, val, 1, 4);
                    if (j & 1) continue;
                    val |= high << 4;
                    word /= 2;
                }
                if constexpr (Pool)
                    if (!ok) val = 0;
                if (!RequestBase && !a.capacity && word == Keep)
                    a.query(row)[Half ? 201 : 202] = val;
                else
                    dst[word_offset + word] = val;
            }
        }
    }
    if constexpr (RequestBase) {
        // Bit zero is the last visited page. Reduce masks across all lanes,
        // including the scale words assigned to inactive queries.
        if (!__all_sync(Full, invalid == 0)) {
#pragma unroll
            for (int d = 16; d; d >>= 1) invalid |= __shfl_xor_sync(Full, invalid, d);
            if (__popc(invalid) <= 2) {
                __syncwarp();
                while (invalid) {
                    int k = iters - __ffs(invalid);
                    invalid &= invalid - 1;
                    fix_page(a, first, address(k), logical(k) * 16, center, folded);
                }
            } else if (!j && h < a.queries) {
                atomicOr(a.query(first + h) + 203, 1u);
            }
        }
    } else if (invalid) {
        // The non-deferred projection voted on the scale range across
        // the whole warp. Restore the bad pages in their original bins.
        __syncwarp();
        while (invalid) {
            int page = iters - __ffs(invalid);
            invalid &= invalid - 1;
            auto key = address(page);
            for (int r = 0; r < a.queries; ++r) {
                auto packed = Pool ? shared_q : a.query(first + r);
                Query exact;
                exact.load(packed);
                float gain = slope;
                if constexpr (Normalize && !Pool)
                    gain = __uint_as_float(packed[202]) * (Half ? 104.f : 768.f);
#pragma unroll 1
                for (int k = 0; k < 16; k += 4) {
                    // The low nibbles hold keys 0..3, the high nibbles
                    // keys 4..7 in the same four bytes.
                    int item = k + l / 8;
                    int id = Half ? (item & 8) + ((item & 1) << 2) + ((item & 7) >> 1) : item;
                    float score = raw_score(exact.score<true>(key + id * Pack, nullptr));
                    float value;
                    if constexpr (Half) value = fmaf(score, gain, 8.f - center * 104.f);
                    else if constexpr (Share) {
                        float z = fmaf(score, gain, -center * 3072.f);
                        value = 128.f + fminf(88.f + z * .125f, fmaxf(-88.f + z * .125f, z));
                    } else if constexpr (Normalize) value = fmaf(score, gain, 128.f - center * 768.f);
                    else value = fmaf(score - center, gain, 128.f);
                    unsigned bin = unsigned(fmaxf(1.f, fminf(Half ? 15.f : 254.f, value)));
                    if constexpr (Half) bin |= __shfl_xor_sync(Full, bin, 8) << 4;
                    if (!(l & (Half ? 15 : 7))) {
                        int ix = (logical(page) * 16 + item) / (Half ? 2 : 1);
                        int row_id = first + r;
                        auto out = a.capacity ? reinterpret_cast<Byte *>(a.entries(row_id))
                                              : reinterpret_cast<Byte *>(a.dst(row_id));
                        if (!a.capacity && ix / 4 == Keep)
                            reinterpret_cast<Byte *>(a.query(row_id) + (Half ? 201 : 202))[ix & 3] = bin;
                        else
                            out[ix] = bin;
                    }
                }
            }
        }
    }
}

// Try a low histogram cutoff first. If it is too high to retain the
// neighbouring bin, retry with all keys in registers, without reloading K.
template <int NT, int Steps, bool Vector = false, bool Short = false, bool Share = false,
          bool Half = Short && Steps == 2, bool Tail = false>
__global__ void select_bins(Args a) {
    static_assert(NT >= 128 && Steps <= 32);
    static_assert(!Short || NT == 512);
    static_assert(!Half || (Short && Steps == 2));
    static_assert(!Tail || (Vector && !Short));
    __shared__ Local m;

    int row = blockIdx.x, t = threadIdx.x, l = t % 32, w = t / 32;
    auto packed = a.query(row);
    // The two exact exits are mutually exclusive. Use one replay buffer.
    __shared__ Merge replay;
    if (!Short && packed[203]) {
        if (!t) packed[202] = 0;
        return;
    }
    int n = (a.start + row % a.queries) / 4;
    auto src = a.capacity ? reinterpret_cast<const unsigned *>(a.entries(row))
                          : reinterpret_cast<const unsigned *>(a.dst(row));
    for (int j = t; j < 256; j += NT) m.bins[j] = 0;
    if (!t) m.tail = 0;
    init_table(m.lut, t);
    __syncthreads();

    unsigned v[Steps];
    unsigned bad = 0;
    if constexpr (Tail) {
        // Stripe vectors across the CTA. Only the last load can straddle
        // the causal end. The arena has a whole number of 16-byte records.
        static_assert(Steps % 4 == 0);
#pragma unroll
        for (int k = 0; k < Steps; k += 4) {
            const int offset = k * NT + 4 * t;
            U4 u{};
            if (k != Steps - 4 || offset * 4 < n) u = *reinterpret_cast<const U4 *>(src + offset);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                unsigned x = u[i];
                if (k == Steps - 4) {
                    const int count = min(4, max(0, n - (offset + i) * 4));
                    x &= count == 4 ? ~0u : (1u << (8 * count)) - 1;
                }
                v[k + i] = x;
            }
        }
    } else if constexpr (Vector) {
        // The plan guarantees aligned candidate storage and at most
        // four masked keys in the very last word, even for Q8.
        static_assert(Steps % 4 == 0);
#pragma unroll
        for (int k = 0; k < Steps; k += 4) {
            auto u = *reinterpret_cast<const U4 *>(src + w * Steps * 32 + k * 32 + l * 4);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                v[k + i] = u[i];
                if constexpr (Short) bad |= !u[i];
            }
        }
        if (t == NT - 1) {
            int rem = n - (NT * Steps * 4 - 4);
            v[Steps - 1] &= rem == 4 ? ~0u : ((1u << (rem * 8)) - 1);
        }
    } else {
#pragma unroll
        for (int k = 0; k < Steps; k++) {
            int col = (w * Steps + k) * 128 + l * 4;
            unsigned val = 0;
            if constexpr (Half) {
                if (col < n) {
                    unsigned both = !a.capacity && col / 8 == Keep ? packed[201] : src[col / 8];
                    val = (both >> (col & 4)) & 0x0f0f0f0fu;
                }
            } else if (col < n) {
                val = !a.capacity && col / 4 == Keep ? packed[202] : src[col / 4];
            }
            if (col + 4 > n) val &= col >= n ? 0u : ((1u << (8 * (n - col))) - 1);
            if constexpr (Short) bad |= col < n && !val;
            v[k] = val;
        }
    }
    if constexpr (Short) {
        // All readers must finish with the borrowed word before resetting
        // the stats, including when the last word contains masked columns.
        if (__syncthreads_or(bad || packed[203])) {
            if (!t) {
                packed[201] = packed[202] = 0;
                packed[203] = 1;
            }
            stream_exact(a, row, replay);
            return;
        }
        if (!t) packed[201] = 0;
    }
    // One mask can represent eight words. A vectorized 24K row
    // has twelve words per thread, so the last mask uses only four.
    constexpr int Groups = (Steps + 7) / 8;
    constexpr int Block = Steps < 8 ? Steps : 8;
    auto slot = [&](int group, int bit) {
        int k = group * Block + (bit & 7);
        if constexpr (Tail)
            return (k & ~3) * NT * 4 + t * 16 + (k & 3) * 4 + bit / 8;
        if constexpr (Vector)
            return w * Steps * 128 + (k & ~3) * 128 + l * 16 + (k & 3) * 4 + bit / 8;
        else
            return (w * Steps + k) * 128 + l * 4 + bit / 8;
    };
    if constexpr (Half) {
        // Private counters per warp, skip the two clamped tails.
        int tails = 0;
#pragma unroll
        for (int k = 0; k < Steps; k++) {
            unsigned both = v[k];
            unsigned upper = __vsetgtu4(both, 0x0e0e0e0eu);
            tails += __popc(upper);
            unsigned hits = __vsetgtu4(both, 0x01010101u) ^ upper;
            while (hits) {
                int bit = __ffs(hits) - 1;
                hits &= hits - 1;
                atomicAdd(m.bins + 16 * w + ((both >> bit) & 15), 1u);
            }
        }
#pragma unroll
        for (int d = 16; d; d /= 2) tails += __shfl_xor_sync(Full, tails, d);
        if (!l) m.bins[16 * w + 15] = tails;
        __syncthreads();
        if (t < 32) {
            int id = 15 - (l & 15);
            unsigned count = 0;
#pragma unroll
            for (int j = 0; j < NT / 32; j++) count += m.bins[16 * j + id];
            unsigned sum = count;
#pragma unroll
            for (int d = 1; d < 16; d *= 2) {
                unsigned add = __shfl_up_sync(Full, sum, d);
                if (l >= d) sum += add;
            }
            unsigned rank = Keep - (sum - count);
            if (l < 16) {
                // Bin 1 was deliberately skipped. Prevent adjacent-bin
                // expansion into it. A cutoff there takes the exact path.
                m.bins[id] = id == 1 ? 129u : count;
                if (rank && rank <= count) {
                    m.threshold = id;
                    m.need = rank;
                    m.equal = count;
                }
                if (l == 15 && sum < Keep) m.equal = 129;
            }
        }
        __syncthreads();
    } else {
        // The wider central slope moves more of the lower tail to
        // small byte codes. Admit those before trying a second pass.
        unsigned floor = Share ? 8u : (Vector || (Short && Steps == 2)) ? 48u : Steps <= 2 ? 0u : 32u;
        for (int pass = 0; pass < 2; pass++) {
            if constexpr (!Short && Steps % 4 == 0) {
                // Four bits per byte identify the source word. Iterate
                // over the surviving digits without spilling the vector.
#pragma unroll
                for (int k = 0; k < Steps; k += 4) {
                    unsigned hits = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        hits |= __vsetgtu4(v[k + j], floor * 0x01010101u) << j;
                    while (hits) {
                        int bit = __ffs(hits) - 1;
                        hits &= hits - 1;
                        unsigned first = (bit & 1) ? v[k + 1] : v[k];
                        unsigned second = (bit & 1) ? v[k + 3] : v[k + 2];
                        unsigned word = (bit & 2) ? second : first;
                        atomicAdd(m.bins + ((word >> (bit & 24)) & 255u), 1u);
                    }
                }
            } else if constexpr (Vector || (Short && Steps % 2 == 0)) {
                // Keep both source words in registers. Each byte contributes
                // two predicate bits, so FFS selects the word and byte directly.
#pragma unroll
                for (int k = 0; k < Steps; k += 2) {
                    unsigned hits =
                        __vsetgtu4(v[k], floor * 0x01010101u) | (__vsetgtu4(v[k + 1], floor * 0x01010101u) << 1);
                    while (hits) {
                        int i = __ffs(hits) - 1;
                        hits &= hits - 1;
                        unsigned word = (i & 1) ? v[k + 1] : v[k];
                        atomicAdd(m.bins + ((word >> (i & 24)) & 255u), 1u);
                    }
                }
            } else {
#pragma unroll
                for (int k = 0; k < Groups; k++) {
                    // Each compare produces four independent 0/1 bytes. One
                    // bit per step fits into each byte of the packed mask.
                    unsigned hits = 0;
#pragma unroll
                    for (int i = 0; i < Block; i++) hits |= __vsetgtu4(v[k * Block + i], floor * 0x01010101u) << i;
                    while (hits) {
                        int i = __ffs(hits) - 1;
                        hits &= hits - 1;
                        unsigned word = 0;
#pragma unroll
                        for (int j = 0; j < Block; j++)
                            if ((i & 7) == j) word = v[k * Block + j];
                        atomicAdd(m.bins + ((word >> (i & 24)) & 255), 1u);
                    }
                }
            }
            if (!t) m.threshold = 0;
            __syncthreads();
            rank_hist(m, t);
            __syncthreads();
            if (m.threshold > floor + 1 || !floor) break;
            __syncthreads();
            for (int i = t; i < 256; i += NT) m.bins[i] = 0;
            floor = 0;
            __syncthreads();
        }
    }
    // Finish all reads of threshold before packing the adjacent bins.
    __syncthreads();
    if (!t) {
        packed[202] = 0;
        // Chained FP8 dots can shift more than two ranks near a bin
        // edge. Recheck the complete adjacent bins when they fit.
        if (!Half || m.equal <= 128) include_adjacent(m, !Short);
    }
    __syncthreads();
    if (m.equal > 128) {
        if (!t) packed[203] = 1;
        if constexpr (Short) {
            stream_exact(a, row, replay);
        }
        return;
    }
    unsigned lo = max(1u, m.threshold & 255), hi = m.threshold >> 8;
    // Include the complete boundary only after checking the adjacent
    // bins. If every candidate is needed, scatter in key order without
    // a second K load or a ranking pass.
    static_assert(!Share || (Short && Steps >= 5 && Steps <= 8));
    bool complete = m.need == m.equal;
    if (complete) hi = lo - 1;
    unsigned masks[Groups];
    int used = 0;
#pragma unroll
    for (int k = 0; k < Groups; k++) {
        unsigned mask = 0, edge = 0;
#pragma unroll
        for (int i = 0; i < Block && k * Block + i < Steps; i++) {
            unsigned x = __vsetgtu4(v[k * Block + i], hi * 0x01010101u);
            unsigned y = __vsetgtu4(v[k * Block + i], (lo - 1) * 0x01010101u);
            mask |= x << i;
            edge |= (x ^ y) << i;
        }
        masks[k] = mask;
        used += __popc(mask);
        while (edge) {
            int b = __ffs(edge) - 1;
            edge &= edge - 1;
            m.edge[atomicAdd(&m.tail, 1u)] = slot(k, b);
        }
    }
    int upto = used;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        int x = __shfl_up_sync(Full, upto, d);
        if (l >= d) upto += x;
    }
    if (l == 31) m.exchange[w] = upto;
    __syncthreads();
    int off = upto - used;
#pragma unroll
    for (int i = 0; i < NT / 32; i++)
        if (i < w) off += m.exchange[i];
#pragma unroll
    for (int k = 0; k < Groups; k++) {
        unsigned mask = masks[k];
        while (mask) {
            int i = __ffs(mask) - 1;
            mask &= mask - 1;
            // The block-wide scan has finished reading even the bins
            // that borrow output storage. Each lane owns a disjoint range.
            a.dst(row)[off++] = slot(k, i);
        }
    }
    if (!complete) resolve<Short, true>(a, row, m, t);
}

// One ID per thread. Alternate buffers between cross-warp steps.
// The next barrier protects all reads of the previous buffer.
DG_DECODE_DEVICE void scatter_full(unsigned id, unsigned *first, unsigned *second, int *dst, int t) {
    int round = 0;
#pragma unroll
    for (int span = 2; span <= 512; span *= 2) {
#pragma unroll
        for (int d = span / 2; d; d >>= 1) {
            unsigned other;
            if (d >= 32) {
                unsigned *buf = (round++ & 1) ? second : first;
                buf[t] = id;
                __syncthreads();
                other = buf[t ^ d];
            } else
                other = __shfl_xor_sync(Full, id, d);
            id = ((t & span) != 0) == ((t & d) != 0) ? min(id, other) : max(id, other);
        }
    }
    if (t < Keep) dst[t] = id;
}

DG_DECODE_DEVICE void recover(Args a, int row, Merge &m, bool bounded);

// The main scan can emit provisional candidates from a page whose
// exponent does not fit E4M3. Inspect only the marked regions and
// ignore all provisional hits from those pages. The histogram consumes
// their exact keys from CTA scratch, including any missing winners.
template <int Threads, bool Listed>
DG_DECODE_DEVICE int correct_pages(Args a, int row, Local &m, unsigned regions, int n) {
    constexpr int MaxPages = MaxRepairPages;
    int t = threadIdx.x, b = row / a.queries;
    int visible = (a.start + row % a.queries) / 4;
    // Queued warps publish exact IDs. Other dispatches still report
    // 256-page regions, which require checking the per-key exponents.
    if constexpr (Listed) {
        static_assert(Threads >= 128);
        if (t < 128) m.exchange[t] = 0;
        if (!t) m.tail = regions;
        if (t < regions && t < MaxPages) m.edge[t] = a.dst(row)[t];
        __syncthreads();
    } else {
        if (!t) m.tail = 0;
        __syncthreads();
        while (regions) {
            int base = (__ffs(regions) - 1) * 256;
            regions &= regions - 1;
            // Each half warp checks the eight exponent bytes of 16 keys.
            for (int i = t / 16; i < 256; i += Threads / 16) {
                int page = base + i;
                bool unsafe = false;
                if (page * 16 < visible) {
                    auto key = a.page(b, page) + (t & 15) * Pack;
                    uint2 e = *reinterpret_cast<const uint2 *>(key + 128);
                    unsigned x = e.x - 0x7a7a7a7au, y = e.y - 0x7a7a7a7au;
                    unsafe = (x | y | (x + 0x04040404u) | (y + 0x04040404u)) & 0xf0f0f0f0u;
                }
                unsigned bad = __ballot_sync(Full, unsafe);
                if (!(t & 15) && (bad & (65535u << (t & 16)))) {
                    unsigned k = atomicAdd(&m.tail, 1u);
                    if (k < MaxPages) m.edge[k] = page;
                }
            }
        }
        __syncthreads();
    }
    int count = m.tail;
    static_assert(16 * MaxPages <= sizeof(m.ids) / sizeof(unsigned));
    if (count > MaxPages || n + 16 * count > a.capacity) return -1;
    if constexpr (Listed) {
        // The queued walk spans at most 4096 logical pages. Reuse the
        // idle prefix-scan scratch to discard stale hits in constant time.
        if (t < count) atomicOr(m.exchange + (m.edge[t] >> 5), 1u << (m.edge[t] & 31));
    }
    // Suppressing provisional hits can leave fewer than Keep candidates.
    // If rank_hist never finds a cutoff, force an exact replay.
    if (!t) {
        m.threshold = 0;
        m.equal = 129;
        m.need = 1;
    }
    Query exact;
    auto p = a.query(row);
    exact.load(p);
    // Use the output staging area for exact scores until the histogram
    // retires. No global read after a cross-warp store is needed.
    for (int i = t / 8; i < count * 16; i += Threads / 8) {
        int page = m.edge[i / 16], id = page * 16 + (i & 15);
        unsigned score = exact.score<true>(a.page(b, page) + (i & 15) * Pack, nullptr);
        if (!(t & 7)) m.ids[i] = id < visible ? score : 0;
    }
    __syncthreads();
    return count;
}

template <bool Narrow, bool Inline, bool Bitmap, int Items, bool Listed, class Scratch>
DG_DECODE_DEVICE void merge_candidates(Args a, Scratch &scratch, unsigned *bits, int n, int dirty) {
    constexpr int Threads = Inline ? 512 : 256;
    constexpr bool compact = Items * Threads < Cap;
    int row = blockIdx.x, t = threadIdx.x;
    auto p = a.query(row);
    Local &m = scratch.sel;
    uint2 *in = a.entries(row);
    unsigned bound = p[202];
    if (t < 256) m.bins[t] = 0;
    if (!t) m.used = m.tail = 0;
    init_table(m.lut, t);
    __syncthreads();
    // Shift the histogram window with the candidate floor. The clamp
    // changes work only; saturated/overfull buckets use exact replay.
    unsigned e = min(250u, max(8u, __float_as_uint(fabsf(raw_score(bound))) >> 23));
    float scale = __uint_as_float((260 - max(126u, e)) << 23);
    if (bound < 0x80000000u) scale = 64.f;
    // No valid winner can be below a certified discard bound. Spend
    // more bins near this floor for shorter lists. An overfull cutoff
    // still goes through the existing K32 replay checks.
    auto digit_of = [&](unsigned key) {
        if constexpr (Listed) {
            // An empty sample gives a zero floor, with no useful linear
            // scale. Keep four mantissa bits per positive exponent so
            // unrelated scores need not share the saturated bucket.
            if (bound == 0x80000000u)
                return min(255, max(0, int(key >> 19) - int(0xbf800000u >> 19) + 160));
        }
        if constexpr (Narrow) {
            float gain = scale * (compact ? 12.f : 6.f);
            return int(fminf(255.f, fmaxf(0.f, fmaf(raw_score(key) - raw_score(bound), gain, 4.f))));
        }
        else
            return bucket(key, scale);
    };
    unsigned bin[Items], id[Items];
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        int j = t + i * Threads;
        uint2 x = j < n ? in[j] : uint2{};
        bool valid = j < n;
        if (dirty) {
            if (valid) {
                if constexpr (Listed) {
                    unsigned page = x.y >> 4;
                    valid = !(m.exchange[page >> 5] & (1u << (page & 31)));
                } else {
                    for (int k = 0; k < dirty; k++)
                        if ((x.y >> 4) == m.edge[k]) valid = false;
                }
            } else if (j - n < 16 * dirty) {
                int offset = j - n;
                x = make_uint2(m.ids[offset], m.edge[offset / 16] * 16 + (offset & 15));
                valid = x.x > bound;
            }
        }
        int digit = digit_of(x.x);
        bin[i] = valid ? digit + 1 : 0;
        id[i] = x.y;
        if constexpr (!Bitmap)
            if (valid) atomicAdd(m.bins + digit, 1u);
    }
    if constexpr (Bitmap) {
        // Issue the candidate loads before the contended histogram updates.
#pragma unroll
        for (int i = 0; i < Items; ++i)
            if (bin[i]) atomicAdd(m.bins + bin[i] - 1, 1u);
    }
    __syncthreads();
    rank_hist(m, t);
    __syncthreads();
    if (!t) include_adjacent(m, Narrow);
    __syncthreads();
    unsigned lo = (m.threshold & 255) + 1, hi = (m.threshold >> 8) + 1;
    if (m.equal > 128 || unsigned(digit_of(bound)) + 1 >= lo) {
        if (!t) p[203] = dirty ? 1 : 2;
        if constexpr (Inline) {
            __syncthreads();
            recover(a, row, scratch.replay, !dirty);
        }
        return;
    }
    unsigned mask = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        mask |= unsigned(bin[j] > hi) << j;
        eq |= unsigned(bin[j] >= lo && bin[j] <= hi) << j;
    }
    if constexpr (Bitmap) {
        // Mark only definite winners here. Resolve writes the surviving
        // boundary IDs into the same map after the exact K32 comparison.
#pragma unroll
        for (int i = 0; i < Items; ++i)
            if (eq & (1u << i)) m.edge[atomicAdd(&m.tail, 1u)] = id[i];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < Items; ++i)
            if (mask & (1u << i)) mark_block(bits, id[i]);
        resolve<false, false, true>(a, row, m, t, bits);
        emit_map(bits, m.exchange, a.dst(row), t);
        return;
    }
    int first = mask ? atomicAdd(&m.used, __popc(mask)) : 0;
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        if (mask & (1u << i)) m.ids[first++] = id[i];
        if (eq & (1u << i)) m.edge[atomicAdd(&m.tail, 1u)] = id[i];
    }
    __syncthreads();
    resolve<Inline>(a, row, m, t);
    if constexpr (Inline)
        scatter_full(t < Keep ? m.ids[t] : ~0u, m.exchange, m.ids, a.dst(row), t);
    else
        scatter(m, a.dst(row), t);
}

template <bool Narrow = false, bool Inline = false, bool Bitmap = false, bool Queued = false>
__global__ __maxnreg__(Inline ? 96 : 64) void merge(Args a) {
    static_assert(!Bitmap || (Narrow && !Inline));
    __shared__ unsigned bits[Bitmap ? 2048 : 1];
    if constexpr (Bitmap) {
#pragma unroll
        for (int i = threadIdx.x; i < 2048; i += 256) bits[i] = 0;
    }
    int row = blockIdx.x, t = threadIdx.x;
    auto p = a.query(row);
    static_assert(!Queued || Bitmap || Inline);
    constexpr int Threads = Inline ? 512 : 256;
    __shared__ union {
        Local sel;
        std::conditional_t<Inline, Merge, Local> replay;
    } scratch;
    Local &m = scratch.sel;
    int n = p[201];
    unsigned status = p[203];
    int dirty = 0;
    if (status >= 4 && !(status & 3) && n <= a.capacity) {
        dirty = correct_pages<Threads, Queued>(a, row, m, status >> 2, n);
        if (!t) p[203] = 0;
        status = 0;
        __syncthreads();
    }
    if (n < Keep || n > a.capacity || status || dirty < 0) {
        if (!t) p[203] = 1;
        if constexpr (Inline) {
            __syncthreads();
            recover(a, row, scratch.replay, false);
        }
        return;
    }
    // The count includes provisional hits. Each repaired page can
    // contribute up to sixteen more slots, even at the causal tail.
    // Keep the full merge for dense rows, without another launch or
    // a K reread. All threads take the same path before the barriers.
    if constexpr (Queued && Bitmap) {
        constexpr int Small = 5;
        if (n + 16 * dirty <= Small * Threads) {
            merge_candidates<Narrow, Inline, Bitmap, Small, Queued>(a, scratch, bits, n, dirty);
            return;
        }
    }
    merge_candidates<Narrow, Inline, Bitmap, Cap / Threads, Queued>(a, scratch, bits, n, dirty);
}

DG_DECODE_DEVICE void recover(Args a, int row, Merge &m, bool bounded) {
    if (bounded) {
        // A saturated coarse bin is not proof of missing winners. Resolve
        // the existing bounded list before deciding to rescan the row.
        int t = threadIdx.x, n = a.query(row)[201];
        // A crowded histogram can hide ties near the FP8 cutoff.
        // Rescore the bounded list with the K32 scales for every query
        // in the request, just as for an ordinary boundary bucket.
        Query q;
        q.load(a.query(row));
        init_table(m.lut, t);
        __syncthreads();
        for (int j = t / 8; j < ((n + 3) & ~3); j += 64) {
            unsigned id = a.entries(row)[min(j, n - 1)].y;
            auto p = a.page(row / a.queries, id / 16) + (id % 16) * Pack;
            unsigned key = q.score(p, m.lut);
            if (!(t & 7) && j < n) {
                m.keys[j] = key;
                m.ids[j] = id;
            }
        }
        __syncthreads();
        unsigned cut = choose<512>(m.s, m.keys, n, t);
        if (cut > a.query(row)[202] && m.s.equal == m.s.need) {
            emit<512>(m.s, m.keys, m.ids, n, t, cut, m.winners, m.kept);
            __syncthreads();
            unsigned id = t < Keep ? unsigned(m.winners[t]) : ~0u;
            scatter_full(id, m.kept, m.ids, a.dst(row), t);
            return;
        }
        if (!t) a.query(row)[203] = 1;
        __syncthreads();
    }
    stream_exact(a, row, m);
}

// Amortize the clean-row check. Each set bit enters the same exact
// recovery routine, with the CTA reusing one scratch allocation.
template <int N = 16> __global__ void repair(Args a, int rows) {
    static_assert(N <= 32);
    __shared__ Merge m;
    int t = threadIdx.x, first = blockIdx.x * N;
    __shared__ unsigned pending;
    if (!t) pending = 0;
    __syncthreads();
    if (t < N && first + t < rows && a.query(first + t)[203]) atomicOr(&pending, 1u << t);
    __syncthreads();
    unsigned flags = pending;
    while (flags) {
        int at = __ffs(flags) - 1;
        flags &= flags - 1;
        recover(a, first + at, m, a.query(first + at)[203] == 2);
        __syncthreads();
    }
}

#undef DG_DECODE_DEVICE
} // namespace deep_gemm::paged_mqa_moba_logits::decode_fused
