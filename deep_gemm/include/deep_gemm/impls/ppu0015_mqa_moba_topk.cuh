#pragma once

#include <deep_gemm/impls/ppu0015_mqa_moba_logits.cuh>

#define DG_MOBA_DEVICE __device__ __forceinline__

namespace deep_gemm::paged_mqa_moba_logits {


struct Radix {
    int hist[256], warp[8], need, bin, count, ties, better;
    unsigned values[CAP], ids[CAP];
};

// Order signed finite floats lexicographically; collapse the two zero encodings.
DG_MOBA_DEVICE unsigned ordered(float x) {
    unsigned u = x == 0.f ? 0u : __float_as_uint(x);
    return u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u);
}

// Finer bins in the common exponent range. Saturated tails are refined exactly.
DG_MOBA_DEVICE int bucket(unsigned key) {
    int off = key >> 31 ? 3008 : 960;
    return int(key >> 31) * 128 + min(127, max(0, int(key >> 20) - off));
}

// Exclusive descending scan across eight warps. Return the order statistic
// within its winning bin for the next pass.
template <class Scratch> DG_MOBA_DEVICE void cutoff(Scratch& s, int need) {
    __syncthreads();
    int t = threadIdx.x, w = t / 32, lane = t % 32;
    int a = t < 256 ? s.hist[255 - t] : 0, n = a;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        int u = __shfl_up_sync(FULL, n, d);
        if (lane >= d) n += u;
    }
    if (lane == 31 && w < 8) s.warp[w] = n;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 7; ++j)
        if (j < w) n += s.warp[j];
    if (t < 256 && n >= need && n - a < need) {
        s.bin = 255 - t;
        s.need = need - (n - a);
    }
    __syncthreads();
}

template <bool Overflow> DG_MOBA_DEVICE void refine(Radix& s, const float* x, int n, int* out) {
    int t = threadIdx.x, need = 511;
    unsigned prefix = 0, mask = 0;
// Full scans are only required when the bounded candidate list overflowed.
#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (t < 256) s.hist[t] = 0;
        __syncthreads();
        for (int i = t; i < n; i += blockDim.x) {
            unsigned u = Overflow ? ordered(x[i]) : s.values[i];
            if ((u & mask) == prefix) atomicAdd(s.hist + ((u >> shift) & 255), 1);
        }
        cutoff(s, need);
        prefix |= unsigned(s.bin) << shift;
        mask |= 255u << shift;
        need = s.need;
        __syncthreads();
    }
    for (int i = t; i < n; i += blockDim.x) {
        unsigned u = Overflow ? ordered(x[i]) : s.values[i];
        if (u >= prefix) {
            int j = u == prefix ? (511 - need + atomicAdd(&s.ties, 1)) : atomicAdd(&s.better, 1);
            if (j < 511) out[j] = Overflow ? i : s.ids[i];
        }
    }
}

template <int = 0>
__global__ void select_blocks(const float* scores, int* ids, int width, int start) {
    __shared__ Radix s;
    int row = blockIdx.x, t = threadIdx.x;
    const float* x = scores + row * width;
    int* out = ids + row * 511;
    int n = (start + row) / 4;
    if (n <= 511) {
        for (int i = t; i < 511; i += 256) out[i] = i < n ? i : -1;
        return;
    }
    if (!t) s.better = s.ties = s.count = 0;
    s.hist[t] = 0;
    __syncthreads();
    const float* m = x;
    int len = n;
    for (int j = t; j < len; j += 256) atomicAdd(s.hist + bucket(ordered(m[j])), 1);
    cutoff(s, min(len, 511));
    // At least K keys cannot fall below this bin. The group bound may be
    // loose but never eliminates a strictly better candidate.
    int bin = s.bin;
    {
        for (int i = t; i < n; i += blockDim.x) {
            unsigned key = ordered(x[i]);
            if (bucket(key) >= bin) {
                int dst = atomicAdd(&s.count, 1);
                if (dst < CAP) {
                    s.values[dst] = key;
                    s.ids[dst] = i;
                }
            }
        }
    }
    __syncthreads();
    if (s.count > CAP)
        refine<true>(s, x, n, out);
    else
        refine<false>(s, x, s.count, out);
}

// Enough rows to fill the machine: make the lower bound and count
// local to one CTA. No global histogram atomics or buffer clear.
template <int = 0>
__global__ void row_bound(const float* maxima, Buffer* buffers, int width, int start) {
    __shared__ Radix s;
    int r = blockIdx.x, t = threadIdx.x;
    int n = ((start + r) / 4 + 15) / 16;
    s.hist[t] = 0;
    __syncthreads();
    for (int i = t; i < n; i += 256) atomicAdd(s.hist + bucket(ordered(maxima[r * (width / 16) + i])), 1);
    cutoff(s, 511);
    if (t == 0) {
        buffers[r].bin = s.bin;
        buffers[r].count = 0;
    }
}

// Continue the positive bins at the same spacing beyond bucket 255.
// For every original cutoff <= 255 this gives the same inclusive test.
template <bool Extend> DG_MOBA_DEVICE int decode_bucket(unsigned key) {
    if (Extend && (key >> 31))
        return 128 + min(127 + 255, max(0, int(key >> 20) - 3008));
    return bucket(key);
}

template <bool Extend>
__global__ void histogram(const float* maxima, Buffer* buffers, int width, int start) {
    int r = blockIdx.y, t = threadIdx.x;
    __shared__ int h[256];
    h[t] = 0;
    __syncthreads();
    int n = ((start + r) / 4 + 15) / 16;
    for (int i = blockIdx.x * 256 + t; i < n; i += blockDim.x * gridDim.x) {
        unsigned key = ordered(maxima[r * (width / 16) + i]);
        int bin = bucket(key);
        atomicAdd(h + bin, 1);
        // Decode can have thousands of peaks in the saturated positive bin.
        // The parallel path clears Buffer before this kernel. Reuse the ID
        // slots until bound() finishes, before gather() writes candidates.
        if (Extend && bin == 255)
            atomicAdd(buffers[r].ids + (decode_bucket<Extend>(key) - 255), 1u);
    }
    __syncthreads();
    if (h[t]) atomicAdd(buffers[r].hist + t, h[t]);
}

template <bool Extend>
__global__ void bound(Buffer* buffers) {
    __shared__ Radix s;
    Buffer& b = buffers[blockIdx.x];
    const bool high = Extend && b.hist[255] >= 511;
    s.hist[threadIdx.x] = high ? int(b.ids[threadIdx.x]) : b.hist[threadIdx.x];
    cutoff(s, 511);
    if (threadIdx.x == 0) b.bin = s.bin + (high ? 255 : 0);
}

template <bool Extend>
__global__ void gather(const float* scores, const float* peaks, Buffer* buffers, int width, int start) {
    int r = blockIdx.y, n = (start + r) / 4, t = threadIdx.x;
    Buffer& b = buffers[r];
    int bin = b.bin;
    for (int j = blockIdx.x * 64 + t / 4; j < (n + 15) / 16; j += gridDim.x * 64) {
        if (decode_bucket<Extend>(ordered(peaks[r * (width / 16) + j])) < bin) continue;
        int i = j * 16 + (t % 4) * 4;
        float4 v = *reinterpret_cast<const float4*>(scores + r * width + i);
#pragma unroll
        for (int z = 0; z < 4; z++) {
            unsigned key = ordered(reinterpret_cast<float*>(&v)[z]);
            if (i + z < n && decode_bucket<Extend>(key) >= bin) {
                int dst = atomicAdd(&b.count, 1);
                if (dst < CAP) {
                    b.values[dst] = key;
                    b.ids[dst] = i + z;
                }
            }
        }
    }
}

// Wide prefill: skip most score traffic by gathering only groups whose
// maximum can still reach the cutoff. One CTA scans 2048 groups.
template <int = 0>
__global__ void gather_rows(const float* scores, const float* peaks, Buffer* buffers, int width, int start) {
    int row = blockIdx.y, t = threadIdx.x, n = (start + row) / 4;
    Buffer& b = buffers[row];
    __shared__ int groups[2048], count;
    if (!t) count = 0;
    __syncthreads();
    int bin = b.bin;
#pragma unroll
    for (int u = 0; u < 8; u++) {
        int j = blockIdx.x * 2048 + u * 256 + t;
        if (j < (n + 15) / 16 && bucket(ordered(peaks[row * (width / 16) + j])) >= bin)
            groups[atomicAdd(&count, 1)] = j;
    }
    __syncthreads();
    __shared__ unsigned values[256], ids[256];
    __shared__ int size, base;
    if (!t) size = 0;
    __syncthreads();
    for (int j = t / 4; j < count; j += 64) {
        int col = groups[j] * 16 + (t & 3) * 4;
        float4 v = *reinterpret_cast<const float4*>(scores + row * width + col);
#pragma unroll
        for (int u = 0; u < 4; u++) {
            unsigned key = ordered(reinterpret_cast<float*>(&v)[u]);
            if (col + u < n && bucket(key) >= bin) {
                int i = atomicAdd(&size, 1);
                if (i < 256) {
                    values[i] = key;
                    ids[i] = col + u;
                } else {
                    int dst = atomicAdd(&b.count, 1);
                    if (dst < CAP) {
                        b.values[dst] = key;
                        b.ids[dst] = col + u;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (!t && size) base = atomicAdd(&b.count, min(size, 256));
    __syncthreads();
    if (t < size && base + t < CAP) {
        b.values[base + t] = values[t];
        b.ids[base + t] = ids[t];
    }
}

template <int = 0>
__global__ void finalize(const float* scores, Buffer* buffers, int* ids, int width, int start) {
    int r = blockIdx.x, t = threadIdx.x;
    __shared__ Radix s;
    Buffer& b = buffers[r];
    int n = b.count;
    int* out = ids + r * 511;
    if (!t) s.better = s.ties = s.count = 0;
    s.hist[t] = 0;
    __syncthreads();
    if (n > CAP || n < 511) {
        refine<true>(s, scores + r * width, (start + r) / 4, out);
        return;
    }
    // Monotone fine bins starting at the coarse bound. Include both
    // saturated tails: any ambiguous boundary is ranked by the full key.
    int coarse = b.bin;
    int origin = (coarse + (coarse >= 128 ? 2880 : 960)) * 32;
    unsigned value[8], index[8];
    int band[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int i = t + 256 * j;
        if (i < n) {
            value[j] = b.values[i];
            index[j] = b.ids[i];
            band[j] = min(255, max(0, int(value[j] >> 15) - origin));
            atomicAdd(s.hist + band[j], 1);
        }
    }
    cutoff(s, 511);
    int win = s.bin, need = s.need;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        if (t + 256 * j >= n || band[j] < win) continue;
        if (band[j] > win)
            out[atomicAdd(&s.better, 1)] = index[j];
        else {
            int at = atomicAdd(&s.count, 1);
            if (at < 128) {
                s.values[at] = value[j];
                s.ids[at] = index[j];
            }
        }
    }
    __syncthreads();
    int count = s.count;
    if (count > 128) {
        if (!t) s.better = 0;
        __syncthreads();
        refine<true>(s, scores + r * width, (start + r) / 4, out);
    } else if (t < count) {
        unsigned u = s.values[t];
        int rank = 0;
        for (int j = 0; j < count; j++) rank += s.values[j] > u || (s.values[j] == u && j < t);
        if (rank < need) out[511 - need + rank] = s.ids[t];
    }
}

// Keep the long-row group list, candidates and final boundary together.
// The two capacity checks are exact fallbacks, including constant scores.
template <int Threads>
__global__ void local_top(const float* scores, const float* maxima, int* ids, int width, int start) {
    __shared__ Radix s;
    __shared__ unsigned groups[CAP];
    int row = blockIdx.x, t = threadIdx.x, n = (start + row) / 4, ng = (n + 15) / 16;
    const float* x = scores + row * width;
    const float* hi = maxima + row * (width / 16);
    int* out = ids + row * 511;
    if (!t) s.count = s.better = s.ties = 0;
    if (t < 256) s.hist[t] = 0;
    __syncthreads();
    for (int i = t; i < ng; i += Threads) atomicAdd(s.hist + bucket(ordered(hi[i])), 1);
    cutoff(s, 511);
    int coarse = s.bin;
    for (int i = t; i < ng; i += Threads) {
        if (bucket(ordered(hi[i])) >= coarse) {
            int j = atomicAdd(&s.count, 1);
            if (j < CAP) groups[j] = i;
        }
    }
    __syncthreads();
    int keep = s.count;
    if (keep > CAP) {
        refine<true>(s, x, n, out);
        return;
    }
    __syncthreads();
    if (!t) s.count = 0;
    if (t < 256) s.hist[t] = 0;
    __syncthreads();
    int origin = (coarse + (coarse >= 128 ? 2880 : 960)) * 32;
    for (int j = t / 16; j < keep; j += Threads / 16) {
        int i = groups[j] * 16 + (t & 15);
        unsigned key = ordered(x[i]);
        if (i < n && bucket(key) >= coarse) {
            int at = atomicAdd(&s.count, 1);
            if (at < CAP) {
                s.values[at] = key;
                s.ids[at] = i;
                atomicAdd(s.hist + min(255, max(0, int(key >> 15) - origin)), 1);
            }
        }
    }
    __syncthreads();
    int size = s.count;
    if (size > CAP || size < 511) {
        refine<true>(s, x, n, out);
        return;
    }
    cutoff(s, 511);
    int win = s.bin, need = s.need;
    if (!t) s.count = 0;
    __syncthreads();
    for (int i = t; i < size; i += Threads) {
        int band = min(255, max(0, int(s.values[i] >> 15) - origin));
        if (band > win) out[atomicAdd(&s.better, 1)] = s.ids[i];
        if (band == win) {
            int j = atomicAdd(&s.count, 1);
            if (j < 128) groups[j] = i;
        }
    }
    __syncthreads();
    int count = s.count;
    if (count > 128) {
        if (!t) s.better = 0;
        __syncthreads();
        refine<true>(s, x, n, out);
    } else if (t < count) {
        unsigned at = groups[t], u = s.values[at];
        int rank = 0;
        for (int j = 0; j < count; j++) {
            unsigned other = s.values[groups[j]];
            rank += other > u || (other == u && j < t);
        }
        if (rank < need) out[511 - need + rank] = s.ids[at];
    }
}

// Short rows fit in registers. Retain only one boundary bin in shared
// memory. Re-scan all scores with radix selection for pathological ties.
template <int Threads, int Items>
__global__ void short_select(const float* scores, int* ids, int start, int width) {
    constexpr int Bins = 2048;

    __shared__ union Workspace {
        Radix radix;

        struct {
            int hist[Bins], sums[32], bin, need, count, emitted;
            unsigned keys[128], index[128];
        } stage;
    } work;

    auto& s = work.stage;
    int t = threadIdx.x, row = blockIdx.x, n = (start + row) / 4;
    auto* out = ids + row * 511;
    auto* x = scores + row * width;
    if (n <= 511) {
        for (int i = t; i < 511; i += Threads) out[i] = i < n ? i : -1;
        return;
    }
    if (!t) s.count = s.emitted = 0;
#pragma unroll
    for (int i = t; i < Bins; i += Threads) s.hist[i] = 0;
    unsigned keys[Items];
    int bins[Items];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Items; j++) {
        int i = t + j * Threads;
        unsigned u = i < n ? ordered(x[i]) : 0;
        keys[j] = u;
        // 6 mantissa bits plus a clamped exponent window per sign.
        int b = (u >> 31) * 1024 + min(1023, max(0, int(u >> 17) - (u >> 31 ? 24064 : 7680)));
        bins[j] = b;
        if (i < n) atomicAdd(s.hist + b, 1);
    }
    __syncthreads();
    int w = t / 32, lane = t % 32, k = 0;
    constexpr int Per = Bins / Threads;
#pragma unroll
    for (int i = 0; i < Per; i++) k += s.hist[Bins - 1 - t * Per - i];
    int scan = k;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        int x = __shfl_up_sync(0xffffffff, scan, d);
        if (lane >= d) scan += x;
    }
    if (lane == 31) s.sums[w] = scan;
    __syncthreads();
    int a = lane < Threads / 32 ? s.sums[lane] : 0;
#pragma unroll
    for (int d = 1; d < Threads / 32; d *= 2) {
        int x = __shfl_up_sync(0xffffffff, a, d);
        if (lane >= d) a += x;
    }
    int before = __shfl_sync(0xffffffff, a, (w + 31) & 31);
    scan += w ? before : 0;
    if (scan >= 511 && scan - k < 511) {
        int rem = 511 - (scan - k);
#pragma unroll
        for (int j = 0; j < Per; j++) {
            int bin = Bins - 1 - t * Per - j;
            int count = s.hist[bin];
            if (rem > 0 && rem <= count) {
                s.bin = bin;
                s.need = rem;
            }
            rem -= count;
        }
    }
    __syncthreads();
    int bin = s.bin, need = s.need;
#pragma unroll
    for (int j = 0; j < Items; j++) {
        if (t + j * Threads >= n || bins[j] < bin) continue;
        if (bins[j] > bin)
            out[atomicAdd(&s.emitted, 1)] = t + j * Threads;
        else {
            int dst = atomicAdd(&s.count, 1);
            if (dst < 128) {
                s.keys[dst] = keys[j];
                s.index[dst] = t + j * Threads;
            }
        }
    }
    __syncthreads();
    int count = s.count;
    __syncthreads();
    if (count <= 128) {
        if (t < count) {
            unsigned u = s.keys[t];
            int rank = 0;
            for (int j = 0; j < count; j++) rank += s.keys[j] > u || (s.keys[j] == u && j < t);
            if (rank < need) out[511 - need + rank] = s.index[t];
        }
    } else {
        if (!t) work.radix.better = work.radix.ties = 0;
        __syncthreads();
        refine<true>(work.radix, x, n, out);
    }
}

// The single-MMA epilogue already emits a maximum for each 16 blocks.
// Scan all valid maxima. Each qualifying group contains at least one
// candidate, so the lower edge of the 511th group bounds the real cutoff.
// Saturation and ties reuse the exact full-row fallback in finalize().
template <int = 0>
__global__ void peak_bound(const float* maxima, Buffer* buffers, int width, int start) {
    __shared__ Radix s;
    int r = blockIdx.x, t = threadIdx.x;
    int n = ((start + r) / 4 + 15) / 16;
    auto* x = maxima + r * (width / 16);
    // Center on several peaks to avoid a saturated bin when a single
    // group is negative or tiny. Saturation cannot drop a winner.
    float4 v = *reinterpret_cast<const float4*>(x);
    float center = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
    // Positive FP32 exponent and six high fraction bits. Negative
    // maxima share bin zero, whose inclusive lower edge is -infinity.
    int origin = max(0, min(0x3f00, (__float_as_int(center) >> 17) - 96));
    if (t < 256) s.hist[t] = 0;
    __syncthreads();
#pragma unroll 4
    for (int i = t; i < n; i += blockDim.x)
        atomicAdd(s.hist + min(255, max(0, (__float_as_int(x[i]) >> 17) - origin)), 1);
    cutoff(s, 511);
    if (t == 0) {
        int bits = s.bin ? (origin + s.bin) << 17 : int(0xff800000u);
        buffers[r].threshold = __int_as_float(bits);
        buffers[r].bin = bucket(ordered(__int_as_float(bits)));
        buffers[r].count = 0;
    }
}

DG_MOBA_DEVICE float lower_edge(int bin) {
    if (!bin) return -__int_as_float(0x7f800000);
    if (bin == 128) return 0.f;
    unsigned u = unsigned(bin + (bin >= 128 ? 2880 : 960)) << 20;
    return __uint_as_float(bin >= 128 ? u ^ 0x80000000u : ~u);
}

template <int Groups, int Staged>
__global__ void collect_candidates(const float* scores, const float* peaks, Buffer* buffers, int width, int start) {
    int row = blockIdx.y, t = threadIdx.x, n = (start + row) / 4;
    Buffer& b = buffers[row];
    __shared__ int groups[Groups], count;
    if (!t) count = 0;
    __syncthreads();
    float cut = b.threshold;
#pragma unroll
    for (int u = 0; u < Groups / 256; u++) {
        int j = blockIdx.x * Groups + u * 256 + t;
        if (j < (n + 15) / 16 && peaks[row * (width / 16) + j] >= cut) groups[atomicAdd(&count, 1)] = j;
    }
    __syncthreads();
    __shared__ unsigned values[Staged], ids[Staged];
    __shared__ int size, base;
    if (!t) size = 0;
    __syncthreads();
    for (int j = t / 4; j < count; j += 64) {
        int col = groups[j] * 16 + (t & 3) * 4;
        float4 v = *reinterpret_cast<const float4*>(scores + row * width + col);
#pragma unroll
        for (int u = 0; u < 4; u++) {
            float x = reinterpret_cast<float*>(&v)[u];
            if (col + u < n && x >= cut) {
                unsigned key = ordered(x);
                int i = atomicAdd(&size, 1);
                if (i < Staged) {
                    values[i] = key;
                    ids[i] = col + u;
                } else {
                    int dst = atomicAdd(&b.count, 1);
                    if (dst < CAP) {
                        b.values[dst] = key;
                        b.ids[dst] = col + u;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (!t && size) base = atomicAdd(&b.count, min(size, Staged));
    __syncthreads();
    for (int j = t; j < min(size, Staged) && base + j < CAP; j += 256) {
        b.values[base + j] = values[j];
        b.ids[base + j] = ids[j];
    }
}

// Use a small sample of the row to center a finer histogram. Each
// passing score is counted. Underflow and large ties use exact radix.
template <int Threads, int Items>
__global__ void medium_select(const float* scores, int* ids, int start, int width) {
    __shared__ Radix s;
    int t = threadIdx.x, row = blockIdx.x, n = (start + row) / 4;
    auto x = scores + row * width;
    auto out = ids + row * 511;
    if (n <= 511) {
        for (int i = t; i < 511; i += Threads) out[i] = i < n ? i : -1;
        return;
    }
    if (t < 256) s.hist[t] = 0;
    if (!t) s.better = s.count = s.ties = 0;
    float v[Items];
#pragma unroll
    for (int j = 0; j < Items; j++) v[j] = t + Threads * j < n ? x[t + Threads * j] : -__int_as_float(0x7f800000);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 1024 / Threads; j++) atomicAdd(s.hist + bucket(ordered(v[j])), 1);
    // Bias the pilot towards a few more than 511 survivors. A biased
    // prefix cannot invalidate the result: the second pass counts all
    // eligible values, and a short list triggers full radix selection.
    cutoff(s, (888 * 1024 + n - 1) / n);
    int b = s.bin, origin = (b + (b >= 128 ? 2880 : 960)) * 32;
    float cut = lower_edge(b);
    if (t < 256) s.hist[t] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Items; j++) {
        if (v[j] >= cut && t + Threads * j < n)
            atomicAdd(s.hist + min(255, max(0, int(ordered(v[j]) >> 15) - origin)), 1);
    }
    if (t == 0) s.bin = -1;
    cutoff(s, 511);
    int win = s.bin, need = s.need;
    if (win < 0) {
        refine<true>(s, x, n, out);
        return;
    }
#pragma unroll
    for (int j = 0; j < Items; j++) {
        if (v[j] < cut || t + Threads * j >= n) continue;
        unsigned key = ordered(v[j]);
        int f = min(255, max(0, int(key >> 15) - origin));
        if (f > win) out[atomicAdd(&s.better, 1)] = t + Threads * j;
        if (f == win) {
            int z = atomicAdd(&s.count, 1);
            if (z < 128) {
                s.values[z] = key;
                s.ids[z] = t + Threads * j;
            }
        }
    }
    __syncthreads();
    int size = s.count;
    if (size > 128) {
        if (!t) s.better = 0;
        __syncthreads();
        refine<true>(s, x, n, out);
    } else if (t < size) {
        int rank = 0;
        unsigned key = s.values[t];
        for (int j = 0; j < size; j++) rank += s.values[j] > key || (s.values[j] == key && j < t);
        if (rank < need) out[511 - need + rank] = s.ids[t];
    }
}

namespace compact {
using namespace fp8;
using Key = unsigned short;
using Q = QPanel<true>;
using K = KPanel<true>;

DG_MOBA_DEVICE unsigned order16(unsigned x) {
    return x ^ (x & 0x8000u ? 0xffffu : 0x8000u);
}

// Exact fallback over the compact keys for a saturated shortlist or a
// tile too close to the causal origin to have 511 valid group maxima.
template <bool Groups> __global__ void partition(const Key* keys, Buffer* buffers, int* ids, int width, int start) {
    __shared__ Radix s;
    int t = threadIdx.x, row = blockIdx.x, n = (start + row) / 4;
    auto* out = ids + row * 511;
    Buffer& b = buffers[row];
    if (n <= 511) {
        for (int i = t; i < 511; i += 256) out[i] = i < n ? i : -1;
        if (!t) b.count = b.bin = 0;
        return;
    }
    auto* x = keys + row * width;
    if (Groups && b.count != -1) return;
    if (!t) s.count = s.better = 0;
    int needed = 511, cut = 0;
    for (int shift = 8; shift >= 0; shift -= 8) {
        s.hist[t] = 0;
        __syncthreads();
        for (int i = t; i < n; i += 256) {
            int v = order16(x[i]);
            if (shift || (v & 0xff00) == cut) atomicAdd(s.hist + ((v >> shift) & 255), 1);
        }
        cutoff(s, needed);
        cut |= s.bin << shift;
        needed = s.need;
        __syncthreads();
    }
    auto emit = [&](int v, int id) {
        if (v > cut) out[atomicAdd(&s.better, 1)] = id;
        if (v == cut) {
            int i = atomicAdd(&s.count, 1);
            if (i < CAP) s.ids[i] = id;
        }
    };
    for (int i = t; i < n; i += 256) emit(order16(x[i]), i);
    __syncthreads();
    int count = s.count;
    if (count == needed) {
        if (t < needed) out[511 - needed + t] = s.ids[t];
        if (t + 256 < needed) out[511 - needed + t + 256] = s.ids[t + 256];
    } else if (count <= CAP) {
        for (int i = t; i < count; i += 256) b.ids[i] = s.ids[i];
    }
    if (!t) {
        b.bin = needed;
        b.hist[0] = cut;
        b.count = count == needed ? 0 : count;
    }
}

// Sample only to estimate a floor. Check every visible group peak against
// it, count the surviving keys and fall back if the floor excluded a winner.
// Candidate pairs store an 8-bit bin and a 24-bit logical ID in shared memory.
template <int Items, int Threads, int H = 0, bool Mask = false>
__global__ void select_groups(const Key* keys, const float* peaks, Buffer* buffers, int* ids, int width,
                              int start) {
    __shared__ Radix s;
    int t = threadIdx.x, row = blockIdx.x, n = (start + row) / 4, ng = (n + 15) / 16;
    auto* out = ids + row * 511;

    Buffer& b = buffers[row];
    if (t < 256) s.hist[t] = 0;
    if (!t) s.count = s.better = s.ties = 0;
    int hi[Items];
    constexpr int Sample = !Mask && Items > 8 && Threads == 1024 ? 4 : Items;
    int origin;
    if constexpr (H > 0) {
        // For each query, read four groups together. Row h occupies the
        // low half, row h+8 the high half. A nonpositive cutoff falls
        // through to the full signed radix pass below.
        auto* base = reinterpret_cast<const unsigned*>(peaks) + peak_offset<H>(row, 0, width);
        unsigned shift = (row / 8 % 2) * 16;
        auto high = [&](unsigned x) { return int((x >> shift) << 16); };
        uint4 a = *reinterpret_cast<const uint4*>(base);
        int center = max(max(high(a.x), high(a.y)), max(high(a.z), high(a.w)));
        origin = max(0, min(0x3f00, (center >> 17) - 96));
        __syncthreads();
#pragma unroll
        for (int i = 0; i < Items; i += 4) {
            int j = t * 4 + i * Threads;
            uint4 z = j < ng ? *reinterpret_cast<const uint4*>(base + j * H) : uint4{};
#pragma unroll
            for (int b = 0; b < 4; b++) {
                hi[i + b] = j + b < ng ? high(reinterpret_cast<unsigned*>(&z)[b]) : int(0xff800000u);
                if (i + b < Sample) atomicAdd(s.hist + min(255, max(0, (hi[i + b] >> 17) - origin)), 1);
            }
        }
    } else {
        auto* x = peaks + row * (width / 16);
        float4 v = *reinterpret_cast<const float4*>(x);
        float center = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
        origin = max(0, min(0x3f00, (__float_as_int(center) >> 17) - 96));
        __syncthreads();
#pragma unroll
        for (int i = 0; i < Items; i++) {
            int j = t + i * Threads;
            hi[i] = j < ng ? __float_as_int(x[j]) : int(0xff800000u);
            if (i < Sample) atomicAdd(s.hist + min(255, max(0, (hi[i] >> 17) - origin)), 1);
        }
    }
    cutoff(s, Sample == Items ? 511 : min(511, (680 * Threads * Sample + ng - 1) / ng));
    int lo = (origin + s.bin) * 2;
    if (s.bin == 0) {
        if (!t) b.count = -1;
        return;
    }
    if constexpr (Mask) {
        // Use one shared allocation per nonempty mask. No global list or
        // data-dependent launch is needed. Bit i names one 16-key group.
        static_assert(H > 0 && Items % 4 == 0);
#pragma unroll
        for (int base = 0; base < Items; base += 32) {
            unsigned hits = 0;
#pragma unroll
            for (int i = 0; i < 32 && i < Items; i++)
                if (hi[base + i] >= (lo << 16)) hits |= 1u << i;
            if (hits) {
                int at = atomicAdd(&s.count, __popc(hits));
                while (hits && at < CAP) {
                    int i = base + __ffs(hits) - 1;
                    s.ids[at++] = (i / 4 * Threads + t) * 4 + i % 4;
                    hits &= hits - 1;
                }
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < Items; i++) {
            if (hi[i] >= (lo << 16)) {
                int at = atomicAdd(&s.count, 1);
                if (at < CAP) s.ids[at] = H ? (i / 4 * Threads + t) * 4 + i % 4 : i * Threads + t;
            }
        }
    }
    if (t < 256) s.hist[t] = 0;
    __syncthreads();
    if (s.count > CAP) {
        if (!t) b.count = -1;
        return;
    }
    if constexpr (Mask) {
        // The key row is padded to 128 columns. The last vector is safe
        // to read, but only causal columns can participate in the radix.
        struct alignas(16) Group {
            uint4 a, b;
        };

        for (int j = t; j < s.count; j += Threads) {
            int col = s.ids[j] * 16;
            Group w = *reinterpret_cast<const Group*>(keys + row * width + col);
            unsigned hits = 0;
#pragma unroll
            for (int i = 0; i < 16; i++) {
                unsigned raw = reinterpret_cast<Key*>(&w)[i];
                if (raw >= lo && raw < 0x8000 && col + i < n) hits |= 1u << i;
            }
            if (hits) {
                int at = atomicAdd(&s.ties, __popc(hits));
#pragma unroll
                for (int i = 0; i < 16; i++)
                    if (hits & (1u << i)) {
                        unsigned raw = reinterpret_cast<Key*>(&w)[i];
                        unsigned bin = min(255u, raw - lo);
                        atomicAdd(s.hist + bin, 1);
                        if (at < CAP) s.values[at++] = (bin << 24) | (col + i);
                    }
            }
        }
        __syncthreads();
        if (s.ties < 511 || s.ties > CAP) {
            if (!t) b.count = -1;
            return;
        }
    } else {
        for (int j = t / 4; j < s.count; j += Threads / 4) {
            int col = s.ids[j] * 16 + (t % 4) * 4;
            uint2 w = *reinterpret_cast<const uint2*>(keys + row * width + col);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                unsigned raw = reinterpret_cast<Key*>(&w)[i];
                if (raw >= lo && raw < 0x8000 && col + i < n) {
                    unsigned bin = min(255u, raw - lo);
                    int at = atomicAdd(&s.ties, 1);
                    atomicAdd(s.hist + bin, 1);
                    if (at < CAP) s.values[at] = (bin << 24) | (col + i);
                }
            }
        }
    }
    cutoff(s, 511);
    if (s.bin == 255 || s.ties > CAP || s.ties < 511) {
        if (!t) b.count = -1;
        return;
    }
    if (!t) s.count = 0;
    __syncthreads();
    for (int i = t; i < s.ties; i += Threads) {
        unsigned pair = s.values[i], bin = pair >> 24, id = pair & 0xffffff;
        if (bin > s.bin) out[atomicAdd(&s.better, 1)] = id;
        if (bin == s.bin) s.ids[atomicAdd(&s.count, 1)] = id;
    }
    __syncthreads();
    int count = s.count;
    if (count == s.need) {
        for (int i = t; i < count; i += Threads) out[511 - count + i] = s.ids[i];
    } else {
        for (int i = t; i < count; i += Threads) b.ids[i] = s.ids[i];
    }
    if (!t) {
        b.bin = s.need;
        b.count = count == s.need ? 0 : count;
    }
}

// One K64 fragment carries two K32 groups and four exponent bytes.
// Paired replay uses both Q halves. A dense replay keeps only the half
// containing the requested row and uses its scale for each K32 group.
template <bool Explicit, bool Paired>
DG_MOBA_DEVICE F8 replay_fragment(const Q& query, int row, int g, int lane, U4 frag, unsigned scale, F8 acc) {
    int t = lane % 4, u = row % 8 * 4 + t;
    U4 lo = *reinterpret_cast<const U4*>(query.data[g][u]);
    U4 hi = *reinterpret_cast<const U4*>(query.data[g + 1][u]);
    if constexpr (Explicit) {
        // Decode the two unscaled K32 groups exactly. Lane 8*t owns
        // even output columns, lane 8*t+4 the odd columns. Each scale
        // word carries both K32 exponents for both selected keys.
        U4 k0 = mx_unfold<0>(frag, lane, 0x7f7f7f7fu);
        U4 k1 = mx_unfold<1>(frag, lane, 0x7f7f7f7fu);
        unsigned even = __shfl_sync(FULL, scale, t * 8);
        unsigned odd = __shfl_sync(FULL, scale, t * 8 + 4);
#pragma unroll
        for (int piece = 0; piece < 2; piece++) {
            F8 v = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(piece ? hi : lo, piece ? k1 : k0, F8{}, 0);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                unsigned e = ((j % 2 ? odd : even) >> (piece * 8 + (j / 2) * 16)) & 255;
                float factor = __uint_as_float(e ? e << 23 : 0x400000u);
#pragma unroll
                for (int m = 0; m < 2; m++) {
                    int p = (j / 2) * 4 + 2 * m + j % 2;
                    acc[p] += (v[p] * query.scales[g + piece][row % 16 + (Paired ? 8 * m : 0)]) * factor;
                }
            }
        }
    } else {
        acc = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(lo, mx_unfold<0>(frag, lane, scale), acc, 0);
        acc = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(hi, mx_unfold<1>(frag, lane, scale), acc, 0);
    }
    return acc;
}

// One warp replays 16 consecutive keys or gathers an arbitrary boundary.
// Each output lane returns its largest ordered score for streaming merges.
template <bool Dense, bool Slow, bool Raw = false, bool Alias = false, bool Panel = false, bool Paged = false>
DG_MOBA_DEVICE unsigned replay(const Q* q, const K* k, int r, const unsigned* ids, int base, int count,
                               unsigned* dst, const Byte* cache = nullptr, const int* pages = nullptr,
                               int64_t pitch = 0) {
    int l = threadIdx.x % 32, h = l / 4, t = l % 4;
    int i = base + (h / 2) * 4 + h % 2;
    std::conditional_t<Alias, unsigned, int> a, b;
    if constexpr (Alias) {
        static_assert(!Dense);
        // The selector has finished writing this row. Clamp the last
        // fragment before its two gathers, so padding reuses a real
        // column without a separate broadcast or a load from K[0].
        a = __ldg(ids + min(i, count - 1));
        b = __ldg(ids + min(i + 2, count - 1));
    } else if constexpr (!Panel) {
        a = i < count ? (Dense ? i : int(ids[i])) : 0;
        b = i + 2 < count ? (Dense ? i + 2 : int(ids[i + 2])) : 0;
    }
    const Q& query = q[r / 16];
    int u = (r % 8) * 4 + t;
    F8 acc = {};
    if constexpr (Panel) {
        static_assert(Dense);
        // All dense callers start at an aligned 16-key panel. The masked
        // suffix is allocated and initialized by the K gather. Read each
        // payload and scale pair once in native MMA lane order.
        const K& panel = k[base / 16];
#pragma unroll
        for (int g = 0; g < 8; g += 2) {
            uint4 v = __ldg(reinterpret_cast<const uint4*>(panel.data[g + l / 16]) + l % 16);
            unsigned scale = __ldg(reinterpret_cast<const unsigned*>(panel.exp[g + h / 4]) + h % 4);
            U4 frag = {v.x, v.y, v.z, v.w};
            acc = replay_fragment<Slow, false>(query, r, g, l, frag, scale, acc);
        }
    } else if constexpr (Paged && Slow) {
        // Recreate one panel fragment from two original keys. The K32
        // exponents are dynamic and must not be folded into the FP8 codes.
        auto ptr = [&](int id) { return cache + int64_t(pages[id / 16]) * pitch + id % 16 * 136; };
        auto pa = ptr(a), pb = ptr(b);
        const auto* x = reinterpret_cast<const unsigned*>(pa) + t;
        const auto* y = reinterpret_cast<const unsigned*>(pb) + t;
#pragma unroll 1
        for (int g = 0; g < 8; g += 2) {
            int j = 4 * g;
            U4 frag = {x[j], y[j], x[j + 4], y[j + 4]};
            unsigned ea = *reinterpret_cast<const unsigned short*>(pa + 128 + g);
            unsigned eb = *reinterpret_cast<const unsigned short*>(pb + 128 + g);
            acc = replay_fragment<true, false>(query, r, g, l, frag, ea | (eb << 16), acc);
        }
    } else if constexpr (!Slow) {
        // A packed panel stores each K64 pair together. Replay across
        // shards uses two K32 loads from the original physical page.
#pragma unroll
        for (int g = 0; g < 8; g += 2) {
            auto fetch = [&](std::conditional_t<Alias, unsigned, int> id) {
                if constexpr (Paged) {
                    auto data = cache + int64_t(pages[id / 16]) * pitch + id % 16 * 136;
                    auto words = reinterpret_cast<const unsigned*>(data) + g * 4 + t;
                    unsigned x = __ldg(words), y = __ldg(words + 4);
                    auto l0 = scale_lut(data[128 + g]), l1 = scale_lut(data[129 + g]);
                    return U4{expand_scaled4(x, l0), expand_scaled4(x >> 16, l0),
                              expand_scaled4(y, l1), expand_scaled4(y >> 16, l1)};
                }
                int z = id % 16 / 4 * 2 + id % 2;
                const K& p = k[id / 16];
                int lane = (z % 4) * 4 + t;
                auto v = __ldg(reinterpret_cast<const uint4*>(p.data[g + z / 4]) + lane);
                unsigned e =
                    __ldg(reinterpret_cast<const unsigned short*>(p.exp[g + z / 4]) + (z % 4) * 2 + id / 2 % 2);
                unsigned x, y;
                if constexpr (Alias) {
                    // The K64 halves use the same byte selector.
                    unsigned perm = (id & 2) ? 0x7654u : 0x3210u;
                    x = __byte_perm(v.x, v.y, perm);
                    y = __byte_perm(v.z, v.w, perm);
                } else {
                    x = (id & 2) ? v.y : v.x;
                    y = (id & 2) ? v.w : v.z;
                }
                uint2 l0 = scale_lut(e & 255), l1 = scale_lut(e >> 8);
                return U4{expand_scaled4(x, l0), expand_scaled4(x >> 16, l0), expand_scaled4(y, l1),
                          expand_scaled4(y >> 16, l1)};
            };
            U4 x = fetch(a), y = fetch(b);
#pragma unroll
            for (int j = 0; j < 2; j++) {
                U4 qa = *reinterpret_cast<const U4*>(query.data[g + j][u]);
                U4 kb = {x[2 * j], x[2 * j + 1], y[2 * j], y[2 * j + 1]};
                acc = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(qa, kb, acc, 0);
            }
        }
    } else {
#pragma unroll 4
        for (int g = 0; g < 8; g++) {
            U4 qa = *reinterpret_cast<const U4*>(query.data[g][u]);
            auto get = [&](int id) {
                int z = (id % 16) / 4 * 2 + id % 2;
                const K& p = k[id / 16];
                uint2 words = key_words<true>(p, g, z * 4 + t);
                unsigned w = (id & 2) ? words.y : words.x;
                auto lut = scale_lut(127);
                return make_uint2(expand_scaled4(w, lut), expand_scaled4(w >> 16, lut));
            };
            uint2 x = get(a), y = get(b);
            U4 kb = {x.x, x.y, y.x, y.y};
            F8 v = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(qa, kb, F8{}, 0);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int ix = base + 4 * t + j;
                int id = ix < count ? (Dense ? ix : int(ids[ix])) : 0;
                int z = id % 16 / 4 * 4 + id % 2 * 2 + id / 2 % 2;
                unsigned e = key_exp<true>(k[id / 16], g, z);
                float factor = __uint_as_float(e ? e << 23 : 0x400000);
#pragma unroll
                for (int m = 0; m < 2; m++) {
                    int p = (j / 2) * 4 + 2 * m + j % 2;
                    acc[p] += (v[p] * query.scales[g][r % 16]) * factor;
                }
            }
        }
    }
    unsigned peak = 0;
    if (!h) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int p = (j / 2) * 4 + (r / 8 % 2) * 2 + j % 2;
            float v = (Slow || Raw) ? acc[p] : acc[p] * query.scales[0][r % 16];
            unsigned raw = __float_as_uint(v);
            unsigned key = raw ^ ((raw >> 31) ? 0xffffffffu : 0x80000000u);
            dst[j + t * 4] = key;
            peak = max(peak, key);
        }
    }
    return peak;
}

// Prefix sampling only picks a histogram range. If it misses the
// cutoff, repeat a full radix pass on the keys without pruning.
// One warp scans eight adjacent bins per lane. The caller can leave
// bin at -1 when a statistical pilot did not supply enough entries.
template <bool Scatter = false, bool Reversed = false, class Scratch> DG_MOBA_DEVICE void cut_one(Scratch& s, int need) {
    __syncthreads();
    int lane = threadIdx.x % 32;
    if (threadIdx.x < 32) {
        // Reversed stores the highest score in slot zero. Keep the
        // reported threshold in logical (increasing score) order.
        static_assert(!Reversed || !Scatter);
        int a[8], x = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) x += (a[j] = s.hist[Reversed ? lane * 8 + j : 255 - lane * 8 - j]);
        int n = x;
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            int delta = __shfl_up_sync(FULL, n, d);
            if (lane >= d) n += delta;
        }
        int left = need - (n - x);
        // Locate the winning bin with three comparisons. Only the lane
        // containing the requested rank writes the residual and bin.
        int s0 = a[0] + a[1], s1 = a[2] + a[3], s2 = a[4] + a[5];
        int firstFour = s0 + s1;
        bool h = left > firstFour;
        left -= h ? firstFour : 0;
        int two = h ? s2 : s0;
        bool m = left > two;
        left -= m ? two : 0;
        int one = h ? (m ? a[6] : a[4]) : (m ? a[2] : a[0]);
        bool l = left > one;
        left -= l ? one : 0;
        if constexpr (Scatter) {
            // Each lane owns eight bins. Reuse their counts as disjoint
            // write cursors after the last scan, in descending score order.
            int base = n - x;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                s.hist[255 - lane * 8 - j] = base;
                base += a[j];
            }
        }
        if (n >= need && n - x < need) {
            s.bin = 255 - lane * 8 - (h * 4 + m * 2 + l);
            s.need = left;
            if constexpr (Scatter) {
                int odd = h ? (m ? a[7] : a[5]) : (m ? a[3] : a[1]);
                s.count = l ? odd : one;
            }
        }
    }
    __syncthreads();
}

template <bool Stream, bool Stable = false, class Scratch>
DG_MOBA_DEVICE unsigned exact_cut(Scratch& s, Buffer& b, int prev, int base, int n, int take, int* out);

// Eight descending bins per lane. The lane that owns rank 511
// publishes the physical slot, remaining rank and bin size together.
// A pilot miss leaves the caller's -1 sentinel intact. A clipped top
// bin (slot zero) must also be resolved by the full signed radix pass.
template <class Scratch> DG_MOBA_DEVICE unsigned cut_window(Scratch& s) {
    __syncthreads();
    int lane = threadIdx.x;
    if (lane < 32) {
        int a[8];
#pragma unroll
        for (int i = 0; i < 8; i++) a[i] = s.hist[8 * lane + i];
        int p0 = a[0] + a[1], p1 = a[2] + a[3], p2 = a[4] + a[5], p3 = a[6] + a[7];
        int first4 = p0 + p1, local = first4 + (p2 + p3), prefix = local;
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            int z = __shfl_up_sync(FULL, prefix, d);
            prefix += lane >= d ? z : 0;
        }
        int left = 511 - prefix + local;
        bool h = left > first4;
        left -= h ? first4 : 0;
        int two = h ? p2 : p0;
        bool m = left > two;
        left -= m ? two : 0;
        int one = h ? (m ? a[6] : a[4]) : (m ? a[2] : a[0]);
        int odd = h ? (m ? a[7] : a[5]) : (m ? a[3] : a[1]);
        bool l = left > one;
        left -= l ? one : 0;
        // 8 bits for the slot, 9 for the residual and 15 for
        // the count. Every caller has fewer than 32768 visible keys.
        if (prefix >= 511 && prefix - local < 511) {
            unsigned slot = lane * 8 + 4 * h + 2 * m + l;
            s.bin = slot | (unsigned(left) << 8) | (unsigned(l ? odd : one) << 17);
        }
    }
    __syncthreads();
    return unsigned(s.bin);
}

template <int Items, int Threads, bool Batch = false, bool Grouped = false, bool Flat = false, bool Defer = false>
__global__ void medium(const Q* q, const K* k, const Key* keys, Buffer* buffers, int* ids, int width, int start) {
    // Scheduled rows above 4K delegate exact ranking to a separate warp.
    // The final histogram already gives the number of tied keys.
    // The scheduled 4K launch pairs one ID-only row with one ranked
    // row. Even the last ranked row has at most 1023 valid keys.
    constexpr int Width = Items * Threads;
    constexpr bool Direct = Grouped && Width == 1024;
    static_assert(!Grouped || (Items <= 32 && Width % 1024 == 0));
    constexpr bool Signed = Grouped && Width >= 2048;
    static_assert(!Signed || (Width <= (Flat ? 16384 : 12288) && Threads % 32 == 0));
    // The last 1024 columns can span a partial pair stripe (e.g. 160
    // threads). Round up to include every affected pair.
    constexpr int Tail = 2 * ((1024 + 2 * Threads - 1) / (2 * Threads));

    struct PrefixScratch {
        int hist[256], need, bin, count, better;
    };

    struct alignas(16) AlignedPrefix : PrefixScratch {};

    using Scratch = std::conditional_t<Signed, AlignedPrefix, PrefixScratch>;
    __shared__ std::conditional_t<Grouped, Scratch, Radix> s;
    // An append of at most 2048 rows to the first 4K has no ID-only half.
    const bool twin = Direct && (!Flat || start == 0);
    int t = threadIdx.x, row = blockIdx.x + (twin ? 2048 : 0), n = (start + row) / 4;
    auto* out = ids + row * 511;
    Buffer& b = buffers[row];
    if (twin) {
        // Reverse only the independent ID-only rows. A longer
        // ranked prefix is paired with a shorter early prefix.
        int early = 2047 - blockIdx.x;
        // The 511-ID rows start at different alignments. Exactly three
        // scalar elements surround the 127 aligned four-word stores.
        int* dst = ids + early * 511;
        int first = (-reinterpret_cast<uintptr_t>(dst) >> 2) & 3;
        if (t < 3) {
            int i = t + (t < first ? 0 : 508);
            dst[i] = i < early / 4 ? i : -1;
        }
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int i = first + 4 * (j * Threads + t);
            if (j == 0 || t < 63) {
                *reinterpret_cast<int4*>(dst + i) =
                    make_int4(i < early / 4 ? i : -1, i + 1 < early / 4 ? i + 1 : -1,
                              i + 2 < early / 4 ? i + 2 : -1, i + 3 < early / 4 ? i + 3 : -1);
            }
        }
        if (!t) buffers[early].count = buffers[early].bin = 0;
    } else if (n <= 511) {
        for (int i = t; i < 511; i += Threads) out[i] = i < n ? i : -1;
        if (!t) b.count = b.bin = 0;
        return;
    }
    // Issue the read-only pair loads before clearing the histogram.
    // Keep the direct radix and generic launch on their original schedule.
    if constexpr (!Signed) {
        // Direct radix initializes the histogram in each pass.
        if constexpr (!Direct)
            for (int i = t; i < 256; i += Threads) s.hist[i] = 0;
        if (!t) s.better = s.count = 0;
    }
    auto x = keys + row * width;
    int v[Items];
    unsigned pairs[Signed ? Items / 2 : 1];
    constexpr int Pack = Batch ? 2 : Items * Threads <= 2048 ? 4 : 2;

    int first = t * Pack;
    static_assert(!Flat || Grouped);
    if constexpr (Grouped && !Flat) {
        // Two 8-row stripes of 32 keys per row. The mask and output
        // IDs use logical coordinates, including on the slow path.
        static_assert(Batch && Pack == 2);
        x = keys + (row & ~7) * width + (row & 7) * 32;
        first = (first & ~63) * 8 + (first & 7) + ((first & 48) >> 1) + ((first & 8) << 5);
    }
#pragma unroll
    for (int j = 0; j < Items / Pack; j++) {
        int i = (t + j * Threads) * Pack;
        using V = std::conditional_t<Pack == 4, uint2, unsigned>;
        // The aligned 4096-query grid has at most 1024 future keys.
        // The final stripe is allocated in full but only its visible
        // entries may participate in the pilot, histogram or replay.
        V raw;
        if constexpr (Signed) {
            // At 8K the unconditional tail load schedules better than
            // predication. The causal mask below still applies to both.
            raw = (Width == 2048 || j * Pack < Items - Tail || i < n)
                      ? __ldg(reinterpret_cast<const V*>(x + first + j * Threads * Pack * (Flat ? 1 : 8)))
                      : V{};
        } else {
            raw = (Grouped || i < n)
                      ? *reinterpret_cast<const V*>(x + first + j * Threads * Pack * (Grouped && !Flat ? 8 : 1))
                      : V{};
        }
        if constexpr (Signed) {
            // The last aligned pair may straddle the causal boundary.
            // Zero cannot pass the positive pilot. Restore the masked
            // suffix separately when converting to full radix order.
            if (j * Pack >= Items - Tail && i + 1 >= n) raw = i >= n ? 0u : raw & 65535u;
            pairs[j] = raw;
        }
        if constexpr (Direct) {
            // These rows always see at least 512 keys. Convert both
            // digits together and guard the remaining half-row in pairs.
            unsigned key = raw ^ (__prmt(raw, raw, 0xbb99) | 0x80008000u);
            if (j >= Items / 4 && i + 1 >= n) key = i >= n ? 0u : key & 65535u;
            v[2 * j] = key & 65535u;
            v[2 * j + 1] = key >> 16;
            continue;
        }
#pragma unroll
        for (int k = 0; k < Pack; k++) {
            if constexpr (Signed) {
                // A positive cutoff can compare signed prefixes directly.
                // Zero also represents masked lanes until full radix replay.
                v[j * Pack + k] = short(reinterpret_cast<Key*>(&raw)[k]);
            } else {
                v[j * Pack + k] = i + k < n ? int(order16(reinterpret_cast<Key*>(&raw)[k])) : 0;
            }
        }
    }
    if constexpr (Signed) {
        static_assert(Threads >= 64);
        if (t < 64) reinterpret_cast<int4*>(s.hist)[t] = make_int4(0, 0, 0, 0);
        if (!t) s.better = s.count = 0;
    }
    // At 4K the causal cutoff can lie on either side of zero. A
    // direct high/low-byte selection is cheaper than estimating a range.
    // The 4K fast path packs signed binary16 scores, the explicit-scale
    // path packs FP32 high words. Both use the same monotone sign map.
    // Rounding can only merge bins. Replay resolves the ties.
    int cut = 0, needed = 511, window_count = 0;
    bool refine = Direct;
    if constexpr (!Direct) {
        int lo;
        if constexpr (Batch && (Items >= 12 || Signed)) {
            // A warp sample places a 256-bin window. Verify the rank inside
            // the window or replay both digits over all visible keys.
            if (t < 32) {
                int high = 0;
                if constexpr (Signed) {
                    static_assert(Items % 4 == 0);
#pragma unroll
                    for (int i = 0; i < Items / 4; i++) high = __vmaxs2(high, pairs[i]);
                    high = max(high & 65535, high >> 16);
                } else {
#pragma unroll
                    for (int i = 0; i < Items / 2; i++) high = max(high, v[i]);
                }
                // One exceptional K can dominate a whole-warp maximum.
                // For signed rows use the lower envelope of independent
                // maxima. A misplaced window takes the exact radix path.
                constexpr int Lanes = Signed ? (Width == 2048 ? 16 : 8) : 32;
                // With a regular key pattern, adjacent lanes can all sample
                // the same low band. Interleave the four groups across the
                // warp at these strides without adding shuffles or loads.
                constexpr bool Spread = Signed && (Width == 3072 || Width == 4096 || Width == 6144);
                if constexpr (Spread) {
#pragma unroll
                    for (int i = 16; i >= 4; i /= 2) high = max(high, __shfl_xor_sync(FULL, high, i));
#pragma unroll
                    for (int i = 1; i <= 2; i *= 2) high = min(high, __shfl_xor_sync(FULL, high, i));
                } else {
#pragma unroll
                    for (int i = Lanes / 2; i; i /= 2) high = max(high, __shfl_xor_sync(FULL, high, i));
#pragma unroll
                    for (int i = Lanes; i < 32; i *= 2) high = min(high, __shfl_xor_sync(FULL, high, i));
                }
                constexpr int below = Width == 3072 ? 330 : Width == 5120 ? 280 : Width >= 8192 ? 205 : 250;
                // Only the amount of work depends on this pilot estimate.
                constexpr int adjust = Width == 3072   ? -24
                                       : Width == 4096 ? 24
                                       : Width == 5120 ? -32
                                       : Width == 6144 ? -40
                                       : Width == 7168 ? -24
                                                       : 0;
                int margin = Signed ? below - 50 + adjust : below;
                if constexpr (Signed && Width == 2048) {
                    // The earliest rows select nearly half of all keys. As
                    // n approaches 1024, lower the pilot in log-magnitude
                    // units. This estimate cannot discard a winner. Both
                    // clipped ends still trigger full signed radix repair.
                    // 0x4480 is the high word of 1024.f. The 980 and
                    // 370 offsets tune the pilot, not the target rank.
                    int distance = 0x4480 - (__float_as_int(float(n - 980)) >> 16);
                    // Near the median the signed cutoff often lies
                    // below the usual window in the earliest 768 rows.
                    margin = 370 + ((3 * distance) >> 2) + (n < 1216 ? 60 : 0);
                }
                if (t == 0) {
                    s.need = max(1, high - margin);
                    s.bin = -1;
                }
            }
            __syncthreads();
            lo = s.need;
        } else {
            __syncthreads();
            constexpr int Pilot = Items * Threads <= 2048 ? Items * Threads : 1024;
#pragma unroll
            for (int j = 0; j < Pilot / Threads; j++) {
                // The unscaled dot covers larger magnitudes. Keep the sign
                // bands disjoint and refine a saturated tail exactly below.
                if constexpr (Batch) {
                    int sign = v[j] >> 15;
                    int bin = int(v[j] >> 4) - (sign ? 3040 : 928);
                    atomicAdd(s.hist + sign * 128 + min(127, max(0, bin)), 1);
                } else
                    atomicAdd(s.hist + bucket(v[j] << 16), 1);
            }
            int target = Pilot == Items * Threads ? 511 : min(Pilot, (888 * 1024 + n - 1) / n);
            if constexpr (Batch)
                cut_one(s, target);
            else
                cutoff(s, target);
            int bin = s.bin;
            __syncthreads();
            if constexpr (Batch)
                lo = (bin + (bin >= 128 ? 2912 : 928)) * 16;
            else
                lo = (bin + (bin >= 128 ? 2880 : 960)) * 16;
            for (int i = t; i < 256; i += Threads) s.hist[i] = 0;
            if (t == 0) s.bin = -1;
            __syncthreads();
        }
        if constexpr (Signed) {
            // sat16(lo - 32513 - key) has high byte 0x80 precisely
            // for keys >= lo, including the clipped high bucket. The
            // low byte is the reversed bucket. Zero padding never votes.
            // On PPU0015 the checked schedule batches the two predicates
            // per pair and uses non-returning masked shared atomics.
            unsigned delta = ((unsigned(lo) - 32513u) & 65535u) * 0x10001u;
#pragma unroll
            for (int j = 0; j < Items / 2; j++) {
                unsigned d = __vsubss2(delta, pairs[j]);
                if (short(d) < -32512) atomicAdd(s.hist + (d & 255), 1);
                if (int(d) < int(0x81000000u)) atomicAdd(s.hist + ((d >> 16) & 255), 1);
            }
        } else {
#pragma unroll
            for (int j = 0; j < Items; j++)
                if (v[j] >= lo) atomicAdd(s.hist + min(255, v[j] - lo), 1);
        }
        if constexpr (Signed) {
            unsigned info = cut_window(s);
            int slot = info & 255;
            refine = info == ~0u || slot == 0;
            if (!refine) {
                cut = 255 - slot + lo;
                needed = (info >> 8) & 511;
                window_count = info >> 17;
            }
        } else {
            if constexpr (Batch)
                cut_one(s, 511);
            else
                cutoff(s, 511);
            refine = s.bin < 0 || s.bin == 255;
            if (!refine) {
                cut = s.bin + lo;
                needed = s.need;
            }
        }
    }
    if (refine) {
        if constexpr (Signed) {
// Replicate the sign of each high byte with PRMT. This
// implements order16 twice and keeps the ordered pair for
// the final comparisons. Masked entries rank below -inf.
#pragma unroll
            for (int j = 0; j < Items / 2; j++) {
                unsigned x = pairs[j];
                unsigned y = x ^ (__prmt(x, x, 0xbb99) | 0x80008000u);
                int i = 2 * (t + j * Threads);
                if ((j + 1) * 2 > Items - Tail && i + 1 >= n) y = i >= n ? 0u : y & 65535u;
                // Only the repaired path converts the comparison keys.
                // Keep radix digits unsigned for both histogram passes.
                pairs[j] = y ^ 0x80008000u;
                v[2 * j] = y & 65535;
                v[2 * j + 1] = y >> 16;
            }
        }
        // Sample two separated keys per lane. This decision changes only the
        // way we reserve counts, never which keys enter the histogram.
        bool groupHigh = false, groupLow = false;
        if constexpr (Signed) {
            unsigned sample = unsigned(v[0]) | (unsigned(v[Items / 2]) << 16);
            unsigned diff = sample ^ __shfl_sync(FULL, sample, 0);
            groupHigh = __popc(__ballot_sync(FULL, (diff & 0xff00ff00u) == 0)) >= 8;
            groupLow = __all_sync(FULL, diff == 0);
        }
        for (int shift = 8; shift >= 0; shift -= 8) {
            for (int i = t; i < 256; i += Threads) s.hist[i] = 0;
            __syncthreads();
#pragma unroll
            for (int j = 0; j < Items; j++) {
                int k = v[j];
                // A masked suffix can otherwise serialize hundreds of
                // useless increments to bin zero on the first pass.
                bool use = shift || (k & 0xff00) == cut;
                if constexpr (Signed) {
                    if (j >= Items - Tail) use = use && (t + j / 2 * Threads) * 2 + j % 2 < n;
                } else if constexpr (Direct) {
                    int id = (t + j / 2 * Threads) * 2 + j % 2;
                    use = (j < Items / 2 || id < n) && use;
                }
                unsigned bin = (unsigned(k) >> shift) & 255;
                if (Signed && (shift ? groupHigh : groupLow)) {
                    // Full warp participates. Noncontributors match only
                    // sentinel 256 and never reserve a histogram slot.
                    unsigned peers = __match_any_sync(FULL, use ? bin : 256u);
                    if (use && (t & 31) == 31 - __clz(peers)) atomicAdd(s.hist + bin, __popc(peers));
                } else if (use)
                    atomicAdd(s.hist + bin, 1);
            }
            if constexpr (Grouped)
                cut_one(s, needed);
            else
                cutoff(s, needed);
            cut |= s.bin << shift;
            needed = s.need;
            // cut_one already published bin/need. The next digit clears
            // only hist, then synchronizes before rewriting bin/need.
            // After the last digit the histogram remains read-only.
            if constexpr (!Signed) {
                if (!Direct || shift) __syncthreads();
            }
        }
    }
    // In the scheduled layout, route the cutoff bin directly to
    // its final destination. No ID staging or post-scatter barrier.
    int count = 0;
    int* boundary = nullptr;
    if constexpr (Grouped) {
        count = Signed && !refine ? window_count : s.hist[s.bin];
        boundary = count == needed ? out + 511 - needed : reinterpret_cast<int*>(b.ids);
    }
    if constexpr (Batch && Items > 4) {
        unsigned g = 0, e = 0;
        if constexpr (Grouped) {
            // Pairs are already signed for the fast and repaired paths.
            // Only the direct 4K radix path still has unsigned digits.
            int cmp = refine ? cut - 32768 : cut;
            unsigned delta = (unsigned(Signed ? cmp : -1 - cmp) & 65535u) * 0x10001u;
            if constexpr (Signed) {
                // Each PRMT selects four sign bits and replicates each
                // into a byte. In CLZ order the bytes are high j, high
                // j+8, low j, low j+8. This preserves take()'s ID map.
                static_assert(Items >= 16 && Items <= 32);
                // A full cutoff bin needs no separate tie allocation.
                // cmp > INT16_MIN makes the inclusive test strict at
                // cmp-1 without crossing the packed signed boundary.
                if (count == needed && cmp > -32768) {
                    unsigned lower = (unsigned(cmp - 1) & 65535u) * 0x10001u;
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        unsigned a = __vsubss2(lower, pairs[i]);
                        unsigned b = i + 8 < Items / 2 ? __vsubss2(lower, pairs[i + 8]) : 0u;
                        g |= __prmt(a, b, 0xbf9d) & (0x80808080u >> i);
                    }
                    e = g; // The common XOR below clears the tie mask.
                } else {
                    auto signs = [&](int i) {
                        if (i >= Items / 2) return make_uint2(0, 0);
                        unsigned gt = __vsubss2(delta, pairs[i]);
                        return make_uint2(gt, __vaddss2(gt, 0xffffffffu));
                    };
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        uint2 a = signs(j), b = signs(j + 8);
                        unsigned mask = 0x80808080u >> j;
                        g |= __prmt(a.x, b.x, 0xbf9d) & mask;
                        e |= __prmt(a.y, b.y, 0xbf9d) & mask;
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < Items; j += 2) {
                    unsigned pair = (v[j] & 65535u) | (unsigned(v[j + 1]) << 16);
                    unsigned a = __vaddss2(pair ^ 0x80008000u, delta);
                    unsigned b = __vaddss2(a, 0x00010001u);
                    g |= (a & 0x80008000u) >> (j / 2);
                    e |= (b & 0x80008000u) >> (j / 2);
                }
            }
            e ^= g;
            if constexpr (!Signed) {
                constexpr unsigned active = ((1u << (Items / 2)) - 1u) << (16 - Items / 2);
                g ^= active * 0x10001u;
            }
        } else {
#pragma unroll
            for (int j = 0; j < Items; j++) {
                if (v[j] > cut) g |= 1u << j;
                if (v[j] == cut) e |= 1u << j;
            }
        }
        // The large CTA can reserve ties before writing winners. The
        // smaller CTA can issue its winner reservation without a branch.
        constexpr bool Early = Grouped && Threads == 256;
        unsigned eq = 0;
        if constexpr (Early) {
            if (e && count <= CAP) eq = atomicAdd(&s.count, __popc(e));
        }
        auto take = [&](unsigned& mask) {
            if constexpr (Grouped) {
                int bit = __clz(mask);
                mask ^= 0x80000000u >> bit;
                // Fold the half-word correction into two integer MADs.
                if constexpr (Signed) return (2 * t + 1) + bit * (2 * Threads) - (bit >> 4) * (32 * Threads + 1);
                return (2 * t + 1) + (bit & 15) * (2 * Threads) - (bit >> 4);
            } else {
                int j = __ffs(mask) - 1;
                mask &= mask - 1;
                return Pack * t + (j / Pack) * Pack * Threads + (j % Pack);
            }
        };
        if ((Grouped && !Early) || g) {
            unsigned pos = atomicAdd(&s.better, __popc(g));
            constexpr int Unroll = Grouped ? (Early ? 4 : 6) : 1;
#pragma unroll Unroll
            while (g) out[pos++] = take(g);
        }
        if (e && count <= CAP) {
            unsigned pos = Early ? eq : atomicAdd(&s.count, __popc(e));
            while (e && (Grouped || pos < CAP)) {
                int id = take(e);
                if constexpr (Grouped)
                    boundary[pos++] = id;
                else
                    s.ids[pos++] = id;
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < Items; j++) {
            if (v[j] > cut) out[atomicAdd(&s.better, 1)] = Pack * t + (j / Pack) * Pack * Threads + (j % Pack);
            if (v[j] == cut) {
                int at = atomicAdd(&s.count, 1);
                if (at < CAP) s.ids[at] = Pack * t + (j / Pack) * Pack * Threads + (j % Pack);
            }
        }
    }
    if constexpr (!Grouped) {
        __syncthreads();
        count = s.count;
        if (count == needed) {
            for (int i = t; i < count; i += Threads) out[511 - needed + i] = s.ids[i];
        } else if constexpr (Items * Threads <= 2048 && !Defer) {
            bool slow = *reinterpret_cast<const unsigned*>(k + width / 16) != 0;
            for (int i = t / 32 * 16; i < count; i += Threads / 2) {
                if (!slow)
                    replay<false, false>(q, k, row, s.ids, i, count, s.values + i);
                else
                    replay<false, true>(q, k, row, s.ids, i, count, s.values + i);
            }
            __syncthreads();
            for (int i = t; i < count; i += Threads) {
                unsigned val = s.values[i];
                int rank = 0;
                for (int j = 0; j < count; j++) rank += s.values[j] > val || (s.values[j] == val && j < i);
                if (rank < needed) out[511 - needed + rank] = s.ids[i];
            }
        } else if (count <= CAP) {
            for (int i = t; i < count; i += Threads) b.ids[i] = s.ids[i];
        }
    }
    if (!t) {
        const bool full = Grouped && count > CAP;
        b.bin = full ? -1 : needed;
        // Publish the same radix key whether the signed window hit or missed.
        b.hist[0] = cut + ((Signed && !refine) ? 32768 : 0);
        b.count = count == needed ? 0 : full ? -1 : count;
    }
    if constexpr (Direct && !Defer) {
        // This aligned 4K CTA sees at most 1023 causal keys. There is
        // no over-capacity case. A complete cutoff bin is already final.
        if (count == needed) return;
        // Finish ID publication and all histogram reads before reusing
        // its storage for up to eight 16-key replay fragments.
        __syncthreads();
        unsigned* values = count <= 128 ? reinterpret_cast<unsigned*>(s.hist) : b.values;
        bool slow = *reinterpret_cast<const unsigned*>(k + width / 16) != 0;
        for (int i = t / 32 * 16; i < count; i += Threads / 2) {
            // IDs were produced by this CTA. Do not use read-only alias loads.
            if (!slow)
                replay<false, false>(q, k, row, b.ids, i, count, values + i);
            else
                replay<false, true>(q, k, row, b.ids, i, count, values + i);
        }
        __syncthreads();
        if (count > 128) {
            exact_cut<false>(s, b, 0, 0, count, needed, out + 511 - needed);
            return;
        }
        // After the large-bin return all exact values reside in TSM.
        // Keep these loads in shared address space and prefetch the ID
        // before the rank loop. Unroll independent comparisons in groups.
        for (int i = t; i < count; i += Threads) {
            unsigned v = static_cast<unsigned>(s.hist[i]);
            unsigned id = b.ids[i];
            int rank = 0;
#pragma unroll 8
            for (int j = 0; j < count; j++) {
                unsigned other = static_cast<unsigned>(s.hist[j]);
                rank += other > v || (other == v && j < i);
            }
            if (rank < needed) out[511 - needed + rank] = id;
        }
    }
}

template <bool Alias>
DG_MOBA_DEVICE void resolve_row(const Q* q, const K* k, const Buffer* buffers, int* ids, int width, unsigned* exact,
                                int row) {
    int t = threadIdx.x;
    auto& b = buffers[row];
    int count = b.count;
    if (!count || count > CAP) return;
    bool slow = *reinterpret_cast<const unsigned*>(k + width / 16) != 0;
    for (int i = t / 32 * 16; i < count; i += blockDim.x / 2)
        if (!slow)
            replay<false, false, false, Alias>(q, k, row, b.ids, i, count, exact + i);
        else
            replay<false, true, false, Alias>(q, k, row, b.ids, i, count, exact + i);
    __syncthreads();
    constexpr int RankUnroll = Alias ? 4 : 1;
    for (int i = t; i < count; i += blockDim.x) {
        unsigned v = exact[i];
        unsigned id = Alias ? b.ids[i] : 0;
        int rank = 0;
#pragma unroll RankUnroll
        for (int j = 0; j < count; j++) rank += exact[j] > v || (exact[j] == v && j < i);
        if (rank < b.bin) ids[row * 511 + 511 - b.bin + rank] = Alias ? id : b.ids[i];
    }
}

template <int = 0>
__global__ void resolve(const Q* q, const K* k, const Buffer* buffers, int* ids, int width) {
    __shared__ unsigned exact[CAP];
    resolve_row<false>(q, k, buffers, ids, width, exact, blockIdx.x);
}

// Rare large boundary buckets: radix-select the missing low bits in
// shared memory. Never allocate a full-precision row or cap the tie count.
template <bool Raw = false>
__global__ void overflow(const Q* q, const K* k, const Key* keys, const Buffer* buffers, int* ids, int rows,
                         int width, int start) {
    __shared__ Radix s;
    int t = threadIdx.x;
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        auto& b = buffers[r];
        if (b.count <= CAP) continue;
        bool slow = *reinterpret_cast<const unsigned*>(k + width / 16) != 0;
        int n = (start + r) / 4, need = b.bin;
        unsigned prefix = unsigned(b.hist[0]) << 16, mask = 0xffff0000u;
        if (!t) {
            s.ties = 0;
            s.better = 511 - need;
        }
        for (int shift = 8; shift >= -8; shift -= 8) {
            s.hist[t] = 0;
            __syncthreads();
            for (int f = 0; f < n; f += 128) {
                int pos = f + t / 32 * 16;
                bool use = pos + t % 32 < n && t % 32 < 16 &&
                           order16(keys[r * width + pos + t % 32]) == unsigned(b.hist[0]);
                bool any = __any_sync(FULL, use);
                if (any) {
                    if (!slow)
                        replay<true, false, Raw>(q, k, r, nullptr, pos, n, s.values + t / 32 * 16);
                    else
                        replay<true, true>(q, k, r, nullptr, pos, n, s.values + t / 32 * 16);
                }
                __syncthreads();
                if (use) {
                    unsigned v = s.values[t / 32 * 16 + t % 32];
                    if (shift >= 0) {
                        if ((v & mask) == prefix) atomicAdd(s.hist + ((v >> shift) & 255), 1);
                    } else if (v >= prefix) {
                        int at = (v > prefix) ? atomicAdd(&s.better, 1) : 511 - need + atomicAdd(&s.ties, 1);
                        if (at < 511) ids[r * 511 + at] = pos + t % 32;
                    }
                }
                __syncthreads();
            }
            if (shift >= 0) {
                cutoff(s, need);
                need = s.need;
                prefix |= unsigned(s.bin) << shift;
                mask |= 255u << shift;
                __syncthreads();
            }
        }
    }
}

// Retain small boundaries in shared memory. Large lists reuse the
// per-row value buffer for a linear-time radix selection.
struct FinishRadix {
    int hist[256], need, bin, count, better;
    unsigned values[128];
};

// Select exact ordered bits. The source is either a list of gathered
// candidates, or a running Top511 followed by up to 1024 fresh scores.
// The latter has implicit column IDs for the fresh part.
template <bool Stream, bool Stable, class Scratch>
DG_MOBA_DEVICE unsigned exact_cut(Scratch& s, Buffer& b, int prev, int base, int n, int take, int* out) {
    int t = threadIdx.x, need = take;
    unsigned prefix = 0, mask = 0;
    auto slot = [&](int i) {
        if constexpr (!Stream) return i;
        if (!base) return 1024 + i;
        return i < 511 ? prev + i : 1024 + i - 511;
    };
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += blockDim.x) s.hist[i] = 0;
        __syncthreads();
        for (int i = t; i < n; i += blockDim.x) {
            unsigned v = b.values[slot(i)];
            if ((v & mask) == prefix) atomicAdd(s.hist + ((v >> shift) & 255), 1);
        }
        cut_one(s, need);
        prefix |= unsigned(s.bin) << shift;
        mask |= 255u << shift;
        need = s.need;
        __syncthreads();
    }
    // A split tie must use the same (score, -ID) order as the short
    // boundary resolver. Reuse the histogram only for a genuine tie.
    // Every logical column in this slab fits in the low 24 bits.
    auto column = [&](int at) -> unsigned {
        return Stream && at >= 1024 ? base + at - 1024 : b.ids[at];
    };
    unsigned last = ~0u;
    if constexpr (Stable) {
        int equal = s.hist[prefix & 255];
        __syncthreads();
        if (equal > need) {
            unsigned key = 0, matched = 0;
            int left = need;
            for (int shift = 16; shift >= 0; shift -= 8) {
                for (int i = t; i < 256; i += blockDim.x) s.hist[i] = 0;
                __syncthreads();
                for (int i = t; i < n; i += blockDim.x) {
                    int at = slot(i);
                    if (b.values[at] != prefix) continue;
                    unsigned inv = ~column(at);
                    if ((inv & matched) == key) atomicAdd(s.hist + ((inv >> shift) & 255), 1);
                }
                cut_one(s, left);
                key |= unsigned(s.bin) << shift;
                matched |= 255u << shift;
                left = s.need;
                __syncthreads();
            }
            last = (~key) & 0xffffffu;
        }
    }
    if (!t) {
        s.count = 0;
        s.better = 0;
    }
    __syncthreads();
    for (int i = t; i < n; i += blockDim.x) {
        int at = slot(i);
        unsigned v = b.values[at];
        if (v >= prefix && (v != prefix || column(at) <= last)) {
            int j = v > prefix ? atomicAdd(&s.better, 1) : take - need + atomicAdd(&s.count, 1);
            if (j < take) {
                unsigned id = column(at);
                if (out)
                    out[j] = id;
                else {
                    b.values[512 - prev + j] = v;
                    b.ids[512 - prev + j] = id;
                }
            }
        }
    }
    __syncthreads();
    return prefix;
}

// Eight lanes per candidate. Match the K32 FP32 reference reduction for
// the cutoff bucket only. Read K from its contiguous 136-byte source.
DG_MOBA_DEVICE unsigned refine_keys(const Q* q, const Byte* cache, const int* pages, int64_t pitch,
                                    int row, const unsigned* columns, int count, unsigned* scores, int base = 0) {
    int lane = threadIdx.x & 7, r = row & 15;
    int start = threadIdx.x / 8;
    if ((start & ~3) >= count) return 0;
    const Q& panel = q[row / 16];
    unsigned query[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        query[i] = panel.data[lane][(r & 7) * 4 + i / 2][r / 8 + (i % 2) * 2];
    float qs = panel.scales[lane][r];
    unsigned peak = 0;
    auto address = [&](int at) {
        int index = min(at, count - 1);
        unsigned id = columns ? columns[index] : unsigned(base + index);
        return cache + int64_t(__ldg(pages + id / 16)) * pitch + id % 16 * 136;
    };
    const Byte* key = address(start);
    for (int at = start; (at & ~3) < count; at += blockDim.x / 8) {
        uint2 x0 = __ldg(reinterpret_cast<const uint2*>(key) + lane * 2);
        uint2 x1 = __ldg(reinterpret_cast<const uint2*>(key) + lane * 2 + 1);
        U4 bits = {x0.x, x0.y, x1.x, x1.y};
        unsigned e = __ldg(key + 128 + lane);
        // Start the next page walk before consuming this K32 fragment.
        int next = at + blockDim.x / 8;
        if ((next & ~3) < count) key = address(next);
        float scale = __uint_as_float(e ? e << 23 : 0x400000);
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            unsigned word = bits[i];
#pragma unroll
            for (int h = 0; h < 2; h++) {
                unsigned digits = word >> (16 * h);
                // All E2M1 numbers are exact halves with a zero low byte.
                // Keep Q packed until use and preserve the FP32 FMA order.
                unsigned mag = __byte_perm(0x3e3c3800u, 0x46444240u, digits & 0x7777u);
                unsigned hi = mag | __byte_perm(0x8000u, 0, (digits >> 3) & 0x1111u);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    unsigned kv = __byte_perm(0, hi, j ? 0x7060 : 0x5040);
                    unsigned short q8 = query[i * 2 + h] >> (16 * j);
                    unsigned q16;
                    asm("ppu.cvt.rn.f16x2.e4m3x2 %0,%1;" : "=r"(q16) : "h"(q8));
                    float2 x = __half22float2(__builtin_bit_cast(__half2_raw, kv));
                    float2 y = __half22float2(__builtin_bit_cast(__half2_raw, q16));
                    sum = __fmaf_rn(x.x, y.x, sum);
                    sum = __fmaf_rn(x.y, y.y, sum);
                }
            }
        }
        sum = sum * qs * scale;
#pragma unroll
        for (int delta = 4; delta; delta /= 2) sum += __shfl_xor_sync(FULL, sum, delta);
        if (!lane && at < count) {
            unsigned value = ordered(sum);
            scores[at] = value;
            peak = max(peak, value);
        }
    }
    return peak;
}


// A full row of ties must not trigger repeated Q/K reads. Split the
// existing buffer into two disjoint winner lists and one staging area.
// Each chunk replaces the older list with the Top511 of their union.
template <bool Panel = false, bool Precise = false>
DG_MOBA_DEVICE void stream_row(const Q* q, const K* k, int row, Buffer& b, int* out, int n, bool slow,
                               FinishRadix& s, const Byte* cache = nullptr, const int* pages = nullptr,
                               int64_t pitch = 0) {
    // Slots [0,511) and [512,1023) alternate. The remaining 1024
    // slots hold a fresh chunk including any padded final MMA lanes.
    static_assert(CAP >= 2048);
    int t = threadIdx.x, prev = 0;
    // Padding can produce an all-zero query and an entire row of ties.
    // On the bounded scale path every expanded K is finite. Check both
    // signs of zero before replaying the cache for such a row.
    if (!slow && n >= 511) {
        unsigned bits = 0;
        if (t < 32) {
            auto p = q[row / 16].data[t / 4][row % 8 * 4 + t % 4];
            int side = row % 16 / 8;
            bits = (p[side] | p[side + 2]) & 0x7f7f7f7fu;
        }
        if (!__syncthreads_or(bits != 0)) {
            for (int i = t; i < 511; i += blockDim.x) out[i] = i;
            if (!t) b.count = 0;
            return;
        }
    }
    unsigned cutoff = 0;
    for (int base = 0; base < n; base += 1024) {
        int count = min(1024, n - base);
        unsigned peak = 0;
        if constexpr (Precise) {
            // Overflow must follow the same K32 arithmetic as a small
            // boundary, including a clipped row of near-tied scores.
            peak = refine_keys(q, cache, pages, pitch, row, nullptr, count, b.values + 1024, base);
        } else {
            for (int j = t / 32 * 16; j < count; j += blockDim.x / 2) {
                auto dst = b.values + 1024 + j;
                unsigned v = slow ? replay<true, true, false, false, Panel>(q, k, row, nullptr, base + j, n, dst)
                                  : replay<true, false, true, false, Panel>(q, k, row, nullptr, base + j, n, dst);
                peak = max(peak, v);
            }
        }
        // Keep the previous 511 IDs if no new score beats the exact cutoff.
        // Padded lanes can force an extra merge but never suppress one.
        bool merge = __syncthreads_or(!base || peak > cutoff);
        if (!merge) {
            if (base + count == n)
                for (int i = t; i < 511; i += blockDim.x) out[i] = b.ids[prev + i];
            continue;
        }
        cutoff = exact_cut<true, Precise>(s, b, prev, base, count + (base ? 511 : 0), 511,
                                 base + count == n ? out : nullptr);
        prev = 512 - prev;
    }
    if (!t) b.count = 0;
}

DG_MOBA_DEVICE void finish_window(const Q* q, const K* k, Buffer* buffers, int* ids, int width, int row, int n,
                                  bool slow, FinishRadix& s) {
    int warp = threadIdx.x / 32;
    auto& b = buffers[row];
    int count = b.count;
    if (count < 0 || count > CAP) {
        stream_row(q, k, row, b, ids + row * 511, n, slow, s);
    } else if (count <= 128) {
        resolve_row<true>(q, k, buffers, ids, width, s.values, row);
    } else {
        for (int i = warp * 16; i < count; i += blockDim.x / 2) {
            if (!slow)
                replay<false, false, false, true>(q, k, row, b.ids, i, count, b.values + i);
            else
                replay<false, true, false, true>(q, k, row, b.ids, i, count, b.values + i);
        }
        __syncthreads();
        exact_cut<false>(s, b, 0, 0, count, b.bin, ids + row * 511 + 511 - b.bin);
    }
}

// Adjacent lanes check rows a grid stride apart so a short run of ties
// does not serialize on a single CTA. All warps traverse the same mask.
template <int Group, class Test, class Run>
DG_MOBA_DEVICE void pending_rows(Test test, Run run) {
    static_assert(Group >= 1 && Group <= 32);
    int lane = threadIdx.x % 32;
    auto row = [&](int i) { return int(blockIdx.x + i * gridDim.x); };
    unsigned mask = __ballot_sync(FULL, lane < Group && test(row(lane)));
    while (mask) {
        __syncthreads();
        run(row(__ffs(mask) - 1));
        mask &= mask - 1;
    }
}

template <int Group, bool Full>
__global__ __maxnreg__(192) void finish_pruned(const Q* q, const K* k, Buffer* buffers, int* ids, int width, int start) {
    __shared__ FinishRadix s;
    pending_rows<Group>([&](int r) { return buffers[r].count != 0; }, [&](int r) {
        bool slow = *reinterpret_cast<const unsigned*>(k + width / 16);
        finish_window(q, k, buffers, ids, width, r, Full ? width : (start + r) / 4, slow, s);
    });
}

// Bound register use on the four-warp replay grid. The common short
// boundary shares its register allocation with the streaming fallback.
template <bool Finish = false, bool Full = false>
__global__ __maxnreg__((Finish ? 72 : 252)) void window_fallback(const Q* q, const K* k, Buffer* buffers, int* ids,
                                                                 int width, int start) {
    int row = blockIdx.x;
    __shared__ std::conditional_t<Finish, FinishRadix, Radix> s;
    auto& b = buffers[row];
    int count = b.count;
    if (!count || (!Finish && count != -1)) return;
    int t = threadIdx.x, lane = t % 32, warp = t / 32, n = Full ? width : (start + row) / 4;
    bool slow = *reinterpret_cast<const unsigned*>(k + width / 16);
    if constexpr (Finish) {
        finish_window(q, k, buffers, ids, width, row, n, slow, s);
    } else {
        unsigned prefix = 0, mask = 0;
        int need = 511;
        for (int shift = 24; shift >= -8; shift -= 8) {
            for (int j = t; j < 256; j += blockDim.x) s.hist[j] = 0;
            if (!t) {
                s.count = 0;
                s.better = 0;
            }
            __syncthreads();
            for (int col = warp * 16; col < n; col += blockDim.x / 2) {
                unsigned* tmp = s.values + warp * 16;
                if (!slow)
                    replay<true, false, true>(q, k, row, nullptr, col, n, tmp);
                else
                    replay<true, true>(q, k, row, nullptr, col, n, tmp);
                __syncwarp();
                if (lane < 16 && col + lane < n) {
                    unsigned val = tmp[lane];
                    if (shift >= 0) {
                        if ((val & mask) == prefix) atomicAdd(s.hist + ((val >> shift) & 255), 1);
                    } else if (val >= prefix) {
                        int i = val > prefix ? atomicAdd(&s.better, 1) : 511 - need + atomicAdd(&s.count, 1);
                        if (i < 511) ids[row * 511 + i] = col + lane;
                    }
                }
                __syncwarp();
            }
            if (shift >= 0) {
                cutoff(s, need);
                need = s.need;
                mask |= 255u << shift;
                prefix |= unsigned(s.bin) << shift;
            }
        }
        if (!t) buffers[row].count = 0;
    }
}

// Keep sparse K reads out of the score kernel. The selector has already
// committed all strictly higher bins and left only the cutoff bucket.
template <int Lanes = 1>
__global__ __maxnreg__(80) void precise_finish(const Q* q, const K* k, Buffer* buffers, int* ids, int width, int start,
                               const Byte* cache, const int* pages, int64_t pitch) {
    __shared__ FinishRadix s;
    int row = blockIdx.x, t = threadIdx.x;
    Buffer& b = buffers[row];
    int count = b.count;
    if (!count) return;
    if (count < 0 || count > CAP) {
        bool slow = *reinterpret_cast<const unsigned*>(k + width / 16);
        stream_row<false, true>(q, k, row, b, ids + row * 511, (start + row) / 4, slow, s, cache, pages, pitch);
        return;
    }
    int need = b.bin;
    int* out = ids + row * 511 + 511 - need;
    unsigned* scores = count <= 128 ? s.values : b.values;
    refine_keys(q, cache, pages, pitch, row, b.ids, count, scores);
    __shared__ unsigned list[128];
    if (count <= 128) {
        for (int j = t; j < count; j += blockDim.x) list[j] = b.ids[j];
    }
    __syncthreads();
    if (count > 128) {
        exact_cut<false, true>(s, b, 0, 0, count, need, out);
        return;
    }
    static_assert(Lanes == 1 || Lanes == 4);
    if constexpr (Lanes == 4) {
        // Independent groups of four lanes rank one candidate each. All
        // lanes stay live for the shuffle, including the final partial warp.
        int lane = t % Lanes;
        for (int base = (t / 32) * 8; base < count; base += blockDim.x / Lanes) {
            int i = base + (t % 32) / Lanes;
            unsigned value = s.values[min(i, count - 1)], id = list[min(i, count - 1)];
            int rank = 0;
#pragma unroll 4
            for (int j = lane; j < count; j += Lanes) {
                unsigned other = s.values[j];
                rank += other > value || (other == value && list[j] < id);
            }
#pragma unroll
            for (int d = Lanes / 2; d; d /= 2) rank += __shfl_xor_sync(FULL, rank, d);
            if (!lane && i < count && rank < need) out[rank] = id;
        }
    } else {
        for (int i = t; i < count; i += blockDim.x) {
            unsigned value = s.values[i], id = list[i];
            int rank = 0;
#pragma unroll 4
            for (int j = 0; j < count; ++j) {
                unsigned other = s.values[j];
                rank += other > value || (other == value && list[j] < id);
            }
            if (rank < need) out[rank] = id;
        }
    }
}

// Each CTA checks multiple immutable overflow markers. Offset adjacent
// stripes by one row so that adjacent queries and repeated group positions
// can enter streaming replay on different CTAs.
template <int Group, bool Full = false>
__global__ __maxnreg__(168) void wide_stream(const Q* q, const K* k, Buffer* buffers, int* ids, int width, int start) {
    static_assert(Group > 0 && Group <= 32 && (Group & (Group - 1)) == 0);
    __shared__ FinishRadix s;
    int lane = threadIdx.x % 32;
    // The 4096-row launch always has a power-of-two grid.
    auto row_at = [&](int i) { return int(((blockIdx.x + i) & (gridDim.x - 1)) + i * gridDim.x); };
    unsigned pending = __ballot_sync(FULL, lane < Group && buffers[row_at(lane)].bin < 0);
    while (pending) {
        int row = row_at(__ffs(pending) - 1);
        bool slow = __ldg(reinterpret_cast<const unsigned*>(k + width / 16));
        stream_row<true>(q, k, row, buffers[row], ids + row * 511, Full ? width : (start + row) / 4, slow, s);
        pending &= pending - 1;
        __syncthreads();
    }
}

#ifdef DG_MOBA_SCHEDULE
// Two queries eight rows apart share the same Q fragment. Gather their
// concatenated boundary IDs into the K operand and select the matching
// half of the accumulator per column. Never mix the two ranking domains.
template <bool Explicit>
DG_MOBA_DEVICE void replay_pair(const Q* q, const K* k, int row, int split, int base, unsigned id, unsigned* exact) {
    int lane = threadIdx.x, h = lane / 4, t = lane % 4;
    int i = (base & 16) + (h / 2) * 4 + h % 2;
    unsigned a = __shfl_sync(FULL, id, i);
    unsigned b = __shfl_sync(FULL, id, i + 2);
    const Q& query = q[row / 16];
    F8 acc = {};
    constexpr int Unroll = Explicit ? 1 : 4;
#pragma unroll Unroll
    for (int g = 0; g < 8; g += 2) {
        // Gather one K64 group. Keep the two FP4 payloads and their
        // E8M0 exponents in the lane order expected by mx_unfold.
        auto fetch = [&](unsigned key) {
            int z = key % 16 / 4 * 2 + key % 2;
            const K& p = k[key / 16];
            auto v = __ldg(reinterpret_cast<const uint4*>(p.data[g + z / 4]) + (z % 4) * 4 + t);
            unsigned e =
                __ldg(reinterpret_cast<const unsigned short*>(p.exp[g + z / 4]) + (z % 4) * 2 + key / 2 % 2);
            unsigned perm = (key & 2) ? 0x7654u : 0x3210u;
            return make_uint3(__byte_perm(v.x, v.y, perm), __byte_perm(v.z, v.w, perm), e);
        };
        uint3 x = fetch(a), y = fetch(b);
        U4 frag = {x.x, y.x, x.y, y.y};
        unsigned scale = x.z | (y.z << 16);
        acc = replay_fragment<Explicit, true>(query, row, g, lane, frag, scale, acc);
    }
    if (!h) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int col = base + j + t * 4, p = (j / 2) * 4 + j % 2;
            float v0 = Explicit ? acc[p] : acc[p] * query.scales[0][row % 16];
            float v1 = Explicit ? acc[p + 2] : acc[p + 2] * query.scales[0][row % 16 + 8];
            unsigned raw = __float_as_uint(col < split ? v0 : v1);
            exact[col] = raw ^ ((raw >> 31) ? 0xffffffffu : 0x80000000u);
        }
    }
}

// Gather up to 32 IDs once. The final fragment pads with a valid ID
// and only the logical prefix is ranked. Both destinations are multiples
// of 16, including at the 128 and CAP boundaries.
template <bool Explicit>
DG_MOBA_DEVICE void gather_boundary(const Q* q, const K* k, int first, int split, int count, const Buffer* buffers,
                            unsigned* dst) {
    int lane = threadIdx.x;
#pragma unroll 1
    for (int at = 0; at < count; at += 32) {
        int j = min(at + lane, count - 1);
        unsigned id = __ldg(buffers->ids + j);
#pragma unroll 1
        for (int part = 0; part < 2; part++) {
            int base = at + part * 16;
            if (base < count) replay_pair<Explicit>(q, k, first, split, base, id, dst);
        }
    }
}

// One warp per CTA. For at most 32 keys across a pair of rows, the
// first half of the grid replays both lists. Use independent warps for
// larger lists, streamed rows and explicit per-K32 scaling.
template <bool DeferStream = false, bool Partial = false>
__global__ __maxnreg__(192) void paired_finish(const Q* q, const K* k, Buffer* buffers, int* ids, int width,
                                               int start) {
    // The selector grid is a multiple of 16. Map each pair to the
    // two halves of one Q panel, also for partial prefill tiles.
    const int half = Partial ? int(gridDim.x) / 2 : 2048;
    const int offset = blockIdx.x >= half ? blockIdx.x - half : blockIdx.x;
    int lane = threadIdx.x, first = offset / 8 * 16 + offset % 8;
    __shared__ FinishRadix s;
    bool slow = __ldg(reinterpret_cast<const unsigned*>(k + width / 16));
    // On long rows a separate four-warp pass owns streaming replay.
    // Both counts then stay immutable until this launch completes.
    int n0 = -1, n1 = -1;
    if (DeferStream || (__ldg(&buffers[first].bin) | __ldg(&buffers[first + 8].bin)) >= 0) {
        n0 = __ldg(&buffers[first].count);
        n1 = __ldg(&buffers[first + 8].count);
    }
    if (!(n0 | n1)) return;
    int total = n0 + n1;
    if ((n0 | n1) >= 0 && total <= 32 && !slow) {
        if (blockIdx.x >= half) return;
        // One ID per lane. Keep it live across the MMA so the same
        // lane can publish it without another access to the list.
        int pick = min(lane, total - 1);
        const unsigned* list = pick < n0 ? buffers[first].ids : buffers[first + 8].ids;
        unsigned id = list[pick < n0 ? pick : pick - n0];
#pragma unroll 1
        for (int base = 0; base < total; base += 16) replay_pair<false>(q, k, first, n0, base, id, s.values);
        __syncwarp();
        if (lane < total) {
            int offset = lane < n0 ? 0 : n0;
            int count = lane < n0 ? n0 : n1;
            int row = lane < n0 ? first : first + 8;
            int need = buffers[row].bin;
            unsigned v = s.values[lane];
            int rank = 0;
#pragma unroll 4
            for (int j = 0; j < count; j++) {
                unsigned other = s.values[offset + j];
                rank += other > v || (other == v && offset + j < lane);
            }
            if (rank < need) ids[row * 511 + 511 - need + rank] = id;
        }
        return;
    }
    int row = first + (blockIdx.x >= half ? 8 : 0);
    auto& b = buffers[row];
    int count = b.count;
    if (!count) return;
    if (count < 0 || count > CAP) {
        if constexpr (!DeferStream) stream_row(q, k, row, b, ids + row * 511, (start + row) / 4, slow, s);
        return;
    }
    // Select only the appropriate half of the Q fragment in this CTA.
    int split = row == first ? count : 0;
    auto gather = [&](unsigned* dst) {
        if (slow)
            gather_boundary<true>(q, k, first, split, count, &b, dst);
        else
            gather_boundary<false>(q, k, first, split, count, &b, dst);
    };
    if (count <= 128) {
        gather(s.values);
        __syncwarp();
        for (int i = lane; i < count; i += 32) {
            unsigned v = s.values[i], id = b.ids[i];
            int rank = 0;
#pragma unroll 4
            for (int j = 0; j < count; j++) rank += s.values[j] > v || (s.values[j] == v && j < i);
            if (rank < b.bin) ids[row * 511 + 511 - b.bin + rank] = id;
        }
    } else {
        gather(b.values);
        __syncthreads();
        // Large ties can survive all the way through FP32 replay. Check
        // the ordered words before spending four radix passes on one bin.
        // Every lane participates, including lanes past the final key.
        unsigned first_word = b.values[0], diff = 0;
#pragma unroll 8
        for (int i = lane; i < count; i += 32) diff |= first_word ^ b.values[i];
        if (!__any_sync(FULL, diff != 0)) {
            int need = b.bin;
            for (int i = lane; i < need; i += 32) ids[row * 511 + 511 - need + i] = b.ids[i];
            return;
        }
        exact_cut<false>(s, b, 0, 0, count, b.bin, ids + row * 511 + 511 - b.bin);
    }
}
#endif

// The 511th maximum of disjoint groups bounds the 511th key from
// below. Only pages that meet that bound need their detail vectors.
// Fan controls the number of 16-key pages merged per histogram entry.
// Groups are allocated in units of 1024 pages. Two strips per thread
// let four warps select a row without halving the boundary capacity.
// Limit register use only on the widest cross-shard filter. Its common
// path skips the pilot and can trade a small spill for more resident CTAs.
template <int Items, int Fan, int R, bool Aligned = false, bool Fast = false, bool ShortAppend = false,
          bool Full = false, bool Shard = false, bool Prune = false, class Span = int, bool Wide = false>
__global__ __maxnreg__(Wide ? 144 : (Prune && Items == 64 ? 128 : 256))
void select_vector(const Key* keys, const float* peaks,
                   std::conditional_t<std::is_same_v<Span, DynamicTile>, RankedCandidates, Buffer>* buffers,
                   int* ids, int width, Span span) {
    constexpr bool Dynamic = std::is_same_v<Span, DynamicTile>;
    constexpr bool Relative = RelativePages && Fast;
    constexpr bool Compact = Fast && Aligned;
    // At most 1024 pages on the shortest tiles. Pair each page ID
    // with its peak in the existing 4096-byte list.
    constexpr bool Carry = Compact && Items == 4 && Relative;
    constexpr bool StagePeaks = Compact && Relative && Fan == 4;
    constexpr bool PackedPages = Carry || StagePeaks;
    // Twice as many lanes shorten the peak scan on a full 1M tile.
    // The page and score lists retain their original capacity.
    static_assert(!Wide || (StagePeaks && Items == 64 && !Shard && !Dynamic));
    constexpr int Threads = Compact && !Wide ? 128 : 256, H = 1;
    constexpr int Words = Wide ? 16 * Threads : CAP;
    constexpr int Last = 1024 / Threads, PerLane = (Items / 4) * Last;
    static_assert(!Compact || (R == 4 && PerLane <= 128));
    constexpr bool RowMajor = Fast;
    constexpr int Vec = RowMajor && (StagePeaks || Items % 8 == 0) ? 8 : 4;
    static_assert(Items % 4 == 0 && Items <= 64 && (Fan == 1 || Fan == 2 || Fan == 4));

    // A page ID fits in 14 bits. Pair it with the peak on wide tiles
    // to avoid a dependent read from the large peak matrix. The key ID
    // in the subsequent scatter still uses the low 24 bits of values.
    struct PageScratch {
        int hist[256], need, bin, count, ties, better;
        std::conditional_t<PackedPages, unsigned, unsigned short> ids[Carry ? CAP / 2 : CAP];
        unsigned values[Words];
    };

    __shared__ std::conditional_t<Compact, PageScratch, Radix> s;
    int t = threadIdx.x, row = blockIdx.x, n;
    auto& b = buffers[row];
    if constexpr (Dynamic) {
        static_assert(Compact && !Shard && !Prune && !ShortAppend);
        auto r = query_row(span, row);
        if (r.count <= 4) return;
        n = min(width, r.start / 4 - span.base);
        if (n <= 511) {
            for (int i = t; i < n; i += Threads) b.ids[i] = span.base ? (0xff000000u | i) : i;
            if (!t) {
                b.count = max(n, 0);
                b.origin = 0;
            }
            return;
        }
    } else {
        n = Full ? width : (span + row) / 4;
    }
    int ng = (n + 15) / 16;
    auto* out = Dynamic ? nullptr : ids + row * 511;
    // For cross-shard selection preserve the bin in the unused high
    // byte of the local column. Zero origin marks uncertified rows.
    if constexpr (Shard) {
        static_assert(Compact && !ShortAppend);
        if (!t) b.hist[0] = 0;
    }
    // In-kernel streaming checks both bins before touching either count.
    // A streaming CTA clears its count, but never changes this marker.
    auto overflow = [&]() {
        if (!t) {
            if constexpr (Compact && Relative && !Dynamic) b.bin = -1;
            b.count = -1;
        }
    };
    // After two complete slabs the previous global cutoff is a certified
    // floor. Test it before building a new pilot histogram. A shift in
    // distribution or a clipped page retries once with the regular pilot.
    int floor = 0;
    if constexpr (Dynamic) {
        if (span.base) floor = max(0, b.bin);
    }
    if constexpr (Prune) {
        static_assert(Shard && Relative && StagePeaks);
        floor = max(0, b.hist[2]);
    }
pilot:
    for (int i = t; i < 256; i += Threads) s.hist[i] = 0;
    if (!t) {
        s.count = s.better = s.ties = 0;
        if constexpr (Compact) s.bin = 0;
    }
    auto* base = reinterpret_cast<const unsigned*>(peaks) + peak_offset<H>(row, 0, width);
    unsigned shift = (row / 8 % 2) * 16;
    auto high = [&](unsigned x) { return int((x >> shift) << 16); };
    auto* contiguous = reinterpret_cast<const unsigned short*>(peaks) + row * (width / 16);
    int center;
    if (floor) {
        // Only a pilot retry needs the two page samples.
        center = 0;
    } else if constexpr (RowMajor) {
        // A cold prefix can crowd the last histogram bin and force a
        // full replay. Sample the middle as well, then take the second
        // largest of four pair maxima to reject a lone high outlier.
        auto src = reinterpret_cast<const uint2*>(contiguous);
        // Each uint2 holds four peaks. Bound the whole midpoint load
        // by the allocated row, including the last partially visible page.
        int last_vector = width / 64 - 1;
        uint2 a = __ldg(src), b = __ldg(src + min(ng / 8, last_vector));
        unsigned left = __vmaxs2(a.x, a.y), right = __vmaxs2(b.x, b.y);
        unsigned v = __vmaxs2(left, right), w = __vmins2(left, right);
        center = int(__vmaxs2(__vmins2(v, __byte_perm(v, 0, 0x1032)), __vmaxs2(w, __byte_perm(w, 0, 0x1032))));
    } else {
        uint4 a = *reinterpret_cast<const uint4*>(base);
        center = max(max(high(a.x), high(a.y)), max(high(a.z), high(a.w)));
    }
    // Short rows select a larger fraction of the groups. Leave more
    // room below the center when an early group contains an outlier.
    constexpr int Below = Items <= 8 ? 136 : 96;
    int origin = max(0, min(0x3f00, (center >> 17) - Below));
    __syncthreads();
    unsigned packed[PerLane / 2];
    if constexpr (Aligned) {
        // A dynamic row can end in any group, even far below the graph capacity.
        // Width is padded to 128 keys, so every vector in use is complete.
        unsigned perm = shift ? 0x7632 : 0x5410;
#pragma unroll
        for (int i = 0; i < PerLane; i += Vec) {
            int j = t * Vec + i * Threads;
            // Width is a multiple of 128 keys. Redirect fully padded
            // vectors to the last allocated one, then mask every lane
            // outside the causal prefix using its logical index.
            int src = i + Vec <= PerLane - Last ? j : min(j, width / 16 - Vec);
            if constexpr (RowMajor) {
                using Pack = std::conditional_t<Vec == 8, uint4, uint2>;
                auto z = *reinterpret_cast<const Pack*>(contiguous + src);
#pragma unroll
                for (int b = 0; b < Vec; b += 2) {
                    unsigned v = reinterpret_cast<unsigned*>(&z)[b / 2];
                    if ((Dynamic || i + Vec > PerLane - Last) && j + b + 1 >= ng)
                        v = j + b >= ng ? 0xff80ff80u : ((v & 65535) | 0xff800000u);
                    packed[(i + b) / 2] = v;
                }
            } else {
                uint4 z = *reinterpret_cast<const uint4*>(base + src);
                if (i >= PerLane - Last && j + 3 >= ng) {
#pragma unroll
                    for (int b = 0; b < 4; b++)
                        if (j + b >= ng) reinterpret_cast<unsigned*>(&z)[b] = 0xff80ff80u;
                }
                packed[i / 2] = __byte_perm(z.x, z.y, perm);
                packed[i / 2 + 1] = __byte_perm(z.z, z.w, perm);
            }
        }
        if (!floor) {
            // A large graph can replay a much shorter request. A pilot
            // of 504 four-page maxima is then either underfilled or
            // nearly the entire prefix. Sample individual visible pages.
            if constexpr (Dynamic && !Relative && Fan > 1) {
                if (ng <= 4096) {
#pragma unroll
                    for (int i = 0; i < min(PerLane / 2, 16); ++i) {
                        unsigned v = packed[i];
                        int pg = i / (Vec / 2) * (Threads * Vec) + t * Vec + i % (Vec / 2) * 2;
                        if (pg < ng) atomicAdd(s.hist + min(255, max(0, (int(short(v)) >> 1) - origin)), 1);
                        if (pg + 1 < ng) atomicAdd(s.hist + min(255, max(0, (int(v) >> 17) - origin)), 1);
                    }
                }
            }
            // On wide rows keep the even and odd maxima in separate halves.
            // Four packed pairs yield two independent four-page histogram hits.
            constexpr int Pairs = StagePeaks ? Fan : (Fan == 1 ? 1 : Fan / 2);
#pragma unroll
            for (int i = 0; i < PerLane / 2; i += Pairs) {
                if constexpr (Dynamic && !Relative && Fan > 1)
                    if (ng <= 4096) break;
                unsigned v = packed[i];
#pragma unroll
                for (int j = 1; j < Pairs; j++) v = __vmaxs2(v, packed[i + j]);
                if constexpr (Compact && (Fan == 1 || StagePeaks)) {
                    // Move the upper end of the pilot window to INT16_MAX.
                    // The saturating add clips that end for free. Clamp the
                    // lower end to 0x7e00 and extract the eight bits above bit 0.
                    unsigned delta = (unsigned(32256 - 2 * origin) & 65535u) * 0x10001u;
                    unsigned d = __vaddss2(v, delta);
                    d = __vmaxs2(d, 0x7e007e00u);
                    if (StagePeaks || i * 2 < PerLane - Last || (i * 2 / Vec * Threads + t) * Vec < ng) {
                        atomicAdd(s.hist + ((d >> 1) & 255), 1);
                        atomicAdd(s.hist + ((d >> 17) - 0x3f00), 1);
                    }
                } else {
                    if constexpr (Fan > 1)
                        v = __vmaxs2(v, __byte_perm(v, 0, 0x1032));
                    else
                        atomicAdd(s.hist + min(255, max(0, (int(short(v)) >> 1) - origin)), 1);
                    atomicAdd(s.hist + min(255, max(0, (int(v) >> 17) - origin)), 1);
                }
            }
        }
    } else {
        int hi[PerLane];
#pragma unroll
        for (int i = 0; i < PerLane; i += 4) {
            int j = t * 4 + i * Threads;
            uint4 z = j < ng ? *reinterpret_cast<const uint4*>(base + j * H) : uint4{};
#pragma unroll
            for (int b = 0; b < 4; b++)
                hi[i + b] = j + b < ng ? high(reinterpret_cast<unsigned*>(&z)[b]) : int(0xff800000u);
#pragma unroll
            for (int b = 0; b < 4; b += 2) packed[(i + b) / 2] = __byte_perm(hi[i + b], hi[i + b + 1], 0x7632);
        }
#pragma unroll
        for (int i = 0; i < PerLane; i += Fan) {
            int val = hi[i];
            if constexpr (Fan >= 2) {
                unsigned v = packed[i / 2];
#pragma unroll
                for (int j = 1; j < Fan / 2; j++) v = __vmaxs2(v, packed[i / 2 + j]);
                val = int(__vmaxs2(v, __byte_perm(v, 0, 0x1032)));
            }
            atomicAdd(s.hist + min(255, max(0, (val >> 17) - origin)), 1);
        }
    }
    if (!floor) {
        // The last partial page can contain a future peak. Pilot ranks
        // can therefore only propose a floor. Always verify it below.
        if constexpr (Fast) {
            // A smaller pilot raises the floor on compact appends. The full
            // hit count, span and overflow tests below still certify it.
            int pilot = 512;
            if constexpr (Items == 4) {
                pilot = ShortAppend ? 454 : 480;
                // Fit the pilot to this row's visible pages on short appends.
                // The existing hit and unknown counts still certify the floor.
                if constexpr (ShortAppend) pilot = min(pilot, 290 + ng / 6);
            }
            if constexpr (Items == 8) pilot = 496;
            if constexpr (Items == 12) pilot = 504;
            if constexpr (Items == 16) pilot = 508;
            // Multi-page groups can admit more than one winner. Keep the
            // same verified count and boundary checks as the one-page case.
            if constexpr (Fan > 1) pilot = 504;
            if constexpr (Dynamic && !Relative && Fan > 1) {
                if (ng <= 1024)
                    pilot = min(ng, min(240 + (ng - 256) * 5 / 8, 400 + (ng - 512) / 5));
            }
            cut_one(s, pilot);
        } else
            cutoff(s, 511);
    }
    int lo = floor ? floor : (origin + s.bin) * 2;
    // The page gate may be speculative. Never read unwritten slots.
    // The key count below certifies this floor or triggers radix replay.
    if (!floor && s.bin == 0) {
        overflow();
        return;
    }
    // Keep each 32-page strip per lane in registers. The last strip can be
    // partial, so absent packed pairs contribute no sign bits.
    auto collect = [&](auto offset) {
        constexpr int off = decltype(offset)::value;
        unsigned hits = 0;
        // For a positive floor the sign of sat16(lo-1-peak) is
        // exactly the inclusive hit test. General layouts retain
        // their original signed comparison and sparse reservation.
        constexpr bool DirectPages = Compact && Relative;
        unsigned bias = (unsigned(DirectPages ? lo - 1 : -lo) & 65535) * 0x10001u;
        if constexpr (DirectPages && !Carry) {
            // Each byte carries eight sign bits. In CLZ order these
            // refer to low halves 0..15, then high halves 0..15.
            // Zero in the absent upper pairs cannot mark a hit.
            constexpr int Pairs = (PerLane - off) / 2;
            if constexpr (StagePeaks) {
                // Each thread owns a column until the barrier preceding
                // the detail pass. Reuse the same space for every strip.
                static_assert(16 * Threads <= Words);
#pragma unroll
                for (int i = 0; i < 16 && i < Pairs; ++i) s.values[i * Threads + t] = packed[off / 2 + i];
            }
#pragma unroll
            for (int i = 0; i < 8; i++) {
                unsigned a = i < Pairs ? __vsubss2(bias, packed[off / 2 + i]) : 0u;
                unsigned b = i + 8 < Pairs ? __vsubss2(bias, packed[off / 2 + i + 8]) : 0u;
                hits |= __prmt(a, b, 0x9dbf) & (0x80808080u >> i);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16 && i < (PerLane - off) / 2; i++) {
                unsigned p = packed[off / 2 + i];
                unsigned neg = DirectPages ? __vsubss2(bias, p) : ~__vaddss2(p, bias);
                hits |= (neg & 0x80008000u) >> (15 - i);
            }
        }
        if ((DirectPages && !Wide) || hits) {
            int pages = __popc(hits);
            int at = atomicAdd(&s.count, pages);
            // Overflow discards the entire list before any detail read.
            if (at + pages > CAP) return;
            constexpr int PageUnroll = DirectPages ? 4 : 1;
#pragma unroll PageUnroll
            while (hits) {
                if constexpr (DirectPages && !Carry) {
                    int bit = __clz(hits);
                    int i = (bit & 15) * 2 + (bit >> 4);
                    int strip = (bit & 15) / (Vec / 2);
                    unsigned page = off * Threads + t * Vec + i + strip * Vec * (Threads - 1);
                    if constexpr (StagePeaks) {
                        unsigned pair = s.values[(bit & 15) * Threads + t];
                        page |= (pair >> (bit & 16)) << 16;
                    }
                    s.ids[at++] = page;
                    hits ^= 0x80000000u >> bit;
                } else {
                    int bit = __ffs(hits) - 1;
                    int i = off + (bit % 16) * 2 + bit / 16;
                    s.ids[at++] = (i / Vec * Threads + t) * Vec + i % Vec;
                    hits &= hits - 1;
                }
            }
        }
    };
    if constexpr (Carry) {
        static_assert(PerLane == 8 && CAP / 2 >= 1024);
        // Reserve once even for an empty lane, so the atomic is
        // converged. Derive all eight offsets from the original mask
        // instead of carrying the write cursor through divergent stores.
        unsigned hits = 0, bias = (unsigned(lo - 1) & 65535) * 0x10001u;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            unsigned diff = __vsubss2(bias, packed[i]);
            hits |= (diff & 0x80008000u) >> (15 - i);
        }
        int at = atomicAdd(&s.count, __popc(hits));
#pragma unroll
        for (int i = 0; i < 8; i++) {
            unsigned bit = 1u << (i / 2 + 16 * (i % 2));
            if (hits & bit) {
                unsigned h = packed[i / 2] >> ((i % 2) * 16);
                int page = (i / 4 * Threads + t) * 4 + i % 4;
                s.ids[at + __popc(hits & (bit - 1))] = (h << 16) | page;
            }
        }
    } else {
        collect(std::integral_constant<int, 0>{});
        if constexpr (PerLane > 32) collect(std::integral_constant<int, 32>{});
        if constexpr (PerLane > 64) collect(std::integral_constant<int, 64>{});
        if constexpr (PerLane > 96) collect(std::integral_constant<int, 96>{});
    }
    for (int i = t; i < 256; i += Threads) s.hist[i] = 0;
    __shared__ int wide;
    if constexpr (!Fast) {
        if (!t) wide = 0;
    }
    __syncthreads();
    if (s.count > CAP) {
        if (floor) {
            __syncthreads();
            floor = 0;
            goto pilot;
        }
        overflow();
        return;
    }

    struct Detail {
        uint4 bytes;
        int col;
        unsigned limit;
    };

    auto fetch = [&](int j) {
        unsigned entry = s.ids[j];
        int page = PackedPages ? int(entry & 65535) : int(entry);
        int offset = Compact ? (row & ~3) * (width / 16) + (page & ~3) * 4 + (row & 3) * 4 + (page & 3)
                            : detail_offset<R>(row, page, width);
        auto addr = reinterpret_cast<const uint4*>(keys) + offset;
        uint4 w = Fast ? __ldg(addr) : *addr;
        int h = PackedPages ? int(entry >> 16)
                            : RowMajor ? contiguous[page] : (base[page] >> shift) & 65535;
        return Detail{w, page * 16, unsigned(h - lo)};
    };
    // The last page has the same causal mask for every detail fetch.
    // In every byte, bit i represents the corresponding byte of word i.
    int rem = n & 15;
    unsigned suffix = 0x00010101u >> (8 * (3 - (rem & 3)));
    unsigned tailMask = ((1u << (rem / 4)) - 1) * 0x01010101u | (suffix << (rem / 4));
    auto filter = [&](Detail d) {
        uint4 w = d.bytes;
        int col = d.col;
        unsigned limit = d.limit;
        // Both the original low bytes and relative codes clip at a distance of 255.
        // If clipping can alias a winner, retain the entire visible
        // page with reserved bin 255. Never rank its byte payload.
        if constexpr (!Fast) {
            if (limit >= 255) atomicExch(&wide, 1);
        }
        // For a wide page the byte comparison accepts every key. Apply
        // the causal mask before admitting the sentinel to the histogram.
        unsigned span = Fast ? min(limit, 255u) : limit;
        unsigned hits = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            unsigned x = reinterpret_cast<unsigned*>(&w)[i];
            if constexpr (Relative) {
                // Test four bytes against 255-span. Low seven bits cannot
                // carry across bytes. The high bit of the majority of
                // x, span and z implements unsigned >= per byte.
                // At equality the low parts can sum to 127; the extra
                // one includes that boundary (127 + 127 + 1 <= 255).
                unsigned mask = span * 0x01010101u;
                unsigned z = (x & 0x7f7f7f7fu) + ((span & 127) + 1) * 0x01010101u;
                unsigned pass;
                asm("ppu.lop3.b32 %0, %1, %2, %3, 0xe8;" : "=r"(pass) : "r"(x), "r"(mask), "r"(z));
                hits |= (pass & 0x80808080u) >> (7 - i);
            } else {
                unsigned diff = __vsub4(x, (lo & 255) * 0x01010101u);
                hits |= (__vcmpgeu4(span * 0x01010101u, diff) & 0x01010101u) << i;
            }
        }
        if constexpr (RowMajor) hits &= col + 16 > n ? tailMask : 0xffffffffu;
        return hits;
    };
    auto emit = [&](Detail d, unsigned hits, int at) {
        uint4 w = d.bytes;
        int col = d.col;
        unsigned span = Fast ? min(d.limit, 255u) : d.limit;
        constexpr int HitUnroll = Relative && Compact ? 3 : 1;
#pragma unroll HitUnroll
        while (hits) {
            int bit = 31 - __clz(hits);
            int i = (bit % 8) * 4 + bit / 8;
            unsigned bin;
            if constexpr (Compact) {
                // Bits 1 and 0 select the word pair and word. Bits 4:3
                // select its byte. Only the low result byte is consumed.
                unsigned sel = i & 7;
                unsigned byte = (bit & 2) ? __byte_perm(w.z, w.w, sel) : __byte_perm(w.x, w.y, sel);
                bin = Relative ? span + (byte & 255) - 255 : (byte - lo) & 255;
            } else {
                unsigned word;
                if constexpr (RowMajor) {
                    int index = bit % 8;
                    word = index < 2 ? (index ? w.y : w.x) : (index == 2 ? w.z : w.w);
                } else
                    word = reinterpret_cast<unsigned*>(&w)[i / 4];
                unsigned byte = word >> (8 * (i % 4));
                bin = Relative ? span + (byte & 255) - 255 : (byte - lo) & 255;
            }
            if constexpr (Fast) bin |= span == 255 ? 255u : 0u;
            atomicAdd(s.hist + bin, 1);
            s.values[at++] = (bin << 24) | (col + i);
            hits ^= 1u << bit;
        }
    };
    // Reserve a complete run. Every failed reservation leaves ties
    // above CAP, so the CTA takes the exact fallback before any read.
    auto accept = [&](Detail d) {
        unsigned hits = filter(d);
        int count = __popc(hits);
        int at = atomicAdd(&s.ties, count);
        if (at + count <= CAP) emit(d, hits, at);
    };
    int j = t;
    if constexpr (Relative && Compact) {
        // Merged groups admit extra pages at the pilot threshold.
        // Prefetch one more strip for them before the scalar tail.
        // Allocate one contiguous run per thread using register prefixes.
        constexpr int N = Prune ? 2 : (Fan == 1 || Wide) ? 4 : 5;
        int end = s.count;
        if (!end) {
            if (floor) {
                if (!t) {
                    if constexpr (!Dynamic) {
                        b.hist[0] = lo;
                        b.hist[1] = ~0;
                        b.bin = 0;
                    }
                    b.count = 0;
                }
            } else {
                overflow();
            }
            return;
        }
        Detail batch[N];
        unsigned masks[N];
        int offsets[N];
#pragma unroll
        for (int i = 0; i < N; i++) batch[i] = fetch(min(j + i * Threads, end - 1));
        int count = 0;
#pragma unroll
        for (int i = 0; i < N; i++) {
            unsigned hits = filter(batch[i]);
            // Redirected loads never contribute a duplicate key.
            masks[i] = j + i * Threads < end ? hits : 0;
            offsets[i] = count;
            count += __popc(masks[i]);
        }
        int pos = atomicAdd(&s.ties, count);
        if (pos + count <= CAP) {
#pragma unroll
            for (int i = 0; i < N; i++) emit(batch[i], masks[i], pos + offsets[i]);
        }
        j += N * Threads;
    }
    for (; j < s.count; j += Threads) accept(fetch(j));
    __syncthreads();
    int unknown = Fast ? s.hist[255] : 0;
    if constexpr (Dynamic) {
        // A saved 511th score is already a lower bound. Otherwise
        // retain every key in the cutoff bucket, including clipped
        // pages that could conceal a winner. The next kernel orders
        // only these candidates using their exact scores and IDs.
        if (floor && s.ties > RankedCandidates::Limit) {
            __syncthreads();
            floor = 0;
            goto pilot;
        }
        int count = s.ties;
        unsigned cut = 0;
        if (!floor) {
            if (count > CAP || count - unknown < 511) {
                overflow();
                return;
            }
            if (count > 511 + unknown) {
                cut_one<true>(s, 511 + unknown);
                cut = s.bin;
                count = 511 + unknown - s.need + s.count;
            }
        }
        if (count > RankedCandidates::Limit) {
            overflow();
            return;
        }
        for (int i = t; i < s.ties; i += Threads) {
            unsigned pair = s.values[i], bin = pair >> 24;
            if (bin >= cut) {
                int pos = count == s.ties ? i : atomicAdd(s.hist + bin, 1);
                b.ids[pos] = span.base || query_row(span, row).start / 4 > width ? pair : pair & 0xffffff;
            }
        }
        if (!t) {
            b.count = count;
            b.origin = lo;
        }
        return;
    }
    if constexpr (ShortAppend && Relative && Compact) {
        // An underfilled regular list certifies all its hits as winners.
        // Try the next lower prefix interval before replaying a full row.
        if (s.ties < 511 && !unknown && lo > 4) {
            for (int i = t; i < s.ties; i += Threads) out[i] = s.values[i] & 0xffffff;
            int lower = lo - 4;
            // s.better was initialized to zero and is unused until scatter.
            for (int page = t; page < ng; page += Threads) {
                int h = short(contiguous[page]);
                if (h < lower) continue;
                if (h - lower >= 255) {
                    // A clipped byte could conceal an unseen winner.
                    atomicAdd(&s.better, CAP + 1);
                    continue;
                }
                int offset = (row & ~3) * (width / 16) + (page & ~3) * 4 + (row & 3) * 4 + (page & 3);
                uint4 w = __ldg(reinterpret_cast<const uint4*>(keys) + offset);
#pragma unroll 4
                for (int i = 0; i < 16; i++) {
                    unsigned byte = (reinterpret_cast<unsigned*>(&w)[i / 4] >> (8 * (i % 4))) & 255;
                    int id = page * 16 + i;
                    if (unsigned(h + int(byte) - 255 - lower) < 4 && id < n) {
                        int at = atomicAdd(&s.better, 1);
                        if (at < CAP) b.ids[at] = id;
                    }
                }
            }
            __syncthreads();
            if (!t) {
                int need = 511 - s.ties;
                bool ok = s.better >= need && s.better <= CAP;
                b.bin = ok ? need : -1;
                b.count = ok ? s.better : -1;
            }
            return;
        }
    }
    if constexpr (Prune) {
        if (floor && (s.ties > CAP || unknown)) {
            __syncthreads();
            floor = 0;
            goto pilot;
        }
        // Older slabs already supply 511 winners. Encode the number of
        // new candidates as a negative cutoff, including an empty list.
        if (floor && s.ties <= 511) {
            for (int i = t; i < s.ties; i += Threads) out[i] = s.values[i];
            if (!t) {
                b.hist[0] = lo;
                b.hist[1] = ~s.ties;
                b.bin = 0;
                b.count = 0;
            }
            return;
        }
    }
    if (s.ties > CAP || s.ties - unknown < 511 || unknown >= 511 || (!Fast && wide)) {
        overflow();
        return;
    }
    if constexpr (Fast) {
        if (unknown) {
            // Bin 255 contains W unknown keys. Counting them all last
            // or all first puts the true cutoff between regular ranks
            // 511 and 511-W. The histogram includes W sentinels, so
            // shift both ranks by W. cut_one begins with a barrier.
            cut_one(s, 511 + unknown);
            unsigned lower = s.bin;
            cut_one(s, 511);
            unsigned upper = s.bin;
            if (!t) s.count = 0;
            __syncthreads();
            for (int i = t; i < s.ties; i += Threads) {
                unsigned pair = s.values[i], bin = pair >> 24, id = pair & 0xffffff;
                // Only regular scores strictly above the upper cutoff
                // are guaranteed winners. Replay both edges and all W
                // sentinels in the existing FP32 boundary resolver.
                if (bin > upper && bin != 255)
                    out[atomicAdd(&s.better, 1)] = id;
                else if (bin >= lower)
                    b.ids[atomicAdd(&s.count, 1)] = id;
            }
            __syncthreads();
            if (!t) {
                b.bin = 511 - s.better;
                b.count = s.count;
            }
            return;
        }
    }
    if constexpr (Compact) {
        // The floor has been verified and no unknown keys remain.
        // Exactly 511 hits require no second histogram scan.
        if (s.ties == 511) {
            for (int i = t; i < 511; i += Threads)
                out[i] = Shard ? s.values[i] : (s.values[i] & 0xffffff);
            if (!t) {
                if constexpr (Shard) {
                    b.hist[0] = lo;
                    b.hist[1] = 0;
                }
                b.bin = 0;
                b.count = 0;
            }
            return;
        }
        // At least 512 hits. Stage the first 512 entries
        // before the first warp turns counts into exclusive offsets.
        constexpr int Group = 512 / Threads;
        static_assert(Group * Threads == 512);
        unsigned held[Group], slots[Group];
#pragma unroll
        for (int k = 0; k < Group; k++) held[k] = s.values[t + k * Threads];
        cut_one<true>(s, 511);
        int cut = s.bin, need = s.need, equal = s.count;
        bool all = equal == need;
        if (!t) {
            if constexpr (Shard) {
                b.hist[0] = lo;
                b.hist[1] = cut;
            }
            b.bin = need;
            b.count = all ? 0 : equal;
        }
// Issue all four reservations before consuming their results.
// Winners and cutoff ties use disjoint contiguous bin intervals.
#pragma unroll
        for (int k = 0; k < Group; k++) slots[k] = atomicAdd(s.hist + (held[k] >> 24), 1);
#pragma unroll
        for (int k = 0; k < Group; k++) {
            unsigned bin = held[k] >> 24, id = held[k] & 0xffffff;
            if (bin > cut || (all && bin == cut)) out[slots[k]] = Shard ? held[k] : id;
        }
#pragma unroll
        for (int k = 0; k < Group; k++) {
            unsigned bin = held[k] >> 24, id = held[k] & 0xffffff;
            if (bin == cut && !all) b.ids[slots[k] - (511 - need)] = id;
        }
        // The first partial group usually completes the row. Issue it
        // separately so its reservation is independent of the loop latch.
        int first = t + Group * Threads;
        if (first < s.ties) {
            unsigned pair = s.values[first], bin = pair >> 24, id = pair & 0xffffff;
            unsigned rank = atomicAdd(s.hist + bin, 1);
            if (bin > cut || (all && bin == cut)) out[rank] = Shard ? pair : id;
            if (bin == cut && !all) b.ids[rank - (511 - need)] = id;
        }
        for (int i = first + Threads; i < s.ties; i += Threads) {
            unsigned pair = s.values[i], bin = pair >> 24, id = pair & 0xffffff;
            unsigned rank = atomicAdd(s.hist + bin, 1);
            if (bin > cut || (all && bin == cut)) out[rank] = Shard ? pair : id;
            if (bin == cut && !all) b.ids[rank - (511 - need)] = id;
        }
        return;
    }
    if constexpr (Fast)
        cut_one(s, 511);
    else
        cutoff(s, 511);
    if (s.bin == 255) {
        overflow();
        return;
    }
    if (!t) s.count = 0;
    __syncthreads();
    for (int i = t; i < s.ties; i += Threads) {
        unsigned pair = s.values[i], bin = pair >> 24, id = pair & 0xffffff;
        if (bin > s.bin) out[atomicAdd(&s.better, 1)] = id;
        if (bin == s.bin) s.ids[atomicAdd(&s.count, 1)] = id;
    }
    __syncthreads();
    int count = s.count;
    if (count == s.need) {
        for (int i = t; i < count; i += Threads) out[511 - count + i] = s.ids[i];
    } else {
        for (int i = t; i < count; i += Threads) b.ids[i] = s.ids[i];
    }
    if (!t) {
        b.bin = s.need;
        b.count = count == s.need ? 0 : count;
    }
}

} // namespace compact

// Keep the rare exact fallback out of the register-resident selector.
// If the pivot straddles rank 511, two vector scans suffice. Otherwise
// the unmodified counters are ready for full signed radix selection.
template <int Threads>
__device__ __noinline__ void decode_replay(Radix& s, const float* x, int n, int* out) {
    int t = threadIdx.x;
    float pivot = x[n / 2];
    if (t < 2) s.hist[t] = 0;
    __syncthreads();
    int above = 0, equal = 0;
    for (int i = 4 * t; i < n; i += 4 * Threads) {
        U4 v = *reinterpret_cast<const U4*>(x + i);
#pragma unroll
        for (int z = 0; z < 4; z++) {
            float u = __uint_as_float(v[z]);
            above += i + z < n && u > pivot;
            equal += i + z < n && u == pivot;
        }
    }
    if (above) atomicAdd(s.hist, above);
    if (equal) atomicAdd(s.hist + 1, equal);
    __syncthreads();
    int better = s.hist[0], same = s.hist[1];
    __syncthreads();
    if (better > 511 || better + same < 511) {
        refine<true>(s, x, n, out);
        return;
    }
    int first = above ? atomicAdd(&s.better, above) : 0;
    int tie = equal ? better + atomicAdd(&s.ties, equal) : 511;
    if (!above && tie >= 511) return;
    for (int i = 4 * t; i < n; i += 4 * Threads) {
        U4 v = *reinterpret_cast<const U4*>(x + i);
#pragma unroll
        for (int z = 0; z < 4; z++) {
            float u = __uint_as_float(v[z]);
            if (i + z < n && u > pivot) out[first++] = i + z;
            if (i + z < n && u == pivot && tie < 511) out[tie++] = i + z;
        }
        if (!above && tie >= 511) break;
    }
}

// A missed pilot or a wide cutoff needs the signed path. First reduce
// this tile exactly, then select from at most 1022 entries in the same CTA.
// Keep both input lists intact until all old IDs and scores are staged.
template <int Threads>
__device__ __noinline__ void decode_shard_replay(Radix& s, const float* x, int n, int* out, int* local,
                                                 unsigned* running, int base) {
    constexpr int Take = 511;
    static_assert(Threads >= 2 * Take && CAP >= 4 * Take);
    int t = threadIdx.x;
    if (n > Take) decode_replay<Threads>(s, x, n, local);
    __syncthreads();
    int size = min(n, Take);
    if (t < size) {
        int col = n > Take ? local[t] : t;
        unsigned rank = ordered(x[col]);
        if (!base) {
            out[t] = col;
            running[t] = rank;
        } else {
            s.values[t] = rank;
            s.values[t + 2 * Take] = base + col;
        }
    }
    if (!base) return;
    if (t < Take) {
        s.values[size + t] = running[t];
        s.values[size + t + 2 * Take] = out[t];
    }
    if (t < size + Take) s.ids[t] = t;
    if (!t) s.ties = s.better = 0;
    __syncthreads();
    // refine returns slots in the concatenated lists. Keep their absolute
    // IDs above the prefix keys and the result above the two input lists.
    auto* chosen = reinterpret_cast<int*>(s.ids + 2 * Take);
    refine<false>(s, nullptr, size + Take, chosen);
    __syncthreads();
    if (t < Take) {
        int pos = chosen[t];
        out[t] = s.values[pos + 2 * Take];
        running[t] = s.values[pos];
    }
}

// Exact fallback for the ordered selector. Locate the score before any
// reservation, then let earlier logical IDs consume the tie quota first.
template <int Threads>
__device__ __noinline__ void stable_replay(Radix& s, const float* x, int n, int* out) {
    int t = threadIdx.x, need = 511;
    unsigned prefix = 0, mask = 0;
#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (t < 256) s.hist[t] = 0;
        __syncthreads();
        for (int i = t; i < n; i += Threads) {
            unsigned u = ordered(x[i]);
            if ((u & mask) == prefix) atomicAdd(s.hist + ((u >> shift) & 255), 1);
        }
        compact::cut_one(s, need);
        prefix |= unsigned(s.bin) << shift;
        mask |= 255u << shift;
        need = s.need;
        __syncthreads();
    }
    if (!t) s.better = 0;
    __syncthreads();
    int lane = t % 32, warp = t / 32, left = need;
    for (int i = t; i - t < n; i += Threads) {
        unsigned u = i < n ? ordered(x[i]) : 0;
        if (u > prefix) out[atomicAdd(&s.better, 1)] = i;
        if (left > 0) {
            unsigned ties = __ballot_sync(FULL, u == prefix);
            if (!lane) s.hist[warp] = __popc(ties);
            __syncthreads();
            int before = 0, total = 0;
#pragma unroll
            for (int w = 0; w < Threads / 32; ++w) {
                if (w < warp) before += s.hist[w];
                total += s.hist[w];
            }
            int rank = before + __popc(ties & ((1u << lane) - 1));
            if (u == prefix && rank < left) out[511 - left + rank] = i;
            left -= total;
            __syncthreads();
        }
    }
}

// Decode has very few independent rows. Load aligned four-score vectors
// once, reserve output slots by lane mask and rank only the cutoff bin.
// Wide rows instead keep page maxima in registers. The 511th maximum of
// disjoint pages bounds the cutoff from below, including the partial page
// (decode_score writes -inf beyond the causal end).
template <int Threads, int Items, int Peaks = 0, class Span = int, bool Full = false>
__global__ void decode_select(const float* scores, const float* peaks, int* ids, Span span, int width) {
    constexpr bool Paged = Peaks != 0;
    constexpr bool Shard = std::is_same_v<Span, DecodeShard>;
    constexpr bool Stable = std::is_same_v<Span, DynamicTile>;
    static_assert(!Shard || (Paged && Threads >= 1022));
    constexpr bool Short = Threads * Items <= 1024;
    constexpr int Shift = Paged ? 15 : 17;
    constexpr int PageLimit = Threads * Items / 16;
    static_assert(Items % 4 == 0 && Items <= 32 && Peaks % 4 == 0);
    static_assert(Threads * Items < 32768 && Threads * Peaks < 32768);
    static_assert(!Paged || (Threads == 1024 && PageLimit <= CAP));
    __shared__ Radix s;
    int t = threadIdx.x, row = blockIdx.x, n;
    int* out;
    // Non-merged rows in the same ragged grid write their final IDs
    // directly. Later slabs contain only rows with a complete old list.
    unsigned* running = nullptr;
    int offset = 0, prior = 0, prior_id = 0;
    if constexpr (Stable) {
        auto r = query_row(span, row);
        n = min(width, r.start / 4 - span.base);
        if (!r.count || r.count > 4 || (span.base && n <= 0)) return;
        out = ids + row * 511;
    } else if constexpr (Shard) {
        auto r = span.rows[row];
        offset = span.base;
        n = min(width, r.position / 4 - offset);
        out = ids + r.offset * 511;
        if (row < span.merge) running = span.running + row * 511;
        if (offset && t < 511) {
            // The positive pilot window excludes all signed negative keys.
            prior = int(running[t] ^ 0x80000000u);
            prior_id = out[t];
        }
    } else if constexpr (std::is_same_v<Span, DecodeBatch>) {
        auto r = span.rows[row];
        n = min(width, r.position / 4 - span.base);
        out = row < span.merge ? span.local + row * 511 : ids + r.offset * 511;
    } else {
        n = Full ? width : (span + row) / 4;
        out = ids + row * 511;
    }
    auto* x = scores + row * width;
    if (!offset && n <= 511) {
        for (int i = t; i < 511; i += Threads) out[i] = i < n ? i : -1;
        return;
    }
    if (t < 256) s.hist[t] = 0;
    if (!t) s.count = s.better = s.ties = 0;
    if (t == 1) s.bin = -1;

    auto replay = [&]() {
        if constexpr (Shard) {
            if (running) {
                decode_shard_replay<Threads>(s, x, n, out, span.local + row * 511, running, offset);
                return;
            }
        }
        if constexpr (Stable)
            stable_replay<Threads>(s, x, n, out);
        else
            decode_replay<Threads>(s, x, n, out);
    };
    auto store = [&](int slot, int id, unsigned bits) {
        out[slot] = id;
        if constexpr (Shard) {
            if (running) running[slot] = bits ^ 0x80000000u;
        }
    };

    // A sample only places a positive window. Never commit any IDs until
    // there are enough votes and the cutoff is outside the saturated bin.
    auto pilot = [&](const int* v) {
        if (t < 32) {
            int h = max(max(v[0], v[1]), max(v[2], v[3]));
            constexpr int Lanes = Paged ? 8 : 16;
#pragma unroll
            for (int d = Lanes / 2; d; d /= 2) h = max(h, __shfl_xor_sync(FULL, h, d));
#pragma unroll
            for (int d = Lanes; d < 32; d *= 2) h = min(h, __shfl_xor_sync(FULL, h, d));
            constexpr int margin = Paged ? (Peaks < 8 ? 170 : 135)
                                         : Threads * Items <= 4096 ? 228 : Threads * Items <= 8192 ? 160 : 118;
            if (!t) s.need = max(1, (h >> (Paged ? 16 : Shift)) - margin);
        }
        __syncthreads();
        return s.need;
    };

    int base[Items / 4], lo = 0;
    if constexpr (Paged) {
        int ng = (n + 15) / 16;
        auto* p = peaks + row * (width / 16);
        int high[Peaks];
#pragma unroll
        for (int j = 0; j < Peaks; j += 4) {
            int i = t * 4 + j * Threads;
            U4 v = i < ng ? *reinterpret_cast<const U4*>(p + i) : U4{};
#pragma unroll
            for (int z = 0; z < 4; z++) high[j + z] = i + z < ng ? int(v[z]) : 0;
        }
        int origin = pilot(high);
#pragma unroll
        for (int j = 0; j < Peaks; j++) {
            int bin = (high[j] >> 16) - origin;
            if (bin >= 0) atomicAdd(s.hist + max(0, 255 - bin), 1);
        }
        // Each retained score is a singleton page. The union of singleton
        // scores and new page peaks still gives a certified lower bound.
        if constexpr (Shard) {
            int bin = (prior >> 16) - origin;
            if (bin >= 0) atomicAdd(s.hist + max(0, 255 - bin), 1);
        }
        unsigned gate = compact::cut_window(s);
        if (gate == ~0u || !(gate & 255)) {
            replay();
            return;
        }
        int floor = origin + 255 - (gate & 255);
        unsigned pass = 0;
#pragma unroll
        for (int j = 0; j < Peaks; j++)
            if ((high[j] >> 16) >= floor) pass |= 1u << j;
        if (pass) {
            int pos = atomicAdd(&s.count, __popc(pass));
            while (pass && pos < PageLimit) {
                int j = __ffs(pass) - 1;
                s.ids[pos++] = (t + j / 4 * Threads) * 4 + j % 4;
                pass &= pass - 1;
            }
        }
        if (t < 256) s.hist[t] = 0;
        __syncthreads();
        if (s.count > PageLimit) {
            replay();
            return;
        }
#pragma unroll
        for (int j = 0; j < Items / 4; j++) {
            int i = t / 4 + j * (Threads / 4);
            base[j] = i < s.count ? int(s.ids[i]) * 16 + t % 4 * 4 : width;
        }
        lo = floor << (16 - Shift);
    } else {
#pragma unroll
        for (int j = 0; j < Items / 4; j++) base[j] = (t + j * Threads) * 4;
    }

    int bits[Items];
#pragma unroll
    for (int j = 0; j < Items / 4; j++) {
        int i = base[j];
        U4 v = i < n ? *reinterpret_cast<const U4*>(x + i) : U4{};
#pragma unroll
        for (int z = 0; z < 4; z++) {
            int key = int(v[z]);
            if constexpr (Short)
                bits[4 * j + z] = i + z < n ? int(ordered(__int_as_float(key))) : 0;
            else
                bits[4 * j + z] = i + z < n ? key : 0;
        }
    }
    if constexpr (Paged) {
        // The page list must be consumed before its storage holds tie IDs.
        __syncthreads();
        if (!t) s.count = 0;
        if (t == 1) s.bin = -1;
    } else if constexpr (Short) {
        __syncthreads();
    } else {
        lo = pilot(bits);
    }
    auto digit = [&](int key) { return Short ? bucket(unsigned(key)) : (key >> Shift) - lo; };
#pragma unroll
    for (int j = 0; j < Items; j++) {
        int bin = digit(bits[j]);
        if (bin >= 0 && (!Short || bits[j])) atomicAdd(s.hist + max(0, 255 - bin), 1);
    }
    if constexpr (Shard) {
        int bin = digit(prior);
        if (bin >= 0) atomicAdd(s.hist + max(0, 255 - bin), 1);
    }
    unsigned info = compact::cut_window(s);
    int slot = info & 255, need = (info >> 8) & 511, count = info >> 17;
    if (info == ~0u || (!Short && !slot) || count > 64) {
        replay();
        return;
    }
    int cut = 255 - slot;
    unsigned mask = 0, ties = 0;
#pragma unroll
    for (int j = 0; j < Items; j++) {
        int bin = digit(bits[j]);
        if (Short && !bits[j]) continue;
        if (bin > cut || (count == need && bin == cut)) mask |= 1u << j;
        if (bin == cut) ties |= 1u << j;
    }
    if constexpr (Shard) {
        int bin = digit(prior);
        if (bin > cut || (bin == cut && count == need)) store(atomicAdd(&s.better, 1), prior_id, prior);
        if (bin == cut && count != need) {
            int pos = atomicAdd(&s.count, 1);
            s.ids[pos] = prior_id;
            s.values[pos] = prior;
        }
    }
    if (mask) {
        int pos = atomicAdd(&s.better, __popc(mask));
        while (mask) {
            int j = __ffs(mask) - 1;
            // Avoid dynamically indexing a register array on direct rows.
            int addr = Paged ? base[j / 4] : (t + j / 4 * Threads) * 4;
            int col = addr + j % 4;
            if constexpr (Shard)
                store(pos++, offset + col, __float_as_uint(x[col]));
            else
                out[pos++] = col;
            mask &= mask - 1;
        }
    }
    if (count == need) return;
    if (ties) {
        int pos = atomicAdd(&s.count, __popc(ties));
#pragma unroll
        for (int j = 0; j < Items; j++) {
            if (ties & (1u << j)) {
                s.values[pos] = bits[j];
                s.ids[pos++] = offset + base[j / 4] + j % 4;
            }
        }
    }
    __syncthreads();
    // One warp ranks one exact FP32 value at a time. Equal scores break
    // ties by their unique reservation slot, including signed zero.
    int lane = t % 32;
    for (int i = t / 32; i < count; i += Threads / 32) {
        unsigned v = s.values[i];
        int rank = 0;
        for (int j = lane; j < ((count + 31) & ~31); j += 32) {
            unsigned u = s.values[min(j, count - 1)];
            bool earlier = Stable ? s.ids[min(j, count - 1)] < s.ids[i] : j < i;
            rank += __popc(__ballot_sync(FULL, j < count && (u > v || (u == v && earlier))));
        }
        if (!lane && rank < need) store(511 - need + rank, s.ids[i], v);
    }
}

// Use a single scale policy for every shard of a request. In particular,
// a late outlier must also switch earlier shards to explicit K32 scales.
template <class Span = int>
__global__ void check_page_scales(const Byte* cache, const int* table, Span span, int64_t pitch, unsigned* slow) {
    int cols;
    if constexpr (std::is_same_v<Span, DynamicTile>) {
        auto r = span.requests[0];
        if (r.count <= 4) return;
        cols = (r.start + r.count - 1) / 4;
        table += r.slot * span.stride;
    } else {
        cols = span;
    }
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    bool outside = false;
    if (col < cols) {
        const Byte* p = cache + int64_t(table[col / 16]) * pitch + (col % 16) * 136;
        uint2 v = *reinterpret_cast<const uint2*>(p + 128);
        outside = __vminu4(__vminu4(v.x, v.y), 0x7a7a7a7au) != 0x7a7a7a7au ||
                  __vmaxu4(__vmaxu4(v.x, v.y), 0x85858585u) != 0x85858585u;
    }
    if (__syncthreads_or(outside) && !threadIdx.x) atomicExch(slow, 1u);
}

// The selector uses one Buffer per row, leaving room for the extra
// cutoff ties in its existing 4608-word workspace. These IDs all have
// the same prefix as the 511th carried item.
struct DeferredTies {
    static constexpr int Capacity = 240;
    int count;
    unsigned edge, ids[Capacity];
};
static_assert(sizeof(Buffer) + sizeof(DeferredTies) <= 4608 * sizeof(int));

// A discarded key has at least 511 local winners ahead of it. Thus only
// the two lists of 511 need to participate in the next radix selection.
// Keep absolute block IDs in int32, never in the compact page-ID field.
template <bool Compact> struct MergeScratch {
    int hist[256], need, bin, count, better;
    // Round two 511-entry lists and the deferred tail up to an MMA tile.
    static constexpr int Size = Compact ? ((2 * 511 + DeferredTies::Capacity + 15) / 16) * 16 : 1;
    unsigned ids[Size], values[Size];
};

// The high 16 bits are comparable across slabs. All slabs use either
// the raw dot with one common Q scale, or the score after explicit K32
// scaling. Replay global ties from the page map with the same scale policy.
template <bool Fast>
DG_MOBA_DEVICE void merge_prefix(MergeScratch<!Fast>& s, const compact::Q* q, const compact::K* k,
                                 const int* local, unsigned* carry, int* output, int base, Buffer* meta,
                                 bool tagged, bool last, const Byte* cache, const int* pages, int64_t pitch,
                                 int row, int rows, bool slow) {
    constexpr int Take = 511, Threads = 256;
    int t = threadIdx.x;
    local += row * Take;
    auto* running = reinterpret_cast<unsigned short*>(carry) + row * Take;
    output += row * Take;
    auto& pending = reinterpret_cast<DeferredTies*>(meta + rows)[row];
    int origin = tagged ? meta[row].hist[0] : 0;
    if (!Fast && !origin) {
        // Clipping, streaming fallback and striped layouts have no
        // certified prefix. Their local IDs are ordinary column numbers.
        auto* cols = reinterpret_cast<const unsigned*>(local);
        for (int j = t / 32 * 16; j < Take; j += Threads / 2) {
            if (slow)
                compact::replay<false, true, true, true>(q, k, row, cols, j, Take, s.values + j);
            else
                compact::replay<false, false, true, true>(q, k, row, cols, j, Take, s.values + j);
        }
        __syncthreads();
    }
    unsigned rank[4] = {};
    int id[4] = {};
    int cut = (Fast || origin) ? meta[row].hist[1] : 0;
    // All warps must read the descriptor before lane zero marks it done.
    if constexpr (Fast) __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int j = t + i * Threads;
        if (j < Take) {
            bool present = cut >= 0 || j < ~cut;
            unsigned key = present ? local[j] : 0;
            id[i] = base + (key & 0xffffff);
            // The local exact resolver writes bare IDs in the cutoff
            // interval. Their implicit bin is the certified local cutoff.
            rank[i] = (Fast || origin) ? 0x8000u + origin + max(cut, int(key >> 24)) : s.values[j] >> 16;
            if (base) {
                if (!present) rank[i] = 0;
                rank[i + 2] = running[j];
                id[i + 2] = output[j];
            } else {
                running[j] = rank[i];
                output[j] = id[i];
            }
        }
    }
    if (!base) {
        if (!t) {
            if constexpr (Fast) meta[row].hist[0] = -1;
            pending.count = 0;
            pending.edge = 0;
            meta[row].hist[2] = 0;
        }
        return;
    }
    int saved = pending.count;
    unsigned previous = pending.edge;
    __syncthreads();
    // A certified slab supplies 511 prefixes in [origin, origin+254].
    // A pending cutoff can only raise this lower bound. Bin 255 can
    // therefore contain only previous winners.
    unsigned lo = 0;
    int higher = 0;
    if (Fast || origin) {
        lo = 0x8000u + origin;
        if (saved) lo = max(lo, previous);
    } else {
        s.hist[t] = 0;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (t + (i & 1) * Threads < Take) atomicAdd(&s.hist[rank[i] >> 8], 1);
        compact::cut_one(s, Take);
        // Keep whole high-byte winners separate. Otherwise clamping
        // them into 255 could inflate a real low-byte tie at 0xff.
        lo = s.bin << 8;
        higher = Take - s.need;
        if (!t) s.better = 0;
        __syncthreads();
    }
    s.hist[t] = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (rank[i] >= lo && (Fast || origin || rank[i] < lo + 256) && t + (i & 1) * Threads < Take)
            atomicAdd(s.hist + min(rank[i] - lo, 255u), 1);
    compact::cut_one<true>(s, Take - higher);
    if ((Fast || origin) && s.bin == 255) {
        if (Fast && !t) {
            meta[row].hist[0] = -1;
            if (last) meta[row].hist[3] = 0;
        }
        return;
    }
    unsigned edge = lo + s.bin;
    // Deferred entries cannot raise the prefix cutoff. If it advances
    // they all lose. Otherwise they join only the current cutoff bin.
    if (edge != previous) saved = 0;
    int need = s.need, count = s.count + saved;
    int first = Take - need;
    // The last slab can hand small cutoff groups to a two-warp pass.
    // Larger groups leave both lists untouched for the general merge.
    bool defer = last ? Fast && (count <= 64 || count == need) : count - need <= DeferredTies::Capacity;
    if (Fast && !defer) return;
    if (!t) {
        if constexpr (Fast) meta[row].hist[0] = -1;
        if (Fast && last) meta[row].hist[3] = count == need ? 0 : need;
        pending.count = defer ? count - need : 0;
        pending.edge = edge;
        meta[row].hist[2] = int(edge) - 0x8000;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (rank[i] >= edge && t + (i & 1) * Threads < Take) {
            int dst = !Fast && !origin && rank[i] >= lo + 256 ? atomicAdd(&s.better, 1)
                                                     : higher + atomicAdd(s.hist + min(rank[i] - lo, 255u), 1);
            if ((Fast || defer) && dst >= Take) {
                pending.ids[saved + dst - Take] = id[i];
            } else if (Fast || defer || rank[i] > edge || count == need) {
                running[dst] = rank[i];
                output[dst] = id[i];
            } else {
                s.ids[dst - first] = id[i];
            }
        }
    }
    if (Fast || defer || count == need) return;
    if (t < saved) s.ids[count - saved + t] = pending.ids[t];
    __syncthreads();
    for (int j = t / 32 * 16; j < count; j += Threads / 2) {
        if (slow)
            compact::replay<false, true, true, false, false, true>(q, k, row, s.ids, j, count, s.values + j,
                                                                   cache, pages, pitch);
        else
            compact::replay<false, false, true, false, false, true>(q, k, row, s.ids, j, count, s.values + j,
                                                                    cache, pages, pitch);
    }
    __syncthreads();
    if (count <= 64) {
        if (t >= count) return;
        unsigned value = s.values[t];
        int pos = 0;
        for (int j = 0; j < count; ++j)
            pos += s.values[j] > value || (s.values[j] == value && j < t);
        if (pos < need) {
            output[first + pos] = s.ids[t];
            running[first + pos] = edge;
        }
        return;
    }
    // Large ties can span both lists and the deferred IDs. Refine the low 16 bits
    // with two radix passes, including the all-equal case.
    unsigned prefix = 0, mask = 0;
    for (int shift = 8; shift >= 0; shift -= 8) {
        s.hist[t] = 0;
        __syncthreads();
        for (int j = t; j < count; j += Threads) {
            unsigned value = s.values[j];
            if ((value & mask) == prefix) atomicAdd(s.hist + ((value >> shift) & 255), 1);
        }
        compact::cut_one(s, need);
        prefix |= unsigned(s.bin) << shift;
        mask |= 255u << shift;
        need = s.need;
        __syncthreads();
    }
    if (!t) {
        s.better = first;
        s.count = Take - need;
    }
    __syncthreads();
    for (int j = t; j < count; j += Threads) {
        unsigned value = s.values[j] & 65535;
        if (value < prefix) continue;
        int dst = value > prefix ? atomicAdd(&s.better, 1) : atomicAdd(&s.count, 1);
        if (dst < Take) {
            output[dst] = s.ids[j];
            running[dst] = edge;
        }
    }
}

// A prefix-only pass needs just the 256 histogram counters. If its
// bounded tie list would overflow, leave the input intact for merge_shard.
template <bool Last = false>
__global__ void merge_bins(const int* local, unsigned* running, int* output, int base, Buffer* meta,
                           const unsigned* slow) {
    __shared__ MergeScratch<false> s;
    // Explicit K32 replay needs the original exponents at the final
    // boundary. Leave that slab to merge_shard and keep merge_ties small.
    if (meta[blockIdx.x].hist[0] > 0 && (!Last || !*slow))
        merge_prefix<true>(s, nullptr, nullptr, local, running, output, base, meta, true, Last, nullptr, nullptr, 0,
                           blockIdx.x, gridDim.x, false);
}

// The bin scatter left the first 'need' tied IDs at the end of
// output and the extra IDs in the existing deferred list.
template <int = 0>
__global__ void merge_ties(const compact::Q* q, const compact::K* k, const Buffer* meta, int* output,
                           const Byte* cache, const int* pages, int64_t pitch) {
    int row = blockIdx.x, t = threadIdx.x;
    if (meta[row].hist[0] >= 0) return;
    int need = meta[row].hist[3];
    if (!need) return;
    auto& pending = reinterpret_cast<const DeferredTies*>(meta + gridDim.x)[row];
    int count = need + pending.count;
    output += row * 511 + 511 - need;
    __shared__ unsigned ids[64], values[64];
    if (t < count) ids[t] = t < need ? output[t] : pending.ids[t - need];
    __syncthreads();
    for (int j = t / 32 * 16; j < count; j += 32)
        compact::replay<false, false, true, false, false, true>(q, k, row, ids, j, count, values + j, cache, pages, pitch);
    __syncthreads();
    if (t >= count) return;
    unsigned value = values[t];
    int pos = 0;
    for (int j = 0; j < count; ++j)
        pos += values[j] > value || (values[j] == value && j < t);
    if (pos < need) output[pos] = ids[t];
}

DG_MOBA_DEVICE void merge_row(MergeScratch<false>& s, const float* scores, const int* local, unsigned* running,
                              int* output, int base, int width) {
    constexpr int Take = 511, Threads = 256;
    int t = threadIdx.x, row = blockIdx.x;
    local += row * Take;
    running += row * Take;
    unsigned rank[4] = {};
    int id[4] = {};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int j = t + i * Threads;
        if (j < Take) {
            int x = local[j];
            id[i] = base + x;
            if (x >= 0) rank[i] = ordered(scores[row * width + x]);
            if (base) {
                rank[i + 2] = running[j];
                id[i + 2] = output[j];
            } else {
                running[j] = rank[i];
                output[j] = id[i];
            }
        }
    }
    if (!base) return;

    int need = Take;
    unsigned prefix = 0, mask = 0;
#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        s.hist[t] = 0;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if ((rank[i] & mask) == prefix && t + (i & 1) * Threads < Take)
                atomicAdd(&s.hist[(rank[i] >> shift) & 255], 1);
        compact::cut_one(s, need);
        prefix |= unsigned(s.bin) << shift;
        mask |= 255u << shift;
        need = s.need;
        __syncthreads();
    }
    if (!t) s.count = s.better = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (rank[i] >= prefix && t + (i & 1) * Threads < Take) {
            int slot = rank[i] > prefix ? atomicAdd(&s.better, 1) : Take - need + atomicAdd(&s.count, 1);
            if (slot < Take) {
                running[slot] = rank[i];
                output[slot] = id[i];
            }
        }
    }
}

template <bool Compact, int Group = 1>
__global__ void merge_shard(const compact::Q* q, const compact::K* k, const float* scores, const int* local,
                            unsigned* running, int* output, int base, int width, Buffer* meta, bool tagged, bool last,
                            const Byte* cache, const int* pages, int64_t pitch) {
    __shared__ MergeScratch<Compact> s;
    auto merge = [&](int row) {
        if constexpr (Compact) {
            bool slow = *reinterpret_cast<const unsigned*>(k + width / 16);
            merge_prefix<false>(s, q, k, local, running, output, base, meta, tagged, last, cache, pages, pitch,
                                row, gridDim.x * Group, slow);
        } else {
            merge_row(s, scores, local, running, output + row * 511, base, width);
        }
    };
    if constexpr (Group == 1) {
        if (Compact && tagged && meta[blockIdx.x].hist[0] < 0) return;
        merge(blockIdx.x);
    } else {
        compact::pending_rows<Group>([&](int r) { return meta[r].hist[0] >= 0; }, merge);
    }
}

template <int = 0>
__global__ void merge_decode_batch(const float* scores, const int* local, unsigned* running, int* output,
                                   DecodeBatch batch, int base, int width) {
    __shared__ MergeScratch<false> s;
    merge_row(s, scores, local, running, output + batch.rows[blockIdx.x].offset * 511, base, width);
}

} // namespace deep_gemm::paged_mqa_moba_logits

#undef DG_MOBA_DEVICE
