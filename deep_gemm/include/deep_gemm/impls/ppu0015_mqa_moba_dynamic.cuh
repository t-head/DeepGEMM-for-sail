#pragma once

#include <deep_gemm/impls/ppu0015_fp8_fp4_paged_mqa_moba_logits.cuh>

namespace deep_gemm::paged_mqa_moba_logits::dynamic {

// A captured graph owns capacity, not the live request list. A slot names
// both a page-table row and a persistent [anchor position, 511 IDs] record.
template <bool Flat, bool ReuseOnly = false>
__global__ void prepare(const int* offsets, const int* starts, const int* slots, const int* anchors,
                        const int* reuse, int* history, DynamicRequest* spans, int* ids, int* positions,
                        int batch, int rows, int max_q, int limit, int capacity) {
    int i = blockIdx.x, b = i, t = threadIdx.x;
    if constexpr (Flat) {
        int lo = 0, hi = batch;
        while (lo + 1 < hi) {
            int mid = (lo + hi) / 2;
            if (offsets[mid] <= i)
                lo = mid;
            else
                hi = mid;
        }
        b = lo;
    }
    int begin = offsets[b], end = offsets[b + 1];
    int start = starts[b], slot = slots ? slots[b] : b;
    bool live = begin >= 0 && end > begin && end <= rows && end - begin <= max_q &&
                start >= 0 && start <= limit - (end - begin) && unsigned(slot) < unsigned(capacity);
    if constexpr (Flat) live = live && i >= begin && i < end;
    int first = Flat ? i : begin;
    int count = Flat ? 1 : live ? end - begin : 0;
    int pos = live ? start + (first - begin) : 0;
    bool save = anchors && anchors[b] >= begin && anchors[b] < end;
    // Flat mode can have four CTAs observing the same slot. Both the old
    // (future) position and -1 reject reuse. Invalidate even on fresh runs.
    int saved = -1;
    if (live && history) {
        auto* position = history + slot * 512;
        if (t % 32 == 0) {
            saved = atomicAdd(position, 0);
            if (!t && first == begin && start < saved) atomicCAS(position, saved, -1);
        }
        saved = __shfl_sync(0xffffffffu, saved, 0);
    }
    bool copy = !save && (ReuseOnly || (reuse && reuse[b])) && saved >= 0 && start >= saved;
    if constexpr (ReuseOnly) {
        live = live && copy;
    } else if (!t) {
        spans[i] = live && !copy ? DynamicRequest{first, count, pos, slot} : DynamicRequest{};
    }
    // The generic grid clears padding before launch. Flat decode handles
    // unused query rows here so the hot path needs no pre-clear.
    if (!live && !Flat) return;
    if (live && !copy) return;
    for (int j = 0; j < count; ++j) {
        if (!t) positions[first + j] = live ? pos + j : -1;
        int n = (pos + j) / 4;
        int recent = copy ? min(511, n - saved / 4) : 0;
        int keep = copy ? min(saved / 4, 511 - recent) : 0;
        for (int z = t; z < 511; z += blockDim.x) {
            int id = z < keep ? history[slot * 512 + 1 + z] : z < keep + recent ? n - recent + z - keep : -1;
            ids[int64_t(first + j) * 511 + z] = id;
        }
    }
}

template <int = 0>
__global__ void save_anchors(const int* offsets, const int* slots, const int* anchors, int* history,
                             const int* ids, const int* positions, int rows, int capacity) {
    int b = blockIdx.x, t = threadIdx.x;
    int row = anchors[b], slot = slots ? slots[b] : b;
    if (unsigned(row) >= unsigned(rows) || row < offsets[b] || row >= offsets[b + 1] ||
        unsigned(slot) >= unsigned(capacity) || positions[row] < 0) return;
    auto* dst = history + slot * 512;
    if (!t) dst[0] = positions[row];
    for (int i = t; i < 511; i += blockDim.x) dst[i + 1] = ids[int64_t(row) * 511 + i];
}

template <int Warps = 1>
__global__ void gather(const Byte* cache, const int* pages, fp8::KPanel<true>* k, DynamicTile tile,
                       int64_t pitch, unsigned* slow) {
    auto r = tile.requests[0];
    int cols = (r.start + r.count - 1) / 4 - tile.base;
    if (fp8::skip_panel(tile, r, cols, slow)) return;
    // Partial stripes read four adjacent pages per warp. A short replay
    // needs complete groups through its last visible page only.
    if constexpr (Warps == 4)
        if (int(blockIdx.x) * 64 >= cols) return;
    pages += r.slot * tile.stride + tile.base / 16;
    fp8::gather_pages<true, Warps>(cache, pages, k, cols, pitch, slow, blockIdx.x);
}

// Limit the explicit-scale replay to the live part of this shard.
template <bool Grouped>
__global__ void score_explicit(const fp8::QPanel<true>* q, const fp8::KPanel<true>* k, float* scores,
                               float* peaks, DynamicTile tile, int width) {
    if (*reinterpret_cast<const unsigned*>(k + width / 16) != 1) return;
    auto r = tile.requests[0];
    int rows = min(tile.rows, r.count - tile.first);
    int start = r.start + tile.first - 4 * tile.base;
    if (r.count <= 4 || int(blockIdx.x) * 256 >= rows) return;
    for (int n0 = blockIdx.y * 4; n0 * 16 < min(width, (start + rows - 1) / 4); n0 += gridDim.y * 4) {
        fp8::score8_tile<2, Grouped, true, false, true, true, true, Grouped ? -fp8::RowWindow : 0>(
            q, k, scores, peaks, rows, start, width, n0);
        __syncthreads();
    }
}

// The fixed-grid producer is tuned for full 512-row stripes. For
// partial stripes reuse its FP4 projection, MMA layout and byte format.
template <int = 0>
__global__ void partial(const compact::Q* q, const compact::K* k, float* codes, float* maxima, DynamicTile tile,
                        int width) {
    using namespace compact;
    auto r = tile.requests[0];
    int first = blockIdx.y * 16, n0 = blockIdx.x * 4;
    int rows = min(tile.rows, r.count - tile.first);
    if (r.count <= 4 || first * 16 >= rows || n0 * 16 >= (r.start + tile.first + rows - 1) / 4 - tile.base ||
        *reinterpret_cast<const unsigned*>(k + width / 16))
        return;
    int l = threadIdx.x, h = l / 4, t = l % 4;
    int pitch = width / 16;
    auto* data = reinterpret_cast<uint4*>(codes) + (h & ~3) * pitch + n0 * 4 + (h & 3) * 4 + t;
    auto* peaks = reinterpret_cast<unsigned short*>(maxima) + h * pitch + n0 + t;
    U4 cache[8][4];
    for (int i = first; i < min(first + 16, (rows + 15) / 16); ++i) {
        F8 acc[4] = {};
        if (i == first) {
            prime_vector(q, k, i, n0, l, acc, [&](int g, int j, U4 v) { cache[g][j] = v; });
        } else {
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                U4 a = *reinterpret_cast<const U4*>(q[i].data[g][l]);
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[j] = __ppu_mma_m16n16k32_mma_f32_e4m3_e4m3(a, cache[g][j], acc[j], 0);
            }
        }
        unsigned held[2][8];
        pack_prefixes(acc, held);
        flush_vector<true, RelativePages>(held, data, peaks, i, width);
    }
}

using Key = unsigned long long;
constexpr int Size = 512;

template <bool Merge> __device__ __forceinline__ Key network(Key key, Key* keys) {
    int t = threadIdx.x;
    auto exchange = [&](int d, bool high) {
        Key other;
        if (d < 32) {
            other = __shfl_xor_sync(FULL, key, d);
        } else {
            keys[t] = key;
            __syncthreads();
            other = keys[t ^ d];
            __syncthreads();
        }
        if (high ? key < other : key > other) key = other;
    };
#pragma unroll
    for (int size = Merge ? Size : 2; size <= Size; size *= 2)
#pragma unroll
        for (int d = size / 2; d > 0; d /= 2) exchange(d, ((t & size) == 0) == ((t & d) == 0));
    return key;
}

// Reassemble the four bytes of K32 scales for an arbitrary pair of keys.
// Keep the same lane order and project with the same FP4 MMA as the producer.
__device__ __forceinline__ void replay_pair(const compact::Q* q, const compact::K* k, int row, const unsigned* ids,
                                            int first, int count, unsigned* dst) {
    using namespace compact;
    int l = threadIdx.x % 32, h = l / 4, t = l % 4;
    int i = first + (h / 2) * 4 + h % 2;
    unsigned a = ids[min(i, count - 1)];
    unsigned b = ids[min(i + 2, count - 1)];
    F8 acc = {};
    const Q& query = q[row / 16];
#pragma unroll
    for (int g = 0; g < 8; g += 2) {
        auto get = [&](unsigned id) {
            int z = id % 16 / 4 * 2 + id % 2;
            const K& p = k[id / 16];
            auto v = __ldg(reinterpret_cast<const uint4*>(p.data[g + z / 4]) + (z % 4) * 4 + t);
            unsigned e = __ldg(reinterpret_cast<const unsigned short*>(p.exp[g + z / 4]) + (z % 4) * 2 + id / 2 % 2);
            unsigned perm = (id & 2) ? 0x7654u : 0x3210u;
            return make_uint3(__byte_perm(v.x, v.y, perm), __byte_perm(v.z, v.w, perm), e);
        };
        auto x = get(a), y = get(b);
        acc = replay_fragment<false, false>(query, row, g, l, U4{x.x, y.x, x.y, y.y}, x.z | (y.z << 16), acc);
    }
    if (!h) {
        float scale = query.scales[0][row % 16];
#pragma unroll
        for (int j = 0; j < 4; j++) dst[t * 4 + j] = ordered(acc[(j / 2) * 4 + (row / 8 % 2) * 2 + j % 2] * scale);
    }
}

// The row-major producer emits unrounded signed prefixes. Estimate a
// histogram window from one strip. Saturating the ends preserves order.
// Keep the full boundary bucket and rank within each admitted bucket.
template <int Items>
__global__ void shortlist(const unsigned short* keys, RankedCandidates* list, DynamicTile tile, int width,
                          const compact::Q* q, const compact::K* k, int* output) {
    int row = blockIdx.x, t = threadIdx.x;
    auto r = query_row(tile, row);
    if (r.count <= 4) return;
    int n = min(width, r.start / 4);
    int& status = reinterpret_cast<int*>(list)[row];
    int* dst = output + int64_t(r.offset) * 511;
    if (!t) status = -2;
    if (n < 511)
        for (int j = t + n; j < 511; j += 256) dst[j] = -1;
    if (!n) return;
    struct State {
        int hist[256], bin, count, need, ties;
        unsigned pairs[1024], low[1024], ids[1024], scores[1024], rank[1024];
    };
    __shared__ State s;
    bool slow = *reinterpret_cast<const unsigned*>(k + width / 16);
    auto* x = keys + row * (slow ? width : 3 * width / 2);
    auto* low = reinterpret_cast<const unsigned char*>(x + width);
    unsigned keys4[Items / 2];
#pragma unroll
    for (int g = 0; g < Items / 4; g++) {
        int j = t * 4 + 1024 * g;
        uint2 a = j < n ? *reinterpret_cast<const uint2*>(x + j) : uint2{};
        keys4[g * 2] = a.x;
        keys4[g * 2 + 1] = a.y;
    }
    s.hist[t] = 0;
    if (!t) s.ties = s.bin = s.need = s.count = 0;
    unsigned mx = __vmaxs2(keys4[0] & 0x7fff7fff, keys4[1] & 0x7fff7fff);
    if (t < 32) {
#pragma unroll
        for (int d = 16; d; d /= 2) mx = __vmaxs2(mx, __shfl_xor_sync(FULL, mx, d));
        if (!t) s.rank[0] = max(mx & 32767u, mx >> 16);
    }
    __syncthreads();
    int origin = int(s.rank[0]) - (Items <= 16 ? 865 : 500);
    auto bin_of = [&](unsigned raw) {
        int mag = raw & 32767, v = mag ? int(short(raw)) : 0;
        if constexpr (Items <= 16) {
            int step = min(127, max(0, (mag - origin) >> 3));
            return v < 0 ? 127 - step : 128 + step;
        } else {
            return min(255, max(0, (v - origin) >> 2));
        }
    };
    __syncthreads();
    // The 511th group maximum lower-bounds the actual cutoff. Use
    // packed comparisons to reserve only hits above that pilot.
    if constexpr (Items > 16) {
        constexpr int group = Items / 8;
#pragma unroll
        for (int g = 0; g < Items; g += group) {
            unsigned m = 0;
#pragma unroll
            for (int i = 0; i < group; i += 2) {
                int j = g + i;
                int col = t * 4 + j / 4 * 1024 + j % 4;
                unsigned a = keys4[j / 2];
                if (col + 1 >= n) a = col >= n ? 0u : a & 65535;
                m = __vmaxs2(m, a);
            }
            int high = max(int(short(m)), int(short(m >> 16)));
            if (high > origin + 3) atomicAdd(s.hist + bin_of(high), 1);
        }
        compact::cut_one(s, 511);
        int pilot = max(1, s.bin);
        __syncthreads();
        s.hist[t] = 0;
        if (!t) s.count = s.bin = s.need = 0;
        __syncthreads();
        int floor = origin + 4 * pilot;
        // Inspect only signed prefixes above the grouped pilot.
        unsigned words[2] = {};
#pragma unroll
        for (int j = 0; j < Items / 2; j++) {
            unsigned neg = __vsubss2(unsigned(max(0, floor - 1)) * 0x10001u, keys4[j]);
            words[j / 16] |= (neg & 0x80008000u) >> (15 - j % 16);
        }
        int count = __popc(words[0]) + __popc(words[1]);
        int pos = atomicAdd(&s.ties, count);
        if (pos + count <= 1024) {
#pragma unroll
            for (int j = 0; j < Items / 32; j++) {
                unsigned mask = words[j];
                while (mask) {
                    int bit = __ffs(mask) - 1;
                    int i = j * 32 + 2 * (bit & 15) + (bit >> 4);
                    int col = t * 4 + i / 4 * 1024 + i % 4;
                    unsigned raw = col < n ? x[col] : 0;
                    if (col < n) {
                        atomicAdd(s.hist + bin_of(raw), 1);
                        s.ids[pos++] = (raw << 16) | col;
                    } else
                        s.ids[pos++] = 0;
                    mask &= mask - 1;
                }
            }
        }
        __syncthreads();
        if (s.ties > 1024 || floor <= 0) {
            if (!t) status = -1;
            return;
        }
    } else {
#pragma unroll
        for (int j = 0; j < Items; j++) {
            unsigned raw = keys4[j / 2] >> ((j & 1) * 16);
            int col = t * 4 + j / 4 * 1024 + j % 4;
            if (col < n) atomicAdd(s.hist + bin_of(raw), 1);
        }
    }
    int needed = min(n, 511);
    compact::cut_one<true>(s, needed);
    int cut = s.bin;
    int count = needed - s.need + s.count;
    if (count > 1024) {
        if (!t) status = -1;
        return;
    }
    if constexpr (Items > 16) {
        if (cut == 0) {
            if (!t) status = -1;
            return;
        }
        for (int i = t; i < s.ties; i += 256) {
            unsigned pair = s.ids[i], raw = pair >> 16;
            int bin = bin_of(raw);
            if (pair && bin >= cut) {
                int pos = atomicAdd(s.hist + bin, 1);
                s.pairs[pos] = pair;
                s.low[pos] = ((raw << 8) | (slow ? 0 : low[pair & 65535])) ^ 0x800000;
            }
        }
        __syncthreads();
        if (!t) s.ties = 0;
    } else {
#pragma unroll
        for (int j = 0; j < Items; j++) {
            unsigned raw = (keys4[j / 2] >> ((j & 1) * 16)) & 65535;
            int col = t * 4 + j / 4 * 1024 + j % 4;
            int bin = bin_of(raw);
            if (col < n && bin >= cut) {
                int pos = atomicAdd(s.hist + bin, 1);
                s.pairs[pos] = (raw << 16) | col;
                unsigned value = (raw << 8) | (slow ? 0 : low[col]);
                s.low[pos] = (raw & 32767) ? value ^ (value >> 23 ? 0xffffffu : 0x800000u) : 0x800000u;
            }
        }
    }
    __syncthreads();
    for (int base = 0; base < count; base += 256) {
        int j = base + t;
        unsigned pair = j < count ? s.pairs[j] : 0;
        int bin = bin_of(pair >> 16);
        int lo = bin == 255 ? 0 : s.hist[bin + 1], end = s.hist[bin];
        unsigned val = j < count ? s.low[j] : 0;
        int rank = lo, equal = 0;
        if (j < count) {
#pragma unroll 4
            for (int x = lo; x < end; x++) {
                unsigned v = s.low[x];
                rank += v > val;
                equal += val == v;
            }
            if (rank < 511) {
                if (equal == 1)
                    dst[rank] = pair & 65535;
                else {
                    int pos = atomicAdd(&s.ties, 1);
                    s.ids[pos] = pair & 65535;
                    s.rank[pos] = rank;
                }
            }
        }
    }
    __syncthreads();
    int ties = s.ties;
    if (!ties) return;
    for (int i = t / 32 * 16; i < ties; i += 128) {
        if (slow)
            compact::replay<false, true>(q, k, row, s.ids, i, ties, s.scores + i);
        else
            replay_pair(q, k, row, s.ids, i, ties, s.scores + i);
    }
    __syncthreads();
    for (int j = t; j < ties; j += 256) {
        int lo = s.rank[j], rank = lo;
        unsigned id = s.ids[j], val = s.scores[j];
        if (val == 0x7fffffffu) val = 0x80000000u;
        for (int i = 0; i < ties; ++i) {
            unsigned other = s.scores[i] == 0x7fffffffu ? 0x80000000u : s.scores[i];
            rank += s.rank[i] == lo && (other > val || (other == val && s.ids[i] < id));
        }
        if (rank < 511) dst[rank] = id;
    }
}

// Consolidate signed prefix intervals across K shards before replay.
// Logical IDs fit in 22 bits for 10M tokens. Code 255 means an
// ambiguous clipped page, never a certified high score.
constexpr unsigned IdMask = (1u << 22) - 1;
template <int = 0> __global__ void fold(RankedCandidates* list, unsigned* carry, DynamicTile tile, int width) {
    int row = blockIdx.x, t = threadIdx.x;
    auto r = query_row(tile, row);
    if (r.count <= 4 || (tile.base && r.start / 4 <= tile.base)) return;
    auto& b = list[row];
    auto* keep = carry + row * RankedCandidates::Limit;
    int held = tile.base ? b.held : 0;
    int count = b.count;
    if (held < 0) {
        // A streaming overflow has already produced an exact sorted run.
        for (int i = t; i < count; i += 256) b.ids[i] &= 0xffffffu;
        return;
    }
    if (r.start / 4 <= width && !tile.base) {
        if (!t) b.held = 0;
        return;
    }
    auto overflow = [&]() {
        // Pass only the retained older candidates to the streaming path.
        for (int i = t; i < held; i += 256) b.ids[i] = keep[i] & IdMask;
        if (!t) {
            b.count = -1;
            b.held = held;
        }
    };
    if (count < 0) {
        overflow();
        return;
    }
    bool last = r.start / 4 <= tile.base + width;
    int floor = tile.base ? b.bin : b.origin;
    int origin = b.origin;
    int total = held + count;
    __shared__ compact::FinishRadix s;
    s.hist[t] = 0;
    __syncthreads();
    unsigned entries[8];
    if (!t) s.better = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int i = t + 256 * j;
        if (i >= total) break;
        unsigned pair;
        if (i < held) {
            pair = keep[i];
        } else {
            unsigned value = b.ids[i - held], bin = value >> 24;
            int prefix = int(bin) + origin - floor;
            if (bin != 255 && prefix < 0) {
                atomicAdd(&s.better, 1);
                entries[j] = 0xffffffffu;
                continue;
            }
            unsigned key = bin == 255 ? 255 : min(prefix, 254);
            pair = (key << 22) | (tile.base + (value & 0xffffff));
        }
        entries[j] = pair;
        atomicAdd(s.hist + (pair >> 22), 1);
    }
    __syncthreads();
    int unknown = s.hist[255];
    // Retain the best 511 *known* prefixes, all their ties, and
    // every unknown. Fold never uses an unknown to raise the floor.
    if (!t) s.bin = 0;
    compact::cut_one<true>(s, 511 + unknown);
    int cut = s.bin;
    int saved = cut ? 511 + unknown - s.need + s.count : total - s.better;
    if (saved > RankedCandidates::Limit) {
        overflow();
        return;
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int i = t + 256 * j;
        if (i >= total) break;
        unsigned pair = entries[j], key = pair >> 22;
        if (key < unsigned(cut) || key > 255) continue;
        int pos = atomicAdd(s.hist + key, 1);
        if (last)
            b.ids[pos] = pair & IdMask;
        else
            keep[pos] = key == 255 ? pair : pair - (unsigned(cut) << 22);
    }
    __syncthreads();
    if (!t) {
        b.bin = floor + cut;
        b.count = last ? saved : -2;
        b.held = saved;
    }
}

template <bool Paged>
__global__ void evaluate(const compact::Q* q, const compact::K* k, const RankedCandidates* list, unsigned* codes,
                         DynamicTile tile, int width, const Byte* cache, const int* pages, int64_t pitch) {
    int row = blockIdx.y;
    auto r = query_row(tile, row);
    if (r.count <= 4 || (tile.base && r.start / 4 <= tile.base)) return;
    int count = list[row].count;
    int i = blockIdx.x * 64 + threadIdx.x / 32 * 16;
    if (i >= count) return;
    auto* scores = codes + row * min(width, RankedCandidates::Limit);
    bool slow = *reinterpret_cast<const unsigned*>(k + width / 16);
    for (; i < count; i += gridDim.x * 64) {
        if (Paged && list[row].held > 0) {
            const int* table = pages + r.slot * tile.stride;
            if (slow)
                compact::replay<false, true, false, false, false, true>(q, k, row, list[row].ids, i, count, scores + i,
                                                                        cache, table, pitch);
            else
                compact::replay<false, false, false, false, false, true>(q, k, row, list[row].ids, i, count, scores + i,
                                                                         cache, table, pitch);
        } else if (slow)
            compact::replay<false, true>(q, k, row, list[row].ids, i, count, scores + i);
        else
            replay_pair(q, k, row, list[row].ids, i, count, scores + i);
    }
}

// Histogram prefixes delimit small intervals. Only compare exact
// (score, logical ID) pairs inside the same interval.
template <bool Multi>
__global__ void finish(const compact::Q* q, const compact::K* k, RankedCandidates* list, unsigned* carry, int* output,
                       DynamicTile tile, int width, const unsigned* codes) {
    int row = blockIdx.x, t = threadIdx.x;
    auto r = query_row(tile, row);
    if (r.count <= 4 || (Multi && r.start / 4 <= tile.base)) return;
    auto& b = list[row];
    int count = b.count;
    if (count < 0 || (Multi && !count)) return;
    int* dst = output + int64_t(r.offset) * 511;
    bool merge = Multi && b.held < 0;
    bool slow = *reinterpret_cast<const unsigned*>(k + width / 16);
    {
        // Sort by a short, monotone score prefix, then rank exactly
        // within a bucket. The last slab has at most 1024 new IDs
        // and the incoming run contains 511 elements.
        __shared__ compact::FinishRadix s;
        __shared__ Key pairs[1536];
        const int total = count + (merge ? 511 : 0);
        const auto* x = codes + row * min(width, RankedCandidates::Limit);
        unsigned values[3] = {}, ids[3] = {};
        if (t < 256) s.hist[t] = 0;
        if (!t) s.better = 0;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int i = t + j * 512;
            if (i < count) {
                values[j] = x[i];
                if (values[j] == 0x7fffffffu) values[j] = 0x80000000u;
                ids[j] = (merge ? tile.base : 0) + b.ids[i];
            }
        }
        if (merge && t < 511) {
            values[2] = carry[row * RankedCandidates::Limit + t];
            ids[2] = dst[t];
        }
        __syncthreads();
        unsigned high = max(values[0], max(values[1], values[2]));
#pragma unroll
        for (int d = 16; d; d /= 2) high = max(high, __shfl_xor_sync(FULL, high, d));
        if (!(t & 31)) atomicMax(&s.better, int(high >> 16));
        __syncthreads();
        int hi = s.better;
        int bins[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            bins[j] = max(0, int(values[j] >> 16) - hi + 255);
            if (values[j]) atomicAdd(s.hist + bins[j], 1);
        }
        compact::cut_one<true>(s, min(511, total));
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (values[j]) {
                int pos = atomicAdd(s.hist + bins[j], 1);
                pairs[pos] = (Key(values[j]) << 32) | ~ids[j];
            }
        }
        __syncthreads();
        if (t < 511 && t >= total) dst[t] = -1;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            int bin = bins[j];
            int lo = bin == 255 ? 0 : s.hist[bin + 1], end = s.hist[bin];
            if (values[j] && lo < 511) {
                Key key = (Key(values[j]) << 32) | ~ids[j];
                int pos = lo;
#pragma unroll 4
                for (int i = lo; i < end; ++i) pos += pairs[i] > key;
                if (pos < 511) {
                    dst[pos] = ids[j];
                    if (merge) {
                        unsigned value = values[j];
                        carry[row * RankedCandidates::Limit + pos] = value;
                        if (pos == 510) {
                            float f = __uint_as_float(value ^ 0x80000000u);
                            if (!slow) f /= q[row / 16].scales[0][row % 16];
                            b.bin = value > 0x80000000u && value < 0xff800000u ? int(__float_as_uint(f) >> 16) : 0;
                        }
                    }
                }
            }
        }
        return;
    }
}

// Replay just the admitted keys. A saturated bucket can span the
// entire row. In that case stream bounded chunks through the same
// comparison network, never staging a full row of FP32 values.
__device__ __forceinline__ void recover_row(const compact::Q* q, const compact::K* k, RankedCandidates* list,
                                            unsigned* carry, int* output, DynamicTile tile, int width, int row,
                                            const Byte* cache, const int* pages, int64_t pitch) {
    int t = threadIdx.x;
    auto r = query_row(tile, row);
    if (r.count <= 4 || (tile.base && r.start / 4 <= tile.base)) return;
    int* dst = output + int64_t(r.offset) * 511;
    auto& b = list[width < 16384 ? 0 : row];
    int n = min(width, r.start / 4 - tile.base);
    int active = width < 16384 ? reinterpret_cast<int*>(list)[row] : b.count;
    if (active != -1) return;
    int count = n;
    int held = tile.base ? b.held : 0;
    bool merge = tile.base && held < 0;
    if (tile.base && !count) return;

    bool slow = *reinterpret_cast<const unsigned*>(k + width / 16);
    {
        unsigned bits = 0;
        if (t < 32) {
            auto* p = q[row / 16].data[t / 4][row % 8 * 4 + t % 4];
            int side = row / 8 % 2;
            bits = (p[side] | p[side + 2]) & 0x7f7f7f7fu;
        }
        if (!__syncthreads_or(bits != 0)) {
            if (!tile.base && t < 511) {
                dst[t] = t < n ? t : -1;
                if (carry) carry[row * RankedCandidates::Limit + t] = 0x80000000u;
            }
            if (!t && carry) {
                b.bin = 0;
                b.held = -1;
            }
            return;
        }
    }
    __shared__ Key keys[Size];
    __shared__ unsigned scores[Size];
    Key best = 0;
    if (merge && t < 511) best = (Key(carry[row * RankedCandidates::Limit + t]) << 32) | ~unsigned(dst[t]);
    int prefix = max(0, held);
    for (int offset = 0, padded = (prefix + Size - 1) / Size * Size; offset < padded + count; offset += Size) {
        bool older = offset < prefix;
        int first = older ? offset : offset - padded;
        int end = min(first + Size, older ? prefix : count);
        for (int i = first + t / 32 * 16; i < end; i += Size / 2) {
            auto* x = scores + (i - first);
            if (older) {
                auto table = pages + r.slot * tile.stride;
                if (slow)
                    compact::replay<false, true, false, false, false, true>(q, k, row, b.ids, i, end, x, cache, table,
                                                                            pitch);
                else
                    compact::replay<false, false, false, false, false, true>(q, k, row, b.ids, i, end, x, cache, table,
                                                                             pitch);
            } else if (slow) {
                compact::replay<true, true, false, false, true>(q, k, row, nullptr, i, end, x);
            } else {
                compact::replay<true, false, false, false, true>(q, k, row, nullptr, i, end, x);
            }
        }
        __syncthreads();
        int idx = first + t;
        Key fresh = 0;
        if (idx < end) {
            unsigned v = scores[t];
            if (v == 0x7fffffffu) v = 0x80000000u;
            unsigned id = older ? b.ids[idx] : tile.base + idx;
            fresh = (Key(v) << 32) | ~id;
        }
        Key sorted = network<false>(fresh, keys);
        if (merge || offset) {
            keys[t] = sorted;
            __syncthreads();
            Key other = keys[Size - 1 - t];
            __syncthreads();
            best = network<true>(best > other ? best : other, keys);
        } else {
            best = sorted;
        }
    }
    if (carry && !t) b.held = -1;
    if (t < 511) {
        dst[t] = int(~unsigned(best));
        if (carry) {
            unsigned value = best >> 32;
            carry[row * RankedCandidates::Limit + t] = value;
            if (t == 510) {
                float x = __uint_as_float(value ^ 0x80000000u);
                if (!slow) x /= q[row / 16].scales[0][row % 16];
                b.bin = value > 0x80000000u && value < 0xff800000u ? int(__float_as_uint(x) >> 16) : 0;
            }
        }
    }
}

template <int Rows = 32>
__global__ void recover(const compact::Q* q, const compact::K* k, RankedCandidates* list, unsigned* carry, int* output,
                        DynamicTile tile, int width, const Byte* cache, const int* pages, int64_t pitch) {
    auto r = tile.requests[0];
    if (r.count <= 4) return;
    if constexpr (Rows == 1) {
        recover_row(q, k, list, carry, output, tile, width, blockIdx.x, cache, pages, pitch);
        return;
    }
    int first = blockIdx.x * Rows, i = first + threadIdx.x % 32;
    bool active = i < tile.rows && tile.first + i < r.count;
    int status = active ? (width < 16384 ? reinterpret_cast<int*>(list)[i] : list[i].count) : 0;
    unsigned mask = __ballot_sync(FULL, status == -1);
    while (mask) {
        recover_row(q, k, list, carry, output, tile, width, first + __ffs(mask) - 1, cache, pages, pitch);
        mask &= mask - 1;
    }
}

// A larger key wins. Zero is reserved for padding and both signs of zero
// have the same score. Carry sorted winners between bounded K shards.
template <bool Merge>
__global__ void rank(const float* scores, const int* local, unsigned* carry, int* output, DynamicTile tile, int width) {
    int row = blockIdx.x, t = threadIdx.x;
    auto r = query_row(tile, row);
    if (!r.count || r.count > 4 || (tile.base && r.start / 4 <= tile.base)) return;
    int* dst = output + int64_t(r.offset) * 511;
    __shared__ Key keys[Size];
    Key key = 0;
    if (t < 511) {
        int id = local[row * 511 + t];
        if (id >= 0) {
            unsigned value = ordered(scores[row * width + id]);
            key = (Key(value) << 32) | ~unsigned(tile.base + id);
        }
    }
    key = network<false>(key, keys);
    if constexpr (Merge) {
        if (t) {
            int j = 511 - t;
            Key old = (Key(carry[row * 511 + j]) << 32) | ~unsigned(dst[j]);
            if (old > key) key = old;
        }
        key = network<true>(key, keys);
    }
    if (t < 511) {
        dst[t] = int(~unsigned(key));
        if (carry) carry[row * 511 + t] = unsigned(key >> 32);
    }
}

} // namespace deep_gemm::paged_mqa_moba_logits::dynamic
