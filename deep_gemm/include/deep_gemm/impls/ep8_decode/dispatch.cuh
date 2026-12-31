#pragma once
#include <cstdint>
#include <hggc_bf16.h>
#include <hggc_runtime.h>

namespace deep_gemm::ep8_decode {
// Source map: [3 rank | 4 top-k slot | 1 fan-out | 24 token].
inline constexpr unsigned SourceRankShift = 29, SourceTokenBits = 25;
inline constexpr unsigned FanOut = 1u << 24;
namespace ptx {
__device__ __forceinline__ uint32_t ld_acq(const uint32_t *ptr) {
    uint32_t ret;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(ret) : "l"(ptr));
    return ret;
}
__device__ __forceinline__ uint32_t atomic_add_rel(const uint32_t *ptr, const uint32_t &value) {
    uint32_t ret;
    asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;" : "=r"(ret) : "l"(ptr), "r"(value));
    return ret;
}
__device__ __forceinline__ void red_add_rel_sys(const int *ptr, const int &value) {
    asm volatile("red.release.sys.global.add.s32 [%0], %1;" ::"l"(ptr), "r"(value));
}
__device__ __forceinline__ int ld_acq_sys(const int *ptr) {
    int ret;
    asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(ret) : "l"(ptr));
    return ret;
}
namespace ppu890 {
__device__ __forceinline__ void warp_copy_bulk(uint32_t lane_id, uint32_t n_int4, int4 *dst, const int4 *src,
                                               bool rmt) {
    uint32_t i = 0;
    // 512B/warp (b32x4)
    constexpr uint32_t kS4 = 512u / sizeof(int4); // 32
    for (; i < (n_int4 / kS4) * kS4; i += kS4) {
        if (rmt)
            __ppu_remote_store_bulk_volatile_b32x4(
                (volatile void *)(dst + i), __ppu_global_load_bulk_volatile_b32x4((const void *)(src + i)));
        else
            __ppu_global_store_bulk_volatile_b32x4(
                (volatile void *)(dst + i), __ppu_global_load_bulk_volatile_b32x4((const void *)(src + i)));
    }
    // 256B/warp (b32x2)
    constexpr uint32_t kS2 = 256u / sizeof(int4); // 16
    for (; i < (n_int4 / kS2) * kS2; i += kS2) {
        if (rmt)
            __ppu_remote_store_bulk_volatile_b32x2(
                (volatile void *)(dst + i), __ppu_global_load_bulk_volatile_b32x2((const void *)(src + i)));
        else
            __ppu_global_store_bulk_volatile_b32x2(
                (volatile void *)(dst + i), __ppu_global_load_bulk_volatile_b32x2((const void *)(src + i)));
    }
    // 128B/warp (b32)
    constexpr uint32_t kS1 = 128u / sizeof(int4); // 8
    for (; i + lane_id / 4 < n_int4; i += kS1) {
        if (rmt)
            __ppu_remote_store_bulk_volatile_b32((volatile void *)(dst + i),
                                                 __ppu_global_load_bulk_volatile_b32((const void *)(src + i)));
        else
            __ppu_global_store_bulk_volatile_b32((volatile void *)(dst + i),
                                                 __ppu_global_load_bulk_volatile_b32((const void *)(src + i)));
    }
}

} // namespace ppu890
} // namespace ptx
template <int Chunks>
__device__ __forceinline__ void move_packet_chunks(int4 *dst, const int4 *src, bool remote) {
    using Chunk = decltype(__ppu_global_load_bulk_volatile_b32x4((const void *)nullptr));
    Chunk chunks[Chunks];
#pragma unroll
    for (int i = 0; i < Chunks; ++i)
        chunks[i] = __ppu_global_load_bulk_volatile_b32x4(src + i * 32);
    if (remote) {
#pragma unroll
        for (int i = 0; i < Chunks; ++i)
            __ppu_remote_store_bulk_volatile_b32x4(dst + i * 32, chunks[i]);
    } else {
#pragma unroll
        for (int i = 0; i < Chunks; ++i)
            __ppu_global_store_bulk_volatile_b32x4(dst + i * 32, chunks[i]);
    }
}

template <int Int4s>
__device__ __forceinline__ void move_packet(uint32_t lane, int4 *dst, const int4 *src, bool remote) {
    constexpr int Chunks = Int4s / 32;
    constexpr int Batch = 4;
#pragma unroll
    for (int i = 0; i < Chunks / Batch; ++i)
        move_packet_chunks<Batch>(dst + i * Batch * 32, src + i * Batch * 32, remote);
    if constexpr (Chunks % Batch != 0)
        move_packet_chunks<Chunks % Batch>(dst + Chunks / Batch * Batch * 32, src + Chunks / Batch * Batch * 32,
                                           remote);
    if constexpr (Int4s % 32 != 0)
        ptx::ppu890::warp_copy_bulk(lane, Int4s % 32, dst + Chunks * 32, src + Chunks * 32, remote);
}

struct DispatchArgs {
    uint8_t *recv_x;
    uint16_t *recv_sf;
    uint32_t *source_map;
    int32_t *counts;
    uint8_t *messages;
    int32_t *message_counts;
    uint8_t *send_stage;
    uint32_t *phase_gate;
    uint32_t *epoch;
    const int64_t *peer_offsets;
    const __ppu_bfloat16 *x;
    const void *topk_ids;
    const float *weights;
    int64_t *ids_out;
    float *weights_out;
    uint32_t num_tokens;
    uint32_t rank;
    uint32_t narrow;
    float scale;
};

// Every CTA must be resident; KernelRuntime validates the cooperative grid.
template <uint32_t Grid> __device__ __forceinline__ void grid_sync(uint32_t *gate) {
    constexpr uint32_t Tag = 0x80000000u;
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t old = ptx::atomic_add_rel(gate, blockIdx.x == 0 ? Tag - (Grid - 1u) : 1u);
        while (((ptx::ld_acq(gate) ^ old) & Tag) == 0u) {
        }
    }
    __syncthreads();
}

// Serving Dispatch scales and multiplies in BF16, then rounds FP4 ties to even.
__device__ __forceinline__ uint32_t pack_serving_fp4(const __ppu_bfloat162 *values, float amax,
                                                     uint32_t &scale_byte) {
    auto scaled_max = __hmul(__float2bfloat16_rn(amax), __float2bfloat16_rn(1.0f / 6.0f));
    const auto bits = *reinterpret_cast<const uint16_t *>(&scaled_max);
    const int exponent = int(bits >> 7) - 127 + ((bits & 127u) != 0);
    scale_byte = uint32_t(exponent + 127);
    const auto inv = __float2bfloat162_rn(__uint_as_float(uint32_t(127 - exponent) << 23));
    uint32_t packed = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const auto pair = __bfloat1622float2(__hmul2(values[j], inv));
        unsigned short byte;
        asm("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %2, %1;"
            " mov.b16 %0, {b, 0}; }"
            : "=h"(byte)
            : "f"(pair.x), "f"(pair.y));
        packed |= uint32_t(byte) << (8 * j);
    }
    return packed;
}

template <uint32_t kHidden, uint32_t kNumThreads>
__device__ __forceinline__ void quant_row_mxfp4(const int4 *__restrict__ x_int4, uint32_t *__restrict__ out_vec,
                                                uint8_t *__restrict__ out_scales, uint32_t thread_id,
                                                uint32_t lane_id) {
    constexpr uint32_t kInt4PerRow = kHidden / 8u; // 8 bf16 per int4
#pragma unroll 1
    for (uint32_t i = thread_id; i < kInt4PerRow; i += kNumThreads) {
        const int4 raw = __ldg(x_int4 + i);
        const __ppu_bfloat162 *v2 = reinterpret_cast<const __ppu_bfloat162 *>(&raw);
        float v[8];
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(v2[j]);
            v[j * 2] = f.x;
            v[j * 2 + 1] = f.y;
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        uint32_t b;
        out_vec[i] = pack_serving_fp4(v2, amax, b);
        uint32_t pack = b << (((lane_id >> 2u) & 3u) * 8u);
        pack |= __shfl_xor_sync(0xffffffffu, pack, 4);
        pack |= __shfl_xor_sync(0xffffffffu, pack, 8);
        const uint32_t high = __shfl_sync(0xffffffffu, pack, 16);
        if (lane_id == 0)
            reinterpret_cast<uint64_t *>(out_scales)[i / 32u] = uint64_t(pack) | (uint64_t(high) << 32u);
    }
}

template <unsigned Rows, int K> __device__ __forceinline__ void dispatch(const DispatchArgs &p) {
    static_assert(Rows % 32 == 0 && Rows <= 128);
    static_assert(K == 6 || K == 8 || K == 10);
    constexpr unsigned H = K == 8 ? 6144 : K == 6 ? 4096 : 2560;
    constexpr unsigned Local = K == 10 ? 64 : 32;
    constexpr unsigned Payload = H / 2 + H / 32; // MXFP4 values and their scale bytes
    constexpr unsigned Word = Payload / 4;
    constexpr unsigned Slots = K == 10 ? 5 : K == 6 ? 6 : 4, Bits = K == 10 ? 6 : 5;
    // The low 24 bits can carry four Top-6 masks or two Top-10
    // masks. GLM uses one presence bit and stores the mask in the packet.
    constexpr unsigned Flags = Local * 8;
    constexpr unsigned FlagBits = K == 8 ? 1 : K;
    static_assert(FlagBits * ((Rows + Local - 1) / Local) <= 24);
    constexpr unsigned stride = K == 8 ? 3328 : K == 6 ? 2304 : 1408;
    constexpr unsigned Stage = K == 8 ? 3584 : K == 6 ? 2560 : 1536;
    static_assert(Payload + 12 <= stride && Word % 32 <= 30);
    const unsigned b = blockIdx.x, t = threadIdx.x, l = t & 31, w = t / 32;
    const unsigned step = ptx::ld_acq(p.epoch);
    int *flags = p.message_counts + (step & 7) * Flags;
    if (b == 0) {
        for (unsigned i = t; i < Flags; i += 256)
            p.message_counts[((step + 1) & 7) * Flags + i] = 0;
        if (t < Local)
            p.counts[t] = 0;
        __syncthreads();
        if (!t)
            __threadfence();
    }
    auto *st = p.send_stage + b * Stage;
    if (b < p.num_tokens)
        quant_row_mxfp4<H, 256>(reinterpret_cast<const int4 *>(p.x + b * H), reinterpret_cast<unsigned *>(st),
                                st + H / 2, t, l);
    // Top-6 and Top-10 use the raw router output. One warp prepares
    // the reduction inputs while the other warps send to their owners.
    int e = -1;
    if (b < p.num_tokens && l < K) {
        const unsigned index = b * K + l;
        e = (K != 8 && p.narrow) ? __ldg(static_cast<const int32_t *>(p.topk_ids) + index)
                                 : int(__ldg(static_cast<const int64_t *>(p.topk_ids) + index));
        if (K != 8 && w == 0) {
            p.ids_out[index] = e;
            p.weights_out[index] = __fmul_rn(p.weights[index], p.scale);
        }
    }
    const bool hit = e >= 0 && unsigned(e) / Local == w;
    const unsigned mask = __ballot_sync(0xffffffffu, hit);
    unsigned code = (hit ? (unsigned(e) & (Local - 1)) : 0u) << (Bits * (l % Slots));
    unsigned hi = 0;
    if constexpr (K == 10) {
        hi = l >= Slots ? code : 0;
        code = l < Slots ? code : 0;
#pragma unroll
        for (int d = 1; d < 16; d *= 2) {
            code |= __shfl_xor_sync(0xffffffffu, code, d);
            hi |= __shfl_xor_sync(0xffffffffu, hi, d);
        }
    } else {
        code |= __shfl_xor_sync(0xffffffffu, code, 1);
        code |= __shfl_xor_sync(0xffffffffu, code, 2);
        if constexpr (K == 6)
            code |= __shfl_xor_sync(0xffffffffu, code, 4);
    }
    __syncthreads();
    if (mask) {
        auto *row = reinterpret_cast<uint8_t *>(
            p.peer_offsets[w] + reinterpret_cast<int64_t>(p.messages + (p.rank * Rows + b) * stride));
        if constexpr (K == 10) {
            if (!l)
                *reinterpret_cast<uint2 *>(row + Payload) = make_uint2(code, hi);
        } else if constexpr (K == 6) {
            if (!l)
                *reinterpret_cast<unsigned *>(row + Payload) = code;
        } else if (l == 0 || l == 4) {
            *reinterpret_cast<unsigned *>(row + Payload + l) = code;
        }
        if (K == 8 && l == 0)
            *reinterpret_cast<unsigned *>(row + Payload + 8) = mask;
        move_packet<Payload / 16>(l, reinterpret_cast<int4 *>(row), reinterpret_cast<int4 *>(st), w != p.rank);
    }
    const unsigned shift = FlagBits * (b / Local);
    const unsigned present = K == 8 ? unsigned(mask != 0) : mask;
    grid_sync<Rows>(p.phase_gate);
    if (!l) {
        auto *f = reinterpret_cast<int *>(p.peer_offsets[w] +
                                          reinterpret_cast<int64_t>(flags + p.rank * Local + b % Local));
        ptx::red_add_rel_sys(f, int((1u << 24) | (present << shift)));
    }
    if (!b && !t)
        ptx::atomic_add_rel(p.epoch, 1u);
    int ready = 0;
    if (!l) {
        unsigned guard = 0;
        while (((ready = ptx::ld_acq_sys(flags + w * Local + b % Local)) >> 24) !=
               ((Rows + Local - 1 - b % Local) / Local))
            if (++guard == 200000000u)
                asm("trap;");
    }
    const unsigned valid = (__shfl_sync(0xffffffffu, ready, 0) >> shift) & ((1u << FlagBits) - 1);
    auto *row = p.messages + (w * Rows + b) * stride;
    const uint32_t *mine = reinterpret_cast<const uint32_t *>(row);
    unsigned bits = K == 8 ? (valid ? mine[Word + 2] : 0u) : valid;
    // Compare the mask, packed local expert IDs, all FP4 values and
    // all scale bytes. Each source applies its own weights in combine.
    bool same = false;
    {
        __shared__ unsigned masks[8];
        if (!l)
            masks[w] = bits;
        __syncthreads();
        const unsigned first = masks[0];
        bool diff = first != bits;
        if (first && bits && w) {
            const uint32_t *ref = reinterpret_cast<const uint32_t *>(p.messages + b * stride);
            unsigned v = 0;
#pragma unroll 2
            for (int j = 0; j < Word / 32; ++j)
                v |= mine[l + 32 * j] ^ ref[l + 32 * j];
            if (l < Word % 32 + (K == 6 ? 1 : 2))
                v |= mine[l + Word / 32 * 32] ^ ref[l + Word / 32 * 32];
            diff = diff || (v != 0);
        }
        same = !__syncthreads_or(diff);
    }
    if (!bits || (same && w))
        return;
    // A row can reach an expert at most once. Reject duplicate positive
    // IDs instead of indexing outside its 8 x 128 landing area.
    const unsigned extra = same ? FanOut : 0u;
    while (bits) {
        const unsigned k = __ffs(bits) - 1;
        bits &= bits - 1;
        const unsigned expert = (mine[Word + k / Slots] >> (Bits * (k % Slots))) & (Local - 1);
        unsigned pos = 0;
        if (!l)
            pos = atomicAdd(p.counts + expert, 1);
        pos = __shfl_sync(0xffffffffu, pos, 0);
        if (pos >= 1024)
            asm("trap;");
        const unsigned off = expert * 1024 + pos;
        if (!l)
            p.source_map[off] = (w << SourceRankShift) | (k << SourceTokenBits) | extra | b;
        move_packet<H / 32>(l, reinterpret_cast<int4 *>(p.recv_x + off * (H / 2)),
                            reinterpret_cast<const int4 *>(row), false);
        auto *sf = reinterpret_cast<const uint16_t *>(row + H / 2);
        const unsigned base = expert * (H / 64) * 1024 + off % 1024;
#pragma unroll
        for (unsigned i = l; i < H / 64; i += 32)
            p.recv_sf[base + i * 1024] = sf[i];
    }
}
} // namespace deep_gemm::ep8_decode
