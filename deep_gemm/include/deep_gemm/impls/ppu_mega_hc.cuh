#pragma once

#include <hggc_runtime.h>
#include <hggc_bf16.h>

namespace deep_gemm::hc {

using BF = __ppu_bfloat16;

// Cooperative decode uses three resident CTAs per SM on PPU15.
constexpr int kDecodeSms = 39;
constexpr int kDecodeBlocks = 3 * kDecodeSms;

// Separate the counters so independently published groups do not share a line.
struct DecodeState {
    unsigned norm[32];
    unsigned tickets[128];
    unsigned partial[6][32];  // Up to five Down tiles and one gate tile.
    unsigned activation[32];
};

struct Args {
    const BF *input, *residual, *norm_weight, *down_weight, *gate_weight, *up_weight;
    const float *gate;
    BF *updated, *normed, *activation, *y;
    float *partials, *next_gate;
    DecodeState *state;
    int m, splits;
};

} // namespace deep_gemm::hc

#ifndef DG_HC_ARGS_ONLY
#include <type_traits>
#include <cute/arch/mma_ppu0015.hpp>
#include <cute/arch/copy_ppu.hpp>
#include <cute/arch/copy_ppu0015_aiu.hpp>
#include <cute/arch/util.hpp>
#include <deep_gemm/impls/bf16_gemm_cute_free.cuh>

namespace deep_gemm::hc {

__device__ float f(BF x) { return __bfloat162float(x); }
__device__ BF bf(float x) { return __float2bfloat16_rn(x); }
__device__ float sig(float x) { return __ppu_sgmdf(x); }
__device__ void mma(float *d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
                    uint32_t b2, uint32_t b3) {
    asm volatile("ppu.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(b2), "r"(b3));
}
__device__ void ld4(const BF *p, uint32_t *d) {
    cute::PPU_U32x4_LDSM_N::copy(*reinterpret_cast<const cute::uint128_t *>(p), d[0], d[1], d[2], d[3]);
}

// All Norm schedules round the updated residual to BF16 before accumulating
// its squared norm. Keep the FP32 reduction order identical across schedules.
__device__ __forceinline__ float update_and_sum(uint4 input, uint4 residual, float gate, uint4& updated) {
    const auto *x = reinterpret_cast<const __ppu_bfloat162 *>(&input);
    const auto *r = reinterpret_cast<const __ppu_bfloat162 *>(&residual);
    auto *u = reinterpret_cast<__ppu_bfloat162 *>(&updated);
    float sums[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 b = __bfloat1622float2(x[i]), v = __bfloat1622float2(r[i]);
        u[i] = __floats2bfloat162_rn(fmaf(b.x, gate, v.x), fmaf(b.y, gate, v.y));
        const float2 q = __bfloat1622float2(u[i]);
        sums[i] = q.x * q.x + q.y * q.y;
    }
    return ((sums[0] + sums[1]) + sums[2]) + sums[3];
}

__device__ __forceinline__ uint4 normalize(uint4 updated, uint4 weight, float inv) {
    const auto *u = reinterpret_cast<const __ppu_bfloat162 *>(&updated);
    const auto *w = reinterpret_cast<const __ppu_bfloat162 *>(&weight);
    uint4 result;
    auto *out = reinterpret_cast<__ppu_bfloat162 *>(&result);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 v = __bfloat1622float2(u[i]), q = __bfloat1622float2(w[i]);
        out[i] = __floats2bfloat162_rn(v.x * inv * (1.f + q.x), v.y * inv * (1.f + q.y));
    }
    return result;
}

__device__ __forceinline__ float warp_sum(float sum) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, d);
    return sum;
}

template <int H, int Branches, int Threads> __device__ void norm(Args a) {
    constexpr unsigned WarpGroup = (Threads / 32) / Branches, Span = 256 * WarpGroup, Groups = 4 / Branches;
    unsigned lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    __shared__ float partial_sums[Threads / 32];
    unsigned task = blockIdx.x;
    unsigned row = task / Groups, branch = (task % Groups) * Branches + warp / WarpGroup;
    uint4 values[(H + Span - 1) / Span];
    uint4 weights[(H + Span - 1) / Span];
    float sum = 0.f;
    float gate = a.gate[row * 4 + branch];
#pragma unroll
    for (int i = 0; i < (H + Span - 1) / Span; ++i) {
        unsigned h = i * Span + (warp % WarpGroup) * 256 + lane * 8;
        if (h >= H) continue;
        uint4 bv = *reinterpret_cast<const uint4 *>(a.input + row * H + h);
        uint4 rv = *reinterpret_cast<const uint4 *>(a.residual + (row * 4 + branch) * H + h), uv;
        weights[i] = *reinterpret_cast<const uint4 *>(a.norm_weight + branch * H + h);
        sum += update_and_sum(bv, rv, gate, uv);
        values[i] = uv;
        // Only the normalized residual is read again by this invocation.
        __stwt(reinterpret_cast<uint4 *>(a.updated + (row * 4 + branch) * H + h), uv);
    }
    sum = warp_sum(sum);
    float total;
    if constexpr (WarpGroup == 1) {
        // Keep lane 0's reduction order for every lane.
        total = __shfl_sync(0xffffffff, sum, 0);
    } else {
        if (lane == 0) partial_sums[warp] = sum;
        __syncthreads();
        total = partial_sums[(warp / WarpGroup) * WarpGroup];
#pragma unroll
        for (unsigned w = 1; w < WarpGroup; ++w) total += partial_sums[(warp / WarpGroup) * WarpGroup + w];
    }
    float inv = rsqrtf(total * (1.f / H) + 1e-6f);
#pragma unroll
    for (int i = 0; i < (H + Span - 1) / Span; ++i) {
        unsigned h = i * Span + (warp % WarpGroup) * 256 + lane * 8;
        if (h >= H) continue;
        *reinterpret_cast<uint4 *>(a.normed + (row * 4 + branch) * H + h) = normalize(values[i], weights[i], inv);
    }
}

// Only the gate uses a narrow B tile. Down and Up share the same swizzle.
template <int K, int SK, int TileRows, bool Wide, bool NarrowGate, bool ExtraStep = false, int Cut = 1,
          bool Pipeline = false, int Lookahead = 2>
__device__ void gemm_bulk(const BF *input, const BF *weight, int nr, int cols, int split, BF *storage, float *d,
                          int valid_rows, const volatile unsigned *ready = nullptr, unsigned epoch = 0) {
    constexpr int Warps = TileRows / 8;
    constexpr int Stages = NarrowGate || (Wide && !Pipeline) ? 2 : 3;
    constexpr bool SingleSync = Stages == 3 && !(Wide && K > 256);
    constexpr bool SplitB = !NarrowGate;
    constexpr int Prefetched = NarrowGate ? 0 : Lookahead;
    constexpr int TotalSteps = K / 64, BaseSteps = TotalSteps / SK, ExtraParts = TotalSteps % SK;
    constexpr int Steps = BaseSteps + ExtraStep;
    static_assert(!ExtraStep || ExtraParts > 0);
    const int split_start = (split * BaseSteps + (ExtraParts ? min(split, ExtraParts) : 0)) * 64;
    constexpr int N = NarrowGate ? 16 : (Wide ? 128 : 64), StageEl = (TileRows + N) * 64;
    constexpr int WarpsN = SplitB ? 2 : (Warps < 4 ? Warps : 4);
    constexpr int Groups = NarrowGate ? 1 : N / (WarpsN * 16);
    constexpr int RowGroups = TileRows == 16 ? 1 : TileRows / (16 * (Warps / WarpsN));
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned mw = warp / WarpsN, nw = warp % WarpsN;
    constexpr int CopyRows = SplitB ? TileRows : 16;
    using Aiu = cute::PPU0015_AIU_LOAD<cute::C<CopyRows * 64 * 16>, BF, false, CopyRows, 64, true>;
    using SplitBiu = cute::PPU0015_AIU_LOAD<cute::C<64 * 32 * 16>, BF, false, 64, 32, true>;
    auto stage = [&](int step) {
        int buffer = step % Stages;
        BF *tile = storage + buffer * StageEl;
        cute::AiuDesc desc;
        desc.dim_h = valid_rows;
        desc.dim_w = K;
        desc.stride_w = K;
        if constexpr (Wide) {
            if (threadIdx.x < 32 && (step == 0 || step == Cut)) {
                // Warp-uniform polling avoids carrying an address across a divergent yield.
                while (!__all_sync(0xffffffffu, ready[step ? 16 : 0] == epoch)) {
                }
                asm volatile("ppu.fence.acq_rel.gpu;" ::: "memory");
            }
        }
        if (threadIdx.x == 0) {
#pragma unroll
            for (int row_tile = 0; row_tile < TileRows / CopyRows; ++row_tile)
                Aiu::copy(tile + row_tile * CopyRows * 64, input, desc, split_start + step * 64,
                          row_tile * CopyRows);
        }
        desc.dim_h = cols;
        if (threadIdx.x == 32 && step >= Prefetched) {
            if constexpr (NarrowGate) {
                using GateCopy = cute::PPU0015_AIU_LOAD<cute::C<16 * 64 * 16>, BF, false, 16, 64, true>;
                GateCopy::copy(tile + TileRows * 64, weight, desc, split_start + step * 64, nr);
            } else {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
#pragma unroll
                    for (int strip = 0; strip < N / 64; ++strip)
                        SplitBiu::copy(tile + TileRows * 64 + (half * N + strip * 64) * 32, weight, desc,
                                       split_start + step * 64 + half * 32, nr + strip * 64);
                }
            }
        }
        cute::cp_async_fence();
    };
    static_assert(!SingleSync || (Stages >= 2 && Stages <= 4 && Steps >= Stages));
#pragma unroll
    for (int step = 0; step < Stages - (SingleSync ? 1 : 0); ++step) stage(step);
#pragma unroll
    for (int step = 0; step < Steps; ++step) {
        // The Down ring issues two copies ahead, as does the double-buffered Up.
        if (!SingleSync && Stages == 3 && step + 2 < Steps)
            cute::cp_async_wait<2>();
        else if (step + 1 < Steps)
            cute::cp_async_wait<1>();
        else
            cute::cp_async_wait<0>();
        __syncthreads();
        if constexpr (SingleSync) {
            // All reads from the slot used on the preceding step have
            // finished at this barrier. Refill that slot for a later step.
            if (step + Stages - 1 < Steps) stage(step + Stages - 1);
        }
        const BF *tile = storage + (step % Stages) * StageEl;
        if ((TileRows != 16 || warp < Warps) && (!NarrowGate || nw == 0)) {
#pragma unroll
            for (int k = 0; k < 64; k += 16) {
                uint32_t a[RowGroups][4];
#pragma unroll
                for (int mg = 0; mg < RowGroups; ++mg) {
                    uint64_t ptr =
                        cute::cast_smem_ptr_to_uint(tile + (mg * (Warps / WarpsN) + mw) * 1024 + k) / 16;
                    asm volatile("ppu.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;"
                                 : "=r"(a[mg][0]), "=r"(a[mg][1]), "=r"(a[mg][2]), "=r"(a[mg][3])
                                 : "l"(ptr), "r"(1), "r"(64), "r"(0));
                }
#pragma unroll
                for (int group = 0; group < Groups; ++group) {
                    unsigned row = nw * 16 + group * WarpsN * 16 + (lane / 16) * 8 + lane % 8;
                    unsigned col = k + (lane / 8 % 2) * 8;
                    uint32_t b[4];
                    if constexpr (SplitB) {
                        const unsigned swizzle = ((row / 2) & 3) * 8;
                        ld4(tile + TileRows * 64 + (k / 32) * N * 32 + row * 32 + ((col % 32) ^ swizzle), b);
                    } else {
                        ld4(tile + TileRows * 64 + row * 64 + (col ^ ((row & 7) * 8)), b);
                    }
#pragma unroll
                    for (int mg = 0; mg < RowGroups; ++mg)
                        if constexpr (NarrowGate) {
                            float *p = d + (mg * Groups + group) * 8;
                            asm volatile("ppu.tc02.mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, 0, 0, 0;"
                                         : "+f"(p[0]), "+f"(p[1]), "+f"(p[2]), "+f"(p[3])
                                         : "r"(a[mg][0]), "r"(a[mg][1]), "r"(a[mg][2]), "r"(a[mg][3]), "r"(b[0]),
                                           "r"(b[1]));
                        } else
                            mma(d + (mg * Groups + group) * 8, a[mg][0], a[mg][1], a[mg][2], a[mg][3], b[0], b[1],
                                b[2], b[3]);
                }
            }
        }
        if (!SingleSync && step + Stages < Steps) {
            __syncthreads();
            stage(step + Stages);
        }
    }
}

// Stage independent weight panels while waiting for the producers.
template <int Rows, int N, int K, int Depth>
__device__ void prefetch(BF *storage, const BF *w, int cols, int nr, int first) {
    using Load = cute::PPU0015_AIU_LOAD<cute::C<64 * 32 * 16>, BF, false, 64, 32, true>;
    if (threadIdx.x == 32) {
        cute::AiuDesc desc;
        desc.dim_h = cols;
        desc.dim_w = desc.stride_w = K;
#pragma unroll
        for (int step = 0; step < Depth; ++step) {
            auto *ptr = storage + (step * (Rows + N) + Rows) * 64;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
#pragma unroll
                for (int strip = 0; strip < N / 64; ++strip)
                    Load::copy(ptr + (half * N + strip * 64) * 32, w, desc, first + step * 64 + half * 32,
                               nr + strip * 64);
            }
        }
    }
    cute::cp_async_fence();
}

template <int H, int Rows, int SK, bool Stagger, bool Pipeline = false, bool Full = false>
__device__ __forceinline__ void decode(Args a) {
    // Use two additional warps for Norm on short tiles. They also participate
    // in the block barriers, while the original warps own all MMA fragments.
    constexpr int Threads = Pipeline && Rows == 16 ? 128 : Rows * 4;
    constexpr int L = H / 8, NT = L / 64 + 1,
                  Reducers = Pipeline && Rows == 16 && SK == 16  ? SK
                             : (Stagger || (Full && Rows == 32)) ? 8
                                                                 : 4,
                  Width = Rows / Reducers;
    // Let Up start either after one tile, or when only two K tiles remain.
    constexpr int Cut = (Full ? Rows == 32 : Stagger) ? L / 64 - 2 : 1;
    constexpr int DownDepth = Full && Rows == 16 ? 1 : 2;
    // For a full 64-row tile, store each split contiguously and issue
    // two Up loads while the reducers are waiting for the last split.
    constexpr bool SplitMajor = Full && Rows == 64 && Stagger;
    constexpr int UpDepth = Full && !SplitMajor ? 1 : 2;
    constexpr bool Triple = Pipeline && (Rows <= 32 || SplitMajor);
    constexpr int Steps = 4 * H / 64, Extra = Steps % SK;
    constexpr int Elements = (Triple ? 3 : 2) * (Rows + 128) * 64;
    static_assert(Elements >= 3 * (Rows + 64) * 64);
    __shared__ __align__(16) BF backing[Elements + 512];
    BF *storage = backing + ((0u - cute::cast_smem_ptr_to_uint(backing)) & 1023) / sizeof(BF);
    static_assert(NT <= 6 && SK <= 32 && NT * SK <= kDecodeBlocks);
    // Rotate work so that the Normalization and Down producers need not start on the same CTAs.
    constexpr int Shift = SplitMajor ? kDecodeBlocks - Rows : Full ? 26 : 0;
    int task = (blockIdx.x + Shift) % kDecodeBlocks, lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane / 4,
        k2 = lane % 4 * 2;
    // Rotate short-tile Up work by one SM wave, then stripe by output channel.
    constexpr int UpShift = SplitMajor ? 2 * kDecodeSms : Full ? 0 : Pipeline && Rows == 16 ? kDecodeSms : 25;
    int up_task = (task + UpShift) % kDecodeBlocks;
    int output_tile = (up_task % 4) * (H / 128) + up_task / 4;
    // Each CTA owns one generation ticket. Increment it even for CTAs without work:
    // they can start after normalization has already published the next epoch.
    __shared__ unsigned ticket;
    if (threadIdx.x == 0) {
        ticket = a.state->tickets[task] + 512u;
        a.state->tickets[task] = ticket;
    }
    const volatile unsigned *norm_ready = a.state->norm;
    auto *activation = a.state->activation;
    int valid = Full ? Rows : a.m;
    // The 512 tickets sum exactly even when M is not a power of two.
    int active = valid * (64 / Rows);
    if (blockIdx.x < active) {
        norm<H, Rows / 16, Threads>(a);
        __ppu_threadfence_uncache();
        __syncthreads();
        if (threadIdx.x == 0) {
            asm volatile("ppu.fence.acq_rel.gpu;" ::: "memory");
            atomicAdd(a.state->norm, 512 / active + (blockIdx.x < 512 % active));
        }
    }
    __syncthreads();
    const unsigned epoch = ticket;
    if (task < NT * SK) {
        int split = task / NT, tile = Full && !Stagger ? NT - 1 - task % NT : task % NT;
        bool gate = tile == NT - 1;
        int nr = gate ? 0 : tile * 64, cols = gate ? 4 : L;
        if (!gate)
            prefetch<Rows, 64, 4 * H, DownDepth>(storage, a.down_weight, L, nr,
                                                 (split * (Steps / SK) + min(split, Extra)) * 64);
        if (threadIdx.x == 0) {
            while (*norm_ready != epoch) {
            }
            asm volatile("ppu.fence.acq_rel.gpu;" ::: "memory");
        }
        __syncthreads();
        float d[16] = {};
        auto compute = [&](auto extra) {
            constexpr bool more = decltype(extra)::value;
            if (gate)
                gemm_bulk<4 * H, SK, Rows, false, true, more>(a.normed, a.gate_weight, 0, 16, split, storage, d, valid);
            else
                gemm_bulk<4 * H, SK, Rows, false, false, more, 1, false, DownDepth>(a.normed, a.down_weight, nr, L, split,
                                                                                    storage, d, valid);
        };
        if constexpr (Extra) {
            if (split < Extra)
                compute(std::true_type{});
            else
                compute(std::false_type{});
        } else
            compute(std::false_type{});

        auto partial = [&](int row, int s, int col) {
            if (gate) return a.partials + Rows * SK * L + (s * Rows + row) * 4 + col;
            if constexpr (SplitMajor) return a.partials + ((tile * SK + s) * Rows + row) * 64 + col - nr;
            return a.partials + ((tile * Rows + row) * SK + s) * 64 + col - nr;
        };
        if (!gate) {
#pragma unroll
            for (int z = 0; z < 16; z += 2) {
                int row = (warp / 2) * 16 + g + ((z % 4) / 2) * 8;
                int col = nr + (z / 8) * 32 + (warp % 2) * 16 + k2 + (z % 8 / 4) * 8;
                if (row < valid) *reinterpret_cast<float2 *>(partial(row, split, col)) = {d[z], d[z + 1]};
            }
        } else if (warp % 4 == 0 && k2 < 4) {
#pragma unroll
            for (int z = 0; z < (Rows == 16 ? 8 : 16); z += 8) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    int row = (z / 8) * (Rows == 32 ? 16 : 32) + (warp / 4) * 16 + g + i * 8;
                    if (row < valid)
                        *reinterpret_cast<float2 *>(partial(row, split, k2)) = {d[z + i * 2], d[z + i * 2 + 1]};
                }
            }
        }
        __ppu_threadfence_uncache();
        __syncthreads();
        volatile unsigned *flags = a.state->partial[tile];
        if (threadIdx.x == 0) {
            asm volatile("ppu.fence.acq_rel.gpu;" ::: "memory");
            flags[split] = epoch;
        }
        if (up_task < H / 32) prefetch<Rows, 128, L, UpDepth>(storage, a.up_weight, 4 * H, output_tile * 128, 0);
        // Skip polling and publishing for empty row groups in a short batch.
        int groups = Pipeline && Rows == 16 ? (valid + Width - 1) / Width : Reducers;
        if (warp == 0 && split < groups) {
            while (!__all_sync(0xffffffffu, lane >= SK || flags[lane] == epoch)) {
            }
            asm volatile("ppu.fence.acq_rel.gpu;" ::: "memory");
        }
        __syncthreads();
        if (split < groups) {
            if constexpr (Pipeline && (Stagger || Rows < 64)) {
                // Each reducer owns complete rows. Consecutive lanes read FP32
                // pairs from the same split and publish a single vector.
                int row = split * Width + threadIdx.x / 32, col = nr + lane * 2;
                if (threadIdx.x < Width * 32 && row < valid && col < cols) {
                    float2 sum = {};
#pragma unroll
                    for (int s = 0; s < SK; ++s) {
                        float2 v = *reinterpret_cast<float2 *>(partial(row, s, col));
                        sum.x += v.x;
                        sum.y += v.y;
                    }
                    if (gate)
                        *reinterpret_cast<float2 *>(a.next_gate + row * 4 + col) = {2.f * sig(sum.x * .25f),
                                                                            2.f * sig(sum.y * .25f)};
                    else {
                        float x = f(bf(sum.x)) * .25f, y = f(bf(sum.y)) * .25f;
                        *reinterpret_cast<__ppu_bfloat162 *>(a.activation + row * L + col) =
                            __floats2bfloat162_rn(x * sig(x), y * sig(y));
                    }
                }
            } else {
                int row = split * Width + threadIdx.x / 16, col = nr + (threadIdx.x % 16) * 4;
                if (threadIdx.x < Width * 16 && row < valid && col < cols) {
                    float4 sum = {0, 0, 0, 0};
#pragma unroll
                    for (int s = 0; s < SK; ++s) {
                        const auto v = *reinterpret_cast<const float4 *>(partial(row, s, col));
                        sum.x += v.x;
                        sum.y += v.y;
                        sum.z += v.z;
                        sum.w += v.w;
                    }
                    if (gate)
                        *reinterpret_cast<float4 *>(a.next_gate + row * 4 +
                                                    col) = {2.f * sig(sum.x * .25f), 2.f * sig(sum.y * .25f),
                                                            2.f * sig(sum.z * .25f), 2.f * sig(sum.w * .25f)};
                    else {
                        auto act = [](float val) {
                            float x = f(bf(f(bf(val)) * .25f));
                            return x * sig(x);
                        };
                        *reinterpret_cast<__ppu_bfloat162 *>(a.activation + row * L + col) =
                            __floats2bfloat162_rn(act(sum.x), act(sum.y));
                        *reinterpret_cast<__ppu_bfloat162 *>(a.activation + row * L + col + 2) =
                            __floats2bfloat162_rn(act(sum.z), act(sum.w));
                    }
                }
            }
            if (!gate) {
                __ppu_threadfence_uncache();
                __syncthreads();
                if (threadIdx.x == 0) {
                    asm volatile("ppu.fence.acq_rel.gpu;" ::: "memory");
                    int first = tile < Cut ? 0 : Cut, count = (first ? NT - 1 - Cut : Cut) * groups;
                    int index = (tile - first) * groups + split;
                    atomicAdd(activation + (first ? 16 : 0), 512 / count + (index < 512 % count));
                }
            }
        }
    }
    if (up_task >= H / 32) return;
    if (task >= NT * SK) prefetch<Rows, 128, L, UpDepth>(storage, a.up_weight, 4 * H, output_tile * 128, 0);
    // Non-producers can reach Up before Norm publishes the residual.
    // Acquire it before prefetching the four pairs used by each Mix row.
    __ppu_bfloat162 values[4][4];
    auto mix_row = [&](int part) { return warp / 2 * 16 + g + part % 2 * 8; };
    auto mix_col = [&](int part) { return output_tile * 32 + (part / 2 * 2 + warp % 2) * 8 + lane % 4 * 2; };
    if constexpr (Full) {
        if (task >= NT * SK) {
            if (threadIdx.x == 0) {
                while (*norm_ready != epoch) {
                }
                asm volatile("ppu.fence.acq_rel.gpu;" ::: "memory");
            }
            __syncthreads();
        }
        if (warp < Rows / 8) {
#pragma unroll
            for (int part = 0; part < 4; ++part) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    auto x = a.normed + (mix_row(part) * 4 + c) * H + mix_col(part);
                    values[part][c] = *reinterpret_cast<const __ppu_bfloat162 *>(x);
                }
            }
        }
    }
    // The first Up wait also covers the earlier B prefetch group.
    if constexpr (!Full) cute::cp_async_wait<0>();
    float d[32] = {};
    gemm_bulk<L, 1, Rows, true, false, false, Cut, Triple, UpDepth>(a.activation, a.up_weight, output_tile * 128, H * 4, 0,
                                                                    storage, d, valid, activation, epoch);
    if constexpr (Pipeline && Rows == 16)
        if (warp >= 2) return;
    // The packed up weights put adjacent j outputs in one thread.
    // Each residual branch can then be read as a BF16 pair.
#pragma unroll
    for (int ng = 0; ng < 2; ++ng) {
#pragma unroll
        for (int z = 0; z < 4; z += 2) {
            const int part = ng * 2 + z / 2;
            const unsigned row = mix_row(part);
            if (row >= valid) continue;
            const unsigned j = mix_col(part);
            const BF *x = a.normed + row * 4 * H + j;
            float2 v[4];
#pragma unroll
            for (int branch = 0; branch < 4; ++branch) {
                v[branch] = __bfloat1622float2(Full ? values[part][branch]
                                                    : *reinterpret_cast<const __ppu_bfloat162 *>(x + branch * H));
            }
            float2 result;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int off = ng * 8 + z + i * 4;
                const float s0 = __ppu_sgmdf(f(bf(d[off]))), s1 = __ppu_sgmdf(f(bf(d[off + 1])));
                const float s2 = __ppu_sgmdf(f(bf(d[off + 16]))), s3 = __ppu_sgmdf(f(bf(d[off + 17])));
                float value = s1 * (i ? v[1].y : v[1].x);
                value = fmaf(s0, i ? v[0].y : v[0].x, value);
                value = fmaf(s2, i ? v[2].y : v[2].x, value);
                value = fmaf(s3, i ? v[3].y : v[3].x, value);
                if (i)
                    result.y = value * .25f;
                else
                    result.x = value * .25f;
            }
            *reinterpret_cast<__ppu_bfloat162 *>(a.y + row * H + j) = __floats2bfloat162_rn(result.x, result.y);
        }
    }
}

using T = cutlass::bfloat16_t;
using Tag = std::integral_constant<deep_gemm::GemmType, deep_gemm::GemmType::Normal>;

// Each group of W warps normalizes one residual branch.
template <int W, int B>
__device__ __forceinline__ void norm_striped(Args a) {
    constexpr int H = 2560;
    constexpr int Span = 256 * W, I = (H + Span - 1) / Span;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, branch = warp / W;
    int task = blockIdx.x * B + branch, row = task / 4, base = task * H;
    int off = (warp % W) * 256 + lane * 8;
    __shared__ float sm[W * B];
    uint4 us[I], bs[I], rs[I];
    float gate = a.gate[task];
#pragma unroll
    for (int i = 0; i < I; ++i) {
        int j = off + i * Span;
        if (j < H) {
            bs[i] = *reinterpret_cast<const uint4 *>(a.input + row * H + j);
            rs[i] = *reinterpret_cast<const uint4 *>(a.residual + base + j);
        }
    }
    float sum = 0;
#pragma unroll
    for (int i = 0; i < I; ++i) {
        int j = off + i * Span;
        if (j >= H) continue;
        sum += update_and_sum(bs[i], rs[i], gate, us[i]);
        *reinterpret_cast<uint4 *>(a.updated + base + j) = us[i];
    }
    sum = warp_sum(sum);
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    sum = sm[branch * W];
#pragma unroll
    for (int w = 1; w < W; ++w) sum += sm[branch * W + w];
    float inv = rsqrtf(sum * (1.f / H) + 1.e-6f);
#pragma unroll
    for (int i = 0; i < I; ++i) {
        int j = off + i * Span;
        if (j >= H) continue;
        const uint4 w = *reinterpret_cast<const uint4 *>(a.norm_weight + (task % 4) * H + j);
        *reinterpret_cast<uint4 *>(a.normed + base + j) = normalize(us[i], w, inv);
    }
}

// Two groups of four warps each reuse the input across a pair of branches.
__device__ __forceinline__ void norm_reuse(Args a) {
    constexpr int H = 2048, W = 4, Groups = 2, C = 2;
    constexpr int Span = 256 * W, Count = (H + Span - 1) / Span;
    static_assert(4 % (Groups * C) == 0);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int group = warp / W, offset = (warp % W) * 256 + lane * 8;
    const int first = (blockIdx.x * Groups + group) * C;
    __shared__ float partial[Groups * C][W];
    uint4 block[Count], saved[C][Count];
#pragma unroll
    for (int i = 0; i < Count; ++i) {
        int h = offset + i * Span;
        if (h < H) block[i] = *reinterpret_cast<const uint4 *>(a.input + (first / 4) * H + h);
    }
#pragma unroll
    for (int c = 0; c < C; ++c) {
        int branch = first + c;
        float gate = a.gate[branch], sum = 0.f;
#pragma unroll
        for (int i = 0; i < Count; ++i) {
            int h = offset + i * Span;
            if (h >= H) continue;
            uint4 residual = *reinterpret_cast<const uint4 *>(a.residual + branch * H + h);
            uint4 u;
            sum += update_and_sum(block[i], residual, gate, u);
            saved[c][i] = u;
            // Stream earlier rows to leave room for Down. Cache the final
            // quarter (one block input's worth) for the next residual update.
            auto* dst = reinterpret_cast<uint4 *>(a.updated + branch * H + h);
            if (blockIdx.x * 4 < gridDim.x * 3)
                __stwt(dst, u);
            else
                *dst = u;
        }
        sum = warp_sum(sum);
        if (lane == 0) partial[group * C + c][warp % W] = sum;
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < C; ++c) {
        int branch = first + c;
        float sum = partial[group * C + c][0];
#pragma unroll
        for (int w = 1; w < W; ++w) sum += partial[group * C + c][w];
        float inv = rsqrtf(sum * (1.f / H) + 1.e-6f);
#pragma unroll
        for (int i = 0; i < Count; ++i) {
            int h = offset + i * Span;
            if (h >= H) continue;
            const uint4 w = *reinterpret_cast<const uint4 *>(a.norm_weight + (branch % 4) * H + h);
            *reinterpret_cast<uint4 *>(a.normed + branch * H + h) = normalize(saved[c][i], w, inv);
        }
    }
}

template <int BM, int BN, int WM, int WN>
using Kernel =
    deep_gemm::BF16GemmCuteFreeKernel<BM, BN, 64, WM, WN, 64, 4, true, false, false, true, Tag, float, 1, true>;

// Partition K in units of 64, retaining the original leading dimension.
// Each z plane writes a separate FP32 projection, including its gate columns.
template <int BM, int BN, int WM, int WN, bool Split>
__device__ __forceinline__ void split_down(Args a, int n, int k) {
    const auto* x = reinterpret_cast<const T*>(a.normed);
    const auto* w = reinterpret_cast<const T*>(a.down_weight);
    const int m = a.m;
    float* p = a.partials;
    using K = Kernel<BM, BN, WM, WN>;
    using Loop = typename K::Mainloop;
    __shared__ __align__(1024) char smem[K::SharedStorageSize];
    int z = Split ? blockIdx.z : 0;
    int first = Split ? (k / 64 * z / gridDim.z) * 64 : 0;
    int last = Split ? (k / 64 * (z + 1) / gridDim.z) * 64 : k;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int wr = warp / (BN / WN), wc = warp % (BN / WN);
    int i = blockIdx.x * BM, j = blockIdx.y * BN;
    float acc[WM / 16][WN / 16][8] = {};
    typename Loop::Params params{x + first, w + first, m, n, last - first, k, k};
    Loop::run(params, smem, warp, wr, wc, 0, i, j, acc);
    K::Epilogue::store(i, j, wr, wc, lane, p + z * m * n, n, m, n, acc);
}

// One vector per thread. Only the final vector of each row writes gates.
__device__ float roundbf(float a) { return __bfloat162float(__float2bfloat16(a)); }
template <int N> __device__ __forceinline__ void reduce_act(Args args) {
    const auto* p = reinterpret_cast<const float4*>(args.partials);
    auto* g = reinterpret_cast<float4*>(args.next_gate);
    BF* a = args.activation;
    const int m = args.m, sk = args.splits;
    constexpr int n = N / 4;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m * n) return;
    float4 v = p[i];
    for (int s = 1; s < sk; ++s) {
        auto t = p[i + s * m * n];
        v.x += t.x;
        v.y += t.y;
        v.z += t.z;
        v.w += t.w;
    }
    int row = i / n;
    if (i % n == n - 1) {
        g[row] = {2 * __ppu_sgmdf(roundbf(v.x) * .25f), 2 * __ppu_sgmdf(roundbf(v.y) * .25f),
                  2 * __ppu_sgmdf(roundbf(v.z) * .25f), 2 * __ppu_sgmdf(roundbf(v.w) * .25f)};
    } else {
        auto silu = [](float x) {
            x = roundbf(x) * .25f;
            return __float2bfloat16(x * __ppu_sgmdf(x));
        };
        alignas(8) BF out[4] = {silu(v.x), silu(v.y), silu(v.z), silu(v.w)};
        reinterpret_cast<uint2 *>(a)[i - row] = *reinterpret_cast<uint2 *>(out);
    }
}

template <int H, int BM, bool SplitLoads, bool Tail> __device__ __forceinline__ void prefill_up_mix(Args args) {

    // Each group covers 16 rows per warp. A smaller tile uses half the
    // accumulators and avoids computing an empty second group on short inputs.
    static_assert(BM == 128 || BM == 256);
    constexpr int Groups = BM / 128;
    constexpr int L = H / 8, Steps = L / 64, StageEl = (BM + 128) * 64;
    constexpr int Vec = 8;
    using Pack = uint4;
    __shared__ __align__(16) BF backing[2 * StageEl + 512];
    BF *storage = backing + ((0u - cute::cast_smem_ptr_to_uint(backing)) & 1023) / sizeof(BF);
    const int start = (blockIdx.x / (H / 32)) * BM, tile = blockIdx.x % (H / 32);
    const int rows = !Tail ? BM : min(args.m - start, BM);
    const BF *nx = args.normed + start * 4 * H;
    BF *y = args.y + start * H;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane / 4;
    const int col = tile * 32 + (lane % 4) * Vec;
    using LoadA = cute::PPU0015_AIU_LOAD<cute::C<BM * 64 * 16>, BF, false, BM, 64, true>;
    using LoadB = cute::PPU0015_AIU_LOAD<cute::C<128 * 32 * 16>, BF, false, 128, 32, true>;
    auto stage = [&](int step) {
        BF *buf = storage + (step % 2) * StageEl;
        cute::AiuDesc desc;
        desc.dim_h = rows;
        desc.dim_w = L;
        desc.stride_w = L;
        if (threadIdx.x == 0) LoadA::copy(buf, args.activation + start * L, desc, step * 64, 0);
        desc.dim_h = 4 * H;
        // Keep distinct warp leaders for the two independent weight transfers.
        if constexpr (SplitLoads) {
            if (threadIdx.x == 32 || threadIdx.x == 64) {
                const int half = warp - 1;
                LoadB::copy(buf + BM * 64 + half * 128 * 32, args.up_weight, desc, step * 64 + half * 32, tile * 128);
            }
        } else if (threadIdx.x == 32) {
#pragma unroll
            for (int half = 0; half < 2; ++half)
                LoadB::copy(buf + BM * 64 + half * 128 * 32, args.up_weight, desc, step * 64 + half * 32, tile * 128);
        }
        cute::cp_async_fence();
    };
    Pack values[Groups][2][4];
    float accum[Groups * 8 * Vec] = {};
    stage(0);
    stage(1);
#pragma unroll
    for (int step = 0; step < Steps; ++step) {
        if (step + 1 < Steps)
            cute::cp_async_wait<1>();
        else
            cute::cp_async_wait<0>();
        __syncthreads();
        const BF *buf = storage + (step % 2) * StageEl;
#pragma unroll
        for (int k = 0; k < 64; k += 16) {
            // Stagger the 16-byte Mix loads across MMA steps to hide read latency.
            // Rank 320 benefits from splitting the loads between k=0 and k=32.
            if constexpr (SplitLoads) {
#pragma unroll
                for (int mg = 0; mg < Groups; ++mg) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const int row = (mg * 8 + warp) * 16 + g + r * 8;
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            // K=320 prefetches each row group separately in steps 15..18.
                            const int prefetch = H == 2560 ? 15 + 2 * mg + r : 11 + (c & 1) + 2 * mg;
                            if (step * 4 + k / 16 == prefetch && (!Tail || row < rows))
                                values[mg][r][c] = *reinterpret_cast<const Pack *>(nx + row * 4 * H + col + c * H);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int batch = 0; batch < (H == 2560 ? 2 : 1); ++batch) {
                    if (step == Steps - 1 && k == (H == 2560 ? 32 * batch : 16)) {
#pragma unroll
                        for (int mg = 0; mg < Groups; ++mg) {
#pragma unroll
                            for (int r = batch; r < batch + (H == 2560 ? 1 : 2); ++r) {
                                const int row = (mg * 8 + warp) * 16 + g + r * 8;
#pragma unroll
                                for (int c = 0; c < 4; ++c)
                                    if (!Tail || row < rows)
                                        values[mg][r][c] =
                                            *reinterpret_cast<const Pack *>(nx + row * 4 * H + col + c * H);
                            }
                        }
                    }
                }
            }
            // Skip only warp-local work. All warps still participate in
            // the next shared-memory transfer and block barrier.
            if constexpr (Tail && SplitLoads) {
                if (warp * 16 >= rows) continue;
            }
            uint32_t a[Groups][4];
#pragma unroll
            for (int mg = 0; mg < Groups; ++mg) {
                uint64_t ptr = cute::cast_smem_ptr_to_uint(buf + (mg * 8 + warp) * 1024 + k) / 16;
                asm volatile("ppu.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3}, [%4], %5, %6, %7;"
                             : "=r"(a[mg][0]), "=r"(a[mg][1]), "=r"(a[mg][2]), "=r"(a[mg][3])
                             : "l"(ptr), "r"(1), "r"(64), "r"(0));
            }
#pragma unroll
            for (int group = 0; group < Vec; ++group) {
                unsigned row = group * 16 + (lane / 16) * 8 + lane % 8;
                unsigned j = k + (lane / 8 % 2) * 8;
                uint32_t b[4];
                ld4(buf + BM * 64 + (k / 32) * 128 * 32 + row * 32 + ((j % 32) ^ (((row / 2) & 3) * 8)), b);
#pragma unroll
                for (int mg = 0; mg < Groups; ++mg)
                    mma(accum + (mg * Vec + group) * 8, a[mg][0], a[mg][1], a[mg][2], a[mg][3], b[0], b[1], b[2],
                        b[3]);
            }
        }
        if (step + 2 < Steps) {
            __syncthreads();
            stage(step + 2);
        }
    }
#pragma unroll
    for (int mg = 0; mg < Groups; ++mg) {
        float *d = accum + mg * Vec * 8;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const unsigned row = (mg * 8 + warp) * 16 + g + r * 8;
            if (row >= rows) continue;
            Pack result;
#pragma unroll
            for (int ng = 0; ng < Vec / 2; ++ng) {
                float2 v[4];
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    v[c] = __bfloat1622float2(reinterpret_cast<const __ppu_bfloat162 *>(&values[mg][r][c])[ng]);
                float a[2];
#pragma unroll
                for (int ii = 0; ii < 2; ++ii) {
                    int off = ng * 8 + r * 2 + ii * 4;
                    float f1 = __ppu_sgmdf(d[off + 1]) * (ii ? v[1].y : v[1].x);
                    f1 = fmaf(__ppu_sgmdf(d[off]), ii ? v[0].y : v[0].x, f1);
                    f1 = fmaf(__ppu_sgmdf(d[off + 4 * Vec]), ii ? v[2].y : v[2].x, f1);
                    f1 = fmaf(__ppu_sgmdf(d[off + 4 * Vec + 1]), ii ? v[3].y : v[3].x, f1);
                    a[ii] = f1 * .25f;
                }
                reinterpret_cast<__ppu_bfloat162 *>(&result)[ng] = __floats2bfloat162_rn(a[0], a[1]);
            }
            *reinterpret_cast<Pack *>(y + row * H + col) = result;
        }
    }
}

} // namespace deep_gemm::hc
#endif
