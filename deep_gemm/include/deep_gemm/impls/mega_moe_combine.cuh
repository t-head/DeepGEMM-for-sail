#pragma once

#include <hggc_bf16.h>
#include <hggc_fp16.h>
#include <hggc_fp8.h>
#include <deep_gemm/tix/sys_atomics.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/layout/routed_moe.cuh>
#include <deep_gemm/impls/mega_moe_io.cuh>

namespace deep_gemm::mega_moe::detail {

constexpr uint64_t kBarrierTimeoutCycles = 600000000000ULL;

// Every rank enqueues this kernel after its scatter on the same stream. Each
// flag points to one zero-initialized, peer-visible int32 generation counter.
// Only block (0, 0) publishes arrival and polls the peer counters. The local
// done flag is cleared on the launch stream before each invocation, including
// graph replay. Empty ranks must launch this kernel too.
template <bool kLocalInbox = false>
__device__ __forceinline__ void combine_barrier(const layout::SymBuffer<>& sym_buffer, int rank, int world,
                                               layout::RoutedMoESignals* signals, int num_experts) {
    auto* flag = &signals->combine_flag;
    auto* done = &signals->combine_done;
    const int tid = threadIdx.x;
    if (blockIdx.x == 0 && blockIdx.y == 0) {
        // The preceding GEMM2/scatter has completed on this stream. Recycle
        // only per-call counts; generation and arrival counters are excluded.
        for (int i = tid; i < num_experts; i += blockDim.x) {
            signals->expert_send_count[i] = 0;
            signals->expert_recv_count[i] = 0;
        }
        for (int i = tid; i < num_experts / world; i += blockDim.x)
            signals->expert_recv_count_sum[i] = 0;
        tix::fence_acq_rel_sys();
        __syncthreads();
        if (tid < 32) {
            int32_t generation = 0;
            // Order completed scatter writes before publishing this rank.
            tix::fence_acq_rel_sys();
            if (tid == 0) {
                generation = static_cast<int32_t>(static_cast<uint32_t>(tix::load_volatile(flag)) + 1u);
                tix::store_volatile(flag, generation);
            }
            generation = __shfl_sync(0xffffffffu, generation, 0);
            // At EP8 channelwise FP8 pushes its generation to its own slot in each peer's
            // inbox once. Poll local slots to keep retries off the interconnect.
            // Other world sizes poll peer flags directly. Both use the same generation
            // comparison because a peer can already be one round ahead.
            // The eight arrival words fit in the existing flag-to-done padding.
            static_assert(offsetof(layout::RoutedMoESignals, combine_done) -
                          offsetof(layout::RoutedMoESignals, combine_flag) == 128);
            if (kLocalInbox && world == 8 && tid < world) {
                tix::store_volatile(sym_buffer.map(signals->combine_inbox + rank, tid), generation);
            }
            const auto start = clock64();
            while (true) {
                bool arrived = true;
                for (int peer_rank = tid; peer_rank < world; peer_rank += 32) {
                    const int32_t peer = tix::load_volatile(kLocalInbox && world == 8 ? signals->combine_inbox + peer_rank : sym_buffer.map(flag, peer_rank));
                    // A peer may be one generation ahead. Unsigned subtraction
                    // handles the int32 wraparound without signed overflow.
                    arrived &= static_cast<int32_t>(static_cast<uint32_t>(peer) -
                                                    static_cast<uint32_t>(generation)) >= 0;
                }
                if (__all_sync(0xffffffffu, arrived))
                    break;
                if (clock64() - start > kBarrierTimeoutCycles) {
                    if (tid == 0)
                        printf("MegaMoE combine barrier timeout: rank=%d generation=%d\n", rank, generation);
                    asm volatile("ppu.trap;");
                }
            }
            tix::fence_acq_rel_sys();
            if (tid == 0)
                atomicExch(done, 1);
        }
    } else if (tid == 0) {
        const auto start = clock64();
        while (tix::load_volatile(done) == 0) {
            if (clock64() - start > kBarrierTimeoutCycles)
                asm volatile("ppu.trap;");
        }
    }
    // One thread acquires completion for the CTA; the converged CTA barrier
    // orders all consumers after that acquire. Data loads bypass the L1 cache.
    if (tid == 0)
        tix::fence_acq_rel_sys();
#if __HGGC_ARCH__ == 150
    __ppu_barrier_sync_nocnt(0, 1);
#else
    __syncthreads();
#endif
}

template <bool kBulk>
__device__ __forceinline__ float4 load_combine_bf16(const void* buf, int64_t offset) {
        float4 packed;
#if __HGGC_ARCH__ == 150
        if constexpr (kBulk) {
            // Match the routed scatter/combine cache protocol: bypass L1,
            // just like the scalar-vector __ldcg path. Do not use FP4 ldbl here.
            const uint4 value = __ppu_global_ldcg_bulk_b32x4(
                static_cast<const __ppu_bfloat16*>(buf) + offset);
            packed = *reinterpret_cast<const float4*>(&value);
        } else
#endif
            packed = __ldcg(reinterpret_cast<const float4*>(static_cast<const __ppu_bfloat16*>(buf) + offset));
    return packed;
}

// BF16 and FP8 share the barrier, row traversal, masking, accumulation and
// output conversion. Only the vector load/dequantization depends on dtype.
template <bool kFp8, bool kScaled, bool kBulk = false>
__device__ __forceinline__ void load_combine_vector(
    const void* buf, const uint64_t* scales, int64_t row, int hidden, int vector,
    int scale_tiles, int scale_block_n, float& weight, float2 (&values)[4]) {
    const int64_t offset = row * hidden + vector * 8;
    if constexpr (kFp8) {
        const uint2 packed = __ldcg(reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(buf) + offset));
        const uint16_t pairs[4] = {static_cast<uint16_t>(packed.x), static_cast<uint16_t>(packed.x >> 16),
                                   static_cast<uint16_t>(packed.y), static_cast<uint16_t>(packed.y >> 16)};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 half = static_cast<__half2>(
                __hg_cvt_fp8x2_to_halfraw2(static_cast<__hg_fp8x2_storage_t>(pairs[i]), __HG_E4M3));
            values[i] = __half22float2(half);
        }
        if constexpr (kScaled) {
            const uint64_t packed_scale = __ldcg(scales + row * scale_tiles + vector * 8 / scale_block_n);
            weight *= __uint_as_float(static_cast<uint32_t>(packed_scale & 0xffffu) << 16);
        }
    } else {
        const float4 packed = load_combine_bf16<kBulk>(buf, offset);
        const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&packed);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            values[i] = __bfloat1622float2(pairs[i]);
    }
}

template <int kTopk, bool kFp8, bool kScaled, int kThreads,
          bool kPersistent = false, int kGroupThreads = kThreads, int kColumnSplits = 1,
          bool kBulk = false, bool kPrefetch = false, bool kLocalInbox = false>
__device__ __forceinline__ void barrier_reduce_kernel(
    const void* buf, const uint64_t* scales, const float* weights, const int64_t* ids, __ppu_bfloat16* output,
    int tokens, int hidden, int capacity, int num_experts, int scale_tiles, int scale_block_n, int fp8_exp_shift,
    const layout::SymBuffer<>& sym_buffer, int rank, int world, layout::RoutedMoESignals* signals) {
    constexpr bool kEarlyWeights = !kPersistent && kPrefetch;
    if constexpr (!kEarlyWeights) combine_barrier<kLocalInbox>(sym_buffer, rank, world, signals, num_experts);
    static_assert(kGroupThreads % 32 == 0 && kThreads % kGroupThreads == 0);
    static_assert(!kBulk || !kFp8);
    static_assert(!kPrefetch || !kFp8);
    constexpr int kGroups = kThreads / kGroupThreads;
    const int group = kGroups == 1 ? 0 : threadIdx.x / kGroupThreads;
    const int lane = kGroups == 1 ? threadIdx.x : threadIdx.x % kGroupThreads;
    const int first_work = blockIdx.x * kGroups + group;
    float route_weights[kTopk];
    bool all_active = true;
    auto read_weights = [&](int token) {
        all_active = true;
        #pragma unroll
        for (int slot = 0; slot < kTopk; ++slot) {
            const int64_t offset = static_cast<int64_t>(token) * kTopk + slot;
            const int64_t expert = __ldg(ids + offset);
            route_weights[slot] = expert >= 0 && expert < num_experts ? __ldg(weights + offset) : 0.0f;
            if constexpr (kPrefetch)
                all_active &= route_weights[slot] != 0.0f;
            if constexpr (kFp8 && !kScaled)
                route_weights[slot] *= ldexpf(1.0f, fp8_exp_shift);
        }
    };
    if constexpr (kEarlyWeights) {
        if (first_work < tokens * kColumnSplits) read_weights(first_work / kColumnSplits);
        combine_barrier<kLocalInbox>(sym_buffer, rank, world, signals, num_experts);
    }
    for (int work = first_work; work < tokens * kColumnSplits;
         work += kPersistent ? int(gridDim.x) * kGroups : tokens * kColumnSplits) {
        const int token = work / kColumnSplits;
        const int part = work % kColumnSplits;
        if constexpr (!kEarlyWeights) read_weights(token);
        auto reduce = [&](auto all_tag, auto bulk_tag) {
        constexpr bool kAllActive = decltype(all_tag)::value;
        constexpr bool kBulkOrder = decltype(bulk_tag)::value;
        for (int vector = part * (hidden / kColumnSplits / 8) + lane;
             vector < (part + 1) * (hidden / kColumnSplits / 8); vector += kGroupThreads) {
            // Overlap TopK reads before consuming them, without changing sum order.
            float4 prefetched[kPrefetch ? kTopk : 1];
            if constexpr (kPrefetch) {
                #pragma unroll
                for (int slot = 0; slot < kTopk; ++slot) {
                    if (kAllActive || route_weights[slot] != 0.0f) {
                        const int64_t row = static_cast<int64_t>(slot) * capacity + token;
                        prefetched[slot] = load_combine_bf16<kBulkOrder>(buf, row * hidden + vector * 8);
                    }
                }
            }
            float2 acc[4] = {};
            #pragma unroll
            for (int slot = 0; slot < kTopk; ++slot) {
                // Masked routes need not have a scatter producer. In particular,
                // do not read stale NaNs and then multiply them by zero.
                if (!kAllActive && route_weights[slot] == 0.0f)
                    continue;
                const int64_t row = static_cast<int64_t>(slot) * capacity + token;
                float weight = route_weights[slot];
                float2 values[4];
                if constexpr (kPrefetch) {
                    const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&prefetched[slot]);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        values[i] = __bfloat1622float2(pairs[i]);
                } else {
                    load_combine_vector<kFp8, kScaled, kBulkOrder>(buf, scales, row, hidden, vector,
                                                           scale_tiles, scale_block_n, weight, values);
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[i].x += weight * values[i].x;
                    acc[i].y += weight * values[i].y;
                }
            }
            float4 packed;
            auto* pairs = reinterpret_cast<__ppu_bfloat162*>(&packed);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                pairs[i] = __float22bfloat162_rn(acc[i]);
            auto* destination = output + static_cast<int64_t>(token) * hidden;
    #if __HGGC_ARCH__ == 150
            if constexpr (kBulkOrder) {
                // Bulk registers hold one BF16 pair per lane in each 64-element
                // segment of the warp's 256-element block. Preserve this layout
                // through accumulation and use the matching bulk store.
                if ((reinterpret_cast<uintptr_t>(destination) & 15u) == 0) {
                    __ppu_global_store_bulk_b32x4(
                        destination + vector * 8, *reinterpret_cast<const uint4*>(&packed));
                } else {
                    const auto* values = reinterpret_cast<const __ppu_bfloat16*>(&packed);
                    const int column = (vector / 32) * 256 + (vector % 32) * 2;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        destination[column + i * 64] = values[2 * i];
                        destination[column + i * 64 + 1] = values[2 * i + 1];
                    }
                }
            } else
    #endif
                store_bf16x8(destination + vector * 8, packed);
        }
        };
        auto dispatch = [&](auto bulk_tag) {
            if constexpr (kPrefetch) {
                if (all_active) reduce(std::true_type{}, bulk_tag);
                else reduce(std::false_type{}, bulk_tag);
            } else reduce(std::false_type{}, bulk_tag);
        };
        dispatch(std::integral_constant<bool, kBulk>{});
    }
}

} // namespace deep_gemm::mega_moe::detail

namespace deep_gemm::mega_moe::detail {

template <int TopK, bool Fp8, bool Scaled, int Threads, int Group=Threads, int Splits=1, bool Bulk=false>
__global__ __launch_bounds__(Threads)
void sm89_mega_moe_barrier_reduce(
        const void* b, const uint64_t* s, const float* w, const int64_t* ids, __ppu_bfloat16* y,
        int t, int h, int c, int e, int st, int sn, int shift, layout::SymBuffer<> sym,
        int r, int ws, layout::RoutedMoESignals* signals) {
    barrier_reduce_kernel<TopK, Fp8, Scaled, Threads, false, Group, Splits, Bulk, Bulk, /*kLocalInbox=*/Bulk>(
        b, s, w, ids, y, t, h, c, e, st, sn, shift, sym, r, ws, signals);
}

} // namespace deep_gemm::mega_moe::detail
