#pragma once

#ifndef DG_MEGAMOE_OWNER_MODE
#define DG_MEGAMOE_OWNER_MODE 0
#endif

#ifndef DG_MEGAMOE_SPLIT_SYNC
#define DG_MEGAMOE_SPLIT_SYNC 0
#endif

#include <cstdint>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/tix/ld_st.cuh>

namespace deep_gemm::comm {

struct Stage1Count {
    uint32_t count_mask, tag;

    __host__ __device__ constexpr Stage1Count(uint32_t capacity, uint32_t generation)
        : count_mask(math::next_power_of_two(capacity + 1) - 1),
        // The bank holds parity; the remaining tag bits wrap on their own.
          tag(0x80000000u | ((generation >> 1) * (count_mask + 1))) {}

    __host__ __device__ constexpr uint32_t encode(uint32_t count) const {
        return tag | count;
    }

    __device__ __forceinline__ uint32_t wait_and_consume(uint32_t* word) const {
        uint32_t value;
        do {
            value = tix::ld_ready_flag_uncached(word);
        } while ((value & ~count_mask) != tag);
        value &= count_mask;
        // Clear the tag so wrapped rounds and other views cannot accept an old count.
        __stbl(word, value);
        return value;
    }
};

__device__ __forceinline__ uint32_t next_dispatch_generation(const layout::SymBuffer<>& buffer) {
    const auto* signals = buffer.get_base_ptr<const volatile layout::MegaMoESignals*>();
    // Only this rank writes its scatter slot, once per complete forward.
    const uint32_t previous = signals->scatter_arrivals[buffer.rank_idx] >> 1;
    return previous >= kFusedRoundGenerationLimit ? 2u : previous + 1u;
}

__device__ __forceinline__ void wait_expert_metadata(
    const volatile uint32_t* ready, uint32_t generation) {
    while (tix::ld_ready_flag_uncached(ready) != (kPreprocessMetadataReadyBit | generation)) { }
}

// Tags contain a generation and three stripe bits; accept a completed stripe
// only from this generation. The caller controls producer warps and async joins.
__device__ __forceinline__ void wait_copy_stripe(
        const volatile uint32_t* flags, uint32_t generation, uint32_t stripe) {
    const uint32_t tagged_ready = (generation << 3) | stripe;
    constexpr uint32_t kLastStripe = 7u;
    while (tix::ld_ready_flag_uncached(flags) - tagged_ready > kLastStripe - stripe) { }
}

__device__ __forceinline__ void grid_sync(
        layout::MegaMoESignals& signals,
        uint32_t num_blocks, uint32_t block_idx, uint32_t thread_idx) {
    constexpr uint32_t kFinishTag = 0x80000000u;
    __syncthreads();
    if (thread_idx == 0) {
        auto* counter = &signals.grid_sync_count;
        const uint32_t old_value = tix::atomic_add_rel(
            counter, block_idx == 0 ? kFinishTag - (num_blocks - 1) : 1);
        uint32_t new_value;
        do {
            new_value = tix::ld_acq(counter);
        } while (((new_value ^ old_value) & kFinishTag) == 0);
    }
    __syncthreads();
}

// Call after all local writers have released their stores.
template <uint32_t kWorldSize>
__device__ __forceinline__ void rank_arrive(
        const layout::SymBuffer<kWorldSize>& sym_buffer,
        uint32_t* arrivals, uint32_t notification) {
    if (threadIdx.x < kWorldSize)
        __stbl(sym_buffer.map(arrivals, threadIdx.x) + sym_buffer.rank_idx, notification);
}

// Each rank owns one slot. All threads in the CTA participate in the wait.
template <uint32_t kWorldSize, bool kWithWriterMask = false>
__device__ __forceinline__ void rank_barrier(
        const volatile uint32_t* arrivals, uint32_t generation,
        uint32_t* writer_mask = nullptr) {
    uint32_t observed = 0;
    if (threadIdx.x < kWorldSize && generation != 0) {
        do {
            if constexpr (kWithWriterMask) {
                observed = tix::ld_ready_flag_uncached(arrivals + threadIdx.x);
            } else {
                observed = arrivals[threadIdx.x];
            }
        } while ((kWithWriterMask ? observed >> 1 : observed) != generation);
    }
    if constexpr (kWithWriterMask) {
        if (threadIdx.x < 64) {
            const uint32_t mask = __ballot_sync(0xffffffffu,
                threadIdx.x >= kWorldSize || (observed & 1u));
            if ((threadIdx.x & 31u) == 0)
                writer_mask[threadIdx.x / 32] = mask;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void fence_route_writes() {
    __syncwarp();
    if (threadIdx.x % 32 == 0) __ppu_threadfence_system_uncache();
    __syncthreads();
}

// Release all local P2P stores before notifying every peer.
template <uint32_t kWorldSize, bool kNotifyFromLastCTA = false>
__device__ __forceinline__ void scatter_release(
        layout::MegaMoESignals& signals,
        const layout::SymBuffer<kWorldSize>& sym_buffer,
        uint32_t num_blocks, uint32_t block_idx, uint32_t thread_idx,
        uint32_t generation, bool bulk_writer) {
    // Join every writer's release before notifying peers.
    __syncwarp();
    if ((thread_idx & 31u) == 0) {
        __ppu_threadfence_system_uncache();
    }

    if constexpr (kNotifyFromLastCTA && kWorldSize <= 32) {
        // Every writer warp has drained its peer stores before its CTA takes a ticket.
        __syncthreads();
        if (thread_idx < 32) {
            bool last = false;
            if (thread_idx == 0) {
                constexpr uint32_t tag = 0x80000000u;
                uint32_t delta = block_idx == 0 ? tag - (num_blocks - 1u) : 1u;
                auto* counter = &signals.grid_sync_count;
                uint32_t old = tix::atomic_add_rel(counter, delta);
                last = ((old ^ (old + delta)) & tag) != 0;
                if (last) (void)tix::ld_acq(counter);
            }
            if (__shfl_sync(0xffffffffu, int(last), 0))
                rank_arrive(sym_buffer, signals.scatter_arrivals, (generation << 1) | uint32_t(bulk_writer));
        }
        // All CTAs still acquire the generation from every rank, including their own.
        return;
    }
    grid_sync(
        signals, num_blocks, block_idx, thread_idx);

    if (block_idx == 0) {
        const uint32_t notification = (generation << 1) | uint32_t(bulk_writer);
        rank_arrive(sym_buffer, signals.scatter_arrivals, notification);
    }
}

}  // namespace deep_gemm::comm
