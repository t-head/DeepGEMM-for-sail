#pragma once

#include <cstdint>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/tix/ld_st.cuh>

namespace deep_gemm::comm {

// Call after all local writers have released their stores.
template <uint32_t kWorldSize, uint32_t kCapacity>
__device__ __forceinline__ void rank_arrive(
        const layout::SymBuffer<kCapacity>& sym_buffer,
        uint32_t* arrivals, uint32_t notification) {
    static_assert(kWorldSize <= kCapacity);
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

}  // namespace deep_gemm::comm
