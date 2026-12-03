#pragma once

#include <cstdint>
#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/layout/dispatch_layout.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/common/math.cuh>

namespace deep_gemm {

// CTA0 builds and publishes rank prefixes and expert layouts for copy and compute.
template <uint32_t BlockM, uint32_t NumRanks, uint32_t NumLocalExperts,
          uint32_t NumThreads, bool ReshapeSfa = true, class SchedulerArguments>
__device__ __forceinline__ void prepare_expert_metadata(
    const SchedulerArguments& sched, layout::MegaMoESignals* signals,
    uint32_t generation, uint32_t* smem_workspace,
    const uint32_t* __restrict__ local_pushed_counts,
    uint32_t num_compute_ctas = 0) {

    const auto* arrival_slots = signals->dispatch_arrivals;
    auto* __restrict__ copy_grouped_layout = sched.copy_grouped_layout;
    auto* __restrict__ expert_rank_prefix = const_cast<uint32_t*>(sched.expert_rank_prefix);
    auto* __restrict__ expert_base = sched.expert_base;
    auto* __restrict__ masked_m = reinterpret_cast<uint32_t*>(sched.grouped_layout);
    auto* cumulative_local_expert_recv_stats = sched.cumulative_local_expert_recv_stats;
    auto* sfa_ready_flags = signals->preprocess_ready + 1;

    // Generation tags avoid clearing every round. Reset all allocation aliases
    // before the first metadata publication, including FP4's K-partition flags.
    if (generation == 2u) {
        const uint32_t num_copy_ready_flags = sched.staging.tokens / (16 * sizeof(uint32_t));
        for (uint32_t i = threadIdx.x; i < num_copy_ready_flags; i += NumThreads)
            __stbl(const_cast<uint32_t*>(sched.copy_ready_flags + i), 0u);
        constexpr uint32_t kNumPreprocessReadyFlags =
            layout::MegaMoESignals::kNumMaxExperts * FusedSfaPartitionLayout::kNumPartitions;
        for (uint32_t i = threadIdx.x; i < kNumPreprocessReadyFlags; i += NumThreads)
            __stbl(sfa_ready_flags + i, 0u);
    }

    constexpr uint32_t total_pairs = NumLocalExperts * NumRanks;
    constexpr uint32_t kSfaPartitions = FusedSfaPartitionLayout::kNumPartitions;
    uint32_t* pair_counts = smem_workspace;
    uint32_t* expert_m_blocks = pair_counts + total_pairs;
    uint32_t* expert_block_offsets = expert_m_blocks + NumLocalExperts;
    uint32_t* expert_row_offsets = expert_block_offsets + NumLocalExperts;
    uint32_t* expert_counts = expert_row_offsets + NumLocalExperts;

    if constexpr (!DG_MEGAMOE_SPLIT_SYNC)
        comm::rank_barrier<NumRanks>(arrival_slots, generation);
    else
        __syncthreads();

    // Keep each expert's rank counts next to each other in shared memory.
    #pragma unroll
    for (uint32_t tid = threadIdx.x; tid < total_pairs;
         tid += NumThreads) {
        uint32_t src_rank = tid / NumLocalExperts;
        uint32_t local_expert = tid % NumLocalExperts;
        pair_counts[local_expert * NumRanks + src_rank] = __ldbl(
            local_pushed_counts + tid);
    }
    __syncthreads();

    // Use aligned vector loads for the rank counts.
    constexpr uint32_t kCountVecElements = NumRanks < 4 ? NumRanks : 4;
    struct alignas(kCountVecElements * sizeof(uint32_t)) CountVec {
        uint32_t data[kCountVecElements];
    };
    constexpr uint32_t kNumCountVecs = NumRanks / kCountVecElements;
    constexpr uint32_t kBatchVecs = kNumCountVecs < 4 ? 1 : 4;
    for (uint32_t e = threadIdx.x; e < NumLocalExperts;
         e += NumThreads) {
        CountVec* rank_counts = reinterpret_cast<CountVec*>(
            pair_counts + e * NumRanks);
        uint32_t total = 0;
        #pragma unroll
        for (uint32_t base = 0; base < kNumCountVecs;
             base += kBatchVecs) {
            CountVec counts[kBatchVecs];

            #pragma unroll
            for (uint32_t v = 0; v < kBatchVecs; ++v)
                counts[v] = rank_counts[base + v];

            #pragma unroll
            for (uint32_t v = 0; v < kBatchVecs; ++v) {
                #pragma unroll
                for (uint32_t r = 0; r < kCountVecElements; ++r) {
                    total += counts[v].data[r];
                    counts[v].data[r] = total;
                }
            }

            #pragma unroll
            for (uint32_t v = 0; v < kBatchVecs; ++v)
                rank_counts[base + v] = counts[v];
        }
        masked_m[e] = total;
        expert_counts[e] = total;
        expert_m_blocks[e] = (total + BlockM - 1) / BlockM;
        // CTA0 visits each expert once. Count valid routes even when their weight is zero.
        if (cumulative_local_expert_recv_stats != nullptr)
            atomicAdd(cumulative_local_expert_recv_stats + e, static_cast<int32_t>(total));
    }
    __syncthreads();

    // Publish the rank prefixes before lane 0 reuses pair_counts[0].
    for (uint32_t pair = threadIdx.x; pair < total_pairs; pair += NumThreads)
        expert_rank_prefix[pair] = pair_counts[pair];

    // All warps must finish reading prefixes before lane 0 reuses this slot.
    __syncthreads();
    uint32_t& share_rows = smem_workspace[0];
    // Scan experts a warp at a time, keeping both block and row offsets.
    if (threadIdx.x < 32) {
        uint32_t lane = threadIdx.x;
        uint32_t block_prefix = 0;
        uint32_t row_prefix = 0;
        uint32_t max_rows = 0;
        for (uint32_t base = 0; base < NumLocalExperts; base += 32) {
            uint32_t e = base + lane;
            uint32_t blocks = (e < NumLocalExperts)
                ? expert_m_blocks[e] : 0u;
            uint32_t rows = (e < NumLocalExperts)
                ? expert_counts[e] : 0u;
            if constexpr (ReshapeSfa) max_rows = max(max_rows, rows);
            uint32_t block_scan = blocks;
            uint32_t row_scan = rows;
            #pragma unroll
            for (uint32_t offset = 1; offset < 32; offset <<= 1) {
                uint32_t prior_blocks = __shfl_up_sync(0xffffffff, block_scan, offset);
                uint32_t prior_rows = __shfl_up_sync(0xffffffff, row_scan, offset);
                if (lane >= offset) {
                    block_scan += prior_blocks;
                    row_scan += prior_rows;
                }
            }
            if (e < NumLocalExperts) {
                expert_block_offsets[e] = block_prefix + block_scan - blocks;
                expert_row_offsets[e] = row_prefix + row_scan - rows;
            }
            block_prefix += __shfl_sync(0xffffffff, block_scan, 31);
            row_prefix += __shfl_sync(0xffffffff, row_scan, 31);
        }
        const bool multiple_m_blocks = block_prefix > NumLocalExperts;
        if (ReshapeSfa && multiple_m_blocks) {
            #pragma unroll
            for (uint32_t delta = 16; delta > 0; delta >>= 1)
                max_rows = max(max_rows, __shfl_down_sync(0xffffffffu, max_rows, delta));
        }
        if (lane == 0) {
            // Share rows only when a K partition exceeds twice the ideal work per CTA.
            share_rows = ReshapeSfa && multiple_m_blocks &&
                uint64_t(max_rows) * num_compute_ctas > uint64_t(2) * kSfaPartitions * row_prefix;
            copy_grouped_layout[0] = block_prefix;
            if constexpr (ReshapeSfa) copy_grouped_layout[2] = share_rows;
        }
    }
    __syncthreads();

    if (ReshapeSfa && share_rows) {
        // The last completed row chunk brings the first partition tag to generation.
        for (uint32_t work = threadIdx.x; work < NumLocalExperts * kSfaPartitions; work += NumThreads)
            __stbl(sfa_ready_flags + work, generation - expert_m_blocks[work / kSfaPartitions]);
    }

    for (uint32_t e = threadIdx.x; e < NumLocalExperts;
         e += NumThreads) {
        // Entry: expert, token count, first M-block, first row.
        uint4 entry = {e, expert_counts[e], expert_block_offsets[e], expert_row_offsets[e]};
        expert_base[e] = entry.w;
        if (e + 1 == NumLocalExperts)
            expert_base[NumLocalExperts] = entry.w + entry.y;
        for (uint32_t mb = 0; mb < expert_m_blocks[e]; ++mb)
            reinterpret_cast<uint4*>(copy_grouped_layout + 4)[entry.z + mb] = entry;
    }

    // FP4 compute CTAs consume a shared tile queue; INT8 traverses expert rows.
    if constexpr (ReshapeSfa)
        if (threadIdx.x == 0) copy_grouped_layout[1] = 0;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
        __stbl(signals->preprocess_ready, kPreprocessMetadataReadyBit | generation);
}

}  // namespace deep_gemm
