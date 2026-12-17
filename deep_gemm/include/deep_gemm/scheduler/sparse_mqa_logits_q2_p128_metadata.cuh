#pragma once

#include <deep_gemm/common/exception.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/tix/utils.cuh>
#include <deep_gemm/impls/sparse_mqa_logits_layout.cuh>

// Paged Q2 candidate merge from t-head/DeepGEMM-for-sail#341 (3bdc433).
// The existing Q2 workspace and metadata wire layout are unchanged.
// Q2 (`sparse_mqa_logits_metadata_device`):
//   Pairs up to 2 Q tokens per CTA, stages both sorted rows into dynamic SMEM via uint4 loads,
//   runs a merge-path union, atomically reserves a KV-split range, and emits coalesced uint4/uint2
//   KVSplitHeader + KVBlockInfo records. The last CTA builds the balanced schedule table.

namespace deep_gemm::sparse_mqa_logits::paged_q2 {

// This kernel indexes the workspace by Q row rather than by reservation order.
// Keep its private record independent of the generic builder's QBlockInfo layout.
struct alignas(8) Q2BlockInfo {
    uint32_t kv_split_base;
    uint32_t num_kv_splits;
};
static_assert(sizeof(Q2BlockInfo) == sizeof(QBlockInfo));
static_assert(alignof(Q2BlockInfo) == alignof(QBlockInfo));

__device__ __forceinline__ uint32_t atomic_add_relaxed_global_u32(uint32_t* addr, uint32_t value) {
    uint32_t ret;
    asm volatile("ppu.atom.add.gpu.global.u32 %0, [%1], %2;" : "=r"(ret) : "l"(addr), "r"(value));
    return ret;
}

__device__ __forceinline__ uint32_t ld_acquire_global_u32(const uint32_t* addr) {
    uint32_t ret;
    asm volatile("ppu.ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(ret) : "l"(addr));
    return ret;
}

// CTA-wide exclusive prefix sum of per-thread `value` (kNumThreads power of two, <= 1024).
// Returns this thread's exclusive offset; `block_total` receives the sum of all threads.
template <uint32_t kNumThreads>
__device__ __forceinline__ uint32_t cta_exclusive_sum_u32(const uint32_t value, uint32_t* warp_sums,
                                                          uint32_t& block_total) {
    constexpr uint32_t kNumWarps = kNumThreads / 32;
    const uint32_t lane_idx = threadIdx.x & 31u, warp_idx = threadIdx.x >> 5;
    uint32_t inclusive = value;
    #pragma unroll
    for (uint32_t offset = 1; offset < 32; offset <<= 1) {
        const uint32_t neighbor = __shfl_up_sync(0xffffffffu, inclusive, offset);
        if (lane_idx >= offset)
            inclusive += neighbor;
    }
    if (lane_idx == 31)
        warp_sums[warp_idx] = inclusive;
    __syncthreads();
    if (warp_idx == 0) {
        uint32_t w_val = lane_idx < kNumWarps ? warp_sums[lane_idx] : 0u;
        uint32_t w_inc = w_val;
        #pragma unroll
        for (uint32_t offset = 1; offset < kNumWarps; offset <<= 1) {
            const uint32_t neighbor = __shfl_up_sync(0xffffffffu, w_inc, offset);
            if (lane_idx >= offset)
                w_inc += neighbor;
        }
        if (lane_idx < kNumWarps)
            warp_sums[lane_idx] = w_inc - w_val;
        if (lane_idx == kNumWarps - 1)
            warp_sums[kNumWarps] = w_inc;
    }
    __syncthreads();
    block_total = warp_sums[kNumWarps];
    return warp_sums[warp_idx] + inclusive - value;
}

// Divide `total` KV splits evenly across grid slots, then cut each range at Q-block boundaries.
template <uint32_t kNumKVBlocksPerSplit, uint32_t kNumSlots, uint32_t kNumThreads, bool kIsPaged = false>
__device__ __forceinline__ uint32_t build_balanced_schedule(
    ScheduleEntry* schedule_entries, const KVSplit<kNumKVBlocksPerSplit>* kv_splits,
    const Q2BlockInfo* q_block_infos, const uint32_t num_q_tokens, const uint32_t total_kv_splits,
    uint32_t* warp_scratch, uint32_t* smem_max_entries) {
    constexpr uint32_t kNumWarps = kNumThreads / 32;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane_idx = tid & 31u;
    const uint32_t warp_idx = tid >> 5;

    uint32_t thread_max = 1u;
    for (uint32_t slot = tid; slot < kNumSlots; slot += kNumThreads) {
        uint32_t num_slot_entries = 0;
        uint32_t kv_split_idx = static_cast<uint32_t>(
            (static_cast<uint64_t>(total_kv_splits) * slot + kNumSlots - 1) / kNumSlots);
        const uint32_t kv_split_end = static_cast<uint32_t>(
            (static_cast<uint64_t>(total_kv_splits) * (slot + 1) + kNumSlots - 1) / kNumSlots);
        while (kv_split_idx < kv_split_end) {
            const uint32_t q_token_base = __ldg(&kv_splits[kv_split_idx].header.q_token_base);
            const Q2BlockInfo q_block_info = q_block_infos[q_token_base];
            const uint32_t entry_kv_split_end = min(kv_split_end, q_block_info.kv_split_base + q_block_info.num_kv_splits);
            uint32_t num_q_block_tokens;
            if constexpr (kIsPaged) {
                num_q_block_tokens = __ldg(&kv_splits[kv_split_idx].header.q1_slot_base) == kInvalidSparseSlot ? 1u : kBlockQ;
            } else {
                num_q_block_tokens = min(kBlockQ, num_q_tokens - q_token_base);
            }
            *reinterpret_cast<uint4*>(&schedule_entries[num_slot_entries * kNumSlots + slot]) =
                make_uint4(kv_split_idx, entry_kv_split_end, q_token_base, num_q_block_tokens);
            kv_split_idx = entry_kv_split_end;
            ++num_slot_entries;
        }
        smem_max_entries[slot] = num_slot_entries;
        thread_max = max(thread_max, num_slot_entries);
    }
    #pragma unroll
    for (uint32_t offset = 16; offset > 0; offset >>= 1)
        thread_max = max(thread_max, __shfl_xor_sync(0xffffffffu, thread_max, offset));
    if (lane_idx == 0)
        warp_scratch[warp_idx] = thread_max;
    __syncthreads();
    if (warp_idx == 0) {
        uint32_t v = lane_idx < kNumWarps ? warp_scratch[lane_idx] : 1u;
        #pragma unroll
        for (uint32_t offset = kNumWarps / 2; offset > 0; offset >>= 1)
            v = max(v, __shfl_xor_sync(0xffffffffu, v, offset));
        if (lane_idx == 0)
            warp_scratch[0] = v;
    }
    __syncthreads();

    const uint32_t num_waves = warp_scratch[0];
    const uint4 zero_entry = make_uint4(0u, 0u, 0u, 0u);
    for (uint32_t slot = tid; slot < kNumSlots; slot += kNumThreads) {
        for (uint32_t wave_idx = smem_max_entries[slot]; wave_idx < num_waves; ++wave_idx)
            *reinterpret_cast<uint4*>(&schedule_entries[wave_idx * kNumSlots + slot]) = zero_entry;
    }
    return num_waves;
}

template <uint32_t kNumThreads, uint32_t kNumMaxBlocksCap, uint32_t kNumSlots,
          uint32_t SPARSE_BLOCK_KV, bool kUseUnalignedKs, bool kIsPaged, uint32_t PAGE_KV,
          bool kIndependent, bool kTuned>
__device__ __forceinline__ void sparse_mqa_logits_metadata_device(
    const uint32_t num_q_tokens, const uint32_t num_kv_tokens,
    const uint32_t* cu_seq_len_k_start, const uint32_t* cu_seq_len_k_end,
    const uint32_t* context_lens, const uint32_t* block_table,
    const uint32_t block_table_width, const uint32_t block_table_stride,
    const uint32_t* indices,
    const uint32_t* sparse_kv_block_indices, const uint32_t num_max_sparse_blocks,
    uint8_t* metadata, uint8_t* workspace) {
    static_assert(kTuned && !kIndependent && kIsPaged && PAGE_KV == 128 && SPARSE_BLOCK_KV == 8);
    constexpr uint32_t kNumKVBlocksPerSplit = kSplitKV / SPARSE_BLOCK_KV;
    constexpr uint32_t kNumMergedBlocksCap = kBlockQ * kNumMaxBlocksCap;
    constexpr uint32_t kNumKVBlocksPerThread = (kNumMergedBlocksCap + kNumThreads - 1) / kNumThreads;
    DG_STATIC_ASSERT(not kIsPaged or (PAGE_KV > 0 and PAGE_KV % SPARSE_BLOCK_KV == 0), "Invalid page shape");
    DG_STATIC_ASSERT(not kIsPaged or not kUseUnalignedKs, "Paged sparse MQA does not use ks");

    const uint32_t tid = threadIdx.x;

    const auto workspace_state = reinterpret_cast<WorkspaceState*>(workspace);
    const auto q_block_infos = reinterpret_cast<Q2BlockInfo*>(workspace + sizeof(WorkspaceState));
    const auto kv_splits = reinterpret_cast<KVSplit<kNumKVBlocksPerSplit>*>(metadata + sizeof(MetadataHeader));
    // Dynamic SMEM layout (4 * kNumMaxBlocksCap u32s):
    //   [0, 2*Cap)       packed_slots_by_merged_kv_block
    //   [2*Cap, 3*Cap)   smem_q0 (staged logical KV block IDs for q0)
    //   [3*Cap, 4*Cap)   smem_q1 (staged logical KV block IDs for q1)
    extern __shared__ uint32_t smem_dynamic[];
    uint32_t* packed_slots_by_merged_kv_block = smem_dynamic;
    uint32_t* smem_q0 = smem_dynamic + kNumMergedBlocksCap;
    uint32_t* smem_q1 = smem_q0 + kNumMaxBlocksCap;

    __shared__ uint32_t warp_sums[kNumThreads / 32 + 1];
    __shared__ uint32_t smem_max_entries[kNumSlots];
    __shared__ struct {
        uint32_t q_token_base;
        uint32_t num_q_tokens;
        uint32_t num_kv_blocks[kBlockQ];
        uint32_t kv_split_base;
    } q_block;

    const uint32_t paged_chunk_size = (num_q_tokens <= gridDim.x * 2u) ? 1u : 4u;
    uint32_t chunk_begin = blockIdx.x * paged_chunk_size;
    uint32_t chunk_end = min(chunk_begin + paged_chunk_size, num_q_tokens);
    uint32_t local_q = chunk_begin;
    bool chunk_initialized = false;
    uint32_t cur_req_id = 0u;
    uint32_t cur_run_base = 0u;
    uint32_t cached_q_token_idx = 0;
    uint32_t cached_request_q_token_base = 0;

    uint32_t q_token_idx = blockIdx.x * kBlockQ;
    while (true) {
        if constexpr (kIsPaged) {
            if (tid < 32) {
                if (tid == 0)
                    q_block.num_q_tokens = 0;
                while (true) {
                    if (local_q >= chunk_end) {
                        if (tid == 0) {
                            if (gridDim.x * paged_chunk_size < num_q_tokens) {
                                chunk_begin = gridDim.x * paged_chunk_size +
                                    atomic_add_relaxed_global_u32(&workspace_state->next_q_offset, paged_chunk_size);
                            } else {
                                chunk_begin = num_q_tokens;
                            }
                            chunk_end = min(chunk_begin + paged_chunk_size, num_q_tokens);
                            local_q = chunk_begin;
                        }
                        chunk_begin = __shfl_sync(0xffffffffu, chunk_begin, 0);
                        chunk_end = __shfl_sync(0xffffffffu, chunk_end, 0);
                        local_q = chunk_begin;
                        chunk_initialized = false;
                        if (chunk_begin >= num_q_tokens)
                            break;
                    }
                    if (!chunk_initialized) {
                        const uint32_t req = __shfl_sync(
                            0xffffffffu, tid == 0 ? __ldg(&indices[local_q]) : 0u, 0);
                        uint32_t run_base = local_q;
                        const bool prev_same = __shfl_sync(
                            0xffffffffu,
                            (tid == 0 && local_q > 0 && __ldg(&indices[local_q - 1]) == req) ? 1u : 0u, 0) != 0u;
                        if (prev_same) {
                            while (run_base > cached_q_token_idx) {
                                const uint32_t count = min(32u, run_base - cached_q_token_idx);
                                const bool different = tid < count and
                                    __ldg(&indices[run_base - 1u - tid]) != req;
                                const uint32_t boundaries = __ballot_sync(0xffffffffu, different);
                                if (boundaries != 0) {
                                    run_base -= static_cast<uint32_t>(__ffs(boundaries) - 1);
                                    break;
                                }
                                run_base -= count;
                            }
                            if (run_base == cached_q_token_idx)
                                run_base = cached_request_q_token_base;
                        }
                        cached_q_token_idx = local_q;
                        cached_request_q_token_base = run_base;
                        cur_req_id = req;
                        cur_run_base = run_base;
                        chunk_initialized = true;
                    } else {
                        const uint32_t req = __shfl_sync(
                            0xffffffffu, tid == 0 ? __ldg(&indices[local_q]) : 0u, 0);
                        if (req != cur_req_id) {
                            cur_req_id = req;
                            cur_run_base = local_q;
                        }
                        cached_q_token_idx = local_q;
                        cached_request_q_token_base = cur_run_base;
                    }
                    if ((local_q - cur_run_base) % kBlockQ != 0) {
                        ++local_q;
                        continue;
                    }
                    const uint32_t num_q_block_tokens = __shfl_sync(
                        0xffffffffu,
                        (tid == 0 && local_q + 1 < num_q_tokens && __ldg(&indices[local_q + 1]) == cur_req_id)
                            ? kBlockQ : 1u, 0);
                    if (tid == 0) {
                        q_block.q_token_base = local_q;
                        q_block.num_q_tokens = num_q_block_tokens;
                        q_block.num_kv_blocks[0] = min(num_max_sparse_blocks,
                            math::ceil_div(__ldg(&context_lens[local_q]), SPARSE_BLOCK_KV));
                        q_block.num_kv_blocks[1] = num_q_block_tokens == kBlockQ ? min(num_max_sparse_blocks,
                            math::ceil_div(__ldg(&context_lens[local_q + 1]), SPARSE_BLOCK_KV)) : 0u;
                    }
                    local_q += num_q_block_tokens;
                    break;
                }
            }
        } else if (tid == 0) {
            q_block.num_q_tokens = 0;
            if (q_token_idx < num_q_tokens) {
                uint32_t num_q_block_tokens = min(kBlockQ, num_q_tokens - q_token_idx);
                const auto get_num_kv_blocks = [&](const uint32_t q_idx) {
                    const uint32_t kv_begin = min(__ldg(&cu_seq_len_k_start[q_idx]), num_kv_tokens);
                    const uint32_t kv_end = max(kv_begin, min(__ldg(&cu_seq_len_k_end[q_idx]), num_kv_tokens));
                    if constexpr (not kUseUnalignedKs)
                        DG_DEVICE_ASSERT(kv_end == kv_begin or kv_begin % SPARSE_BLOCK_KV == 0);
                    return min(num_max_sparse_blocks, math::ceil_div(kv_end - kv_begin, SPARSE_BLOCK_KV));
                };
                q_block.q_token_base = q_token_idx;
                q_block.num_q_tokens = num_q_block_tokens;
                q_block.num_kv_blocks[0] = get_num_kv_blocks(q_token_idx);
                q_block.num_kv_blocks[1] = num_q_block_tokens == kBlockQ ? get_num_kv_blocks(q_token_idx + 1) : 0;
            }
        }
        __syncthreads();

        const uint32_t num_q_block_tokens = q_block.num_q_tokens;
        if (num_q_block_tokens == 0)
            break;
        const uint32_t q_token_base = q_block.q_token_base;
        const uint32_t num_kv_blocks_in_q0 = q_block.num_kv_blocks[0];
        const uint32_t num_kv_blocks_in_q1 = q_block.num_kv_blocks[1];

        // Stage q0 and q1 sorted logical block indices into SMEM once with coalesced uint4 loads.
        {
            const uint32_t* row0 = sparse_kv_block_indices + static_cast<uint64_t>(q_token_base) * num_max_sparse_blocks;
            const uint32_t ks0_mod = kUseUnalignedKs ? (__ldg(&cu_seq_len_k_start[q_token_base]) % SPARSE_BLOCK_KV) : 0u;
            const bool aligned0 = (reinterpret_cast<uintptr_t>(row0) & 15u) == 0u;
            if (aligned0) {
                const uint32_t nvec0 = num_kv_blocks_in_q0 >> 2;
                for (uint32_t vi = tid; vi < nvec0; vi += kNumThreads) {
                    uint4 v = __ldg(reinterpret_cast<const uint4*>(row0) + vi);
                    if constexpr (kUseUnalignedKs) {
                        v.x = v.x * SPARSE_BLOCK_KV + ks0_mod;
                        v.y = v.y * SPARSE_BLOCK_KV + ks0_mod;
                        v.z = v.z * SPARSE_BLOCK_KV + ks0_mod;
                        v.w = v.w * SPARSE_BLOCK_KV + ks0_mod;
                    }
                    reinterpret_cast<uint4*>(smem_q0)[vi] = v;
                }
                const uint32_t tail0 = nvec0 << 2;
                if (tail0 + tid < num_kv_blocks_in_q0) {
                    uint32_t x = __ldg(row0 + tail0 + tid);
                    if constexpr (kUseUnalignedKs)
                        x = x * SPARSE_BLOCK_KV + ks0_mod;
                    smem_q0[tail0 + tid] = x;
                }
            } else {
                for (uint32_t i = tid; i < num_kv_blocks_in_q0; i += kNumThreads) {
                    uint32_t x = __ldg(row0 + i);
                    if constexpr (kUseUnalignedKs)
                        x = x * SPARSE_BLOCK_KV + ks0_mod;
                    smem_q0[i] = x;
                }
            }
            if (num_kv_blocks_in_q1 > 0) {
                const uint32_t* row1 = row0 + num_max_sparse_blocks;
                const uint32_t ks1_mod = kUseUnalignedKs ? (__ldg(&cu_seq_len_k_start[q_token_base + 1]) % SPARSE_BLOCK_KV) : 0u;
                const bool aligned1 = (reinterpret_cast<uintptr_t>(row1) & 15u) == 0u;
                if (aligned1) {
                    const uint32_t nvec1 = num_kv_blocks_in_q1 >> 2;
                    for (uint32_t vi = tid; vi < nvec1; vi += kNumThreads) {
                        uint4 v = __ldg(reinterpret_cast<const uint4*>(row1) + vi);
                        if constexpr (kUseUnalignedKs) {
                            v.x = v.x * SPARSE_BLOCK_KV + ks1_mod;
                            v.y = v.y * SPARSE_BLOCK_KV + ks1_mod;
                            v.z = v.z * SPARSE_BLOCK_KV + ks1_mod;
                            v.w = v.w * SPARSE_BLOCK_KV + ks1_mod;
                        }
                        reinterpret_cast<uint4*>(smem_q1)[vi] = v;
                    }
                    const uint32_t tail1 = nvec1 << 2;
                    if (tail1 + tid < num_kv_blocks_in_q1) {
                        uint32_t x = __ldg(row1 + tail1 + tid);
                        if constexpr (kUseUnalignedKs)
                            x = x * SPARSE_BLOCK_KV + ks1_mod;
                        smem_q1[tail1 + tid] = x;
                    }
                } else {
                    for (uint32_t i = tid; i < num_kv_blocks_in_q1; i += kNumThreads) {
                        uint32_t x = __ldg(row1 + i);
                        if constexpr (kUseUnalignedKs)
                            x = x * SPARSE_BLOCK_KV + ks1_mod;
                        smem_q1[i] = x;
                    }
                }
            }
        }
        __syncthreads();

        // Partition the two sorted logical index lists (100% SMEM).
        const uint32_t num_input_kv_blocks = num_kv_blocks_in_q0 + num_kv_blocks_in_q1;
        const uint32_t merge_begin = tid * num_input_kv_blocks / kNumThreads;
        const uint32_t merge_end = (tid + 1) * num_input_kv_blocks / kNumThreads;
        uint32_t lo = max(merge_begin, num_kv_blocks_in_q1) - num_kv_blocks_in_q1;
        uint32_t hi = min(merge_begin, num_kv_blocks_in_q0);
        while (lo < hi) {
            const uint32_t q0_slot_idx = (lo + hi) >> 1;
            const uint32_t q1_slot_idx = merge_begin - q0_slot_idx;
            if (q1_slot_idx > 0 and q0_slot_idx < num_kv_blocks_in_q0 and
                smem_q1[q1_slot_idx - 1] >= smem_q0[q0_slot_idx])
                lo = q0_slot_idx + 1;
            else
                hi = q0_slot_idx;
        }
        uint32_t q0_slot_idx = lo;
        uint32_t q1_slot_idx = merge_begin - lo;
        uint32_t num_remaining_inputs = merge_end - merge_begin;
        uint32_t num_merged_kv_blocks_in_thread = 0;

        if (num_remaining_inputs > 0 and q0_slot_idx > 0 and q1_slot_idx < num_kv_blocks_in_q1 and
            smem_q0[q0_slot_idx - 1] == smem_q1[q1_slot_idx]) {
            ++q1_slot_idx;
            --num_remaining_inputs;
        }

        constexpr uint32_t kPresentBit = 1u << (kNumSparseSlotBits - 1);
        constexpr uint32_t kSlotIndexMask = kPresentBit - 1;
        const auto pack_slot = [](const uint32_t q_slot_idx, const bool is_present) {
            return q_slot_idx | (is_present ? kPresentBit : 0u);
        };
        uint32_t packed_slots_in_thread[kNumKVBlocksPerThread];
        uint32_t q0_val = q0_slot_idx < num_kv_blocks_in_q0 ? smem_q0[q0_slot_idx] : ~0u;
        uint32_t q1_val = q1_slot_idx < num_kv_blocks_in_q1 ? smem_q1[q1_slot_idx] : ~0u;
        for (uint32_t merged_offset_in_thread = 0; merged_offset_in_thread < kNumKVBlocksPerThread; ++merged_offset_in_thread) {
            if (num_remaining_inputs == 0)
                break;
            const bool in_q0 = q0_val <= q1_val;
            const bool in_q1 = q1_val <= q0_val;
            const bool consume_q1 = in_q1 and num_remaining_inputs > in_q0;
            packed_slots_in_thread[merged_offset_in_thread] =
                pack_slot(q0_slot_idx, in_q0) | (pack_slot(q1_slot_idx, in_q1) << kNumSparseSlotBits);
            ++num_merged_kv_blocks_in_thread;
            if (in_q0) {
                ++q0_slot_idx;
                q0_val = q0_slot_idx < num_kv_blocks_in_q0 ? smem_q0[q0_slot_idx] : ~0u;
            }
            if (consume_q1) {
                ++q1_slot_idx;
                q1_val = q1_slot_idx < num_kv_blocks_in_q1 ? smem_q1[q1_slot_idx] : ~0u;
            }
            num_remaining_inputs -= in_q0 + consume_q1;
        }
        DG_DEVICE_ASSERT(num_remaining_inputs == 0);

        uint32_t num_merged_kv_blocks;
        const uint32_t merged_kv_block_base = cta_exclusive_sum_u32<kNumThreads>(
            num_merged_kv_blocks_in_thread, warp_sums, num_merged_kv_blocks);
        const uint32_t num_kv_splits_in_q_block = math::ceil_div(num_merged_kv_blocks, kNumKVBlocksPerSplit);
        if (tid == 0) {
            q_block.kv_split_base = num_kv_splits_in_q_block == 0 ? 0 :
                atomic_add_relaxed_global_u32(&workspace_state->num_kv_splits, num_kv_splits_in_q_block);
            q_block_infos[q_token_base] = Q2BlockInfo{q_block.kv_split_base, num_kv_splits_in_q_block};
        }
        #pragma unroll
        for (uint32_t merged_offset_in_thread = 0; merged_offset_in_thread < kNumKVBlocksPerThread; ++merged_offset_in_thread) {
            if (merged_offset_in_thread >= num_merged_kv_blocks_in_thread)
                break;
            packed_slots_by_merged_kv_block[merged_kv_block_base + merged_offset_in_thread] =
                packed_slots_in_thread[merged_offset_in_thread];
        }
        __syncthreads();

        const uint32_t kv_split_base = q_block.kv_split_base;
        const uint32_t* bt_row = kIsPaged ? (block_table + static_cast<uint64_t>(q_token_base) * block_table_stride) : nullptr;
        for (uint32_t merged_kv_block_idx = tid; merged_kv_block_idx < num_merged_kv_blocks; merged_kv_block_idx += kNumThreads) {
            const uint32_t kv_split_offset = merged_kv_block_idx / kNumKVBlocksPerSplit;
            const uint32_t kv_split_idx = kv_split_base + kv_split_offset;
            const uint32_t kv_block_idx_in_split = merged_kv_block_idx % kNumKVBlocksPerSplit;
            const uint32_t packed_slot_bases =
                packed_slots_by_merged_kv_block[merged_kv_block_idx - kv_block_idx_in_split];
            const uint32_t packed_slots = packed_slots_by_merged_kv_block[merged_kv_block_idx];
            const uint32_t q0_slot_idx = packed_slots & kSlotIndexMask;
            const uint32_t q1_slot_idx = (packed_slots >> kNumSparseSlotBits) & kSlotIndexMask;
            const uint32_t q0_slot_base = packed_slot_bases & kSlotIndexMask;
            const uint32_t q1_slot_base = (packed_slot_bases >> kNumSparseSlotBits) & kSlotIndexMask;
            const bool in_q0 = (packed_slots & kPresentBit) != 0;
            const bool in_q1 = ((packed_slots >> kNumSparseSlotBits) & kPresentBit) != 0;
            const uint32_t logical_kv_block_idx = in_q0 ? smem_q0[q0_slot_idx] : smem_q1[q1_slot_idx];
            uint32_t physical_kv_block_idx;
            if constexpr (kIsPaged) {
                constexpr uint32_t kNumKVBlocksPerPage = PAGE_KV / SPARSE_BLOCK_KV;
                const uint32_t logical_page_idx = logical_kv_block_idx / kNumKVBlocksPerPage;
                DG_DEVICE_ASSERT(logical_page_idx < block_table_width);
                physical_kv_block_idx = __ldg(bt_row + logical_page_idx) * kNumKVBlocksPerPage +
                                        logical_kv_block_idx % kNumKVBlocksPerPage;
            } else {
                physical_kv_block_idx = kUseUnalignedKs ? logical_kv_block_idx : logical_kv_block_idx * SPARSE_BLOCK_KV;
            }
            DG_DEVICE_ASSERT(not in_q0 or q0_slot_idx - q0_slot_base < kInvalidSparseSlot);
            DG_DEVICE_ASSERT(not in_q1 or q1_slot_idx - q1_slot_base < kInvalidSparseSlot);
            const uint32_t q0_slot_offset = in_q0 ? q0_slot_idx - q0_slot_base : kInvalidSparseSlot;
            const uint32_t q1_slot_offset = in_q1 ? q1_slot_idx - q1_slot_base : kInvalidSparseSlot;
            if (kv_block_idx_in_split == 0) {
                const uint32_t num_kv_blocks_in_split = min(kNumKVBlocksPerSplit, num_merged_kv_blocks - merged_kv_block_idx);
                bool is_contiguous = false;
                if constexpr ((not kIsPaged and not kUseUnalignedKs) or kIsPaged) {
                    const uint32_t last_packed_slots =
                        packed_slots_by_merged_kv_block[merged_kv_block_idx + num_kv_blocks_in_split - 1];
                    const bool last_in_q0 = (last_packed_slots & kPresentBit) != 0;
                    const uint32_t last_q_slot_idx = last_in_q0 ? last_packed_slots & kSlotIndexMask
                                                                : (last_packed_slots >> kNumSparseSlotBits) & kSlotIndexMask;
                    const uint32_t last_logical_kv_block_idx = last_in_q0 ? smem_q0[last_q_slot_idx] : smem_q1[last_q_slot_idx];
                    if constexpr (kIsPaged) {
                        constexpr uint32_t kNumKVBlocksPerPage = PAGE_KV / SPARSE_BLOCK_KV;
                        is_contiguous = last_logical_kv_block_idx == logical_kv_block_idx + num_kv_blocks_in_split - 1 and
                                        logical_kv_block_idx / kNumKVBlocksPerPage ==
                                            last_logical_kv_block_idx / kNumKVBlocksPerPage;
                    } else {
                        is_contiguous = num_kv_blocks_in_split == kNumKVBlocksPerSplit and
                                        last_logical_kv_block_idx == logical_kv_block_idx + num_kv_blocks_in_split - 1;
                    }
                }
                *reinterpret_cast<uint4*>(&kv_splits[kv_split_idx].header) = make_uint4(
                    q_token_base,
                    num_kv_blocks_in_split | (is_contiguous ? kContiguousFlag : 0u),
                    q0_slot_base,
                    num_q_block_tokens == kBlockQ ? q1_slot_base : kInvalidSparseSlot);
            }
            *reinterpret_cast<uint2*>(&kv_splits[kv_split_idx].kv_block_infos[kv_block_idx_in_split]) =
                make_uint2(physical_kv_block_idx, q0_slot_offset | (q1_slot_offset << kNumSparseSlotBits));
        }

        const uint2 pad_val = make_uint2(0u, kInvalidSparseSlot | (kInvalidSparseSlot << kNumSparseSlotBits));
        for (uint32_t padded_idx = num_merged_kv_blocks + tid;
             padded_idx < num_kv_splits_in_q_block * kNumKVBlocksPerSplit; padded_idx += kNumThreads) {
            *reinterpret_cast<uint2*>(
                &kv_splits[kv_split_base + padded_idx / kNumKVBlocksPerSplit]
                          .kv_block_infos[padded_idx % kNumKVBlocksPerSplit]) = pad_val;
        }
        if constexpr (not kIsPaged) {
            if (tid == 0)
                q_token_idx += gridDim.x * kBlockQ;
        }
        __syncthreads();
    }

    if (tid == 0) {
        const bool is_last_cta = tix::atomic_add_release_global(reinterpret_cast<int*>(&workspace_state->num_finished_ctas), 1) +
                                     1 == static_cast<int>(gridDim.x);
        if (is_last_cta)
            ld_acquire_global_u32(&workspace_state->num_finished_ctas);
        warp_sums[0] = is_last_cta ? 1u : 0u;
    }
    __syncthreads();
    if (warp_sums[0] == 0)
        return;

    const uint32_t total_kv_splits = workspace_state->num_kv_splits;
    const auto schedule_entries = reinterpret_cast<ScheduleEntry*>(kv_splits + total_kv_splits);
    const uint32_t num_waves = build_balanced_schedule<kNumKVBlocksPerSplit, kNumSlots, kNumThreads, kIsPaged>(
        schedule_entries, kv_splits, q_block_infos, num_q_tokens, total_kv_splits, warp_sums,
        smem_max_entries);
    if (tid == 0) {
        const auto header = reinterpret_cast<MetadataHeader*>(metadata);
        header->num_kv_splits = total_kv_splits;
        header->num_waves = num_waves;
        header->use_unaligned_ks = kUseUnalignedKs ? 1u : 0u;
        workspace_state->num_kv_splits = 0;
        workspace_state->next_q_offset = 0;
        workspace_state->num_finished_ctas = 0;
    }
}

} // namespace deep_gemm::sparse_mqa_logits::paged_q2
