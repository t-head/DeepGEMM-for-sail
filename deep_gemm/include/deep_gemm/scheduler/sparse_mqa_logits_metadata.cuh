#pragma once

#include <deep_gemm/common/exception.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/tix/utils.cuh>
#include <deep_gemm/impls/sparse_mqa_logits_layout.cuh>

// Sparse MQA logits metadata kernel, ported from open-source DeepGEMM 26/09
// `scheduler/sm100_sparse_mqa_logits_metadata.cuh`. One kernel serves both KV layouts via
// `kIsPaged`: contiguous (per-Q-block claim, KS/KE windows, unaligned-ks rescale) and paged
// (per-token claim, request-boundary Q pairing via `indices`, context_lens windows, block_table
// physical resolution). Both layouts balance split ranges across compute grid slots.
//
// Per Q block (kBlockQ = 2 paired tokens), one CTA:
//   1. merge-path partitions the two tokens' sorted sparse index rows (for
//      unaligned ks, block ids are rescaled into logical token offsets on the fly) and dedups
//      the union, packing each merged KV block as two 16-bit (slot index | present bit) fields,
//   2. compacts via a CTA exclusive prefix sum and atomically reserves the block's KV-split range,
//   3. writes KVSplitHeader + KVBlockInfo (physical block id + per-token slot offsets), padding the
//      last partial split with invalid slots,
// and the last CTA (release-incremented counter + acquire load) builds the schedule table.
// Long merges stage rows in shared memory. The last CTA reuses that space
// to schedule adjacent P128 groups with similar costs on the same KV ranges.

namespace deep_gemm::sparse_mqa_logits {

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

// Logical KV block id of `slot_idx` in token `global_q_idx`'s sparse index row. With unaligned ks,
// raw block ids are rescaled into logical token offsets (`block * sparse_block_kv + ks % sparse_block_kv`).
template <bool kUseUnalignedKs, uint32_t SPARSE_BLOCK_KV>
__device__ __forceinline__ uint32_t get_sparse_logical_block_value(
    const uint32_t* sparse_kv_block_indices, const uint32_t* cu_seq_len_k_start,
    const uint32_t global_q_idx, const uint32_t num_max_sparse_blocks, const uint32_t slot_idx) {
    const uint32_t raw =
        sparse_kv_block_indices[static_cast<uint64_t>(global_q_idx) * num_max_sparse_blocks + slot_idx];
    if constexpr (kUseUnalignedKs)
        return raw * SPARSE_BLOCK_KV + cu_seq_len_k_start[global_q_idx] % SPARSE_BLOCK_KV;
    return raw;
}

// CTA-wide exclusive prefix sum of per-thread `value` (kNumThreads power of two, <= 1024).
// Returns this thread's exclusive offset; `block_total` receives the sum of all threads.
template <uint32_t kNumThreads>
__device__ __forceinline__ uint32_t cta_exclusive_sum_u32(const uint32_t value, uint32_t* warp_sums,
                                                          uint32_t& block_total) {
    constexpr uint32_t kNumWarps = kNumThreads / 32;
    const uint32_t lane_idx = threadIdx.x % 32, warp_idx = threadIdx.x / 32;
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
    if (threadIdx.x == 0) {
        uint32_t sum = 0;
        for (uint32_t warp = 0; warp < kNumWarps; ++warp) {
            const uint32_t warp_total = warp_sums[warp];
            warp_sums[warp] = sum;
            sum += warp_total;
        }
        warp_sums[kNumWarps] = sum;
    }
    __syncthreads();
    block_total = warp_sums[kNumWarps];
    // Add the warp-exclusive offset to the intra-warp prefix.
    return warp_sums[warp_idx] + inclusive - value;
}

// Schedule nearby Q groups on the same fraction of their own KV lists.
// Compact nonempty group heads in row order using the finished merge buffer.
// Short, skewed or oversized schedules stay on the balanced path.
template <uint32_t kNumSlots, uint32_t kNumThreads>
__device__ __forceinline__ bool schedule_paged_groups(
    ScheduleEntry* schedule, const QBlockInfo* infos, const uint32_t* indices,
    uint32_t rows, uint32_t splits, bool merge_scattered, uint32_t* heads, uint32_t capacity,
    uint32_t* warp_sums, uint32_t* heights) {
    const uint32_t tid = threadIdx.x;
    const uint32_t first = rows * tid / kNumThreads, last = rows * (tid + 1) / kNumThreads;
    uint32_t count = 0, shortest = ~0u, longest = 0;
    for (uint32_t q = first; q < last; ++q) {
        const uint32_t n = infos[q].num_kv_splits;
        if (n) {
            ++count;
            shortest = min(shortest, n);
            longest = max(longest, n);
        }
    }
    uint32_t groups;
    uint32_t offset = cta_exclusive_sum_u32<kNumThreads>(count, warp_sums, groups);
    if (!groups || groups == rows || groups > capacity)
        return false;
    const uint32_t avg = splits / groups;
    if (!__syncthreads_and(shortest >= max(16u, avg * 3 / 4) && longest <= avg * 5 / 4))
        return false;
    for (uint32_t q = first; q < last; ++q)
        if (infos[q].num_kv_splits)
            heads[offset++] = q;
    __syncthreads();

    // A 3/4-row request has two groups, a 5/6-row request three. This
    // hint only changes placement, including for mixed request lengths.
    const bool triples = groups % 3 == 0 &&
        (groups * 5 == rows * 3 || (groups * 2 == rows && indices[0] == indices[5]));
    // For scattered pairs, use all slots on a CU for the same KV range.
    const uint32_t lanes = merge_scattered ? kNumTbPerCuPPU0015 : (triples ? 3u : 2u);
    const uint32_t columns = kNumSlots / lanes;
    const uint32_t bundles = math::ceil_div(groups, lanes);
    // A column intersects at most one partial bundle beyond its rounded
    // width. Keep the same padded allocation bound as balanced scheduling.
    if (math::ceil_div(bundles, columns) + 1 > math::ceil_div(splits, kNumSlots))
        return false;
    for (uint32_t slot = tid; slot < kNumSlots; slot += kNumThreads) {
        // Prefix lists keep their pair/triple placement. Merged scattered
        // lists assign one bundle of neighboring groups to each CU.
        constexpr uint32_t rounds = kNumTbPerCuPPU0015 - 1;
        static_assert(rounds % 6 == 0);
        constexpr uint32_t cus = kNumSlots / kNumTbPerCuPPU0015;
        const uint32_t cu = slot % cus, round = slot / cus;
        const uint32_t prefix_task = round == rounds / 2 ? rounds * cus + cu
                                                        : rounds * cu + round - (round > rounds / 2);
        const uint32_t task = merge_scattered ? cu * kNumTbPerCuPPU0015 + round : prefix_task;
        const uint32_t col = task / lanes;
        const uint32_t begin = bundles * col, end = begin + bundles;
        uint32_t wave = 0;
        for (uint32_t b = begin / columns; b * columns < end; ++b) {
            const uint32_t g = b * lanes + task % lanes;
            if (g >= groups)
                break;
            const uint32_t q = heads[g];
            const auto info = infos[q];
            // Adjacent columns use identical integer cuts, so every split
            // is covered once even when the two lists have different sizes.
            const auto cut = [&](uint32_t pos) {
                return info.kv_split_base + (pos - b * columns) * info.num_kv_splits / columns;
            };
            const uint32_t start = cut(max(begin, b * columns));
            const uint32_t stop = cut(min(end, (b + 1) * columns));
            if (start < stop) {
                const bool paired = q + 1 < rows && indices[q] == indices[q + 1];
                schedule[wave++ * kNumSlots + slot] = ScheduleEntry(start, stop, q, paired ? kBlockQ : 1u);
            }
        }
        heights[slot] = wave;
    }
    return true;
}

// Divide `total` KV splits evenly across grid slots, then cut each range at Q-block boundaries.
// `smem_max_entries[kNumSlots]` is per-thread scratch for the wave-count reduction.
template <uint32_t kNumKVBlocksPerSplit, uint32_t kNumSlots, uint32_t kNumThreads, bool kIsPaged = false>
__device__ __forceinline__ uint32_t build_balanced_schedule(
    ScheduleEntry* schedule_entries, const KVSplit<kNumKVBlocksPerSplit>* kv_splits,
    const QBlockInfo* q_block_infos, const uint32_t num_q_tokens, const uint32_t total_kv_splits,
    uint32_t* smem_num_waves, uint32_t* smem_max_entries, bool scheduled, bool fixed_width) {
    const uint32_t tid = threadIdx.x;

    // Schedule slots need not fit in one CTA: each thread can own multiple
    // independent columns without increasing the metadata merge CTA size.
    for (uint32_t slot = tid; !scheduled && slot < kNumSlots; slot += kNumThreads) {
        uint32_t num_slot_entries = 0;
        // Fixed-width cuts avoid splitting a Q pair across extra waves on
        // short lists. Both plans assign at most ceil(total / slots) splits.
        const auto cut = [&](uint32_t i) {
            if (fixed_width)
                return min(i * math::ceil_div(total_kv_splits, kNumSlots), total_kv_splits);
            return static_cast<uint32_t>(
                (static_cast<uint64_t>(total_kv_splits) * i + kNumSlots - 1) / kNumSlots);
        };
        uint32_t kv_split_idx = cut(slot);
        const uint32_t kv_split_end = cut(slot + 1);
        while (kv_split_idx < kv_split_end) {
            const auto& split_header = kv_splits[kv_split_idx].header;
            const uint32_t q_token_base = split_header.q_token_base;
            const QBlockInfo q_block_info = q_block_infos[q_token_base];
            const uint32_t entry_kv_split_end = min(kv_split_end, q_block_info.kv_split_base + q_block_info.num_kv_splits);
            uint32_t num_q_block_tokens;
            if constexpr (kIsPaged) {
                // This sentinel denotes an unpaired Q, not an empty second context.
                // It preserves request boundaries even when the entry starts mid-pair.
                num_q_block_tokens = split_header.q1_slot_base == kInvalidSparseSlot ? 1u : kBlockQ;
            } else {
                num_q_block_tokens = min(kBlockQ, num_q_tokens - q_token_base);
            }
            schedule_entries[num_slot_entries * kNumSlots + slot] = ScheduleEntry(
                kv_split_idx, entry_kv_split_end, q_token_base, num_q_block_tokens);
            kv_split_idx = entry_kv_split_end;
            ++num_slot_entries;
        }
        smem_max_entries[slot] = num_slot_entries;
    }
    __syncthreads();
    // Reduce the column heights in one warp. The empty case still needs a padded wave.
    if (tid < 32) {
        uint32_t max_entries = 1;
        #pragma unroll
        for (uint32_t slot_idx = tid; slot_idx < kNumSlots; slot_idx += 32)
            max_entries = max(max_entries, smem_max_entries[slot_idx]);
        #pragma unroll
        for (uint32_t delta = 16; delta; delta >>= 1)
            max_entries = max(max_entries, __shfl_down_sync(0xffffffffu, max_entries, delta));
        if (tid == 0)
            *smem_num_waves = max_entries;
    }
    __syncthreads();

    const uint32_t num_waves = *smem_num_waves;
    for (uint32_t slot = tid; slot < kNumSlots; slot += kNumThreads) {
        for (uint32_t wave_idx = smem_max_entries[slot]; wave_idx < num_waves; ++wave_idx)
            schedule_entries[wave_idx * kNumSlots + slot] = ScheduleEntry(0, 0, 0, 0);
    }
    return num_waves;
}

template <uint32_t kNumThreads, uint32_t kNumMaxBlocksCap, uint32_t kNumSlots,
          uint32_t SPARSE_BLOCK_KV, bool kUseUnalignedKs, bool kIsPaged, uint32_t PAGE_KV,
          bool kIndependent, bool kTuned, bool kScatter>
__device__ __forceinline__ void sparse_mqa_logits_metadata_device(
    const uint32_t num_q_tokens, const uint32_t num_kv_tokens,
    const uint32_t* cu_seq_len_k_start, const uint32_t* cu_seq_len_k_end,
    const uint32_t* context_lens, const uint32_t* block_table,
    const uint32_t block_table_width, const uint32_t block_table_stride,
    const uint32_t* indices,
    const uint32_t* sparse_kv_block_indices, const uint32_t num_max_sparse_blocks,
    uint8_t* metadata, uint8_t* workspace) {
    constexpr uint32_t kNumKVBlocksPerSplit = kSplitKV / SPARSE_BLOCK_KV;
    constexpr bool kPagedP128 = kTuned && kIsPaged && PAGE_KV == 128;
    constexpr uint32_t kNumMergedBlocksCap = kBlockQ * kNumMaxBlocksCap;
    constexpr uint32_t kNumKVBlocksPerThread = (kNumMergedBlocksCap + kNumThreads - 1) / kNumThreads;
    DG_STATIC_ASSERT(not kIsPaged or (PAGE_KV > 0 and PAGE_KV % SPARSE_BLOCK_KV == 0), "Invalid page shape");
    DG_STATIC_ASSERT(not kIsPaged or not kUseUnalignedKs, "Paged sparse MQA does not use ks");

    const uint32_t tid = threadIdx.x;

    bool merge_scattered = false, aligned_pairs = false;
    if constexpr (kIndependent) {
        static_assert(kPagedP128);
        // Long page tables may still select only a dense prefix. Probe the
        // last valid block of evenly spaced full lists, identically in every
        // warp. Favor merging until the span adds at least one extra block
        // per independent gather step. Both schedules handle all rows.
        constexpr uint32_t blocks_per_step = kNumKVBlocksPerSplit / kBlockQ;
        const uint32_t dense_span = num_max_sparse_blocks + num_max_sparse_blocks / blocks_per_step;
        const uint32_t sample = (num_q_tokens - 1) * (tid % warpSize) / (warpSize - 1);
        // A row pair runs for the longer list. Split by work when a sampled
        // row has less than half a list of work.
        const uint32_t length = context_lens[sample];
        const bool balanced = length >= num_max_sparse_blocks * SPARSE_BLOCK_KV / kBlockQ;
        const uint32_t peer = sample ^ 1u;
        const bool shared = peer < num_q_tokens && indices[sample] == indices[peer];
        const bool scattered = length > dense_span * SPARSE_BLOCK_KV &&
            sparse_kv_block_indices[uint64_t(sample + 1) * num_max_sparse_blocks - 1] >= dense_span;
        const uint32_t mask = __ballot_sync(0xffffffffu, scattered);
        // A few outliers do not justify independent rows unless request
        // boundaries break global pairs without leaving singleton queries.
        const uint32_t other = (sample & 1u) ? sample + 1 : sample - 1;
        const bool paired = shared || (other < num_q_tokens && indices[sample] == indices[other]);
        const bool misaligned = !__all_sync(0xffffffffu, shared) && __all_sync(0xffffffffu, paired);
        // Singleton requests cannot share pages. Keep Row for compact
        // lists if the last split wave wastes at most one lane per warp
        // across the grid. Deep tail splits pay off only on short grids.
        const uint32_t pairs = math::ceil_div(num_q_tokens, kBlockQ);
        const uint32_t tail = pairs % kNumSlots;
        const uint32_t parts = kNumSlots / max(tail, 1u);
        const bool packed = !tail || ((parts <= kNumTbPerCuPPU0015 || pairs < kBlockQ * kNumSlots) &&
            (kNumSlots - parts * tail) * warpSize <= pairs * parts);
        const uint32_t compact = __ballot_sync(0xffffffffu, length < num_max_sparse_blocks * SPARSE_BLOCK_KV * kBlockQ);
        // More resident work also amortizes independent gathers in sparse pools.
        const uint32_t waves = min(pairs / kNumSlots, kBlockQ);
        const uint32_t sparse_pages = num_max_sparse_blocks - waves * (num_max_sparse_blocks / blocks_per_step);
        const bool sparse = __any_sync(0xffffffffu, length >= sparse_pages * PAGE_KV);
        const bool many = __popc(mask) * blocks_per_step >= warpSize;
        const bool gather = mask && __all_sync(0xffffffffu, balanced) &&
            (__any_sync(0xffffffffu, paired) ? misaligned || many :
             (packed && __popc(compact) * kBlockQ >= warpSize) || (sparse && many));
        // Global pairs match the producer's request-relative pairs only
        // when every request begins on a pair boundary.
        if (gather && num_max_sparse_blocks >= kNumThreads) {
            const bool near_wave = min(tail, kNumSlots - tail) <= kNumTbPerCuPPU0015;
            // A short tail can already split each pair across a full CU of workers.
            const bool split_tail = !near_wave && tail * kNumTbPerCuPPU0015 <= kNumSlots;
            if (!split_tail && gridDim.x < 2 * kNumSlots) {
                bool aligned = true;
                for (uint32_t i = tid * kBlockQ; i + 1 < num_q_tokens; i += kNumThreads * kBlockQ)
                    aligned &= indices[i] == indices[i + 1];
                aligned_pairs = __syncthreads_and(aligned);
            }
            // Every CTA must agree on the layout. Sample the same windows,
            // requiring reuse beyond one pair when pair alignment is unknown
            // or the independent schedule can cheaply split the tail.
            constexpr uint32_t windows = kNumThreads / warpSize;
            const uint32_t center = 2 * (tid / warpSize) + 1;
            const uint32_t q = kBlockQ * ((num_q_tokens / kBlockQ) * center / (2 * windows));
            bool hit = false;
            if (indices[q] == indices[q + 1] &&
                min(context_lens[q], context_lens[q + 1]) >= num_max_sparse_blocks * SPARSE_BLOCK_KV) {
                const auto* row = sparse_kv_block_indices + uint64_t(q) * num_max_sparse_blocks;
                const auto* next = row + num_max_sparse_blocks;
                const uint32_t slot = (num_max_sparse_blocks - warpSize) * center / (2 * windows) + tid % warpSize;
                const uint32_t id = row[slot];
                // Limit the probe to one scheduling unit of the competing path.
                const uint32_t span = split_tail ? blocks_per_step : aligned_pairs ? kNumKVBlocksPerSplit : 0;
                uint32_t lo = slot > span ? slot - span : 0;
                uint32_t hi = min(num_max_sparse_blocks, slot + span + 1), mid = slot;
                while (lo < hi) {
                    const uint32_t value = next[mid];
                    if (value == id) {
                        hit = true;
                        break;
                    }
                    if (value < id)
                        lo = mid + 1;
                    else
                        hi = mid;
                    mid = (lo + hi) / 2;
                }
                if (!aligned_pairs)
                    hit = hit && q + kBlockQ < num_q_tokens && indices[q] == indices[q + kBlockQ] &&
                          context_lens[q + kBlockQ] >= num_max_sparse_blocks * SPARSE_BLOCK_KV &&
                          next[num_max_sparse_blocks + slot] == id;
            }
            // Allow one extra block per query only when a partial wave
            // benefits from balancing. The merge still checks every ID.
            const uint32_t slack = near_wave || split_tail ? 1 : kBlockQ;
            merge_scattered = __syncthreads_count(hit) >= kNumThreads - slack * kNumThreads / kNumKVBlocksPerSplit;
        }
        if (gather && !merge_scattered) {
            // Translate each row once, before its consumer layers reuse it. Never
            // dereference padded TopK IDs, even on an all-empty graph replay.
            constexpr uint32_t per_page = PAGE_KV / SPARSE_BLOCK_KV;
            for (uint32_t q = blockIdx.x; q < num_q_tokens; q += gridDim.x) {
                const uint32_t count = min(num_max_sparse_blocks, math::ceil_div(context_lens[q], SPARSE_BLOCK_KV));
                auto* header = reinterpret_cast<MetadataHeader*>(metadata);
                if (!q && !tid)
                    header->num_kv_splits = kRowSchedule;
                auto* ids = reinterpret_cast<uint32_t*>(header + 1);
                if (!tid)
                    ids[uint64_t(num_q_tokens) * num_max_sparse_blocks + q] = count;
                // Overlap independent page-table lookups across successive tiles.
                #pragma unroll 4
                for (uint32_t slot = tid; slot < num_max_sparse_blocks; slot += kNumThreads) {
                    const uint64_t offset = uint64_t(q) * num_max_sparse_blocks + slot;
                    uint32_t id = 0;
                    if (slot < count) {
                        const uint32_t block = sparse_kv_block_indices[offset];
                        DG_DEVICE_ASSERT(block / per_page < block_table_width);
                        const auto page = block_table[uint64_t(q) * block_table_stride + block / per_page];
                        id = page * per_page + block % per_page;
                    }
                    ids[offset] = id;
                }
            }
            return;
        }
    }

    const auto workspace_state = reinterpret_cast<WorkspaceState*>(workspace);
    const auto q_block_infos = reinterpret_cast<QBlockInfo*>(workspace + sizeof(WorkspaceState));
    const auto kv_splits = reinterpret_cast<KVSplit<kNumKVBlocksPerSplit>*>(metadata + sizeof(MetadataHeader));
    // Shared merge output; reduction scratch is statically allocated.
    extern __shared__ uint32_t smem_dynamic[];
    uint32_t* packed_slots_by_merged_kv_block = smem_dynamic;

    __shared__ uint32_t warp_sums[kNumThreads / 32 + 1];
    __shared__ uint32_t smem_num_waves;
    __shared__ uint32_t smem_max_entries[kNumSlots];
    __shared__ struct {
        uint32_t q_token_base;
        uint32_t num_q_tokens;
        uint32_t num_kv_blocks[kBlockQ];
        uint32_t kv_split_base;
    } q_block;

    uint32_t q_token_idx = blockIdx.x * (kIsPaged ? 1u : kBlockQ);
    if constexpr (!kIsPaged && kTuned) {
        // Interleave 32 ranges of Q pairs to mix short and long prefill windows.
        constexpr uint32_t kRanges = 32;
        const uint32_t range = blockIdx.x % kRanges;
        const uint32_t begin = range * (gridDim.x / kRanges) + min(range, gridDim.x % kRanges);
        q_token_idx = (begin + blockIdx.x / kRanges) * kBlockQ;
    }
    // The first warp caches the previous claim's run start. Claims increase
    // monotonically within each CTA; no state survives a launch/graph replay.
    uint32_t cached_q_token_idx = 0;
    uint32_t cached_request_q_token_base = 0;
    const auto next_paged_query = [&]() {
        if (num_q_tokens <= gridDim.x)
            return num_q_tokens;
        // Odd grids alternate pair leaders naturally. Swap neighbors on
        // even grids so a CTA never owns only the second rows of pairs.
        if constexpr (kPagedP128 && kNumMaxBlocksCap <= 1024) {
            if (gridDim.x < 2 * kNumSlots) {
                const uint32_t swap = gridDim.x % kBlockQ == 0;
                return (q_token_idx ^ swap) + gridDim.x;
            }
        }
        return gridDim.x + atomic_add_relaxed_global_u32(&workspace_state->next_q_offset, 1u);
    };
    while (true) {
        if constexpr (kIsPaged) {
            if (tid < 32) {
                // Only lane 0 claims work and publishes the shared descriptor.
                // All 32 lanes participate in every shuffle/ballot, including
                // claims skipped because their Q was paired with its predecessor.
                q_token_idx = __shfl_sync(0xffffffffu, q_token_idx, 0);
                if (tid == 0)
                    q_block.num_q_tokens = 0;
                while (q_token_idx < num_q_tokens) {
                    const uint32_t request_idx = __shfl_sync(
                        0xffffffffu, tid == 0 ? indices[q_token_idx] : 0u, 0);
                    // A verified pair boundary makes global and request-relative parity identical.
                    uint32_t request_q_token_base = aligned_pairs ? 0 : q_token_idx;
                    while (request_q_token_base > cached_q_token_idx) {
                        const uint32_t count = min(32u, request_q_token_base - cached_q_token_idx);
                        const bool different = tid < count and
                            indices[request_q_token_base - 1u - tid] != request_idx;
                        const uint32_t boundaries = __ballot_sync(0xffffffffu, different);
                        if (boundaries != 0) {
                            // Lane 0 is the nearest predecessor. Stop immediately
                            // after the first different ID, even if IDs recur later.
                            request_q_token_base -= static_cast<uint32_t>(__ffs(boundaries) - 1);
                            break;
                        }
                        request_q_token_base -= count;
                    }
                    if (request_q_token_base == cached_q_token_idx)
                        request_q_token_base = cached_request_q_token_base;
                    cached_q_token_idx = q_token_idx;
                    cached_request_q_token_base = request_q_token_base;
                    if ((q_token_idx - request_q_token_base) % kBlockQ != 0) {
                        if (tid == 0) {
                            q_block_infos[q_token_idx] = QBlockInfo(0, 0);
                            q_token_idx = next_paged_query();
                        }
                        q_token_idx = __shfl_sync(0xffffffffu, q_token_idx, 0);
                        continue;
                    }
                    if (tid == 0) {
                        const uint32_t num_q_block_tokens = q_token_idx + 1 < num_q_tokens and
                            indices[q_token_idx + 1] == request_idx ? kBlockQ : 1;
                        q_block.q_token_base = q_token_idx;
                        q_block.num_q_tokens = num_q_block_tokens;
                        q_block.num_kv_blocks[0] = min(num_max_sparse_blocks,
                            math::ceil_div(context_lens[q_token_idx], SPARSE_BLOCK_KV));
                        q_block.num_kv_blocks[1] = num_q_block_tokens == kBlockQ ? min(num_max_sparse_blocks,
                            math::ceil_div(context_lens[q_token_idx + 1], SPARSE_BLOCK_KV)) : 0;
                    }
                    break;
                }
            }
        } else {
            // Non-paged CTAs own one query pair. Load both windows together
            // on the tuned path and clear the missing row of an odd tail.
            constexpr uint32_t lanes = kTuned ? kBlockQ : 1;
            const uint32_t count = min(kBlockQ, num_q_tokens - q_token_idx);
            if (tid == 0) {
                q_block.q_token_base = q_token_idx;
                q_block.num_q_tokens = count;
            }
            if (tid < lanes) {
                #pragma unroll
                for (uint32_t i = 0; i < kBlockQ / lanes; ++i) {
                    const uint32_t row = tid + i * lanes;
                    uint32_t blocks = 0;
                    if (row < count) {
                        const uint32_t q = q_token_idx + row;
                        const uint32_t begin = min(cu_seq_len_k_start[q], num_kv_tokens);
                        const uint32_t end = max(begin, min(cu_seq_len_k_end[q], num_kv_tokens));
                        if constexpr (!kUseUnalignedKs)
                            DG_DEVICE_ASSERT(end == begin || begin % SPARSE_BLOCK_KV == 0);
                        blocks = min(num_max_sparse_blocks, math::ceil_div(end - begin, SPARSE_BLOCK_KV));
                    }
                    q_block.num_kv_blocks[row] = blocks;
                }
            }
        }
        __syncthreads();

        const uint32_t num_q_block_tokens = q_block.num_q_tokens;
        if (num_q_block_tokens == 0)
            break;
        const uint32_t q_token_base = q_block.q_token_base;
        const uint32_t num_kv_blocks_in_q0 = q_block.num_kv_blocks[0];
        const uint32_t num_kv_blocks_in_q1 = q_block.num_kv_blocks[1];

        // Strictly increasing rows with the same start and consecutive endpoints
        // must share the complete shorter prefix. An empty row needs no merge.
        const auto* row0 = sparse_kv_block_indices + uint64_t(q_token_base) * num_max_sparse_blocks;
        const auto* row1 = row0 + num_max_sparse_blocks;
        const uint32_t common = min(num_kv_blocks_in_q0, num_kv_blocks_in_q1);
        const bool consecutive = kTuned && !kUseUnalignedKs && common && row0[0] == row1[0] &&
            row0[common - 1] == row0[0] + common - 1 && row1[common - 1] == row0[common - 1];
        // Identical runs can share slot offsets. Paged addressing needs full, aligned pages.
        const bool same_run = consecutive && num_kv_blocks_in_q0 == num_kv_blocks_in_q1 &&
            (!kIsPaged || (kPagedP128 && common % kNumKVBlocksPerSplit == 0 && row0[0] % kNumKVBlocksPerSplit == 0));
        const bool direct = kTuned && (!common || consecutive);

        // Partition the two sorted logical index lists.
        const uint32_t num_input_kv_blocks = direct ? 0 : num_kv_blocks_in_q0 + num_kv_blocks_in_q1;
        const uint32_t merge_begin = tid * num_input_kv_blocks / kNumThreads;
        const uint32_t merge_end = (tid + 1) * num_input_kv_blocks / kNumThreads;
        uint32_t lo = max(merge_begin, num_kv_blocks_in_q1) - num_kv_blocks_in_q1;
        uint32_t hi = min(merge_begin, num_kv_blocks_in_q0);
        // Try the midpoint first. Equal IDs from Q0 precede Q1.
        if constexpr (kTuned && !kUseUnalignedKs) {
            const uint32_t i = (lo + hi) / 2;
            const uint32_t j = merge_begin - i;
            if (lo < hi && row1[j - 1] < row0[i] &&
                (!i || j == num_kv_blocks_in_q1 || row0[i - 1] <= row1[j]))
                lo = hi = i;
        }
        while (lo < hi) {
            const uint32_t q0_slot_idx = (lo + hi) / 2;
            const uint32_t q1_slot_idx = merge_begin - q0_slot_idx;
            if (q1_slot_idx > 0 and q0_slot_idx < num_kv_blocks_in_q0 and
                get_sparse_logical_block_value<kUseUnalignedKs, SPARSE_BLOCK_KV>(
                    sparse_kv_block_indices, cu_seq_len_k_start, q_token_base + 1,
                    num_max_sparse_blocks, q1_slot_idx - 1) >=
                get_sparse_logical_block_value<kUseUnalignedKs, SPARSE_BLOCK_KV>(
                    sparse_kv_block_indices, cu_seq_len_k_start, q_token_base,
                    num_max_sparse_blocks, q0_slot_idx))
                lo = q0_slot_idx + 1;
            else
                hi = q0_slot_idx;
        }
        // Stage only valid prefixes for long serial walks on the aligned grid.
        constexpr bool kStageRows = kTuned && !kUseUnalignedKs &&
            (!kIsPaged || kPagedP128) && kNumThreads == 256 && kNumKVBlocksPerThread >= 16;
        if (kStageRows && !direct) {
            for (uint32_t i = tid; i < num_kv_blocks_in_q0; i += kNumThreads)
                smem_dynamic[i] = row0[i];
            for (uint32_t i = tid; i < num_kv_blocks_in_q1; i += kNumThreads)
                smem_dynamic[kNumMaxBlocksCap + i] = row1[i];
            __syncthreads();
        }
        uint32_t q0_slot_idx = lo;
        uint32_t q1_slot_idx = merge_begin - lo;
        uint32_t num_remaining_inputs = merge_end - merge_begin;
        uint32_t num_merged_kv_blocks_in_thread = 0;

        // Drop a duplicate carried across merge partitions
        if (num_remaining_inputs > 0 and q0_slot_idx > 0 and q1_slot_idx < num_kv_blocks_in_q1 and
            get_sparse_logical_block_value<kUseUnalignedKs, SPARSE_BLOCK_KV>(
                sparse_kv_block_indices, cu_seq_len_k_start, q_token_base,
                num_max_sparse_blocks, q0_slot_idx - 1) ==
            get_sparse_logical_block_value<kUseUnalignedKs, SPARSE_BLOCK_KV>(
                sparse_kv_block_indices, cu_seq_len_k_start, q_token_base + 1,
                num_max_sparse_blocks, q1_slot_idx)) {
            ++q1_slot_idx;
            --num_remaining_inputs;
        }

        // Merge and pack each Q's sparse slot and presence bit
        constexpr uint32_t kPresentBit = 1u << (kNumSparseSlotBits - 1);
        constexpr uint32_t kSlotIndexMask = kPresentBit - 1;
        const auto pack_slot = [](const uint32_t q_slot_idx, const bool is_present) {
            return q_slot_idx | (is_present ? kPresentBit : 0u);
        };
        uint32_t packed_slots_in_thread[kNumKVBlocksPerThread];
        for (uint32_t merged_offset_in_thread = 0; merged_offset_in_thread < kNumKVBlocksPerThread; ++merged_offset_in_thread) {
            if (num_remaining_inputs == 0)
                break;
            // Tuned merges have two nonempty rows. Clamp the load when a cursor reaches the end.
            const auto peek = [&](uint32_t row, uint32_t slot, uint32_t count) {
                if constexpr (kStageRows || kPagedP128) {
                    const auto* data = kStageRows ? smem_dynamic + (row - q_token_base) * kNumMaxBlocksCap
                                                  : sparse_kv_block_indices + uint64_t(row) * num_max_sparse_blocks;
                    const uint32_t id = data[min(slot, count - 1)];
                    return slot < count ? id : ~0u;
                } else {
                    return slot < count ? get_sparse_logical_block_value<kUseUnalignedKs, SPARSE_BLOCK_KV>(
                        sparse_kv_block_indices, cu_seq_len_k_start, row, num_max_sparse_blocks, slot) : ~0u;
                }
            };
            const uint32_t q0_logical = peek(q_token_base, q0_slot_idx, num_kv_blocks_in_q0);
            const uint32_t q1_logical = peek(q_token_base + 1, q1_slot_idx, num_kv_blocks_in_q1);
            const bool in_q0 = q0_logical <= q1_logical;
            const bool in_q1 = q1_logical <= q0_logical;
            // Carry a final duplicate into the next partition
            const bool consume_q1 = in_q1 and num_remaining_inputs > in_q0;
            packed_slots_in_thread[merged_offset_in_thread] =
                pack_slot(q0_slot_idx, in_q0) | (pack_slot(q1_slot_idx, in_q1) << kNumSparseSlotBits);
            ++num_merged_kv_blocks_in_thread;
            q0_slot_idx += in_q0;
            q1_slot_idx += consume_q1;
            num_remaining_inputs -= in_q0 + consume_q1;
        }
        DG_DEVICE_ASSERT(num_remaining_inputs == 0);

        // Compact merged blocks and reserve their KV-split range
        uint32_t num_merged_kv_blocks = max(num_kv_blocks_in_q0, num_kv_blocks_in_q1);
        uint32_t merged_kv_block_base = 0;
        if (!direct)
            merged_kv_block_base = cta_exclusive_sum_u32<kNumThreads>(
                num_merged_kv_blocks_in_thread, warp_sums, num_merged_kv_blocks);
        else if (!same_run) {
            for (uint32_t i = tid; i < num_merged_kv_blocks; i += kNumThreads)
                packed_slots_by_merged_kv_block[i] =
                    pack_slot(min(i, num_kv_blocks_in_q0), i < num_kv_blocks_in_q0) |
                    (pack_slot(min(i, num_kv_blocks_in_q1), i < num_kv_blocks_in_q1) << kNumSparseSlotBits);
        }
        const uint32_t num_kv_splits_in_q_block = math::ceil_div(num_merged_kv_blocks, kNumKVBlocksPerSplit);
        if (tid == 0) {
            q_block.kv_split_base = num_kv_splits_in_q_block == 0 ? 0 :
                atomic_add_relaxed_global_u32(&workspace_state->num_kv_splits, num_kv_splits_in_q_block);
            q_block_infos[q_token_base] = QBlockInfo(q_block.kv_split_base, num_kv_splits_in_q_block);
        }
        #pragma unroll
        for (uint32_t merged_offset_in_thread = 0; merged_offset_in_thread < kNumKVBlocksPerThread; ++merged_offset_in_thread) {
            if (merged_offset_in_thread >= num_merged_kv_blocks_in_thread)
                continue;
            packed_slots_by_merged_kv_block[merged_kv_block_base + merged_offset_in_thread] =
                packed_slots_in_thread[merged_offset_in_thread];
        }
        __syncthreads();

        const uint32_t kv_split_base = q_block.kv_split_base;
        if (same_run) {
            constexpr uint32_t both = (1u << kNumSparseSlotBits) | 1u;
            for (uint32_t i = tid * 2; i < common; i += kNumThreads * 2) {
                auto& split = kv_splits[kv_split_base + i / kNumKVBlocksPerSplit];
                const uint32_t offset = i % kNumKVBlocksPerSplit;
                const uint32_t id = row0[0] + i;
                uint32_t addr = id * SPARSE_BLOCK_KV;
                if constexpr (kIsPaged) {
                    const uint32_t page = id / kNumKVBlocksPerSplit;
                    DG_DEVICE_ASSERT(page < block_table_width);
                    addr = block_table[uint64_t(q_token_base) * block_table_stride + page] * kNumKVBlocksPerSplit + offset;
                }
                if (kIsPaged || i + 1 < common) {
                    const uint4 pair = make_uint4(addr, offset * both, addr + (kIsPaged ? 1 : SPARSE_BLOCK_KV), (offset + 1) * both);
                    __builtin_memcpy(&split.kv_block_infos[offset], &pair, sizeof(pair));
                } else {
                    // Leave the next slot to the padding loop.
                    split.kv_block_infos[offset] = KVBlockInfo(addr, offset, offset);
                }
                if (offset == 0) {
                    const uint32_t count = kIsPaged ? kNumKVBlocksPerSplit : min(kNumKVBlocksPerSplit, common - i);
                    split.header = KVSplitHeader(q_token_base, count, count == kNumKVBlocksPerSplit, i, i);
                }
            }
        }
        const uint32_t merge_count = same_run ? 0 : num_merged_kv_blocks;
        for (uint32_t merged_kv_block_idx = tid; merged_kv_block_idx < merge_count; merged_kv_block_idx += kNumThreads) {
            const uint32_t kv_split_offset = merged_kv_block_idx / kNumKVBlocksPerSplit;
            const uint32_t kv_split_idx = kv_split_base + kv_split_offset;
            const uint32_t kv_block_idx_in_split = merged_kv_block_idx % kNumKVBlocksPerSplit;
            // The split's first merged block carries the per-token slot bases
            const uint32_t packed_slot_bases =
                packed_slots_by_merged_kv_block[merged_kv_block_idx - kv_block_idx_in_split];
            const uint32_t packed_slots = packed_slots_by_merged_kv_block[merged_kv_block_idx];
            const uint32_t q0_slot_idx = packed_slots & kSlotIndexMask;
            const uint32_t q1_slot_idx = (packed_slots >> kNumSparseSlotBits) & kSlotIndexMask;
            const uint32_t q0_slot_base = packed_slot_bases & kSlotIndexMask;
            const uint32_t q1_slot_base = (packed_slot_bases >> kNumSparseSlotBits) & kSlotIndexMask;
            const bool in_q0 = (packed_slots & kPresentBit) != 0;
            const bool in_q1 = ((packed_slots >> kNumSparseSlotBits) & kPresentBit) != 0;
            const uint32_t logical_kv_block_idx = in_q0 ?
                get_sparse_logical_block_value<kUseUnalignedKs, SPARSE_BLOCK_KV>(
                    sparse_kv_block_indices, cu_seq_len_k_start, q_token_base,
                    num_max_sparse_blocks, q0_slot_idx) :
                get_sparse_logical_block_value<kUseUnalignedKs, SPARSE_BLOCK_KV>(
                    sparse_kv_block_indices, cu_seq_len_k_start, q_token_base + 1,
                    num_max_sparse_blocks, q1_slot_idx);
            uint32_t physical_kv_block_idx;
            if constexpr (kIsPaged) {
                constexpr uint32_t kNumKVBlocksPerPage = PAGE_KV / SPARSE_BLOCK_KV;
                const uint32_t logical_page_idx = logical_kv_block_idx / kNumKVBlocksPerPage;
                DG_DEVICE_ASSERT(logical_page_idx < block_table_width);
                const uint64_t block_table_idx = static_cast<uint64_t>(q_token_base) * block_table_stride + logical_page_idx;
                physical_kv_block_idx = block_table[block_table_idx] * kNumKVBlocksPerPage +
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
                    // The merged logical IDs are strictly increasing and unique.
                    // Endpoint distance therefore proves every intermediate ID;
                    // paged copies must additionally stay in one logical page.
                    const uint32_t last_packed_slots =
                        packed_slots_by_merged_kv_block[merged_kv_block_idx + num_kv_blocks_in_split - 1];
                    const bool last_in_q0 = (last_packed_slots & kPresentBit) != 0;
                    const uint32_t last_q_slot_idx = last_in_q0 ? last_packed_slots & kSlotIndexMask
                                                                : (last_packed_slots >> kNumSparseSlotBits) & kSlotIndexMask;
                    const uint32_t last_logical_kv_block_idx = last_in_q0 ?
                        get_sparse_logical_block_value<kUseUnalignedKs, SPARSE_BLOCK_KV>(
                            sparse_kv_block_indices, cu_seq_len_k_start, q_token_base,
                            num_max_sparse_blocks, last_q_slot_idx) :
                        get_sparse_logical_block_value<kUseUnalignedKs, SPARSE_BLOCK_KV>(
                            sparse_kv_block_indices, cu_seq_len_k_start, q_token_base + 1,
                            num_max_sparse_blocks, last_q_slot_idx);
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
                kv_splits[kv_split_idx].header.q_token_base = q_token_base;
                kv_splits[kv_split_idx].header.packed_num_kv_blocks =
                    num_kv_blocks_in_split | (is_contiguous ? kContiguousFlag : 0u);
                kv_splits[kv_split_idx].header.q0_slot_base = q0_slot_base;
                kv_splits[kv_split_idx].header.q1_slot_base =
                    num_q_block_tokens == kBlockQ ? q1_slot_base : kInvalidSparseSlot;
            }
            kv_splits[kv_split_idx].kv_block_infos[kv_block_idx_in_split].physical_kv_block_idx = physical_kv_block_idx;
            kv_splits[kv_split_idx].kv_block_infos[kv_block_idx_in_split].packed_slot_offsets =
                q0_slot_offset | (q1_slot_offset << kNumSparseSlotBits);
        }

        // Pad the last split so the main-kernel copy loop stays branch-free
        for (uint32_t padded_idx = num_merged_kv_blocks + tid;
             padded_idx < num_kv_splits_in_q_block * kNumKVBlocksPerSplit; padded_idx += kNumThreads) {
            auto& pad_block = kv_splits[kv_split_base + padded_idx / kNumKVBlocksPerSplit]
                                       .kv_block_infos[padded_idx % kNumKVBlocksPerSplit];
            pad_block.physical_kv_block_idx = 0;
            pad_block.packed_slot_offsets =
                kInvalidSparseSlot | (kInvalidSparseSlot << kNumSparseSlotBits);
        }
        if (kIsPaged && tid == 0)
            q_token_idx = next_paged_query();
        __syncthreads();
        if constexpr (!kIsPaged)
            break;
    }

    // The last CTA acquires all producer writes and builds the schedule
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
    bool scheduled = false;
    if constexpr (kTuned && !kIsPaged && kScatter) {
        // Each query pair owns one disjoint range of splits. Invert the
        // balanced cuts to find the first column, then scatter its entries
        // in parallel instead of chasing split headers down each column.
        // Keep the original walk for small grids and 64-bit cut arithmetic.
        if (total_kv_splits >= kNumSlots &&
            total_kv_splits <= (UINT32_MAX - kNumSlots) / kNumSlots) {
            for (uint32_t slot = tid; slot < kNumSlots; slot += kNumThreads)
                smem_max_entries[slot] = 0;
            __syncthreads();
            for (uint32_t row = tid * kBlockQ; row < num_q_tokens; row += kNumThreads * kBlockQ) {
                const auto info = q_block_infos[row];
                uint32_t start = info.kv_split_base;
                const uint32_t end = start + info.num_kv_splits;
                uint32_t slot = start * kNumSlots / total_kv_splits;
                while (start < end) {
                    const uint32_t limit = math::ceil_div((slot + 1) * total_kv_splits, kNumSlots);
                    const uint32_t next = min(limit, end);
                    const uint32_t wave = atomicAdd(smem_max_entries + slot, 1u);
                    schedule_entries[wave * kNumSlots + slot] =
                        ScheduleEntry(start, next, row, min(kBlockQ, num_q_tokens - row));
                    start = next;
                    ++slot;
                }
            }
            scheduled = true;
        }
    }
    if constexpr (kPagedP128 && kNumMaxBlocksCap >= 256) {
        // Each group spans at most two rows. Limit the scan to twice the scratch capacity.
        if (num_q_tokens >= 128 && num_q_tokens <= 2 * kNumMergedBlocksCap &&
            block_table_width >= 128 && total_kv_splits >= 2 * kNumSlots) {
            __syncthreads();  // All lanes have read the last-CTA flag in warp_sums.
            scheduled = schedule_paged_groups<kNumSlots, kNumThreads>(
                schedule_entries, q_block_infos, indices, num_q_tokens, total_kv_splits, merge_scattered,
                smem_dynamic, kNumMergedBlocksCap, warp_sums, smem_max_entries);
        }
    }
    // Keep balanced cuts while the excess fits on one CU or costs at most
    // one split per Q pair. Fixed widths would leave too many slots idle.
    const bool fixed_width = kPagedP128 && num_q_tokens < warpSize &&
        total_kv_splits > kNumSlots + max(kNumTbPerCuPPU0015, math::ceil_div(num_q_tokens, kBlockQ));
    const uint32_t num_waves = build_balanced_schedule<kNumKVBlocksPerSplit, kNumSlots, kNumThreads, kIsPaged>(
        schedule_entries, kv_splits, q_block_infos, num_q_tokens, total_kv_splits, &smem_num_waves,
        smem_max_entries, scheduled, fixed_width);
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

} // namespace deep_gemm::sparse_mqa_logits
