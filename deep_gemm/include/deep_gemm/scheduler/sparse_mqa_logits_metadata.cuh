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
//   1. merge-path partitions the two tokens' sorted sparse index rows (read straight from global;
//      with unaligned ks, block ids are rescaled into logical token offsets on the fly) and dedups
//      the union, packing each merged KV block as two 16-bit (slot index | present bit) fields,
//   2. compacts via a CTA exclusive prefix sum and atomically reserves the block's KV-split range,
//   3. writes KVSplitHeader + KVBlockInfo (physical block id + per-token slot offsets), padding the
//      last partial split with invalid slots,
// and the last CTA (release-incremented counter + acquire load) builds the schedule table.
// Splits are divided evenly across grid slots, cut at Q-block
// boundaries, and padded to whole waves.
//
// Note: logical index values are read straight from the global source rows (no shared-memory
// staging); only the packed merge output crosses threads, via dynamic shared memory around
// `__syncthreads()`.
//
// Differences vs upstream: no CDP/PDL (plain launch), shared-memory `atomicMax` replaced by a
// plain reduce (and paged wave balancing by warp histograms without shared atomics), PPU
// atomics/acquire via `ppu.*` asm, and logical index values read straight from global (no smem
// staging).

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

// Divide `total` KV splits evenly across grid slots, then cut each range at Q-block boundaries.
// `smem_max_entries[kNumSlots]` is per-thread scratch for the wave-count reduction.
template <uint32_t kNumKVBlocksPerSplit, uint32_t kNumSlots, uint32_t kNumThreads,
          bool kIsPaged = false, uint32_t kQ = kBlockQ>
__device__ __forceinline__ uint32_t build_balanced_schedule(
    ScheduleEntry* schedule_entries, const KVSplit<kNumKVBlocksPerSplit>* kv_splits,
    const QBlockInfo* q_block_infos, const uint32_t num_q_tokens, const uint32_t total_kv_splits,
    uint32_t* smem_num_waves, uint32_t* smem_max_entries) {
    const uint32_t tid = threadIdx.x;

    if (tid == 0)
        *smem_num_waves = 1;
    __syncthreads();

    // Schedule slots need not fit in one CTA: each thread can own multiple
    // independent columns without increasing the metadata merge CTA size.
    for (uint32_t slot = tid; slot < kNumSlots; slot += kNumThreads) {
        uint32_t num_slot_entries = 0;
        uint32_t kv_split_idx = static_cast<uint32_t>(
            (static_cast<uint64_t>(total_kv_splits) * slot + kNumSlots - 1) / kNumSlots);
        const uint32_t kv_split_end = static_cast<uint32_t>(
            (static_cast<uint64_t>(total_kv_splits) * (slot + 1) + kNumSlots - 1) / kNumSlots);
        while (kv_split_idx < kv_split_end) {
            const auto& split_header = kv_splits[kv_split_idx].header;
            const uint32_t q_token_base = kQ == kBlockQFP4
                ? (split_header.q_token_base & kQTokenBaseMaskQ4) : split_header.q_token_base;
            const QBlockInfo q_block_info = q_block_infos[q_token_base];
            const uint32_t entry_kv_split_end = min(kv_split_end, q_block_info.kv_split_base + q_block_info.num_kv_splits);
            uint32_t num_q_block_tokens;
            if constexpr (kQ == kBlockQFP4) {
                num_q_block_tokens = split_header.q_token_base >> kNumQTokensShiftQ4;
            } else if constexpr (kIsPaged) {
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
    if (tid == 0) {
        uint32_t max_entries = 1;
        for (uint32_t slot_idx = 0; slot_idx < kNumSlots; ++slot_idx)
            max_entries = max(max_entries, smem_max_entries[slot_idx]);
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

// Merge-path union of two sorted SMEM u32 arrays into per-thread register buffer `local[]`.
template <uint32_t kNumThreads, uint32_t kPerThr>
__device__ __forceinline__ uint32_t merge_smem_to_local(
    const uint32_t* sa, uint32_t na, const uint32_t* sb, uint32_t nb,
    uint32_t* warp_sums, uint32_t tid, uint32_t (&local)[kPerThr], uint32_t& cnt, uint32_t& base) {
    constexpr uint32_t kPresent = 1u << (kNumSparseSlotBits - 1);
    const uint32_t total = na + nb;
    const uint32_t mb = tid * total / kNumThreads;
    const uint32_t me = (tid + 1u) * total / kNumThreads;
    uint32_t lo = max(mb, nb) - nb, hi = min(mb, na);
    while (lo < hi) {
        const uint32_t ma = (lo + hi) >> 1;
        const uint32_t mb_idx = mb - ma;
        if (mb_idx > 0u && ma < na && sb[mb_idx - 1u] >= sa[ma]) lo = ma + 1u;
        else hi = ma;
    }
    uint32_t ia = lo, ib = mb - lo, rem = me - mb;
    cnt = 0u;
    if (rem > 0u && ia > 0u && ib < nb && sa[ia - 1u] == sb[ib]) {
        ++ib;
        --rem;
    }
    for (uint32_t k = 0u; k < kPerThr && rem > 0u; ++k) {
        const uint32_t va = ia < na ? sa[ia] : ~0u;
        const uint32_t vb = ib < nb ? sb[ib] : ~0u;
        const bool in_a = va <= vb, in_b = vb <= va;
        const bool eat_b = in_b && rem > static_cast<uint32_t>(in_a);
        local[cnt++] = (ia | (in_a ? kPresent : 0u)) | ((ib | (in_b ? kPresent : 0u)) << 16);
        ia += in_a;
        ib += eat_b;
        rem -= static_cast<uint32_t>(in_a) + static_cast<uint32_t>(eat_b);
    }
    uint32_t merged = 0u;
    base = cta_exclusive_sum_u32<kNumThreads>(cnt, warp_sums, merged);
    return merged;
}

template <uint32_t kNumThreads, uint32_t kNumMaxBlocksCap>
__device__ __forceinline__ uint32_t merge_global_pair(
    const uint32_t* ra, uint32_t na, const uint32_t* rb, uint32_t nb, uint32_t* buf_ab,
    uint32_t* out_slots, uint32_t* out_keys, uint32_t* warp_sums, uint32_t tid) {
    constexpr uint32_t kPresent = 1u << (kNumSparseSlotBits - 1);
    constexpr uint32_t kMask = kPresent - 1u;
    if (na + nb == 0u) return 0u;
    if (nb == 0u || na == 0u) {
        const uint32_t n = nb == 0u ? na : nb, sh = nb == 0u ? 0u : 16u;
        const uint32_t* r = nb == 0u ? ra : rb;
        for (uint32_t i = tid; i < n; i += kNumThreads) {
            out_slots[i] = (i | kPresent) << sh;
            out_keys[i] = __ldg(r + i);
        }
        __syncthreads();
        return n;
    }
    uint32_t* sa = buf_ab;
    uint32_t* sb = buf_ab + kNumMaxBlocksCap;
    for (uint32_t i = tid; i < na; i += kNumThreads) sa[i] = __ldg(ra + i);
    for (uint32_t i = tid; i < nb; i += kNumThreads) sb[i] = __ldg(rb + i);
    __syncthreads();
    constexpr uint32_t kPerThr = (2u * kNumMaxBlocksCap + kNumThreads - 1u) / kNumThreads;
    uint32_t local[kPerThr], cnt, base;
    const uint32_t merged = merge_smem_to_local<kNumThreads, kPerThr>(
        sa, na, sb, nb, warp_sums, tid, local, cnt, base);
    for (uint32_t k = 0u; k < cnt; ++k) {
        const uint32_t p = local[k];
        out_slots[base + k] = p;
        out_keys[base + k] = (p & kPresent) ? sa[p & kMask] : sb[(p >> 16) & kMask];
    }
    __syncthreads();
    return merged;
}

template <uint32_t kNumThreads, uint32_t kNumMaxBlocksCap, uint32_t kNumSlots,
          uint32_t SPARSE_BLOCK_KV, bool kUseUnalignedKs, bool kIsPaged, uint32_t PAGE_KV,
          uint32_t kQ = kBlockQ>
__device__ __forceinline__ void sparse_mqa_logits_metadata_device(
    const uint32_t num_q_tokens, const uint32_t num_kv_tokens,
    const uint32_t* cu_seq_len_k_start, const uint32_t* cu_seq_len_k_end,
    const uint32_t* context_lens, const uint32_t* block_table,
    const uint32_t block_table_width, const uint32_t block_table_stride,
    const uint32_t* indices,
    const uint32_t* sparse_kv_block_indices, const uint32_t num_max_sparse_blocks,
    uint8_t* metadata, uint8_t* workspace) {
    constexpr bool kIsQ4 = (kQ == kBlockQFP4);
    constexpr uint32_t kNumKVBlocksPerSplit = kSplitKV / SPARSE_BLOCK_KV;
    constexpr uint32_t kNumMergedBlocksCap = kBlockQ * kNumMaxBlocksCap;
    constexpr uint32_t kNumKVBlocksPerThread = (kNumMergedBlocksCap + kNumThreads - 1) / kNumThreads;
    DG_STATIC_ASSERT(not kIsPaged or (PAGE_KV > 0 and PAGE_KV % SPARSE_BLOCK_KV == 0), "Invalid page shape");
    DG_STATIC_ASSERT(not kIsPaged or not kUseUnalignedKs, "Paged sparse MQA does not use ks");
    DG_STATIC_ASSERT(not kIsQ4 or not kUseUnalignedKs, "Q4 sparse MQA requires aligned ks");

    const uint32_t tid = threadIdx.x;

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
        uint32_t num_kv_blocks[kQ];
        uint32_t kv_split_base;
        uint32_t contig;
        uint32_t base0;
    } q_block;

    uint32_t q_token_idx = blockIdx.x * (kIsPaged ? 1u : kQ);
    // The first warp caches the previous claim's run start. Claims increase
    // monotonically within each CTA; no state survives a launch/graph replay.
    uint32_t cached_q_token_idx = 0;
    uint32_t cached_request_q_token_base = 0;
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
                    uint32_t request_q_token_base = q_token_idx;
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
                    if ((q_token_idx - request_q_token_base) % kQ != 0) {
                        if (tid == 0) {
                            q_block_infos[q_token_idx] = QBlockInfo(0, 0);
                            q_token_idx = gridDim.x + atomic_add_relaxed_global_u32(&workspace_state->next_q_offset, 1u);
                        }
                        q_token_idx = __shfl_sync(0xffffffffu, q_token_idx, 0);
                        continue;
                    }
                    if (tid == 0) {
                        uint32_t num_q_block_tokens = 1u;
                        #pragma unroll
                        for (uint32_t k = 1u; k < kQ; ++k) {
                            if (num_q_block_tokens == k and q_token_idx + k < num_q_tokens and
                                indices[q_token_idx + k] == request_idx)
                                ++num_q_block_tokens;
                        }
                        q_block.q_token_base = q_token_idx;
                        q_block.num_q_tokens = num_q_block_tokens;
                        #pragma unroll
                        for (uint32_t k = 0u; k < kQ; ++k) {
                            q_block.num_kv_blocks[k] = k < num_q_block_tokens ? min(num_max_sparse_blocks,
                                math::ceil_div(context_lens[q_token_idx + k], SPARSE_BLOCK_KV)) : 0u;
                        }
                    }
                    break;
                }
            }
        } else if (tid == 0) {
            q_block.num_q_tokens = 0;
            while (q_token_idx < num_q_tokens) {
                uint32_t num_q_block_tokens = min(kQ, num_q_tokens - q_token_idx);
                const auto get_num_kv_blocks = [&](const uint32_t q_idx) {
                    const uint32_t kv_begin = min(cu_seq_len_k_start[q_idx], num_kv_tokens);
                    const uint32_t kv_end = max(kv_begin, min(cu_seq_len_k_end[q_idx], num_kv_tokens));
                    if constexpr (not kUseUnalignedKs)
                        DG_DEVICE_ASSERT(kv_end == kv_begin or kv_begin % SPARSE_BLOCK_KV == 0);
                    return min(num_max_sparse_blocks, math::ceil_div(kv_end - kv_begin, SPARSE_BLOCK_KV));
                };
                q_block.q_token_base = q_token_idx;
                q_block.num_q_tokens = num_q_block_tokens;
                #pragma unroll
                for (uint32_t k = 0u; k < kQ; ++k)
                    q_block.num_kv_blocks[k] = k < num_q_block_tokens ? get_num_kv_blocks(q_token_idx + k) : 0u;
                break;
            }
        }
        __syncthreads();

        const uint32_t num_q_block_tokens = q_block.num_q_tokens;
        if (num_q_block_tokens == 0)
            break;
        const uint32_t q_token_base = q_block.q_token_base;
        uint32_t num_merged_kv_blocks = 0u;
        uint32_t num_kv_splits_in_q_block = 0u;

        if constexpr (kIsQ4) {
            constexpr uint32_t kHalfB = kNumKVBlocksPerSplit / 2u;
            constexpr bool kHalfOk = not kIsPaged or (PAGE_KV >= kSplitKV / 2u);
            constexpr uint32_t kPresent = 1u << (kNumSparseSlotBits - 1);
            constexpr uint32_t kMask = kPresent - 1u;

            const uint32_t n0 = q_block.num_kv_blocks[0], n1 = q_block.num_kv_blocks[1];
            const uint32_t n2 = q_block.num_kv_blocks[2], n3 = q_block.num_kv_blocks[3];
            if (n0 + n1 + n2 + n3 == 0u) {
                if (tid == 0u)
                    q_block_infos[q_token_base] = QBlockInfo(0u, 0u);
            } else {
                const uint32_t* r0 = sparse_kv_block_indices + static_cast<uint64_t>(q_token_base) * num_max_sparse_blocks;
                const uint32_t* r1 = r0 + num_max_sparse_blocks;
                const uint32_t* r2 = r1 + num_max_sparse_blocks;
                const uint32_t* r3 = r2 + num_max_sparse_blocks;
                const uint32_t* bt_row = kIsPaged ? (block_table + static_cast<uint64_t>(q_token_base) * block_table_stride) : nullptr;
                constexpr uint32_t kChunk = 2u * kNumMaxBlocksCap;
                DG_STATIC_ASSERT(kChunk % kNumKVBlocksPerSplit == 0u, "Q4 chunk must align to split size");
                uint32_t* buf_ab    = smem_dynamic;
                uint32_t* m01_slots = smem_dynamic + kChunk;
                uint32_t* m01_keys  = m01_slots + 2u * kNumMaxBlocksCap;
                uint32_t* m23_slots = m01_keys  + 2u * kNumMaxBlocksCap;
                uint32_t* m23_keys  = m23_slots + 2u * kNumMaxBlocksCap;

                constexpr uint32_t kBpp = kIsPaged ? (PAGE_KV / SPARSE_BLOCK_KV) : 1u;
                auto to_phys = [&](uint32_t logical) -> uint32_t {
                    if constexpr (kIsPaged) {
                        const uint32_t logical_page_idx = logical / kBpp;
                        DG_DEVICE_ASSERT(logical_page_idx < block_table_width);
                        return __ldg(bt_row + logical_page_idx) * kBpp + (logical % kBpp);
                    }
                    return logical * SPARSE_BLOCK_KV;
                };
                auto is_contig = [](uint32_t lo, uint32_t hi, uint32_t cnt) -> bool {
                    return hi == lo + cnt - 1u && (!kIsPaged || (lo / kBpp) == (hi / kBpp));
                };
                auto write_hdr = [&](KVSplitHeader& hdr, uint32_t nb, uint32_t k0, uint32_t kh0_end,
                                     uint32_t kh1_beg, uint32_t kend, uint32_t q01_sb, uint32_t q23_sb) {
                    const bool cf = (nb == kNumKVBlocksPerSplit) && is_contig(k0, kend, nb);
                    const bool h0 = kHalfOk && !cf && nb >= kHalfB && is_contig(k0, kh0_end, kHalfB);
                    const bool h1 = kHalfOk && !cf && nb == kNumKVBlocksPerSplit && is_contig(kh1_beg, kend, kHalfB);
                    hdr.q_token_base = (q_token_base & kQTokenBaseMaskQ4) | (num_q_block_tokens << kNumQTokensShiftQ4);
                    hdr.packed_num_kv_blocks = nb | (cf ? kContiguousFlag : 0u) |
                                               (h0 ? kHalf0ContiguousFlag : 0u) | (h1 ? kHalf1ContiguousFlag : 0u);
                    hdr.q0_slot_base = q01_sb;
                    hdr.q1_slot_base = q23_sb;
                };
                auto pack_pair = [&](uint32_t p, uint32_t b0, uint32_t b1) -> uint32_t {
                    const uint32_t lo = (p & kPresent) ? ((p & kMask) - b0) : kInvalidSparseSlotQ4;
                    const uint32_t hi = ((p >> 16) & kPresent) ? (((p >> 16) & kMask) - b1) : kInvalidSparseSlotQ4;
                    return lo | (hi << 8);
                };
                auto alloc_splits = [&](uint32_t merged_len) -> uint32_t {
                    const uint32_t ns = math::ceil_div(merged_len, kNumKVBlocksPerSplit);
                    if (tid == 0u) {
                        q_block.kv_split_base = atomic_add_relaxed_global_u32(&workspace_state->num_kv_splits, ns);
                        q_block_infos[q_token_base] = QBlockInfo(q_block.kv_split_base, ns);
                    }
                    __syncthreads();
                    return ns;
                };

                if (tid == 0u) {
                    const uint32_t b0 = n0 ? __ldg(r0) : (n1 ? __ldg(r1) : (n2 ? __ldg(r2) : __ldg(r3)));
                    q_block.base0 = b0;
                    auto row_contig = [&](const uint32_t* r, uint32_t n) {
                        if (n == 0u) return true;
                        const uint32_t last = __ldg(r + n - 1u);
                        return __ldg(r) == b0 && last >= b0 && last - b0 == n - 1u;
                    };
                    q_block.contig = (row_contig(r0, n0) && row_contig(r1, n1) &&
                                      row_contig(r2, n2) && row_contig(r3, n3)) ? 1u : 0u;
                }
                __syncthreads();

                if (q_block.contig) {
                    num_merged_kv_blocks = max(max(n0, n1), max(n2, n3));
                    num_kv_splits_in_q_block = alloc_splits(num_merged_kv_blocks);
                    const uint32_t sb = q_block.kv_split_base, b0 = q_block.base0;
                    for (uint32_t idx = tid; idx < num_merged_kv_blocks; idx += kNumThreads) {
                        const uint32_t s = idx / kNumKVBlocksPerSplit, off = idx % kNumKVBlocksPerSplit;
                        const uint32_t sp = s * kNumKVBlocksPerSplit, log_id = b0 + idx;
                        auto& dst = kv_splits[sb + s];
                        if (off == 0u) {
                            const uint32_t nb = min(kNumKVBlocksPerSplit, num_merged_kv_blocks - idx);
                            write_hdr(dst.header, nb, log_id, log_id + kHalfB - 1u, log_id + kHalfB, log_id + nb - 1u,
                                      (sp < n0 ? sp : 0u) | ((sp < n1 ? sp : 0u) << 16),
                                      (sp < n2 ? sp : 0u) | ((sp < n3 ? sp : 0u) << 16));
                        }
                        dst.kv_block_infos[off].physical_kv_block_idx = to_phys(log_id);
                        dst.kv_block_infos[off].packed_slot_offsets =
                            (idx < n0 ? off : kInvalidSparseSlotQ4) | ((idx < n1 ? off : kInvalidSparseSlotQ4) << 8) |
                            ((idx < n2 ? off : kInvalidSparseSlotQ4) << 16) | ((idx < n3 ? off : kInvalidSparseSlotQ4) << 24);
                    }
                } else {
                    const uint32_t m01_len = merge_global_pair<kNumThreads, kNumMaxBlocksCap>(
                        r0, n0, r1, n1, buf_ab, m01_slots, m01_keys, warp_sums, tid);
                    const uint32_t m23_len = (n2 + n3) ? merge_global_pair<kNumThreads, kNumMaxBlocksCap>(
                        r2, n2, r3, n3, buf_ab, m23_slots, m23_keys, warp_sums, tid) : 0u;
                    auto emit_chunk = [&](uint32_t cbase, uint32_t clen, bool single_pair, uint32_t single_sh) {
                        const uint32_t sb = q_block.kv_split_base;
                        auto get_pf = [&](uint32_t li) {
                            return single_pair ? ((li | kPresent) << single_sh) : buf_ab[li];
                        };
                        auto fkey = [&](uint32_t pf) {
                            return (pf & kPresent) ? m01_keys[pf & kMask] : m23_keys[(pf >> 16) & kMask];
                        };
                        for (uint32_t li = tid; li < clen; li += kNumThreads) {
                            const uint32_t gi = cbase + li, s = gi / kNumKVBlocksPerSplit, off = gi % kNumKVBlocksPerSplit;
                            const uint32_t pf = get_pf(li), pb = get_pf(li - off);
                            const uint32_t p01 = (pf & kPresent) ? m01_slots[pf & kMask] : 0u;
                            const uint32_t p23 = ((pf >> 16) & kPresent) ? m23_slots[(pf >> 16) & kMask] : 0u;
                            const uint32_t b01 = (pb & kMask) < m01_len ? m01_slots[pb & kMask] : 0u;
                            const uint32_t b23 = ((pb >> 16) & kMask) < m23_len ? m23_slots[(pb >> 16) & kMask] : 0u;
                            const uint32_t q0b = b01 & kMask, q1b = (b01 >> 16) & kMask;
                            const uint32_t q2b = b23 & kMask, q3b = (b23 >> 16) & kMask;
                            const uint32_t log_id = fkey(pf);
                            auto& dst = kv_splits[sb + s];
                            if (off == 0u) {
                                const uint32_t nb = min(kNumKVBlocksPerSplit, num_merged_kv_blocks - gi);
                                write_hdr(dst.header, nb, log_id, nb >= kHalfB ? fkey(get_pf(li + kHalfB - 1u)) : 0u,
                                          nb == kNumKVBlocksPerSplit ? fkey(get_pf(li + kHalfB)) : 0u,
                                          fkey(get_pf(li + nb - 1u)), q0b | (q1b << 16), q2b | (q3b << 16));
                            }
                            dst.kv_block_infos[off].physical_kv_block_idx = to_phys(log_id);
                            dst.kv_block_infos[off].packed_slot_offsets =
                                pack_pair(p01, q0b, q1b) | (pack_pair(p23, q2b, q3b) << 16);
                        }
                    };
                    if (m23_len == 0u || m01_len == 0u) {
                        num_merged_kv_blocks = m23_len == 0u ? m01_len : m23_len;
                        num_kv_splits_in_q_block = alloc_splits(num_merged_kv_blocks);
                        emit_chunk(0u, num_merged_kv_blocks, true, m23_len == 0u ? 0u : 16u);
                    } else {
                        constexpr uint32_t kPerThr4 = (4u * kNumMaxBlocksCap + kNumThreads - 1u) / kNumThreads;
                        uint32_t local[kPerThr4], cnt, base;
                        num_merged_kv_blocks = merge_smem_to_local<kNumThreads, kPerThr4>(
                            m01_keys, m01_len, m23_keys, m23_len, warp_sums, tid, local, cnt, base);
                        num_kv_splits_in_q_block = alloc_splits(num_merged_kv_blocks);
                        for (uint32_t cbase = 0u; cbase < num_merged_kv_blocks; cbase += kChunk) {
                            const uint32_t clen = min(kChunk, num_merged_kv_blocks - cbase);
                            for (uint32_t k = 0u; k < cnt; ++k) {
                                const uint32_t pos = base + k;
                                if (pos >= cbase && pos < cbase + clen)
                                    buf_ab[pos - cbase] = local[k];
                            }
                            __syncthreads();
                            emit_chunk(cbase, clen, false, 0u);
                            __syncthreads();
                        }
                    }
                }
            }
        } else {
        const uint32_t num_kv_blocks_in_q0 = q_block.num_kv_blocks[0];
        const uint32_t num_kv_blocks_in_q1 = q_block.num_kv_blocks[1];

        // Partition the two sorted logical index lists.
        const uint32_t num_input_kv_blocks = num_kv_blocks_in_q0 + num_kv_blocks_in_q1;
        const uint32_t merge_begin = tid * num_input_kv_blocks / kNumThreads;
        const uint32_t merge_end = (tid + 1) * num_input_kv_blocks / kNumThreads;
        uint32_t lo = max(merge_begin, num_kv_blocks_in_q1) - num_kv_blocks_in_q1;
        uint32_t hi = min(merge_begin, num_kv_blocks_in_q0);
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
                continue;
            const uint32_t q0_logical = q0_slot_idx < num_kv_blocks_in_q0 ?
                get_sparse_logical_block_value<kUseUnalignedKs, SPARSE_BLOCK_KV>(
                    sparse_kv_block_indices, cu_seq_len_k_start, q_token_base,
                    num_max_sparse_blocks, q0_slot_idx) : ~0u;
            const uint32_t q1_logical = q1_slot_idx < num_kv_blocks_in_q1 ?
                get_sparse_logical_block_value<kUseUnalignedKs, SPARSE_BLOCK_KV>(
                    sparse_kv_block_indices, cu_seq_len_k_start, q_token_base + 1,
                    num_max_sparse_blocks, q1_slot_idx) : ~0u;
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
        const uint32_t merged_kv_block_base = cta_exclusive_sum_u32<kNumThreads>(
            num_merged_kv_blocks_in_thread, warp_sums, num_merged_kv_blocks);
        num_kv_splits_in_q_block = math::ceil_div(num_merged_kv_blocks, kNumKVBlocksPerSplit);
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
        // Keep split writes inline to avoid captured-lambda codegen issues.
        for (uint32_t merged_kv_block_idx = tid; merged_kv_block_idx < num_merged_kv_blocks; merged_kv_block_idx += kNumThreads) {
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
        }

        // Pad the last split so the main-kernel copy loop stays branch-free
        const uint32_t kv_split_base_pad = q_block.kv_split_base;
        for (uint32_t padded_idx = num_merged_kv_blocks + tid;
             padded_idx < num_kv_splits_in_q_block * kNumKVBlocksPerSplit; padded_idx += kNumThreads) {
            auto& pad_block = kv_splits[kv_split_base_pad + padded_idx / kNumKVBlocksPerSplit]
                                       .kv_block_infos[padded_idx % kNumKVBlocksPerSplit];
            pad_block.physical_kv_block_idx = 0;
            pad_block.packed_slot_offsets =
                kInvalidSparseSlot | (kInvalidSparseSlot << kNumSparseSlotBits);
        }
        if (tid == 0) {
            q_token_idx = kIsPaged ? gridDim.x + atomic_add_relaxed_global_u32(&workspace_state->next_q_offset, 1u)
                                   : q_token_idx + gridDim.x * kQ;
        }
        __syncthreads();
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
    // At most ceil(total_kv_splits / kNumSlots) entries fit in any column,
    // so padding to num_waves still fits the existing metadata allocation.
    const uint32_t num_waves = build_balanced_schedule<kNumKVBlocksPerSplit, kNumSlots, kNumThreads, kIsPaged, kQ>(
        schedule_entries, kv_splits, q_block_infos, num_q_tokens, total_kv_splits, &smem_num_waves,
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

} // namespace deep_gemm::sparse_mqa_logits
