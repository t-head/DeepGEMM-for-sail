#pragma once
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/impls/mqa_logits_types.cuh>


namespace deep_gemm {

// The C++ JIT emits its own `extern "C" __global__` entry that forwards here.
template <uint32_t SPLIT_KV, uint32_t kNumSMs>
__device__ __forceinline__
void smxx_paged_mqa_logits_metadata_device(const uint32_t batch_size, const uint32_t next_n,
                                          const uint32_t* context_lens, uint32_t* schedule_metadata) {
    extern __shared__ uint32_t prefix_sum[];
    const uint32_t tid = threadIdx.x;

    for (uint32_t q = tid; q < batch_size; q += blockDim.x)
        prefix_sum[q] = math::ceil_div(__ldg(context_lens + q * next_n + next_n - 1), SPLIT_KV);
    __syncthreads();

    uint32_t sum = 0;
    // calculate prefix sum
    uint32_t* temp_prefix_sum = prefix_sum;
    uint32_t loop_num = batch_size / blockDim.x;
    for (uint32_t k = 0; k < loop_num; k++) {
        uint32_t val = temp_prefix_sum[tid];
        for (uint32_t offset = 1; offset < blockDim.x; offset <<= 1) {
            uint32_t temp = 0;
            if (tid >= offset) {
                temp = temp_prefix_sum[tid - offset];
            }
            __syncthreads();
            val += temp;
            temp_prefix_sum[tid] = val;
            // Publish this round before other warps read it in the next round.
            __syncthreads();
        }
        temp_prefix_sum[tid] += sum;
        __syncthreads();
        sum = temp_prefix_sum[blockDim.x - 1];
        temp_prefix_sum += blockDim.x;
    }
    // blockDim.x < 1024: only last loop
    uint32_t last = batch_size - loop_num * blockDim.x;
    uint32_t val = (tid < last) ? temp_prefix_sum[tid] : 0;
    for (uint32_t offset = 1; offset < last; offset <<= 1) {
        uint32_t temp = (tid >= offset && tid < last) ? temp_prefix_sum[tid - offset] : 0;
        __syncthreads();
        val += temp;
        if (tid < last) {
            temp_prefix_sum[tid] = val;
        }
        // All threads must participate, including those outside the tail.
        __syncthreads();
    }
    if (tid < last) {
        temp_prefix_sum[tid] += sum;
    }
    __syncthreads();
    sum = prefix_sum[batch_size - 1];

    // binary search
    const uint32_t& q = sum / kNumSMs, r = sum % kNumSMs;
    for (uint32_t sm_idx = tid; sm_idx < kNumSMs + 1; sm_idx += blockDim.x) {
        uint32_t seg_starts = sm_idx * q + min(sm_idx, r);

        int left = 0;
        int right = batch_size - 1;
        int found_idx = batch_size;
        while (left <= right) {
            int mid = (left + right) / 2;
            if (prefix_sum[mid] > seg_starts) {
                found_idx = mid;
                right = mid - 1;
            } else {
                left = mid + 1;
            }
        }

        uint32_t q_idx = found_idx;
        uint32_t prev_sum = (q_idx == 0) ? 0 : prefix_sum[q_idx - 1];
        uint32_t kv_split_idx = seg_starts - prev_sum;

        schedule_metadata[sm_idx * 2] = q_idx;
        schedule_metadata[sm_idx * 2 + 1] = kv_split_idx;
    }
}


template <uint32_t BLOCK_KV, uint32_t kNumMathWarpGroups, uint32_t kNextN,
          bool kSkipEmpty = false>
struct PagedMQALogitsScheduler {
    uint32_t batch_size;
    const uint32_t* context_lens;
    uint32_t current_q_idx, current_kv_idx;
    uint32_t end_q_idx, end_kv_idx;
    uint32_t current_num_kv;

    __device__ __forceinline__ explicit PagedMQALogitsScheduler(const uint32_t& batch_size, const uint32_t& sm_idx,
                                                                const uint32_t* context_lens, const uint32_t* schedule_meta,
                                                                uint32_t worker_stride = 1)
        : batch_size(batch_size), context_lens(context_lens) {

        const auto& current_pack = __ldg(reinterpret_cast<const uint2*>(schedule_meta) + sm_idx);
        const auto& end_pack = __ldg(reinterpret_cast<const uint2*>(schedule_meta) + sm_idx + worker_stride);
        current_q_idx = current_pack.x, current_kv_idx = current_pack.y * kNumMathWarpGroups;
        end_q_idx = end_pack.x, end_kv_idx = end_pack.y * kNumMathWarpGroups;

        current_num_kv = current_q_idx < batch_size ? math::ceil_div(
            context_len(current_q_idx), BLOCK_KV) : 0;
    }

    __device__ __forceinline__ bool fetch_next_task(uint32_t &q_idx, uint32_t &kv_idx, uint32_t &num_kv) {
        q_idx = current_q_idx;
        kv_idx = current_kv_idx;
        num_kv = current_num_kv;

        if (is_last_task(q_idx, kv_idx))
            return false;

        current_kv_idx += kNumMathWarpGroups;
        const bool advance_q = current_kv_idx >= current_num_kv;
        if (advance_q) {
            current_q_idx = next_q_idx(current_q_idx);
            current_kv_idx = 0;
            current_num_kv = current_q_idx < batch_size ? math::ceil_div(
                context_len(current_q_idx), BLOCK_KV) : 0;
        }

        return true;
    }

    __device__ __forceinline__ uint32_t context_len(uint32_t row) const {
        const uint32_t idx = row * kNextN + kNextN - 1;
        return __ldg(context_lens + idx);
    }

    __device__ __forceinline__ uint32_t next_q_idx(uint32_t q_idx) const {
        ++q_idx;
        if constexpr (kSkipEmpty) {
            // H8 metadata assigns no KV tasks to empty requests. Keep the
            // scheduler and Q lookahead on the same next nonempty request.
            if (__builtin_expect(q_idx < end_q_idx &&
                    context_len(q_idx) == 0, false)) {
                // All lanes enter together. Scan long empty runs a warp at a
                // time; the usual adjacent nonempty request stays scalar.
                const uint32_t lane = threadIdx.x % 32;
                while (q_idx < end_q_idx) {
                    const uint32_t candidate = q_idx + lane;
                    const bool live = candidate < end_q_idx &&
                        context_len(candidate) != 0;
                    const uint32_t mask = __ballot_sync(0xffffffffu, live);
                    if (mask != 0)
                        return q_idx + __ffs(mask) - 1;
                    q_idx = min(q_idx + 32, end_q_idx);
                }
            }
        }
        return q_idx;
    }

    __device__ __forceinline__ bool exist_q_idx(const uint32_t& q_idx) const {
        return q_idx < end_q_idx or q_idx == end_q_idx and 0 < end_kv_idx;
    }

    __device__ __forceinline__ bool is_last_task(const uint32_t& q_idx, const uint32_t& kv_idx) const {
        return q_idx == end_q_idx and kv_idx == end_kv_idx;
    }
};

// Request-grouped FP4 paged scheduling.
template <uint32_t BlockQ> __device__ __forceinline__ uint32_t fp4_varlen_q_shift(uint32_t valid) {
    return valid == 1 ? 0 : (valid <= 2 ? 1 : 2);
}
template <uint32_t BlockQ> __device__ __forceinline__ uint32_t fp4_varlen_q_span(uint32_t valid) {
    return 1u << fp4_varlen_q_shift<BlockQ>(valid);
}

template <uint32_t BlockQ, uint32_t QueriesPerWarp = 1, uint32_t MaxKVPack = BlockQ>
__device__ __forceinline__ uint32_t paged_mqa_kv_pack(uint32_t valid) {
    constexpr uint32_t QueryShift = QueriesPerWarp == 4 ? 2 : (QueriesPerWarp == 2 ? 1 : 0);
    const uint32_t shift = max(fp4_varlen_q_shift<BlockQ>(valid), QueryShift) - QueryShift;
    return min(MaxKVPack, math::ceil_div(BlockQ, QueriesPerWarp) >> shift);
}

// Most requests fit one Q block; keep that path free of dynamic division.
__device__ __forceinline__ uint32_t paged_mqa_balanced_q_size(uint32_t count, uint32_t blocks) {
    return blocks == 1 ? count : count / blocks;
}

// A task's source row is its position in the sparse prefix array.
struct PagedMqaCostInfo {
    uint32_t unit, q_span;
};

template <uint32_t Width = 32>
__device__ __forceinline__ uint64_t paged_mqa_warp_prefix(uint64_t value, uint32_t lane) {
#pragma unroll
    for (uint32_t offset = 1; offset < Width; offset <<= 1) {
        const uint32_t lo = __shfl_up_sync(0xffffffffu, uint32_t(value), offset);
        const uint32_t hi = __shfl_up_sync(0xffffffffu, uint32_t(value >> 32), offset);
        if (lane >= offset)
            value += (uint64_t(hi) << 32) | lo;
    }
    return value;
}

// Short KV uses independent query workers with a fixed grid stride.
template <uint32_t BK, uint32_t MathGroups>
struct PagedMqaGridScheduler {
    const uint32_t* lengths;
    uint32_t current_q_idx, current_kv_idx = 0, current_num_kv, end_q_idx;
    const uint32_t q_stride;
    static constexpr uint32_t end_kv_idx = 0;
    __device__ uint32_t next_q_idx(uint32_t q) const {
        do { q += q_stride; } while (q < end_q_idx && __ldg(lengths + q) == 0);
        return q;
    }
    __device__ PagedMqaGridScheduler(uint32_t n, uint32_t cta, const uint32_t* lens,
                                    const uint32_t*, const uint32_t*)
        : lengths(lens), current_q_idx(cta * gridDim.y + blockIdx.y), end_q_idx(n),
          q_stride(gridDim.x * gridDim.y) {
        if (current_q_idx < n && __ldg(lengths + current_q_idx) == 0)
            current_q_idx = next_q_idx(current_q_idx);
        current_num_kv = current_q_idx < n ? math::ceil_div(__ldg(lengths + current_q_idx), BK) : 0;
    }
    __device__ uint32_t map_kv(uint32_t kv, uint32_t) const { return kv; }
    __device__ uint32_t context_len(uint32_t q) const { return __ldg(lengths + q); }
    __device__ bool exist_q_idx(uint32_t q) const { return q < end_q_idx; }
    __device__ bool is_last_task(uint32_t q, uint32_t) const { return q >= end_q_idx; }
    __device__ bool fetch_next_task(uint32_t& q, uint32_t& kv, uint32_t& n) {
        if (current_q_idx >= end_q_idx) return false;
        q = current_q_idx; kv = current_kv_idx; n = current_num_kv;
        current_kv_idx += MathGroups;
        if (current_kv_idx >= current_num_kv) {
            current_q_idx = next_q_idx(current_q_idx); current_kv_idx = 0;
            current_num_kv = current_q_idx < end_q_idx ? math::ceil_div(__ldg(lengths + current_q_idx), BK) : 0;
        }
        return true;
    }
};

// Cost records and prefix sums are temporary. Only CTA boundaries are returned.
template <uint32_t BlockQ, uint32_t SplitKV, uint32_t NumWorkers, uint32_t SingletonCostMultiplier,
          uint32_t SingletonSetupSteps = 0, uint32_t QueriesPerWarp = 1, uint32_t MaxKVPack = BlockQ,
          bool PairQBlocks = true, uint32_t Threads = 256, uint32_t ScratchRows = 0>
__device__ __forceinline__ void paged_mqa_grouped_metadata(uint32_t nq, const uint32_t *lengths, const uint32_t *indices,
                                                    FP4VarlenCTAStart *metadata, PagedMqaCostInfo *costs,
                                                    uint64_t *prefix) {
    const uint32_t tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    constexpr uint32_t Warps = Threads / 32;
    __shared__ uint64_t warp_cost[Warps];
    __shared__ PagedMqaCostInfo local_costs[ScratchRows ? ScratchRows : 1];
    __shared__ uint64_t local_prefix[ScratchRows ? ScratchRows : 1];
    // The metadata API accepts up to 65536 Q rows. Even when costs spill to
    // global scratch, their request boundary bitmap fits in 8 KiB.
    constexpr uint32_t HeadWords = math::ceil_div(ScratchRows ? ScratchRows : 65536u, 32u);
    __shared__ uint32_t request_heads[HeadWords];
    if constexpr (ScratchRows != 0) {
        costs = local_costs;
        prefix = local_prefix;
    }
    constexpr bool GroupRequests = PairQBlocks || BlockQ > 1;
    if constexpr (GroupRequests) {
        for (uint32_t base = 0; base < nq; base += Threads) {
            const uint32_t q = base + tid;
            if (q < nq) {
                prefix[q] = 0;
                if constexpr (ScratchRows != 0) costs[q].unit = lengths[q];
            }
            const uint32_t id = q < nq ? __ldg(indices + q) : 0;
            const uint32_t previous = __shfl_up_sync(0xffffffffu, id, 1);
            const bool head = q < nq && (!q || id != (lane ? previous : __ldg(indices + q - 1)));
            const uint32_t heads = __ballot_sync(0xffffffffu, head);
            if (lane == 0 && q < nq) request_heads[q / 32] = heads;
        }
        __syncthreads();
    }
    const auto context_len = [&](uint32_t q) {
        if constexpr (GroupRequests && ScratchRows != 0) return costs[q].unit;
        else return lengths[q];
    };
    // Parallelize costly packed-KV records; single-pack plans retain one pass.
    constexpr bool ParallelCost = !PairQBlocks && BlockQ > 1 && MaxKVPack > 1;
    const auto write_cost = [&](uint32_t start, uint32_t valid, uint32_t count, uint32_t context) {
        // Only paired execution reuses KV across Q blocks. Otherwise each
        // block owns its KV bound and contributes an independent task range.
        if constexpr (!PairQBlocks) {
            context = 0;
            #pragma unroll
            for (uint32_t i = 0; i < BlockQ; ++i)
                if (i < valid) context = max(context, context_len(start + i));
        }
        const uint32_t pack = paged_mqa_kv_pack<BlockQ, QueriesPerWarp, MaxKVPack>(valid);
        const uint32_t rows = MaxKVPack == 1 ? BlockQ * (PairQBlocks ? math::ceil_div(count, BlockQ) : 1)
                                           : (PairQBlocks ? count : valid);
        const uint32_t unit = pack == 1 ? rows : valid * pack * (pack == 4 ? SingletonCostMultiplier : 1);
        costs[start] = PagedMqaCostInfo{unit, PairQBlocks ? count : valid};
        const uint32_t setup = valid == 1 ? SingletonSetupSteps : 0;
        prefix[start] = context ? (uint64_t(math::ceil_div(context, SplitKV * pack)) + setup) * unit : 0;
    };
    const auto emit = [&](uint32_t start, uint32_t valid, uint32_t count) {
        if constexpr (ParallelCost) {
            costs[start].q_span = valid;
            prefix[start] = count;
        } else {
            write_cost(start, valid, count, PairQBlocks ? context_len(start + count - 1) : 0);
        }
    };
    const auto emit_run = [&](uint32_t q, uint32_t count, uint32_t b, uint32_t stride) {
        const uint32_t blocks = math::ceil_div(count, BlockQ);
        const uint32_t base = paged_mqa_balanced_q_size(count, blocks), remainder = count - base * blocks;
        for (; b < (PairQBlocks ? 1 : blocks); b += stride)
            emit(q + b * base + min(b, remainder), base + (b < remainder), count);
    };
    constexpr bool GlobalGroups = GroupRequests && !ScratchRows;
    const uint32_t words = math::ceil_div(nq, 32u);
    for (uint32_t q = tid; (GlobalGroups ? q - lane : q) < nq; q += Threads) {
        if constexpr (!GroupRequests) {
            emit(q, 1, 1);
        } else {
            uint32_t word = q / 32;
            const uint32_t heads = request_heads[word];
            uint32_t following = heads & (0xfffffffeu << lane);
            if constexpr (GlobalGroups) {
                if (!heads) continue;
                // A full word of singletons needs no boundary search.
                if (heads == 0xffffffffu && (word + 1 == words || (request_heads[word + 1] & 1))) {
                    emit(q, 1, 1);
                    continue;
                }
                // Only the last request starting in this word can cross its boundary.
                const uint32_t last = word * 32 + 31 - __clz(heads);
                uint32_t next = word + 1;
                while (next < words && !request_heads[next]) {
                    const uint32_t w = next + lane;
                    const uint32_t mask = __ballot_sync(0xffffffffu, w < words && request_heads[w]);
                    next += mask ? __ffs(mask) - 1 : 32;
                }
                const uint32_t end = next < words ? next * 32 + __ffs(request_heads[next]) - 1 : nq;
                if constexpr (!PairQBlocks) {
                    if (end - last > BlockQ) {
                        emit_run(last, end - last, lane, 32);
                        if (!following) continue;
                    }
                }
                if (heads & (1u << lane)) {
                    const uint32_t count = (following ? word * 32 + __ffs(following) - 1 : end) - q;
                    if (count <= BlockQ) emit(q, count, count);
                    else emit_run(q, count, 0, 1);
                }
            } else {
                if (!(heads & (1u << lane))) continue;
                while (!following && ++word < words) following = request_heads[word];
                const uint32_t end = following ? word * 32 + __ffs(following) - 1 : nq;
                emit_run(q, end - q, 0, 1);
            }
        }
    }
    __syncthreads();
    if constexpr (ParallelCost) {
        for (uint32_t q = tid; q < nq; q += Threads) {
            const uint32_t count = uint32_t(prefix[q]);
            if (count) write_cost(q, costs[q].q_span, count, 0);
        }
        __syncthreads();
    }
    // Empty rows contribute zero, so one scan can retain Q-block positions.
    // Scan each thread's consecutive rows in registers, then scan thread totals.
    // Shared scratch bounds the register array; global scratch retains one row per thread.
    constexpr uint32_t Items = ScratchRows ? math::ceil_div(ScratchRows, Threads) : 1;
    uint64_t carried_cost = 0;
    for (uint32_t base = 0; base < nq; base += Threads * Items) {
        const uint32_t first = base + tid * Items;
        uint64_t partial[Items], thread_cost = 0;
        #pragma unroll
        for (uint32_t i = 0; i < Items; ++i) {
            if (first + i < nq) thread_cost += prefix[first + i];
            partial[i] = thread_cost;
        }
        const uint64_t cost = paged_mqa_warp_prefix(thread_cost, lane);
        if (lane == 31)
            warp_cost[warp] = cost;
        __syncthreads();
        if (warp == 0) {
            const uint64_t c = paged_mqa_warp_prefix<Warps>(lane < Warps ? warp_cost[lane] : 0, lane);
            if (lane < Warps)
                warp_cost[lane] = c;
        }
        __syncthreads();
        const uint64_t before = carried_cost + (warp ? warp_cost[warp - 1] : 0) + cost - thread_cost;
        #pragma unroll
        for (uint32_t i = 0; i < Items; ++i)
            if (first + i < nq) prefix[first + i] = before + partial[i];
        carried_cost += warp_cost[Warps - 1];
        __syncthreads();
    }
    const uint64_t total = carried_cost;
    // Prefixes stay uint64; monotonic costs fit uint32 whenever total does.
    const auto emit_boundaries = [&](auto cost_total) {
        using Cost = decltype(cost_total);
        const Cost quotient = cost_total / NumWorkers;
        const uint32_t remainder = uint32_t(cost_total % NumWorkers);
        for (uint32_t worker = threadIdx.x; worker <= NumWorkers; worker += blockDim.x) {
            // The remainder product fits uint32 for practical worker counts.
            const Cost fraction = NumWorkers <= UINT16_MAX ? Cost(remainder * worker / NumWorkers)
                : Cost(uint64_t(remainder) * worker / NumWorkers);
            const Cost target = quotient * worker + fraction;
            uint32_t lo = 0, hi = nq;
            while (lo < hi) {
                const uint32_t mid = lo + (hi - lo) / 2;
                if (Cost(prefix[mid]) <= target)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            const Cost before = lo ? Cost(prefix[lo - 1]) : 0;
            uint32_t split = 0;
            if (lo < nq) {
                const uint32_t unit = !PairQBlocks && MaxKVPack == 1 ? BlockQ : costs[lo].unit;
                const Cost from_start = target - before, to_end = Cost(prefix[lo]) - target;
                // Align a nearby request boundary by at most one split and
                // half a worker's cost budget, preserving the existing schedule.
                const Cost margin = min(Cost(unit), quotient / 2);
                if (min(from_start, to_end) <= margin) {
                    if (to_end < from_start) {
                        const Cost boundary = Cost(prefix[lo]);
                        do { lo += costs[lo].q_span; } while (lo < nq && Cost(prefix[lo]) <= boundary);
                    }
                } else {
                    const Cost setup = costs[lo].q_span == 1 ? Cost(SingletonSetupSteps) * unit : 0;
                    split = uint32_t((from_start > setup ? from_start - setup : 0) / unit);
                }
            }
            metadata[worker] = FP4VarlenCTAStart{lo, split};
        }
    };
    if (total <= UINT32_MAX)
        emit_boundaries(uint32_t(total));
    else
        emit_boundaries(total);
    __syncthreads();
}

// Shared request traversal and two-Q-block dispatch for FP4 and FP8.
template <uint32_t BlockQ, uint32_t SplitKV, uint32_t BlockKV, uint32_t WorkersPerCU,
          uint32_t QueriesPerWarp = 1, uint32_t MaxKVPack = BlockQ,
          uint32_t WorkerStride = 1>
struct FP4GroupedPagedScheduler {
    const FP4VarlenCTAStart* starts;
    const uint32_t* indices;
    const uint32_t* lengths;
    uint32_t nq;
    template <bool PairQBlocks = true, typename RequestFn, typename SingleFn>
    __device__ __forceinline__ void for_each_task(RequestFn&& on_request, SingleFn&& on_single) const {
        const uint32_t num_cus = gridDim.x / WorkersPerCU;
        const uint32_t slot = blockIdx.x / num_cus;
        // Offset each scheduling layer to spread sparse nonempty ranges
        // across CU positions while preserving the original cost mixing.
        const uint32_t worker = slot * num_cus + (blockIdx.x % num_cus + slot) % num_cus;
        const FP4VarlenCTAStart first = starts[worker * WorkerStride], last = starts[(worker + 1) * WorkerStride];
        constexpr uint32_t MathGroups = SplitKV / BlockKV;
        constexpr bool GroupRequests = PairQBlocks || BlockQ > 1;
        for (uint32_t q = first.source_q; q <= last.source_q && q < nq;) {
            if (q == last.source_q && last.kv_split == 0) break;
            const uint32_t id = __ldg(indices + q);
            uint32_t run_end = q + 1;
            // Above (BlockQ - 1)^2 rows the first balanced block is always full.
            // Unpaired execution consumes only that block.
            constexpr uint32_t FullBlockRows = (BlockQ - 1) * (BlockQ - 1) + 1;
            const uint32_t limit = PairQBlocks ? nq : q + min(nq - q, FullBlockRows);
            uint32_t context = 0;
            while (GroupRequests && run_end < limit && __ldg(indices + run_end) == id)
                ++run_end;
            const uint32_t count = run_end - q;
            const uint32_t blocks = math::ceil_div(count, BlockQ);
            const uint32_t base = paged_mqa_balanced_q_size(count, blocks), remainder = count - base * blocks;
            const uint32_t valid = base + (remainder != 0);
            if constexpr (!PairQBlocks) {
                // A suffix beginning at a balanced Q-block boundary has the
                // same first block size, so no request-head lookup is needed.
                run_end = q + valid;
                context = __ldg(lengths + q);
                #pragma unroll
                for (uint32_t i = 1; i < BlockQ; ++i)
                    if (i < valid) context = max(context, __ldg(lengths + q + i));
            } else {
                context = __ldg(lengths + run_end - 1);
            }
            // Pack whole MMA query tiles, including multiple queries per warp.
            // The power-of-two span keeps the divisor a shift.
            const uint32_t pack = paged_mqa_kv_pack<BlockQ, QueriesPerWarp, MaxKVPack>(valid);
            const uint32_t begin = q == first.source_q ? first.kv_split * MathGroups * pack : 0;
            const uint32_t end = q == last.source_q ? last.kv_split * MathGroups * pack
                : deep_gemm::math::ceil_div(context, BlockKV);
            if (begin < end) {
                if constexpr (!PairQBlocks) {
                    on_single(FP4VarlenQBlock{q, valid, context, q}, begin, end);
                } else if (blocks > 1 || (BlockQ == 4 && valid == 3)) {
                    uint32_t source = q;
                    for (uint32_t block = 0; block < blocks; block += 2) {
                        const uint32_t count0 = base + (block < remainder);
                        const uint32_t count1 = block + 1 < blocks ? base + (block + 1 < remainder) : 0;
                        on_request(FP4VarlenQBlock{source, count0, context, q},
                                   FP4VarlenQBlock{source + count0, count1, context, q}, begin, end);
                        source += count0 + count1;
                    }
                } else {
                    on_single(FP4VarlenQBlock{q, valid, context, q}, begin, end);
                }
            }
            q = run_end;
        }
    }
};

template <uint32_t BQ, uint32_t Split, uint32_t BK, uint32_t Workers, uint32_t QueriesPerWarp = 1, uint32_t MaxKVPack = BQ, uint32_t WorkerStride = 1>
using FP8GroupedPagedScheduler = FP4GroupedPagedScheduler<BQ, Split, BK, Workers, QueriesPerWarp, MaxKVPack, WorkerStride>;

template <uint32_t BlockKV, uint32_t MathGroups, uint32_t BlockQ> struct FP4SingleGroupScheduler {
    const uint32_t current_q_idx, end_kv_idx, current_num_kv, step, request_context;
    uint32_t current_kv_idx;
    __device__ __forceinline__ FP4SingleGroupScheduler(uint32_t q, uint32_t begin, uint32_t end, uint32_t context,
                                                       uint32_t pack)
        : current_q_idx(q), end_kv_idx(end), current_num_kv(math::ceil_div(context, BlockKV)), step(MathGroups * pack),
          request_context(context), current_kv_idx(begin) {}
    __device__ __forceinline__ uint32_t context_len(uint32_t) const { return request_context; }
    __device__ __forceinline__ uint32_t next_q(uint32_t q) const { return q + 1; }
    __device__ __forceinline__ bool exist_q_idx(uint32_t) const { return false; }
    __device__ __forceinline__ bool is_last_task(uint32_t, uint32_t kv) const { return kv >= end_kv_idx; }
    __device__ __forceinline__ bool fetch_next_task(uint32_t &q, uint32_t &kv, uint32_t &count) {
        q = current_q_idx;
        kv = current_kv_idx;
        count = current_num_kv;
        current_kv_idx += step;
        return kv < end_kv_idx;
    }
};

} // namespace deep_gemm
