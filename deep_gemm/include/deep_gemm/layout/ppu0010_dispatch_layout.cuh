#pragma once

#include <cstdint>
#include <deep_gemm/common/math.cuh>

namespace deep_gemm {

// Fused FP4 publishes the layout generation first. This bit also certifies token slots and scales.
static constexpr uint32_t kPreprocessMetadataReadyBit = 1u << 31;
// Copy flags encode (generation << 3) | K-stripe watermark.
// Wrap to generation 2 after clearing flags, preserving parity alternation.
static constexpr uint32_t kFusedRoundGenerationLimit = (1u << 27) - 1u;

enum class Stage1RoutePolicy { PerToken, PerPeer, BroadcastScales };

// Direct workspace writers can bypass pre-dispatch. Validate before narrowing the ID.
__host__ __device__ constexpr int normalize_expert_id(int64_t id, int num_experts) {
    return id >= 0 && id < num_experts ? static_cast<int>(id) : -1;
}

// Leave one CTA per peer for counts when token writers still fit.
__host__ __device__ constexpr uint32_t stage1_token_cta_budget(uint32_t route_ctas, uint32_t ranks) {
    return route_ctas > ranks ? route_ctas - ranks : route_ctas;
}

// The indexed table starts with one header and one uint4 per M block.
// Decode borrows unused entries for completion counters, growing from the end.
struct MegaMoEBlockTable {
    enum Header { kBlockCount, kUpQueue, kShareRows, kDownQueue, kHeaderWords };
    // Two-stage kernels reuse the decode queue slot for their tail plan.
    static constexpr int kTailPlan = kDownQueue;
    static constexpr int kEntryWords = 4;
    static constexpr int kCompletionWords = 1;
    static_assert(kHeaderWords % kEntryWords == 0, "Keep uint4 block entries aligned");

    __host__ __device__ static constexpr int64_t words(int64_t blocks) {
        return kHeaderWords + blocks * kEntryWords;
    }
    __host__ __device__ static constexpr bool fits_decode(int64_t blocks, int64_t used) {
        return words(used) + used * kCompletionWords <= words(blocks);
    }
};

static constexpr int kFp4PackedBytesPerScale = 32;

// M-block count, block offset, row offset and token count per expert.
static constexpr int kExpertMetadataAuxFields = 4;

__host__ __device__ constexpr int expert_metadata_smem_bytes(int local_experts, int ranks) {
    return local_experts * (ranks + kExpertMetadataAuxFields) * static_cast<int>(sizeof(uint32_t));
}

// Metadata owner search requires a power-of-two rank count.
__host__ __device__
static constexpr bool is_supported_megamoe_rank_count(uint32_t num_ranks) {
    return num_ranks >= 1 && num_ranks <= 64 &&
        (num_ranks & (num_ranks - 1)) == 0;
}

// Split packed scales among reshape producers independently of FP4 copy stripes.
struct FusedSfaPartitionLayout {
    static constexpr uint32_t kNumPartitions = 3;
    // One int4 load/store in the reshaper carries eight uint16_t scale blocks.
    static constexpr uint32_t kScaleBlocksPerVector = 8;
    // Align SFA rows for hardware memory accesses.
    static constexpr uint32_t kRowAlignment = 4;

    template <typename T>
    __host__ __device__
    static constexpr T align_rows(T rows) {
        return math::constexpr_align<T>(rows, kRowAlignment);
    }

    template <typename T>
    __host__ __device__
    static constexpr T row_offset(T compact_prefix, uint32_t experts_before) {
        return align_rows(compact_prefix) + experts_before * kRowAlignment;
    }

    __host__ __device__
    static constexpr uint32_t partition_begin_vector(
            uint32_t scale_blocks, uint32_t partition) {
        const uint32_t vectors = scale_blocks / kScaleBlocksPerVector;
        return (vectors * partition + kNumPartitions - 1) /
            kNumPartitions;
    }

    __host__ __device__
    static constexpr uint32_t partition_begin_scale_block(
            uint32_t scale_blocks, uint32_t partition) {
        return partition_begin_vector(scale_blocks, partition) *
            kScaleBlocksPerVector;
    }

    __host__ __device__
    static constexpr uint32_t first_k_tile(
            uint32_t scale_blocks, uint32_t block_k,
            uint32_t partition) {
        // Use floor, not ceil: when a K tile straddles a producer boundary it
        // must wait for both partitions before issuing the SFA load.
        return partition_begin_scale_block(scale_blocks, partition) /
            (block_k / 32);
    }
};

}  // namespace deep_gemm
