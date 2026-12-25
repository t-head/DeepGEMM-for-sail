#pragma once

#include <cutlass/detail/helper_macros.hpp>

namespace deep_gemm {

// Four 16-column MMA atoms per warp form one 32-pair MXFP4 group.
CUTLASS_HOST_DEVICE constexpr bool fp4_situ_tile(int bn, int wn) {
    return (bn == 128 || bn == 256) && wn == 64;
}

// The occupancy multiplier preserves divisibility of the actual CTA stride.
CUTLASS_HOST_DEVICE constexpr bool fp4_fused_along_n(int num_sms, int n, int bn) {
    return num_sms > 0 && n > 0 && bn > 0 && num_sms % (1 + (n - 1) / bn) == 0;
}

// Each CTA keeps its N block. K and the shared-memory stages can move in
// different directions when a new expert starts at K = 0.
template <int kNumKBlocks, int kNumStages>
struct Fp4FusedPipeline {
    static constexpr int kNumPrefetchStages = kNumKBlocks < kNumStages ? kNumKBlocks : kNumStages;
    bool reverse_k = false;
    int smem_pipe_start = 0;
    int smem_pipe_step = 1;

    CUTLASS_HOST_DEVICE int get_smem_pipe(int k_tile_iter) const {
        const int pipe = smem_pipe_start + smem_pipe_step * (k_tile_iter % kNumStages);
        return pipe < 0 ? pipe + kNumStages : (pipe >= kNumStages ? pipe - kNumStages : pipe);
    }

    CUTLASS_HOST_DEVICE int advance_smem_pipe(int smem_pipe) const {
        const int next_pipe = smem_pipe + smem_pipe_step;
        return next_pipe < 0 ? kNumStages - 1 : (next_pipe == kNumStages ? 0 : next_pipe);
    }

    CUTLASS_HOST_DEVICE void advance_tile(bool same_expert) {
        reverse_k = same_expert && !reverse_k;
        if (same_expert) {
            // Walk the retained B stages backwards from the last K tile.
            smem_pipe_start = get_smem_pipe(kNumKBlocks - 1);
            smem_pipe_step = -smem_pipe_step;
        } else {
            // The next expert's K = 0 was prefetched into the first stage we freed.
            smem_pipe_start = get_smem_pipe(kNumKBlocks - kNumPrefetchStages);
        }
    }
};

} // namespace deep_gemm
