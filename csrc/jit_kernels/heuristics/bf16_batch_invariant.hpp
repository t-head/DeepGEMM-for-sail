#pragma once

#include "adaptive_tile_selector.hpp"

namespace deep_gemm_bf16_common {

inline bool supports_batch_invariant_nt_shape(int64_t n, int64_t k) {
    // Dense BF16 rows are multiples of 16 bytes, as required by the caller.
    return n > 0 && k > 0 && n % 8 == 0 && k % 8 == 0 &&
           n <= INT_MAX - 511 && k <= INT_MAX - 4096;
}

inline deep_gemm_adaptive::AdaptiveResult
select_batch_invariant_tile(int m, int n, int k, int num_sms) {
    // Every path streams K through one warp per output (BK == WK).
    auto [sms, bm, bn, bk, wm, wn, wk, stages] =
        deep_gemm_adaptive::get_adaptive_configs(m, n, k, num_sms);
    // Small M, one N wave. Keep the adaptive N tile and fill a four-stage
    // pipeline instead of using multiple K partitions. For BF16 the compact
    // tile fits 96 * 256 * 2 * 4 = 192 KiB. Larger tiles halve the K depth
    // and use at most (128 + 64) * 128 * 2 * 4 = 192 KiB.
    if (m <= 128 && n >= 512 && n <= 64 * num_sms && k >= 1024) {
        const bool compact = bm + bn <= 96;
        const int depth = compact ? 256 : 128;
        const int warp_m = compact ? 16 : 32;
        const int block_m = deep_gemm::ceil_div(bm, warp_m) * warp_m;
        // Use larger warp tiles for wide blocks, preserving BN divisibility.
        const int warp_n = block_m > 64 && bn == 64 ? 32 : 16;
        return {sms, block_m, bn, depth, warp_m, warp_n, depth, 4};
    }

    // Stream the planner's per-warp slices without changing its output grid.
    return {sms, bm, bn, wk, wm, wn, wk, stages};
}

} // namespace deep_gemm_bf16_common
