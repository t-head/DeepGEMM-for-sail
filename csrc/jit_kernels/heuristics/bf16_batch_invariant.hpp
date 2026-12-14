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
    // Keep the adaptive output grid and per-warp K depth. When the planner
    // would split K, stream those slices through one FP32 accumulator instead.
    // Shrinking BK to WK also avoids increasing unroll or shared memory.
    auto [sms, bm, bn, bk, wm, wn, wk, stages] =
        deep_gemm_adaptive::get_adaptive_configs(m, n, k, num_sms);
    return {sms, bm, bn, wk, wm, wn, wk, stages};
}

} // namespace deep_gemm_bf16_common
