#pragma once

#include <cstdint>
#include <deep_gemm/common/k_grouped_bf16_nopad_args.cuh>

namespace deep_gemm {

struct KGroupedNopadWgradTile {
    int m, n, k, stages, ctas_per_cu;
};

inline bool use_k_grouped_nopad_packed_wgrad(int m, int n, int groups, int k_capacity) {
    // Two CTA slots per CU help the tall grid with a 128-column remainder.
    // Limit the four-stage pipeline to long reductions with enough experts.
    return m % 256 == 0 && n >= 512 && n <= 1152 && n % 256 == 128 && m >= 3LL * n &&
           groups >= 16 && k_capacity >= int64_t{kPackedWgradMinRowsPerExpert} * groups;
}

inline bool use_short_indirect_wgrad(int m, int n, int groups, int k_capacity) {
    // For a few 64-row panels the smaller ring leaves room for a second CTA.
    // Capacity is a dispatch hint; the device prefix still bounds each reduction.
    return groups >= 16 && m >= 1024 && n >= 512 && m % 256 == 0 && n % 128 == 0 &&
           k_capacity >= 128LL * groups && k_capacity < 384LL * groups;
}

inline KGroupedNopadWgradTile select_k_grouped_nopad_wgrad_tile(int m, int n, bool indirect, bool tall) {
    if (tall)
        return {256, 128, 32, 4, 2};
    if (indirect) {
        if (m % 256 == 0 && n % 256 == 0)
            return {256, 256, 64, 3, 1};
        if (m % 256 == 0 && n % 128 == 0)
            return {256, 128, 64, 3, 1};
        return {64, 64, 32, 3, 1};
    }
    if (m % 512 == 0 && n % 256 != 0)
        return {512, 64, 32, 3, 2};
    if (m >= 768 && m < 2048 && m % 192 == 0 && n % 256 == 0)
        return {192, 256, 32, 3, 2};
    if (m % 256 == 0 && n % 256 == 0)
        return {256, 256, 64, 3, 1};
    return {64, 64, 32, 3, 1};
}

}  // namespace deep_gemm
