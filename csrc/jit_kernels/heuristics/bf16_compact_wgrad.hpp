#pragma once

namespace deep_gemm {

struct CompactWgradTile {
    int m, n, k, stages, ctas_per_cu;
};

inline CompactWgradTile select_compact_wgrad_tile(int m, int n, bool accumulate) {
    if (accumulate) {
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
