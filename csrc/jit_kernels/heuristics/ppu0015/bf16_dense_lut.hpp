#pragma once

#include <iterator>

namespace deep_gemm_bf16_common::dense_lut {

// Direct uses an (M, N) grid. Swizzled keeps the scheduler's 1D order with one tile per CTA.
enum Option {
    SingleWave = 1, GroupM1 = 2, Direct = 4, VectorD = 8,
    AdaptiveMemory = 16, ParallelLoads = 32, BFirst = 64, Swizzled = 128,
};

struct Tile {
    int bm, bn, bk, wm, wn, stages;
    int options = 0;
};

struct Entry {
    int m, n, k;
    Tile tile;
};

// The packed NT fallback also serves other BF16 variants. These measurements
// apply only to a ZW-M890P running with its full 39-CU budget.
inline constexpr Entry nt_m890p[] = {
    {32, 7168, 12288, {32, 192, 64, 16, 32, 6}},
    {32, 7168, 8192,  {32, 192, 64, 32, 16, 6}},
    {64, 7168, 8192,  {64, 192, 64, 32, 32, 7}},
    {64, 12288, 1536, {64, 320, 64, 64, 32, 4}},
};

// Exact exceptions for Qwen4 Dense. The external NT table has priority.
inline constexpr Entry nt[] = {
    {8192, 640, 2048, {256, 320, 64, 64, 80, 3, AdaptiveMemory}},
};

inline constexpr Entry nn[] = {
    {4096, 8192, 256, {320, 256, 64, 80, 64, 3, VectorD}},
    {8192, 8192, 256, {320, 256, 64, 80, 64, 3, VectorD}},
};

// TN entries also serve aligned FP32 accumulation.
inline constexpr Entry tn[] = {
    {2048, 512, 4096, {128, 256, 64, 64, 64, 4, SingleWave}},
    {2048, 512, 8192, {128, 256, 64, 64, 64, 4, SingleWave}},
};

static_assert(std::size(nt_m890p) + std::size(nt) < 10 && std::size(nn) < 10 && std::size(tn) < 10);

template <std::size_t N>
inline const Tile* find(const Entry (&table)[N], int m, int n, int k) {
    for (const auto& e : table)
        if (e.m == m && e.n == n && e.k == k) return &e.tile;
    return nullptr;
}

} // namespace deep_gemm_bf16_common::dense_lut
