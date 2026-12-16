#pragma once

#include <algorithm>
#include <utility>
#include <vector>
#include "../../utils/math.hpp"

namespace deep_gemm::hc {

constexpr int kMaxDecodeRows = 64;

inline int decode_rows(int m) {
    return m <= 16 ? 16 : m <= 32 ? 32 : kMaxDecodeRows;
}

struct Chunk {
    int rows, tile;

    bool operator==(const Chunk& other) const {
        return rows == other.rows && tile == other.tile;
    }
};

struct Plan {
    int splits;
    bool stagger;   // Start Up early in decode or stagger Mix loads in prefill.
    bool pipeline;  // Extra decode pipeline stages on full or short tiles.
    std::vector<Chunk> chunks;  // Empty for cooperative decode.
    int up_rows = 256;
    int norm_warps = 3;
};

struct DownTile {
    int m, n, warp_m, warp_n;
};

inline DownTile down_tile(int h, int tile, bool overlap = false) {
    if (h == 2048) {
        if (tile == 96) return {96, 288, 32, 96};
        if (tile == 128 && overlap) return {128, 288, 32, 96};
        if (tile == 128) return {128, 128, 32, 64};
        if (tile == 160) return {160, 288, 32, 96};
        return {192, 288, 48, 48};
    }
    switch (tile) {
        case 64: return {64, 336, 32, 48};
        case 96: return {96, 336, 32, 48};
        case 128: return {128, 384, 32, 96};
        case 144: return {144, 336, 48, 48};
        case 192: return {192, 192, 48, 48};
        default: return {160, 336, 32, 112};
    }
}

// Mix tile heights to fit the projection into full waves. Keep the short
// normalization chunks first so the side stream can start Down sooner.
inline void add_mixed_plans(std::vector<Plan>& plans, int m, int h, int sms,
                            const std::vector<Chunk>& skip = {}) {
    // Up tuning already includes the winning Down schedule.
    const auto add = [&](std::vector<Chunk> chunks) {
        if (chunks != skip) plans.push_back({1, true, false, std::move(chunks)});
    };
    if (h == 2560) {
        const int tail = (sms / 2 * 192) / 256 * 256;
        if (tail > 0 && m > tail && m <= tail + sms * 128) {
            for (int tile : {192, 96})
                add({{m - tail, 128}, {tail, tile}});
        }
        return;
    }
    constexpr int small = 160, large = 192;
    const int waves = ceil_div(m, large * sms);
    if (waves < 2) return;
    const int wide = ceil_div(std::max(1, m - waves * small * sms), (large - small) * sms);
    if (wide >= waves) return;
    const int height = (waves - wide) * small + wide * large;
    const int blocks = ceil_div(m, height);
    const int slack = blocks * height - m;
    std::vector<Chunk> chunks;
    for (int i = 0; i < waves; ++i) {
        int tile = i < waves - wide ? small : large;
        chunks.push_back({tile * blocks, tile});
    }
    chunks.back().rows -= slack;
    add(chunks);
    // Balance the two Down grids when each fits in a single wave.
    if (waves == 2) {
        for (int a : {96, 128, 160}) {
            for (int b : {96, 128, 160}) {
                const int grid = ceil_div(m, a + b);
                if (grid > sms || (a == small && b == small)) continue;
                const int first = grid * a;
                add({{first, a}, {m - first, b}});
            }
        }
    }
    // Try shorter grids at either end of a three-wave pipeline.
    // The first Norm and the last Down have no work to overlap with.
    if (waves == 3 && wide == 1) {
        const int grid = ceil_div(m, 128 + 2 * small);
        if (grid <= sms) {
            const int mid = grid * small;
            const int short_rows = m - 2 * mid;
            add({{short_rows, 128}, {mid, small}, {mid, small}});
            add({{mid, small}, {mid, small}, {short_rows, 128}});
        }
    }
    if (wide >= 2 && blocks < sms) {
        chunks[waves - 2].rows = (2 * blocks - sms) * large - slack;
        chunks.back().rows = large * sms;
        if (chunks[waves - 2].rows > 0) add(chunks);
    }
}

// Compare Split-K choices for one Down tile. Each wave runs for the
// longest K shard. A second resident CTA shares the same SM compute units.
// Charge both the write and the reduction read of each FP32 plane.
inline double split_cost(int m, int h, int sms, DownTile tile, int blocks, int splits) {
    constexpr int kStep = 64;
    constexpr double flops_per_byte = 64;  // Approximate weight of partial traffic on PPU15.
    const int waves = ceil_div(blocks * splits, sms);
    const int steps = ceil_div(4 * h / kStep, splits);
    const double work = 2.0 * tile.m * tile.n * kStep * steps * waves * sms;
    const double bytes = 2.0 * sizeof(float) * m * (h / 8 + 4) * splits;
    return work + flops_per_byte * bytes;
}

inline std::vector<Plan> candidates(int m, int h, int sms, bool prune = false) {
    std::vector<Plan> plans;
    if (m <= kMaxDecodeRows) {
        // Each split launches one CTA per 64 Down columns and one for Gate.
        // For larger tiles, target two waves of producers alongside Up.
        const int producers = h / 8 / 64 + 1;
        const bool full = m == decode_rows(m);
        const int upper = m <= 16 ? 16 : std::min(16, ceil_div(2 * sms, producers));
        for (int sk : {12, upper}) {
            plans.push_back({sk, false, false, {}});
            plans.push_back({sk, true, false, {}});
            if (m <= 16 || full) plans.push_back({sk, true, true, {}});
            if (full) plans.push_back({sk, false, true, {}});
        }
        return plans;
    }

    const int up_rows = m <= 128 ? 128 : 256;
    const auto add_tile = [&](int tile) {
        const auto shape = down_tile(h, tile);
        const int blocks = ceil_div(m, shape.m) * ceil_div(h / 8 + 4, shape.n);
        const auto add = [&](int splits, int chunk) {
            Plan p{splits, m % 256 == 0, false, {}, up_rows};
            for (int i = 0; i < m; i += chunk)
                p.chunks.push_back({std::min(m - i, chunk), tile});
            plans.push_back(std::move(p));
        };
        // Consider both sides of a wave boundary and one extra wave.
        if (blocks < sms) {
            std::vector<int> choices;
            const int full = std::min(16, sms / blocks);
            for (int sk : {full, 1, ceil_div(sms, blocks), 2 * sms / blocks, full - 1}) {
                if (sk > 0 && sk <= 16 && std::find(choices.begin(), choices.end(), sk) == choices.end())
                    choices.push_back(sk);
            }
            // Prune only when a full wave fits at least three splits.
            // Preserve the two lowest costs, close alternatives and timing order.
            const auto cost = [&](int sk) { return split_cost(m, h, sms, shape, blocks, sk); };
            for (int sk : choices) {
                if (prune && m % up_rows == 0 && full >= 3) {
                    const double score = cost(sk);
                    const auto better = [&](int other) { return cost(other) * 1.05 < score; };
                    if (std::count_if(choices.begin(), choices.end(), better) >= 2) continue;
                }
                add(sk, m);
            }
        } else {
            add(1, m);
            if (shape.n >= h / 8 + 4 && m > tile * sms) {
                add(1, tile * sms);
                const int half = ceil_div(m, 2 * tile) * tile;
                if (half != tile * sms) add(1, half);
            }
        }
    };
    if (h == 2048) {
        for (int tile : {160, 192, 128}) add_tile(tile);
    } else {
        for (int tile : {160, 144, 128, 64}) add_tile(tile);
    }
    // A short first Norm chunk starts the Down stream earlier. Size
    // each grid for one wave and keep the full-width grids together.
    if (h == 2560 && m > 160 * sms) {
        const int waves = ceil_div(m, 144 * sms);
        const int small = m - (waves - 1) * 144 * sms;
        if (small <= 96 * sms) {
            std::vector<Chunk> chunks(waves, {144 * sms, 144});
            chunks.front() = {small, 96};
            plans.push_back({1, m % 256 == 0, false, std::move(chunks)});
        }
        if (m <= 2 * 96 * sms) {
            const int first = ceil_div(m, 2 * 96) * 96;
            for (int tile : {96, 192})
                plans.push_back({1, m % 256 == 0, false, {{first, 96}, {m - first, tile}}});
        }
    }
    add_mixed_plans(plans, m, h, sms);
    return plans;
}

// Tune the independent Up and Norm choices after selecting the Down schedule.
// Precompilation enumerates these same kernels without timing them.
inline std::vector<Plan> up_variants(const Plan& base) {
    std::vector<Plan> plans;
    for (int rows : {128, 256}) {
        for (bool stagger : {true, false}) {
            auto& p = plans.emplace_back(base);
            p.up_rows = rows;
            p.stagger = stagger;
        }
    }
    return plans;
}

inline std::vector<Plan> norm_variants(const Plan& base) {
    std::vector<Plan> plans{base};
    for (int warps : {2, 4}) plans.emplace_back(base).norm_warps = warps;
    return plans;
}

} // namespace deep_gemm::hc
