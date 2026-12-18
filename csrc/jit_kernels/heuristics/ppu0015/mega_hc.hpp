#pragma once

#include <algorithm>
#include <utility>
#include <vector>
#include "../../../utils/math.hpp"

namespace deep_gemm::hc {

constexpr int kMaxDecodeRows = 64;
constexpr int kMaxDecodeRows2560 = 128;

inline int decode_rows(int m) {
    return m <= 16 ? 16 : m <= 32 ? 32 : m <= kMaxDecodeRows ? 64 : 128;
}

struct Chunk {
    int rows, tile;
};

struct Plan {
    int splits;
    bool stagger;   // Start Up early in decode or stagger Mix loads in prefill.
    bool pipeline;  // Enable the decode pipeline and warp-per-row reduction when supported.
    std::vector<Chunk> chunks;  // Empty for cooperative decode.
    int up_rows = 256;
    bool pair_up_rows = false;
    int branches_per_group = 1;  // Number of residual branches sharing an input load.
    int norm_warps = 0;
    int norm_branches = 0;
    bool cache_norm = false;  // Use global-cache stores in Norm.
    int rows = 0;  // Padded M for cooperative decode, actual M otherwise.
    int plane_floats = 0;
    int scratch_floats = 0;

    bool decode() const { return chunks.empty(); }
    int decode_threads() const { return pipeline && rows == 16 ? 128 : std::min(rows, 64) * 4; }
};

struct DownTile {
    int m, n, warp_m, warp_n;
};

inline DownTile down_tile(int h, int m, int tile) {
    if (h == 2048) {
        if (tile == 96 || tile == 160) return {tile, 288, 32, 96};
        // Short grids split N. Four or five row tiles cover all 260
        // columns per CTA with four 80-column warps along N.
        if (tile == 128 && m > 640) return {128, 288, 32, 96};
        if (tile == 128 && m > 384) return {128, 320, 32, 80};
        if (tile == 128) return {128, 128, 32, 64};
        return {192, 288, 48, 48};
    }
    switch (tile) {
        case 64:
        case 96: return {tile, 336, 32, 48};
        case 128: return {128, 384, 32, 96};
        case 144: return {144, 336, 48, 48};
        case 192: return {192, 192, 48, 48};
        default: return {160, 336, 32, 112};
    }
}

// Two producer waves cover 13 K slices at H2560 and 16 at H2048.
// On a partial 32-row tile the pipelined reducer assigns a warp per row.
// Stagger supplies eight reducers so that four warps cover each group.
inline Plan decode_plan(int m, int h, int sms) {
    const int two_waves = std::min(16, ceil_div(2 * sms, h / 512 + 1));
    if (h == 2048) {
        // A full tile uses the 8-group reduction instead of 16 single-row groups.
        if (m == 16) return {15, true, true, {}};
        return {two_waves, m != 32, true, {}};
    }
    // Only the full 64-row tile uses the pipelined 12-split path above 32 rows.
    if (m == kMaxDecodeRows) return {12, false, true, {}};
    if (m > 32) return {two_waves, false, false, {}};
    // Very short tiles can skip unused one-row reducers with 16 splits.
    if (m <= 6) return {16, true, true, {}};
    return {two_waves, m <= 12 || m > 16, true, {}};
}

// Minimize the longest K shard per wave, including the cost of writing and
// re-reading all FP32 partials. Do not split a saturated Down grid.
inline int down_splits(int m, int h, int sms, DownTile tile) {
    const int blocks = ceil_div(m, tile.m) * ceil_div(h / 8 + 4, tile.n);
    if (blocks >= sms) return 1;
    constexpr int step = 64;
    constexpr double flops_per_byte = 64;
    const auto cost = [&](int sk) {
        const int waves = ceil_div(blocks * sk, sms);
        const int steps = ceil_div(4 * h / step, sk);
        const double work = 2.0 * tile.m * tile.n * step * steps * waves * sms;
        const double bytes = 2.0 * sizeof(float) * m * (h / 8 + 4) * sk;
        return work + flops_per_byte * bytes;
    };
    int best = 1;
    for (int sk = 2; sk <= std::min(16, 2 * sms / blocks); ++sk)
        if (cost(sk) < cost(best)) best = sk;
    return best;
}

// Full M890 grids can overlap the next chunk's Norm with the previous Down.
// Balance the H2048 grids by mixing tile heights within the same wave count.
inline std::vector<Chunk> prefill_chunks(int m, int h, int sms) {
    if (h == 2560) {
        if (m <= 160 * sms) {
            // At the four-to-three split boundary, a narrower tile still
            // fits three splits in a single wave (e.g. 12 * 3 CTAs at M1536).
            const bool three_splits = 4 * ceil_div(m, 160) > sms && 3 * ceil_div(m, 128) <= sms;
            const int tile = m <= 384 ? 64 : (m <= 768 || three_splits) ? 128 : 160;
            return {{m, tile}};
        }
        // Launch a short leading Norm so its Down overlaps the next full wave.
        std::vector<Chunk> chunks;
        const int wave = 144 * sms;
        const int first = (m - 1) % wave + 1;
        if (first <= 96 * sms) chunks.push_back({first, 96});
        for (int i = chunks.empty() ? 0 : first; i < m; i += wave)
            chunks.push_back({std::min(wave, m - i), 144});
        return chunks;
    }
    if (m <= 192 * sms) {
        // Four or five 128-row tiles fit in a single wave with
        // 9 or 7 K splits, respectively.
        const int tile = m <= 640 ? 128 : m > 160 * sms ? 192 : 160;
        return {{m, tile}};
    }
    const int waves = ceil_div(m, 192 * sms);
    std::vector<int> tiles(waves, 160);
    if (waves == 2 && m <= 224 * sms) {
        tiles = {96, 128};
    } else if (waves == 3 && m <= 448 * sms) {
        tiles.front() = 128;
    } else {
        const int wide = ceil_div(std::max(0, m - waves * 160 * sms), 32 * sms);
        std::fill(tiles.end() - wide, tiles.end(), 192);
    }
    int height = 0;
    for (int tile : tiles) height += tile;
    const int blocks = ceil_div(m, height);
    std::vector<Chunk> chunks;
    for (int tile : tiles) {
        const int count = std::min(m, tile * blocks);
        if (count > 0) chunks.push_back({count, tile});
        m -= count;
    }
    return chunks;
}

inline Plan prefill_plan(int m, int h, int sms) {
    // Small batches favor shorter Up tiles and fewer Norm warps. Use a
    // single regular grid for reduced CU budgets, independent of capture.
    auto chunks = sms == 39 ? prefill_chunks(m, h, sms) : std::vector<Chunk>{{m, 160}};
    const int sk = chunks.size() > 1 ? 1 : down_splits(m, h, sms, down_tile(h, m, chunks[0].tile));
    // At H2048 an odd number of 128-row tiles can avoid a half-empty
    // last 256-row tile without changing the Down grid.
    const bool short_tail = h == 2048 && sms == 39 && m <= 640 && ceil_div(m, 128) % 2 == 1;
    const int up_rows = m <= 128 || (h == 2560 && m <= 512) || short_tail ? 128 : 256;
    Plan plan{sk, h == 2560 || m > 128, false, std::move(chunks), up_rows};
    if (h == 2048) {
        // Adjacent Up CTAs can share a weight panel across the two row tiles.
        plan.pair_up_rows = plan.chunks.front().tile == 128 && m > 384 && m <= 2 * up_rows;
        // With a partial fifth Up tile, load Mix together in the last MMA step.
        if (up_rows == 128 && m > 512 && m % up_rows != 0) plan.stagger = false;
        plan.branches_per_group = 2;
        plan.norm_warps = 8;
        plan.norm_branches = 4;
    } else {
        const int warps_per_branch = m > 128 && m <= 256 ? 2 : m <= 1536 ? 4 : 3;
        plan.norm_branches = warps_per_branch == 3 ? 2 : 1;
        plan.norm_warps = warps_per_branch * plan.norm_branches;
    }
    return plan;
}

inline Plan select_mega_hc_plan(int m, int h, int sms) {
    // Keep staged execution available for reduced SM budgets above 64 rows.
    const bool wide_decode = h == 2560 && sms == 39 && m <= kMaxDecodeRows2560;
    auto plan = m <= kMaxDecodeRows || wide_decode ? decode_plan(m, h, sms) : prefill_plan(m, h, sms);
    // On M890P, very short batches and large H2048 grids favor the original
    // stores. Keep reduced-SM plans independent of full-device tuning.
    plan.cache_norm = sms == 39 && m >= 44 && (h == 2560 || m <= 256);
    plan.rows = plan.decode() ? decode_rows(m) : m;
    const int rank = h / 8;
    // An unsplit projection fits in y until Up starts.
    if (plan.splits > 1) plan.plane_floats = plan.splits * plan.rows * (rank + 4);
    plan.scratch_floats = plan.plane_floats + m * rank / 2;
    return plan;
}

} // namespace deep_gemm::hc
