#pragma once

#include <algorithm>
#include <tuple>
#include <utility>

namespace deep_gemm::v41f_projection {

struct Tile {
    int m, n, k, warp_m, warp_n, stages;

    auto key() const { return std::make_tuple(m, n, k, warp_m, warp_n, stages); }
    int smem() const { return (m + n) * k * stages; }
    int threads() const { return 32 * (m / warp_m) * (n / warp_n); }
};

struct ProjectionPlan {
    Tile wv, o;
    int threads, smem, tile_count, wv_group_rows, o_group_rows;
    bool tuned;
    bool split_wv_tail, split_o_tail;
    int prefetch_mask;
    bool row_fringe, balance_o, group_o_columns;
    int quant_row_threads;
    bool packed_amax;
};

inline ProjectionPlan select_plan(int m, int cus, bool enable_tuning) {
    const bool full_o_wave = cus == 39;
    const bool tuned = enable_tuning && full_o_wave;
    // Use one 192-row Wv tile to read each group of weights once. Mixed
    // O column widths then keep the 39-CTA wave busy.
    const bool single_wv_row_tile = full_o_wave && m > 128 && m <= 192;
    const bool balance_o = full_o_wave &&
        ((m > 16 && m <= 64) || single_wv_row_tile || (m > 768 && m <= 1024));
    // Three 192-row tiles cover this range in both GEMMs.
    const bool compact_tail = m > 512 && m <= 3 * 192;
    const Tile rows192{192, 256, 128, 48, 64, 3};
    const Tile rows256{256, 256, 128, 64, 64, 4};
    const Tile wv512{512, 128, 128, 64, 64, 3};
    const Tile o144{512, 144, 128, 32, 144, 3};
    const bool grouped_wv = m > 384 && m <= 512;
    const bool grouped_mid = m > 1536 && m <= 2048;
    const bool grouped_high = m > 2048;
    const bool extended = m > 4160;
    const bool large_group = m > 4352;
    const bool row_fringe = m > 2048 && m <= 2176;
    const bool o_192rows = tuned && m > 2176 && m <= 2304;
    const bool group_o_columns = tuned && m > 3888 && m <= 3936;
    const bool wide_o_group = tuned && m >= 8064 && m <= 8448;
    const bool packed_amax = full_o_wave && m >= 480 && m <= 512;
    // With enough rows, a full warp per row improves the quantization
    // phase on the 512-thread tiles that split the Wv tail.
    const bool warp_quant = packed_amax || wide_o_group ||
        (full_o_wave && ((m >= 960 && m <= 1024) || (m >= 4032 && m <= 4096)));
    // Eight quantization rows per CTA cover this M range in one pass.
    const int quant_row_threads = single_wv_row_tile ? 64 : (warp_quant ? 32 : 128);
    const bool split_o_tail = (m > 1280 && m <= 1344) ||
                              (m > 1792 && !row_fringe && !o_192rows && !group_o_columns);
    const bool split_wv_tail = (m > 768 && m <= 1024) ||
                               (m > 1792 && (m <= 4096 || extended) && !row_fringe);
    const bool reuse_weight = compact_tail || grouped_mid || grouped_high;
    constexpr int kPrefetchWv = 1;
    constexpr int kPrefetchO = 2;
    const int prefetch_mask = (grouped_mid || grouped_high ? kPrefetchWv | kPrefetchO : 0) |
                              (grouped_wv ? kPrefetchWv : 0);
    const auto [wv, o] = [&]() -> std::pair<Tile, Tile> {
        if (m <= 8) {
            const Tile tiny{16, 64, 128, 16, 16, 4};
            return {tiny, tiny};
        }
        if (m <= 16) {
            const Tile narrow{16, 128, 128, 16, 32, 5};
            return {narrow, narrow};
        }
        if (m <= 32)
            return {{32, 256, 128, 16, 128, balance_o ? 6 : 3}, {32, 128, 128, 32, 32, balance_o ? 4 : 5}};
        if (m <= 64)
            return {{64, 256, 128, 32, 64, balance_o ? 4 : 3}, {64, 128, 128, 32, 32, balance_o ? 4 : 5}};
        if (m <= 128) {
            const Tile wv128 = full_o_wave ? Tile{128, 256, 128, 32, 64, 4}
                                          : Tile{128, 256, 128, 64, 64, 5};
            return {wv128, {128, 160, 128, 32, 80, 6}};
        }
        if (compact_tail)
            return {rows192, rows192};
        if (single_wv_row_tile)
            return {{192, 256, 128, 48, 64, 4}, {192, 128, 128, 48, 32, 4}};
        if (m <= 192)
            return {{128, 512, 128, 64, 64, 3}, {192, 192, 128, 48, 48, 4}};
        if (m <= 256)
            return {rows256, {256, 160, 128, 32, 80, 4}};
        if (m <= 320) {
            const Tile rows320{320, 256, 128, 80, 64, 3};
            return {rows320, rows320};
        }
        if (m <= 384)
            return {{192, 512, 128, 48, 128, 2}, {192, 320, 128, 48, 80, 3}};
        if (m <= 512)
            return {{256, 256, 128, 128, 32, 3}, o144};
        // Trade a partial N tile for fewer O waves.
        if (m <= 768)
            return {{384, 128, 128, 64, 32, 3}, {192, 288, 128, 48, 48, 3}};
        if (m <= 1024)
            return {wv512, o144};
        if (m <= 1152)
            return {{384, 128, 128, 96, 32, 3}, {320, 192, 128, 80, 48, 3}};
        if (m <= 1344) {
            const Tile wv448{448, 128, 128, 112, 32, 3};
            if (m <= 1280)
                return {wv448, {320, 192, 128, 80, 48, 3}};
            return {wv448, {256, 320, 128, 64, 80, 3}};
        }
        if (m <= 1536)
            return {wv512, {384, 192, 128, 96, 48, 3}};
        const Tile o320{256, 320, 128, 64, 80, 3};
        if (m <= 2048)
            return {rows256, o320};
        if (row_fringe || (m > 4096 && m <= 4160))
            return {{320, 256, 128, 80, 64, 3}, o320};
        if (o_192rows)
            return {rows256, {192, 320, 128, 48, 80, 3}};
        if (tuned && m > 2304 && m <= 2560)
            return {rows256, o320};
        if (extended) {
            const Tile wv_shallow = large_group ? Tile{256, 256, 128, 128, 32, 3}
                                               : Tile{256, 256, 128, 64, 64, 3};
            return {wv_shallow, o320};
        }
        if (m > 2816 && m <= 4096) {
            const Tile wv_shallow = tuned && m > 3584 && m <= 3840
                ? Tile{256, 256, 128, 128, 32, 3}
                : Tile{256, 256, 128, 64, 64, 3};
            return {wv_shallow, o320};
        }
        return {rows256, rows256};
    }();
    const int group_rows = large_group ? 16 : 8;
    const int wv_tiles = (m + wv.m - 1) / wv.m * 8192 / wv.n;
    const int o_columns = balance_o ? 39 : group_o_columns ? 17 : (5120 + o.n - 1) / o.n;
    const int o_tiles = (m + o.m - 1) / o.m * o_columns;
    return {wv, o, wv.threads(), std::max(wv.smem(), o.smem()), std::max(wv_tiles, o_tiles),
            (reuse_weight || grouped_wv) ? group_rows : 1,
            wide_o_group ? 39 : (reuse_weight ? group_rows : 2),
            tuned, split_wv_tail, split_o_tail, prefetch_mask,
            row_fringe, balance_o, group_o_columns, quant_row_threads, packed_amax || single_wv_row_tile};
}

} // namespace deep_gemm::v41f_projection
