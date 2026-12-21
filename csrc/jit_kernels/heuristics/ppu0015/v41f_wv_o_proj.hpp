#pragma once

#include <algorithm>
#include <tuple>

namespace deep_gemm::v41f_projection {

struct Tile {
    int m, n, k, warp_m, warp_n, stages;

    auto key() const { return std::make_tuple(m, n, k, warp_m, warp_n, stages); }
    int smem() const { return (m + n) * k * stages; }
    int threads() const { return 32 * (m / warp_m) * (n / warp_n); }
    bool extra_weight_stage() const { return m == 192 && n == 512 && stages == 2; }
};

struct OColumnTile {
    // A zero stride spaces the wider tiles across the full wave.
    int n = 0, warp_m = 0, warp_n = 0, stride = 1;
    int block_m = 0;
    bool at_end = false;
    bool single_row = false;
};

enum class OSchedule { Standard, RegisterPrefetch, Staggered, OverlapRows, SplitRows };

struct ProjectionPlan {
    Tile wv, o;
    OColumnTile o_wide;
    int threads, smem, tile_count, wv_group_rows, o_group_rows;
    bool tuned;
    bool split_wv_tail, split_o_tail;
    int prefetch_mask;
    bool row_fringe, group_o_columns;
    int quant_row_threads;
    bool packed_amax;
    bool register_wv;
    OSchedule o_schedule;
    int fixed_rows;
};

inline ProjectionPlan select_plan(int m, int cus, bool enable_tuning) {
    const bool full_o_wave = cus == 39;
    const bool tuned = enable_tuning && full_o_wave;
    // Use one Wv row tile to read each group of weights once.
    const bool single_wv_row_tile = full_o_wave && m > 128 && m <= 192;
    // Three 192-row tiles cover this range in both GEMMs.
    const bool compact_tail = m > 512 && m <= 3 * 192;
    const Tile rows192{192, 256, 128, 48, 64, 3};
    const Tile rows224{224, 256, 128, 112, 32, 4};
    const Tile rows256{256, 256, 128, 64, 64, 4};
    const Tile wv512{512, 128, 128, 64, 64, 3};
    const Tile o144{512, 144, 128, 32, 144, 3};
    const bool grouped_wv = m > 384 && m <= 512;
    const bool prefetch_both = m > 1536;
    const bool extended = m > 4160;
    const bool large_group = m > 4352;
    const bool row_fringe = m > 2048 && m <= 2176;
    const bool o_192rows = tuned && m > 2176 && m <= 2304;
    const bool group_o_columns = tuned && m > 3888 && m <= 3936;
    const bool wide_o_group = tuned && m >= 8064 && m <= 8448;
    const bool extended_quant = enable_tuning && extended;
    const bool packed_amax = extended_quant ||
        (full_o_wave && ((m >= 480 && m <= 512) || (m >= 4032 && m <= 4096)));
    // With enough rows, a full warp per row improves the quantization
    // phase on the 512-thread tiles that split the Wv tail.
    const bool warp_quant = packed_amax || wide_o_group ||
        (full_o_wave && ((m >= 960 && m <= 1024) || (m >= 4032 && m <= 4096)));
    // Eight quantization rows per CTA cover this M range in one pass.
    // Wide extended tiles quantize one row per warp with packed BF16 amax.
    const int quant_row_threads = extended_quant ? 32 : (single_wv_row_tile ? 64 : (warp_quant ? 32 : 128));
    const bool split_o_tail = (m > 1280 && m <= 1344) ||
                              (m > 1792 && !row_fringe && !o_192rows && !group_o_columns);
    const bool split_wv_tail = (m > 768 && m <= 1024) || (full_o_wave && m > 512 && m <= 768) ||
                               (m > 1792 && (m <= 4096 || extended) && !row_fringe);
    const bool reuse_weight = compact_tail || prefetch_both;
    constexpr int kPrefetchWv = 1;
    constexpr int kPrefetchO = 2;
    const int prefetch_mask = prefetch_both ? kPrefetchWv | kPrefetchO : (grouped_wv ? kPrefetchWv : 0);
    struct Tiles {
        Tile wv, o;
        OColumnTile o_wide{};
        OSchedule schedule = OSchedule::Standard;
        int fixed_rows = 0;
    };
    auto [wv, o, o_wide, schedule, fixed_rows] = [&]() -> Tiles {
        if (m <= 8) {
            const Tile tiny{16, 64, 128, 16, 16, 4};
            return {tiny, tiny};
        }
        if (m <= 16) {
            const Tile narrow{16, 128, 128, 16, 32, 5};
            return {narrow, narrow};
        }
        if (m <= 64) {
            const Tile wv = m <= 32 ? Tile{32, 256, 128, 16, 128, full_o_wave ? 6 : 3}
                                   : Tile{64, 256, 128, 32, 64, full_o_wave ? 4 : 3};
            return {wv, {wv.m, 128, 128, 32, 32, full_o_wave ? 4 : 5},
                    full_o_wave ? OColumnTile{160, 16, 80, 9} : OColumnTile{}};
        }
        if (m <= 128) {
            if (full_o_wave) {
                const int rows = m <= 96 ? 96 : 128;
                return {{rows, 256, 128, 32, 64, rows == 96 ? 5 : 4},
                        {rows, 128, 128, 32, 32, 4}, {144, 32, 48, 0}};
            }
            return {{128, 256, 128, 64, 64, 5}, {128, 160, 128, 32, 80, 6}};
        }
        if (compact_tail)
            return {rows192, rows192};
        if (single_wv_row_tile) {
            if (m <= 160)
                return {{160, 256, 128, 80, 32, 4}, {160, 128, 128, 80, 16, 4}, {144, 32, 48, 4}};
            return {{192, 256, 128, 48, 64, 4}, {192, 160, 128, 48, 80, 5}};
        }
        if (m <= 192)
            return {{128, 512, 128, 64, 64, 3}, {192, 192, 128, 48, 48, 4}};
        if (m <= 256) {
            if (full_o_wave && m <= 224) {
                const bool exact = tuned && m == 224;
                // The 240-row O tile uses 15 warps with 48x48 output tiles.
                return {rows224, {224, 128, 128, 32, 64, 4}, {144, 48, 48, 0, 240, true},
                        exact ? OSchedule::RegisterPrefetch : OSchedule::Standard, exact ? 224 : 0};
            }
            if (tuned && m == 256)
                return {{256, 256, 128, 32, 128, 4}, {256, 128, 128, 32, 64, 4},
                        {144, 48, 48, 0, 256, true}, OSchedule::RegisterPrefetch};
            return {rows256, {256, 160, 128, 32, 80, 4}};
        }
        if (m <= 320) {
            const Tile rows320{320, 256, 128, 80, 64, 3};
            if (full_o_wave)
                return {rows320, {320, 128, 128, 80, 32, 4}, {144, 64, 48, 4}};
            return {rows320, rows320};
        }
        if (m <= 384) {
            const Tile wv{192, 512, 128, 48, 128, 2};
            if (tuned && m == 384)
                return {wv, {384, 128, 128, 48, 64, 3}, {144, 48, 80, 0, 0, true}, OSchedule::Staggered};
            return {wv, {192, 320, 128, 48, 80, 3}};
        }
        if (m <= 512) {
            const Tile wv{256, 256, 128, 128, 32, 3};
            if (full_o_wave && m <= 448)
                return {rows224, {448, 128, 128, 32, 128, 3}, {144, 32, 144},
                        OSchedule::OverlapRows, tuned && m == 448 ? 448 : 0};
            if (tuned && m == 512)
                return {wv, {256, 256, 128, 64, 64, 3}, {272, 64, 80}, OSchedule::SplitRows};
            if (full_o_wave)
                return {wv, {512, 128, 128, 32, 128, 3}, {144, 32, 144, 0}};
            return {wv, o144};
        }
        // Trade a partial N tile for fewer O waves.
        if (m <= 768)
            return {{384, 128, 128, 64, 32, 3}, {192, 288, 128, 48, 48, 3}};
        if (m <= 1024) {
            if (full_o_wave)
                return {wv512, {512, 128, 128, 32, 128, 3}, {144, 32, 144}};
            return {wv512, o144};
        }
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
    o_wide.single_row = o_wide.n != 0 && m <= o.m;
    const int group_rows = large_group ? 16 : 8;
    const int wv_tiles = (m + wv.m - 1) / wv.m * 8192 / wv.n;
    // One CTA per CU suffices for all Wv producers to keep their tile live.
    // At M=384 each 192-row tile has its own 16 column producers.
    const bool register_wv = tuned && m >= 17 && (m <= 256 || schedule == OSchedule::Staggered) && wv_tiles <= cus &&
        (wv.n == 256 || wv.n == 512) && !split_wv_tail && !row_fringe && !(prefetch_mask & kPrefetchWv);
    const int o_columns = o_wide.n != 0 ? 39 : group_o_columns ? 17 : (5120 + o.n - 1) / o.n;
    const int o_tiles = schedule == OSchedule::SplitRows ? 39 : (m + o.m - 1) / o.m * o_columns;
    const int grid_tiles = schedule == OSchedule::OverlapRows ? 39 : std::max(wv_tiles, o_tiles);
    const int wide_o_m = o_wide.block_m != 0 ? o_wide.block_m : o.m;
    const int o_smem = std::max(o.m + o.n, wide_o_m + o_wide.n) * o.k * o.stages;
    // The 192x512 Wv tile can reserve a third B stage alongside two A stages.
    const int wv_smem = wv.smem() + (wv.extra_weight_stage() ? wv.n * wv.k : 0);
    return {wv, o, o_wide, wv.threads(), std::max(wv_smem, o_smem), grid_tiles,
            (reuse_weight || grouped_wv) ? group_rows : 1,
            wide_o_group ? 39 : (reuse_weight ? group_rows : 2),
            tuned, split_wv_tail, split_o_tail, prefetch_mask,
            row_fringe, group_o_columns, quant_row_threads, packed_amax || single_wv_row_tile,
            register_wv, schedule, fixed_rows};
}

} // namespace deep_gemm::v41f_projection
