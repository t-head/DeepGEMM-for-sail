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

enum class OSchedule { Standard, RegisterPrefetch, Staggered, OverlapRows, SplitRows, Prefill };

struct ProjectionPlan {
    Tile wv, o;
    OColumnTile o_wide;
    int threads, smem, tile_count, wv_group_rows, o_group_rows;
    bool tuned;
    bool split_wv_tail, split_o_tail;
    int prefetch_mask;
    bool row_fringe;
    int quant_row_threads;
    bool packed_amax;
    bool register_wv;
    OSchedule o_schedule;
    int fixed_rows;

    // Key the JIT by the bounds it can elide, without specializing on every M.
    int prefill_alignment(int m) const {
        if (o_schedule != OSchedule::Prefill)
            return 0;
        const int group = o_group_rows * o.m;
        return m % group == 0 ? group : m % wv.m == 0 ? wv.m : 1;
    }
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
    constexpr int kPrefetchWv = 1;
    constexpr int kPrefetchO = 2;
    // The fixed 4K plan below uses mixed-width O tiles. All other long
    // inputs share the four-stage pipeline, including a partial last tile.
    if (tuned && m > 2048 && m != 4096) {
        return {rows256, rows256, {}, rows256.threads(), rows256.smem(), cus, 2, 16, true, true, true,
                kPrefetchWv | kPrefetchO, false, 32, true, false, OSchedule::Prefill, 0};
    }
    const Tile wv512{512, 128, 128, 64, 64, 3};
    const Tile o144{512, 144, 128, 32, 144, 3};
    const bool grouped_wv = m > 384 && m <= 512;
    // Group Wv tiles in pairs along M to reuse weight panels.
    // O covers two row tiles, each with a full wave of 39 CTAs.
    const bool two_o_waves = tuned && m > 768 && m <= 1024;
    // The register path processes complete 256-row Wv slabs in sequence.
    const bool register_slabs = tuned && (m == 512 || m == 1024);
    const bool prefetch_both = m > 1536;
    const bool extended = m > 4160;
    const bool large_group = m > 4352;
    const bool row_fringe = m > 2048 && m <= 2176;
    const bool packed_tail = tuned && m > 1600 && m <= 1792;
    const bool packed_amax = two_o_waves || packed_tail || (enable_tuning && m > 8192) ||
                             (full_o_wave && m >= 480 && m <= 512);
    // With enough rows, a full warp per row improves the quantization
    // phase on the 512-thread tiles that split the Wv tail.
    const bool warp_quant = packed_amax ||
        (full_o_wave && ((m >= 960 && m <= 1024) || (m >= 4032 && m <= 4096)));
    // Eight quantization rows per CTA cover this M range in one pass.
    const int quant_row_threads = single_wv_row_tile ? 64 : (warp_quant ? 32 : 128);
    const bool split_o_tail = (m > 1280 && m <= 1344) || (m > 1792 && !row_fringe);
    const bool split_wv_tail = (m > 768 && m <= 1024 && !register_slabs) || (full_o_wave && m > 512 && m <= 768) ||
                               (m > 1792 && (m <= 4096 || extended) && !row_fringe);
    const bool reuse_weight = compact_tail || prefetch_both;
    const bool prefetch_wv = (grouped_wv || two_o_waves) && !register_slabs;
    const int prefetch_mask = ((prefetch_wv || prefetch_both) ? kPrefetchWv : 0) |
                              ((prefetch_both && !packed_tail) ? kPrefetchO : 0);
    struct Tiles {
        Tile wv, o;
        OColumnTile o_wide{};
        OSchedule schedule = OSchedule::Standard;
        int fixed_rows = 0;
    };
    const Tile rows320{320, 256, 128, 80, 64, 3};
    const Tile o320rows{320, 128, 128, 80, 32, 4};
    const Tile o384rows{384, 128, 128, 48, 64, 3};
    // For multiple O waves, keep all 39 CUs busy with a mix of 128 and
    // 144 columns. Pick the row extent to avoid an almost empty last wave.
    const bool use320 = (m > 512 && m <= 640) || (m > 1152 && m <= 1280) || (m > 1536 && m <= 1600);
    const bool use384 = (m > 640 && m <= 768) || (m > 1024 && m <= 1152) || (m > 1792 && m <= 1920);
    const bool use512 = (m > 1280 && m <= 1536) || (m > 1920 && m <= 2048) || m == 4096;
    const bool multi_wave = tuned && (use320 || use384 || use512);
    auto [wv, o, o_wide, schedule, fixed_rows] = [&]() -> Tiles {
        if (multi_wave) {
            if (use320)
                return {compact_tail ? Tile{192, 256, 128, 48, 64, 4} : rows320, o320rows, {144, 64, 48, 4}};
            if (use384) {
                const Tile wv = m > 1024 && m <= 1152 ? Tile{192, 256, 128, 48, 64, 4} : rows256;
                return {wv, o384rows, {144, 48, 80, 4}, OSchedule::Staggered};
            }
            return {m <= 1344 ? rows224 : rows256, {512, 128, 128, 32, 128, 3}, {144, 32, 144},
                    m == 4096 ? OSchedule::Prefill : OSchedule::Standard, (m == 2048 || m == 4096) ? m : 0};
        }
        if (m <= 8) {
            const Tile tiny{16, 64, 128, 16, 16, 4};
            return {tiny, tiny};
        }
        if (m <= 16) {
            const Tile narrow{16, 128, 128, 16, 32, 5};
            return {narrow, narrow};
        }
        if (tuned && m == 32) {
            // The short tiles can double the warp count and keep eight O stages resident.
            return {{m, 256, 128, 16, 64, 5}, {m, 128, 128, 16, 32, 8}, {144, 16, 48}};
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
            if (tuned && m <= 160)
                return {{160, 256, 128, 80, 32, 4}, {160, 128, 128, 32, 64, 4}, {144, 32, 48}};
            if (tuned) {
                const Tile wv = m == 192 ? Tile{192, 256, 128, 96, 32, 4} : Tile{192, 256, 128, 48, 64, 4};
                return {wv, {192, 128, 128, 48, 32, 4}, {144, 48, 48}};
            }
            if (m <= 160)
                return {{160, 256, 128, 80, 32, 4}, {160, 128, 128, 80, 16, 4}, {144, 32, 48, 4}};
            return {{192, 256, 128, 48, 64, 4}, {192, 160, 128, 48, 80, 5}};
        }
        if (m <= 192)
            return {{128, 512, 128, 64, 64, 3}, {192, 192, 128, 48, 48, 4}};
        if (m <= 256) {
            if (full_o_wave && m <= 224)
                return {rows224, {224, 128, 128, 32, 64, 4}, {144, 48, 48, 0, 240, true}};
            if (tuned)
                return {rows256, {256, 128, 128, 32, 64, 4}, {144, 48, 48}};
            return {rows256, {256, 160, 128, 32, 80, 4}};
        }
        if (m <= 320) {
            if (full_o_wave)
                return {rows320, o320rows, {144, 64, 48, 4}};
            return {rows320, rows320};
        }
        if (m <= 384) {
            const Tile wv{192, 512, 128, 48, 128, 2};
            if (tuned)
                return {wv, o384rows, {144, 48, 80, 0, 0, true}, OSchedule::Staggered, m == 384 ? m : 0};
            return {wv, {192, 320, 128, 48, 80, 3}};
        }
        if (m <= 512) {
            const Tile wv{256, 256, 128, 128, 32, 3};
            if (full_o_wave && m <= 448)
                return {rows224, {448, 128, 128, 32, 128, 3}, {144, 32, 144},
                        OSchedule::OverlapRows, tuned && m == 448 ? 448 : 0};
            if (register_slabs)
                return {rows256, {256, 256, 128, 64, 64, 3}, {}, OSchedule::SplitRows, 512};
            if (tuned)
                return {rows256, {256, 256, 128, 64, 64, 3}, {272, 64, 80}, OSchedule::SplitRows};
            if (full_o_wave)
                return {wv, {512, 128, 128, 32, 128, 3}, {144, 32, 144, 0}};
            return {wv, o144};
        }
        // Trade a partial N tile for fewer O waves.
        if (m <= 768)
            return {{384, 128, 128, 64, 32, 3}, {192, 288, 128, 48, 48, 3}};
        if (m <= 1024) {
            if (two_o_waves && m <= 896) {
                const int rows = m <= 832 ? 416 : 448;
                return {rows224, {rows, 128, 128, 32, 128, 3}, {144, 32, 144}};
            }
            if (full_o_wave)
                return {two_o_waves ? rows256 : wv512, {512, 128, 128, 32, 128, 3}, {144, 32, 144}};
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
        if (extended) {
            const Tile wv_shallow = large_group ? Tile{256, 256, 128, 128, 32, 3}
                                               : Tile{256, 256, 128, 64, 64, 3};
            return {wv_shallow, o320};
        }
        if (m > 2816 && m <= 4096)
            return {{256, 256, 128, 64, 64, 3}, o320};
        return {rows256, rows256};
    }();
    // At 64 and 128 rows the standard register path avoids O prefetch regressions on M890P2.
    if (tuned && m >= 32 && m <= 320 && m != 64 && m != 128) {
        // Prefetch O weights while the matching Wv producers reduce their maxima.
        schedule = OSchedule::RegisterPrefetch;
        o_wide.block_m = wv.m == 224 ? 240 : wv.m;
        o_wide.at_end = true;
        o_wide.stride = 0;
        fixed_rows = m == wv.m ? m : 0;
    }
    o_wide.single_row = o_wide.n != 0 && m <= o.m;
    const int group_rows = large_group ? 16 : 8;
    const int wv_tiles = (m + wv.m - 1) / wv.m * 8192 / wv.n;
    // One CTA per CU suffices for all Wv producers to keep their tile live.
    // At M=384 each 192-row tile has its own 16 column producers.
    const bool single_wave = tuned && m >= 17 && m <= 384 && wv_tiles <= cus &&
        (wv.n == 256 || wv.n == 512) && !split_wv_tail && !row_fringe && !(prefetch_mask & kPrefetchWv);
    const int o_columns = o_wide.n != 0 ? 39 : (5120 + o.n - 1) / o.n;
    const int o_tiles = schedule == OSchedule::SplitRows ? 39 : (m + o.m - 1) / o.m * o_columns;
    const int grid_tiles = register_slabs || schedule == OSchedule::OverlapRows ? 39 : std::max(wv_tiles, o_tiles);
    const int wide_o_m = o_wide.block_m != 0 ? o_wide.block_m : o.m;
    const int o_smem = std::max(o.m + o.n, wide_o_m + o_wide.n) * o.k * o.stages;
    // The 192x512 Wv tile can reserve a third B stage alongside two A stages.
    const int wv_smem = wv.smem() + (wv.extra_weight_stage() ? wv.n * wv.k : 0);
    const int smem = schedule == OSchedule::RegisterPrefetch ? 256 * 1024 : std::max(wv_smem, o_smem);
    if (multi_wave) {
        const int tail = wv_tiles % cus;
        // The fixed 2K and 4K plans use idle tail CTAs to quantize completed rows.
        const bool split_tail = fixed_rows == 0 && tail > 0 && tail * 2 <= cus;
        return {wv, o, o_wide, wv.threads(), smem, cus, 8, 2, true, split_tail, false,
                kPrefetchWv, false, m > 576 && m <= 768 ? 64 : 32, true, false, schedule, fixed_rows};
    }
    const bool split_rows = schedule == OSchedule::SplitRows;
    return {wv, o, o_wide, wv.threads(), smem, grid_tiles,
            two_o_waves ? 2 : (reuse_weight || grouped_wv) ? group_rows : 1,
            reuse_weight ? group_rows : 2,
            tuned, split_wv_tail, split_o_tail, prefetch_mask,
            row_fringe, split_rows ? 32 : quant_row_threads, packed_amax || single_wv_row_tile || split_rows,
            single_wave || register_slabs, schedule, fixed_rows};
}

} // namespace deep_gemm::v41f_projection
