#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <tuple>

#include "../ppu0010/common_int8.hpp"
#include "../ppu0010/gemm_int8_lut.hpp"

namespace deep_gemm_fp8_cf {

struct Fp8CuteFreeConfig {
    int block_m = 32, block_n = 32, block_k = 128;
    int warp_m = 16, warp_n = 16;
    int num_stages = 4, b_cache_policy = 3;
    bool nonpersistent = true;
    int min_occ = 1, grid_x = 1, smem_bytes = 0;
    int warps_k = 1;

    int num_warps() const { return (block_m / warp_m) * (block_n / warp_n) * warps_k; }
};

constexpr int kSmemPerCu = 256 * 1024;
inline int cf_ceil_div(int a, int b) { return (a + b - 1) / b; }
inline int cf_clamped_stages(int stages, int k, int bk) { return std::min(stages, std::max(2, cf_ceil_div(k, bk))); }
inline int cf_smem_occ(int smem_bytes) { return std::max(1, kSmemPerCu / smem_bytes); }

// Validate and finalize SMEM, occupancy, restricted-SM safety, and launch grid.
inline std::optional<Fp8CuteFreeConfig> make_fp8_cute_free_config(
    int bm, int bn, int bk, int wm, int wn, int stages,
    int m, int n, int k, int groups, int num_sms, int physical_sms, bool nonpersistent = true, int warps_k = 1) {
    // A plain dense CTA issues one last zero-padded AIU load for a partial K tile.
    if (bk <= 0 || k <= 0 || (k % bk && (groups != 1 || warps_k != 1 || k % 16)))
        return std::nullopt;
    // Nonpersistent dense CTAs index N only. Multiple M tiles need the scheduler.
    if (groups == 1 && m > bm) nonpersistent = false;
    // Retain the compact fallback for small M or too few full tiles to fill the ring.
    if (!nonpersistent && k % bk && (m <= 128 || bk != 128 || k < stages * bk)) return std::nullopt;
    const int clamped_stages = cf_clamped_stages(stages, k, bk);
    const int smem_bytes = clamped_stages * (bm + bn) * bk;
    if (smem_bytes <= 0 || smem_bytes > kSmemPerCu) return std::nullopt;

    const int blocks_per_cu = cf_smem_occ(smem_bytes);
    const int tiles_m = cf_ceil_div(m, bm), tiles_n = cf_ceil_div(n, bn);
    const int64_t total_tiles_64 = static_cast<int64_t>(groups) * tiles_m * tiles_n;
    if (total_tiles_64 <= 0 || total_tiles_64 > std::numeric_limits<int>::max()) return std::nullopt;
    const int total_tiles = static_cast<int>(total_tiles_64);

    // Restricted-SM guardrail: switch to persistent scheduling whenever tiles exceed SM budget.
    if (num_sms > 0 && num_sms < physical_sms && total_tiles > num_sms) nonpersistent = false;
    // Each group needs whole MMA pairs. All but the first store FP32 partials in the drained ring.
    if (warps_k != 1 && ((warps_k != 2 && warps_k != 4) || bk % (64 * warps_k) ||
                         groups != 1 || !nonpersistent || tiles_m != 1 ||
                         (warps_k - 1) * bm * bn * sizeof(float) > smem_bytes))
        return std::nullopt;

    // Stream B on single-row decode panels that stage channel scales in shared memory.
    const bool stream_b = groups == 1 && nonpersistent && bm == wm &&
        bn >= 320 && bk == 64 && wn == 32;
    Fp8CuteFreeConfig cfg{bm, bn, bk, wm, wn, clamped_stages, (tiles_m == 1 && !stream_b) ? 3 : 1, nonpersistent};
    cfg.warps_k = warps_k;
    const int total_warps = cfg.num_warps();
    if (total_warps <= 0 || total_warps * 32 > 1024) return std::nullopt;
    if (cfg.nonpersistent) {
        cfg.grid_x = total_tiles;
        cfg.min_occ = 1;
    } else {
        cfg.grid_x = std::min(total_tiles, std::max(1, num_sms) * blocks_per_cu);
        const int occ_cap = (total_warps <= 4) ? 5 : (total_warps <= 8 ? 3 : 2);
        cfg.min_occ = std::max(1, std::min(blocks_per_cu, occ_cap));
    }
    cfg.smem_bytes = smem_bytes;
    return cfg;
}

// Try to cover M with one CTA and N with one wave. Each target residency
// determines the minimum aligned BN and the TSM budget for its K ring.
inline std::optional<Fp8CuteFreeConfig> select_fp8_short_decode(int m, int n, int k, int sms) {
    constexpr int step = 128;
    if (m <= 0 || m > 12 * 16 || sms <= 0 || n <= 0 || n % 16 || k <= 0 || k % step || k > 12 * step)
        return std::nullopt;
    const int bm = cf_ceil_div(m, 16) * 16;
    const int cols = 1 + (n - 1) / sms;
    auto pick = [&](int occ, int rows, int bn, int bk, int wm, int wn, int depth,
                    bool stream_b = false) -> std::optional<Fp8CuteFreeConfig> {
        if (cf_ceil_div(cols, bn) != occ) return std::nullopt;
        const int bytes = (rows + bn) * bk;
        const int stages = cf_clamped_stages(std::min(depth, kSmemPerCu / occ / bytes), k, bk);
        if (stages < 2 || deep_gemm_int8::fp8_panel_occupancy(rows, bn, bk, wm, wn, stages * bytes) < occ)
            return std::nullopt;
        auto cfg = make_fp8_cute_free_config(rows, bn, bk, wm, wn, stages, m, n, k, 1, sms, sms);
        if (cfg && stream_b) cfg->b_cache_policy = 1;
        return cfg;
    };

    const int peers = cf_ceil_div(cols, 32);
    // Prefer fewer K iterations when BK256 sustains the target residency.
    if (cols > 16 && peers <= 2 && k % 256 == 0 && k >= (peers + 2) * 256) {
        if (m > 128 && peers > 1) return std::nullopt;
        const int wm = peers == 1 || bm <= 80 ? 16 : 32;
        const int rows = cf_ceil_div(m, wm) * wm;
        if (auto cfg = pick(peers, rows, 32, 2 * step, wm, 16, 6)) return cfg;
        return pick(peers, rows, 32, step, wm, 16, 6);
    }
    if (n % 64) return std::nullopt;
    // At three loads, a two-stage ring keeps six single-column CTAs resident.
    if (bm > 64 && bm <= 128 && peers == 6 && k == 3 * step)
        return pick(peers, cf_ceil_div(m, 32) * 32, 32, step, 32, 32, 2, true);
    if (peers >= 4 && peers <= 8 && bm > 64 && k >= 4 * step) {
        const int rows = cf_ceil_div(m, 32) * 32;
        if (peers * (rows + 32) * step * 4 <= kSmemPerCu)
            return pick(peers, rows, 32, step, 16, 32, 4);
        // Leave the paired BN64 grid to the next selector when it fits.
        const int depth = rows <= 3 * 32 ? 4 : 3;
        if (peers % 2 == 0 && peers / 2 >= 3 && (peers / 2) * (rows + 64) * step * depth <= kSmemPerCu)
            return std::nullopt;
        return pick(peers, rows, 32, step, 32, 32, 4, true);
    }
    if (m > 128) return std::nullopt;
    if (peers >= 3 && peers <= 4 && bm <= 32 && k <= 6 * step)
        return pick(peers, bm, 32, step, 16, 16, 6);
    if (peers > 5 && peers <= 8 && bm > 16 && bm <= 48 && k >= 4 * step) {
        const int slots = kSmemPerCu / (peers * (bm + 32) * step);
        if (slots < 4 && peers * 32 - cols > 16) return std::nullopt;
        return pick(peers, bm, 32, step, 16, 16, 5);
    }
    if (peers > 8 && peers <= 10 && bm > 32 && k <= 4 * step) {
        const int pairs = cf_ceil_div(cols, 64);
        if (bm <= 64) {
            if (pairs * (bm + 64) * k <= kSmemPerCu) return std::nullopt;
            // Both use two stages. Prefer BN32 to reduce the work per CTA.
            const bool split_m = peers * (bm / 16) <= 32;
            if (auto cfg = pick(peers, bm, 32, step, split_m ? 16 : bm, split_m ? 32 : 16, 2, split_m))
                return cfg;
        }
        const int rows = cf_ceil_div(m, 32) * 32;
        return pick(pairs, rows, 64, step, 32, rows <= 96 ? 32 : 64, 2);
    }
    if (cols > 3 * 128 && cols <= 3 * 160 && bm > 16 && bm <= 64 && k > 8 * step) {
        const int bn = cf_ceil_div(cols, 3 * 16) * 16;
        if (3 * bn - cols < 32) return pick(3, bm, bn, step, bm, 16, 3);
    }
    return std::nullopt;
}

// Compact grids avoid a long prologue when K only spans a few loads.
// Choose the N width from the CTA budget, then split tall M panels.
inline std::optional<Fp8CuteFreeConfig> select_fp8_short_grid(int m, int n, int k, int sms) {
    constexpr int bk = 128;
    if (m <= 64 || n <= 0 || n % 64 || k <= 0 || k % bk || k > 8 * bk || sms <= 0) return std::nullopt;
    const int cols = cf_ceil_div(n, sms);
    auto tile = [&](int rows, int width, int wm, int wn, int stages) {
        return make_fp8_cute_free_config(rows, width, bk, wm, wn, stages, m, n, k, 1, sms, sms);
    };

    // For one K load, keep B in one M tile while four double buffers fit.
    // Taller grids reuse small CTAs, so their TSM footprint is independent of M.
    if (k == bk && m > 3 * 64 && cols > 4 * 64 && cols <= 5 * 64) {
        constexpr int max_rows = kSmemPerCu / (4 * 2 * bk) - 32;
        const int rows = m <= max_rows ? cf_ceil_div(m, 16) * 16 : 64;
        auto cfg = tile(rows, 32, 16, 32, 2);
        // Beyond roughly 24 waves the narrow grid loses to larger stores.
        const int64_t tiles = int64_t(1 + (m - 1) / rows) * (n / 32);
        if (!cfg || tiles > 24LL * cfg->grid_x) return std::nullopt;
        cfg->b_cache_policy = 1;
        return cfg;
    }
    if (m > 4 * 128) return std::nullopt;
    const int bm = cf_ceil_div(m, 32) * 32;
    auto fits_wave = [&](int rows, int width, int wm, int wn) {
        const int occ = deep_gemm_int8::fp8_panel_occupancy(
            rows, width, bk, wm, wn, 2 * (rows + width) * bk);
        return int64_t(cf_ceil_div(m, rows)) * cf_ceil_div(n, width) <= int64_t(sms) * occ;
    };

    // Spread one load over narrow warps while all columns fit in one wave.
    if (k == bk) {
        if ((m <= 128 && cols <= 64) || cols > 3 * 64) return std::nullopt;
        if (bm / 16 <= 24 && fits_wave(bm, 32, 16, 32)) return tile(bm, 32, 16, 32, 2);
        return std::nullopt;
    }
    if (cols > 64 && cols <= 3 * 32 && k <= 4 * bk && m <= 128)
        return tile(bm, 32, 16, 32, 3);

    // With many N tiles, cover M in one CTA if two warp columns can
    // still fill the grid. Otherwise reuse a smaller double-buffered CTA.
    if (cols > 2 * 128 && cols <= 5 * 128 && k <= 4 * bk) {
        if (bm <= 3 * 64 && fits_wave(bm, 160, 32, 80))
            return tile(bm, 160, 32, 80, 2);
        const int rows = cf_ceil_div(m, 64);
        if (rows > 6) return std::nullopt;
        return tile(rows > 4 && m <= 3 * 96 ? 96 : 64, 128, 32, 64, 2);
    }
    if (cols <= 3 * 32 || cols > 3 * 64 || m <= 128) return std::nullopt;
    if (k / bk >= 2 * 4 && (cols <= 5 * 32 || bm <= 5 * 32)) return std::nullopt;

    // A three-stage BN64 grid fits up to five 32-row warps. Beyond
    // that, balance the M panels and widen N only if it saves a wave.
    if (bm <= 5 * 32) return tile(bm, 64, 32, 32, 3);
    // Above three 96-row panels, merge the grid while a single M
    // panel still fits one wave. Use BK64 to keep four stages.
    if (m > 3 * 96 && m <= 3 * 144 && cols > 128 && cols <= 160 && k >= 3 * bk) {
        const int rows = cf_ceil_div(m, 48) * 48;
        const int wm = rows / (rows % (4 * 16) == 0 ? 4 : 3);
        if (fits_wave(rows, 160, wm, 32))
            return make_fp8_cute_free_config(rows, 160, bk / 2, wm, 32, 4, m, n, k, 1, sms, sms);
    }
    const int panels = cf_ceil_div(m, 128);
    const int rows = cf_ceil_div(m, panels * 32) * 32;
    // Keep the warp shape used for the occupancy estimate. Splitting
    // the warp column is only useful when neither grid fits one wave.
    for (int width : {64, 128}) {
        if (!fits_wave(rows, width, 32, 64)) continue;
        // Persistent S2 with 32x64 warps uses 160-168 VRegs after JIT.
        // Only three warps fit per WE. Leave a second wave to the dense selector.
        constexpr int resident_warps = 8 * 3;
        const int warps = (rows / 32) * (width / 64);
        if (int64_t(panels) * cf_ceil_div(n, width) > int64_t(sms) * (resident_warps / warps))
            return std::nullopt;
        return tile(rows, width, 32, 64, 2);
    }
    return tile(rows, 64, 32, panels > 2 && rows < 128 ? 32 : 64, 2);
}

// The last BK128 step contains one complete 64-element load and one zero fill.
inline bool fp8_half_panel(int n, int k, int sms) {
    return k % 128 == 64 && k > 12 * 128 && k <= 24 * 128 && n % 64 == 0 &&
           n > 2LL * 64 * sms && n <= 3LL * 64 * sms;
}

// Compare against the already selected dense grid. A nonpersistent dense
// CTA only indexes N, so one CTA must cover the entire M dimension.
inline std::optional<Fp8CuteFreeConfig> select_fp8_dense_medium_panel(
    int m, int n, int k, int sms, int base_m, int base_n) {
    if (m <= 128 || sms <= 0 || n <= 0 || n % 16 || k % 16 || n > 320LL * sms)
        return std::nullopt;
    const int bn = n <= 16LL * sms ? 16 : cf_ceil_div(cf_ceil_div(n, sms), 32) * 32;
    const bool short_tail = bn == 160 && k % 64 && k > 3 * 64 && k < 6 * 64;
    // The two-column panel spills above 24 warps. Switch to two-stage
    // persistent CTAs, and grow BM only if that avoids a third wave.
    if (short_tail && m > 12 * 32) {
        const int cols = cf_ceil_div(n, 128);
        const int64_t tiles = int64_t(1 + (m - 1) / 64) * cols;
        const int64_t capacity = int64_t(sms) * cf_smem_occ(2 * (64 + 128) * 128);
        if (tiles > 12 * capacity || k < 2 * 128) return std::nullopt;
        const bool merge_rows = tiles > 2 * capacity &&
            int64_t(cf_ceil_div(m, 96)) * cols <= 2LL * sms * cf_smem_occ(2 * (96 + 128) * 128);
        return make_fp8_cute_free_config(merge_rows ? 96 : 64, 128, 128, 32, 64, 2, m, n, k, 1, sms, sms, false);
    }
    // If a BN64 panel leaves a third of the device idle, spread the
    // work over three M rows when they fit in one wave at BN128.
    if (bn == 64 && 3LL * n < 2LL * bn * sms && k >= 16 * 256 && k % 256 == 0 &&
        m > 2 * 96 && m <= 3 * 96 && 3LL * cf_ceil_div(n, 128) <= sms)
        return make_fp8_cute_free_config(96, 128, 256, 32, 64, 4, m, n, k, 1, sms, sms, false);
    // Keep four stages by splitting tall half-load panels into two M rows.
    // BK64 lets both CTAs reside together on the smallest split. Larger
    // rows use two waves and widen WM to stay within sixteen warps.
    constexpr int width = 3 * 64;
    constexpr int max_rows = kSmemPerCu / (4 * 128) - width;
    if (m > max_rows && m <= 2 * max_rows && fp8_half_panel(n, k, sms)) {
        const int rows = cf_ceil_div(m, 2 * 64) * 64;
        const bool paired = rows <= width;
        const bool wide = 2 * (rows / 32) > 16;
        // A full-TSM CTA cannot hide idle CUs on a sparse N grid.
        if (wide && 10LL * n < 9LL * width * sms) return std::nullopt;
        return make_fp8_cute_free_config(rows, width, paired ? 64 : 128,
                                          paired ? 48 : (wide ? 64 : 32), paired || wide ? 64 : 96,
                                          4, m, n, k, 1, sms, sms, false);
    }
    if (m > 8 * 64) return std::nullopt;
    const int bm = cf_ceil_div(m, 32) * 32;
    auto panel = [&](int rows, int cols, int bk, int wm, int wn, int depth = 4)
            -> std::optional<Fp8CuteFreeConfig> {
        const int stages = std::min(depth, kSmemPerCu / ((rows + cols) * bk));
        if (rows < m || stages < 3 || cf_ceil_div(n, cols) > sms ||
            deep_gemm_int8::fp8_panel_occupancy(rows, cols, bk, wm, wn, stages * (rows + cols) * bk) <= 0)
            return std::nullopt;
        return make_fp8_cute_free_config(rows, cols, bk, wm, wn, stages, m, n, k, 1, sms, sms);
    };

    // Merge three BN64 panels for tall rows. Widen the warp tile in M,
    // then N, to keep four warp rows and columns while the ring fits.
    if (fp8_half_panel(n, k, sms)) {
        const int wm = m <= 4 * 48 ? 48 : 64;
        const int wn = m <= 4 * 64 ? 48 : 64;
        return panel(cf_ceil_div(m, wm) * wm, 192, 128, wm, wn, 5);
    }
    if (m > 256 && bn > 32 && !short_tail) return std::nullopt;
    // Keep a partial short reduction entirely in the prologue.
    if (short_tail && (m > 256 || (base_m < m && base_n < bn)))
        return panel(bm, bn, 64, 32, bn / 2, cf_ceil_div(k, 64));
    if (k < 8 * 128 || k % 128) return std::nullopt;

    // Keep long reductions in a single warp column. Wider warps need
    // a fuller grid to beat the multi-row schedule on narrow inputs.
    if (bn <= 32) {
        const bool filled = bn == 16 ? 5LL * n >= 4LL * bn * sms : 8LL * n >= 7LL * bn * sms;
        // An underfilled column can split M and still keep a deep BK512
        // pipeline. Round the column count up just enough to stay in one wave.
        const int rows = 2 * bn;
        // Splitting the base tile adds parallelism, so a four-stage ring can pay off sooner.
        if (!filled && k >= 2 * (base_m > rows ? 4 : 5) * 512 && k % 512 == 0) {
            const int slots = sms / cf_ceil_div(m, rows);
            if (slots > 0) {
                const int cols = std::max(64, cf_ceil_div(cf_ceil_div(n, slots), 32) * 32);
                if (cols <= 128) {
                    const int bk = 3 * (rows + cols) * 512 <= kSmemPerCu ? 512 : 256;
                    const int depth = std::min(5, kSmemPerCu / ((rows + cols) * bk));
                    // Rotate a full pair of M panels to share B across twice
                    // as many rows, without increasing the grid or TSM budget.
                    if (bk == 256 && cols == 2 * rows && cf_ceil_div(m, rows) % 2 == 0 &&
                        n % cols == 0 && k >= 8 * depth * bk)
                        return make_fp8_cute_free_config(cols, rows, bk, bn, 32, 4, m, n, k, 1, sms, sms, false);
                    // A shallow ring cannot hide an extra partial N column.
                    if (k >= 2 * depth * bk && (depth > 3 || n % cols == 0))
                        return make_fp8_cute_free_config(rows, cols, bk, bn, 32, depth, m, n, k, 1, sms, sms, false);
                }
            }
        }
        if (!filled || k < 16 * 256 || k % 256) return std::nullopt;
        if (bn == 16 && m > 256) {
            // Beyond 16 warp rows, widen N just enough to keep the M split in one wave.
            const int rows = cf_ceil_div(m, 64);
            for (int cols : {96, 128}) {
                if (rows * cf_ceil_div(n, cols) <= sms)
                    return make_fp8_cute_free_config(64, cols, 256, 32, 32, 5, m, n, k, 1, sms, sms, false);
            }
            return std::nullopt;
        }
        // Above ten 32-row warps the dense grid wins. Halve BK only
        // when a three-stage ring no longer fits in shared memory.
        if (bm > 10 * 32) return std::nullopt;
        const int bk = 3 * (bm + bn) * 256 <= kSmemPerCu ? 256 : 128;
        auto cfg = panel(cf_ceil_div(m, bn) * bn, bn, bk, bn, bn, bk == 256 ? 5 : 4);
        // Use ordinary B loads on tall, single-column warp grids.
        if (cfg && bn == 32 && cfg->num_warps() > 6) cfg->b_cache_policy = 1;
        return cfg;
    }

    // Merge repeated B loads on narrow grids. A deep BK256 ring also
    // replaces a two-stage warp-K reduction when there is enough N work.
    if (bn <= 96) {
        if (3LL * n < 2LL * bn * sms || (bm == 256 && k < 12 * 256)) return std::nullopt;
        if (bn == 96 && bm == 256) {
            // A full 256-row tile cannot fit three BK256 stages.
            if (m <= 240) return panel(240, bn, 256, 48, 32);
            if (k >= 24 * 256) return panel(bm, bn, 128, 64, 48, 5);
            return std::nullopt;
        }
        if (bn == 96 && bm == 192 && k < 12 * 256) {
            if (base_m >= m) return std::nullopt;
            if (k < 8 * 256 && 4LL * n < 3LL * bn * sms) return panel(bm, bn, 128, 32, 32, 5);
        }
        // On tall grids, two warp columns share fewer copies of A than three.
        const int wn = bn == 96 && bm > 5 * 32 && k >= 16 * 256 ? bn / 2 : 32;
        return panel(bm, bn, 256, bn == 96 && bm == 192 ? 48 : 32, bm == 256 ? 64 : wn);
    }
    if (bn == 128) {
        if (n % bn) return std::nullopt;
        // Use two warp columns on short M panels. At seven 32-row
        // warps, split M in two instead to reduce repeated B loads.
        if (m <= 144 && k >= 16 * 256) return panel(144, bn, 256, 48, 64);
        if (bm == 224 && k >= 16 * 256) return panel(bm, bn, 128, bm / 2, 32);
        if (m > 192) return panel(bm, bn, 128, 32, 64, 5);
        return std::nullopt;
    }

    // On wider grids save padded MMA rows or recover idle CUs. Keep
    // the full compute tiles when they already fill the wave.
    if (bn == 192 && m <= 160) return panel(160, bn, 128, 32, 64);
    if (m <= 144 && base_m != 144)
        return bn <= 256 ? panel(144, bn, 128, 48, 32) : panel(144, 320, 128, 48, 64);
    if (bn > 256 && m <= 160 && base_m == bm) return panel(bm, 320, 128, 32, 80);
    if (bn == 160 && m <= 192 && (base_n > bn || base_m < m || (base_m < 192 && base_n == bn)))
        return panel(192, bn, 128, 64, 32);
    if (bn == 160 && m > 192 && base_n < bn) return panel(bm, bn, 128, 32, 80);
    return std::nullopt;
}

// Compare a full-N wave with the selected panel, or the dense grid if no
// panel was selected. Restricted launches have no full-device baseline.
inline std::optional<Fp8CuteFreeConfig> refine_fp8_dense_wave(
    int m, int n, int k, int sms, int physical_sms, std::optional<Fp8CuteFreeConfig> panel,
    int base_m = 0, int base_n = 0) {
    constexpr int bk = 128, stages = 4;
    if (m <= 64 || m > 4 * 128 || n < 128 || n > 160LL * physical_sms || k < bk || k % bk)
        return panel;
    // A single BK load can use the short grid without repeating B.
    if (m > 128 && k == bk && n % 64 == 0 && sms == physical_sms) return panel;
    if (panel) {
        base_m = panel->block_m;
        base_n = panel->block_n;
    }
    const int bm = m <= 96 ? 96 : 128;
    const int rows = cf_ceil_div(m, bm);
    const bool full_rows = 10 * m >= 9 * rows * bm;
    const int base_rows = base_m ? cf_ceil_div(m, base_m) : 0;
    const int base_tiles = base_n ? base_rows * cf_ceil_div(n, base_n) : 0;
    for (int bn : {128, 144, 160}) {
        if (n % bn) continue;
        const int cols = n / bn, tiles = rows * cols;
        if (tiles > physical_sms || 2 * tiles < physical_sms) continue;
        const bool filled = 5 * tiles >= 4 * physical_sms;

        // Bound the narrowest aligned wave by its useful rows and K trips.
        // The three-column warp layout needs high CU coverage.
        if (rows == 1 && bn == 144 && !filled) break;
        if (rows == 1 && bn != 160 && !(bn == 128 && filled)) {
            const int trips = bm == 96 && bn == 128 ? 2 : (bm == 96 || cols >= 24 ? 3 : 4);
            if (k < trips * stages * bk) break;
        }
        if (rows == 2 && (bn < 160 || k < 2 * stages * bk)) break;
        if (rows == 3 && cols > 8 && !full_rows) break;
        if (rows == 4 && (bn > 128 || cols > 8 || k < 3 * stages * bk ||
                          (m % 64 == 0 && m / 64 * cols <= physical_sms))) break;

        if (base_rows) {
            const bool same_tile = bm == base_m && bn == base_n;
            const bool long_k = deep_gemm::fp8_dense_long_k(k);
            if (rows > base_rows) {
                // Splitting a row reloads B. Trade that for more active CUs
                // only on a shallow ring with limited additional MMA padding.
                if (!panel || !filled || 4 * base_tiles >= 3 * physical_sms ||
                    panel->num_stages >= stages || 3 * rows * bm > 4 * base_rows * base_m ||
                    k > (full_rows ? 8 : 4) * panel->num_stages * panel->block_k) break;
            } else if (rows < base_rows) {
                // Merge repeated B reads when we can also halve the CTA width.
                if (base_n < 2 * bn || k < 2 * stages * bk) break;
            } else if (!panel && m > 256) {
                if (!same_tile || !filled || !(full_rows || long_k)) break;
            } else {
                // At equal B reuse, prefer less padding or a deeper ring.
                // Long, well-filled reductions can also use more warp columns.
                const bool deeper = panel && panel->num_stages < stages;
                const bool more_warps = same_tile && full_rows && long_k && panel &&
                                        panel->num_stages <= stages && panel->warp_n > 32;
                if (bm >= base_m && (!filled || (bn <= base_n && !deeper && !more_warps))) break;
            }
        }
        const int wn = bn == 144 ? 48 : 32;
        auto wave = make_fp8_cute_free_config(bm, bn, bk, 32, wn, stages, m, n, k, 1, sms, physical_sms);
        if (wave && deep_gemm_int8::fp8_panel_occupancy(bm, bn, bk, 32, wn, wave->smem_bytes) > 0)
            return wave;
    }
    return panel;
}

// Prefer a single wave, then reuse the dense tile on the same CuTe-Free backend.
inline std::optional<Fp8CuteFreeConfig> select_fp8_dense_medium_config(
    int m, int n, int k, int sms, const deep_gemm::WorkConfigTuple& config, bool prefer_panel, bool require_tail_safe) {
    if (m <= 128 || n <= 0 || k <= 0 || k % 16 || sms <= 0) return std::nullopt;
    auto [tile_sms, bm, bn, bk, wm, wn, wk, stages, s2, smem] = config;
    if (prefer_panel) {
        // With two BK64 loads, split a two-column CTA when the last
        // resident CTA needs only one warp column. Trim unused warp rows.
        if (m <= bm && bk == 64 && k == 2 * bk && wm > 0 && wn > 0 && bn == 2 * wn && n % wn == 0) {
            const int columns = cf_ceil_div(n / wn, sms);
            const int occ = deep_gemm_int8::fp8_panel_occupancy(bm, bn, bk, wm, wn, (bm + bn) * k);
            const int rows = cf_ceil_div(m, wm) * wm;
            if (columns == 2 * occ - 1 &&
                columns <= deep_gemm_int8::fp8_panel_occupancy(rows, wn, bk, wm, wn, (rows + wn) * k))
                return make_fp8_cute_free_config(rows, wn, bk, wm, wn, 2, m, n, k, 1, sms, sms);
        }
        // Merge the M split when the two half-width columns fit together
        // in TSM. Keep four warp rows and use the released B slot for scales.
        if (m <= 4 * 48 && m > bm && bm == wm && bk == 64 && deep_gemm_int8::fp8_short_panels(m, n, k, sms) &&
            n > 2LL * 192 * sms && n <= 2LL * 224 * sms) {
            auto cfg = make_fp8_cute_free_config(192, 224, 64, 48, 112, 4, m, n, k, 1, sms, sms);
            if (cfg) cfg->b_cache_policy = 1;
            return cfg;
        }
        // Use two BN128 panels per CU. Three stages leave at least
        // half of TSM for the second panel.
        if (m <= 6 * 32 && bn <= 128 && k % 128 == 0 && k >= 8 * 128 && k <= 12 * 128 &&
            n % 64 == 0 && n > 192LL * sms && n <= 2LL * 128 * sms)
            return make_fp8_cute_free_config(cf_ceil_div(m, 32) * 32, 128, 128, 32, 64, 3, m, n, k, 1, sms, sms);
        // Double BN when a narrow compute tile would take more than
        // two N waves and the wider ring still fits at the same depth.
        if (m <= bm && bm == 4 * wm && wm == 48 && bn == 128 && bk == 128 && wn == 64 &&
            k % bk == 0 && k <= 3 * stages * bk && n > 2LL * bn * sms && n <= 4LL * bn * sms &&
            (bm + 2 * bn) * stages * bk <= kSmemPerCu)
            return make_fp8_cute_free_config(bm, 2 * bn, bk, wm, wn, stages, m, n, k, 1, sms, sms);
        if (bk == 128 && k >= 12 * bk && k % bk == 0 && n % 16 == 0) {
            // Trim both dimensions of a single-wave panel. Three warp rows
            // reduce M padding while keeping the three-stage ring.
            if (m <= bm && stages == 3 && bm == 2 * wm && wm * wn >= 20 * 256 && n <= int64_t(sms) * bn) {
                const int row = cf_ceil_div(m, 3 * 16) * 16;
                const int width = cf_ceil_div(cf_ceil_div(n, sms), 96) * 96;
                if (3 * row < bm && width < bn && row * 96 <= wm * wn)
                    return make_fp8_cute_free_config(3 * row, width, bk, row, 96, stages, m, n, k, 1, sms, sms);
            }
            // Two M rows can share the B load without increasing the CTA count.
            if (bm == 192 && bn == 288 && m > bm && m <= 320 && n <= int64_t(bn) * sms)
                return make_fp8_cute_free_config(320, bn / 2, bk, 64, 48, 4, m, n, k, 1, sms, sms);

            // For single-row, single-resident grids compare padded columns
            // per CU. A fourth wave can cost less than three wider ones.
            if (bm == 256 && m > 3 * bm / 4 && m <= bm) {
                const int cols = 1 + (n - 1) / sms;
                // Halve BK to keep four stages while dropping a wave.
                if (bn == 192 && cols > bn && cols <= 336 && m <= 240)
                    return make_fp8_cute_free_config(240, 336, 64, 48, 112, 4, m, n, k, 1, sms, sms);
                if (bn == 320) {
                    const int64_t waves = 1 + (cols - 1) / bn;
                    if (cols <= waves * 288)
                        return make_fp8_cute_free_config(bm, 288, bk, 32, 144, 3, m, n, k, 1, sms, sms);
                    if (cols <= (waves + 1) * 224 && (waves + 1) * 224 < waves * bn) {
                        if (m <= 224)
                            return make_fp8_cute_free_config(224, 224, bk, 112, 32, 4, m, n, k, 1, sms, sms);
                        return make_fp8_cute_free_config(bm, 224, bk, 32, 112, 4, m, n, k, 1, sms, sms);
                    }
                }
            }
        }
        auto panel = select_fp8_dense_medium_panel(m, n, k, sms, bm, bn);
        if (!require_tail_safe) panel = refine_fp8_dense_wave(m, n, k, sms, sms, panel, bm, bn);
        if (panel) return panel;
    }
    if (m > 256) return std::nullopt;
    const bool reusable = bm > 0 && bn > 0 && wm > 0 && wn > 0 && !(wm % 16 || wn % 16 || bm % wm || bn % wn) &&
                          bk >= 64 && 512 % bk == 0 && stages >= 2;
    // Only a reused tile inherits WK. Reject unsupported splits before the compact fallback.
    if (wk != bk) {
        if (!reusable || wk <= 0 || wk > bk || bk % wk) return std::nullopt;
        return make_fp8_cute_free_config(bm, bn, bk, wm, wn, stages, m, n, k, 1, sms, sms, true, bk / wk);
    }
    if (reusable) {
        // Let AIU pad the last BK128 load. On a short reduction preserve
        // BK64 when a deeper ring would drop a stage or cost a second wave.
        if (m > bm && bk > 64 && k % bk && k % 64 == 0) {
            const int64_t tiles = int64_t(cf_ceil_div(m, bm)) * cf_ceil_div(n, bn);
            const int bytes = (bm + bn) * bk * stages;
            if (bk != 128 || k < stages * bk ||
                (k < 2 * stages * bk && tiles > int64_t(sms) * cf_smem_occ(bytes) &&
                 tiles <= int64_t(sms) * cf_smem_occ(bytes / 2))) bk = 64;
        }
        // A full-CU ring cannot overlap the next wave through CTA residency.
        // Reuse the CTA instead when it can prefetch the next panel during writeback.
        const bool reuse = n > int64_t(sms) * bn && stages >= 4 && k >= stages * bk &&
            (bm + bn) * bk * stages > kSmemPerCu / 2 && bm / wm >= 4 && wm >= 48 && wm <= 64 && wn == 64;
        if (auto cfg = make_fp8_cute_free_config(bm, bn, bk, wm, wn, stages, m, n, k, 1, sms, sms, !reuse)) {
            // A single wave of wide BK64 tiles benefits from ordinary B loads.
            if (cfg->nonpersistent && bk == 64 && bn > bm && cfg->grid_x <= sms) cfg->b_cache_policy = 1;
            return cfg;
        }
    }
    // A single row of compact CTAs also handles partial K loads with AIU zero fill.
    return make_fp8_cute_free_config(cf_ceil_div(m, 32) * 32, 64, 128, 32, 32, 4, m, n, k, 1, sms, sms);
}

// Select Cute-Free FP8 PTPC config for dense (G == 1) small/medium-M Decode shapes.
// When `require_tail_safe` is set (odd N or 2B-aligned D), all in-scope M <= 128 shapes stay on
// Cute-Free's scalar-safe epilogue instead of falling back to Cutlass3's 32-bit vector store.
inline std::optional<Fp8CuteFreeConfig> preferred_fp8_dense_cute_free_config(
    int m, int n, int k, int num_sms, int physical_sms, bool require_tail_safe = false) {
    if (m <= 0 || m > 128 || n < 64 || k < 128 || physical_sms <= 0) return std::nullopt;

    const bool restricted_sm = (num_sms > 0 && num_sms < physical_sms);
    const bool tail_safe = ((n & 1) != 0) || require_tail_safe;
    const bool overridden = deep_gemm_adaptive::int8_adaptive_override().has_value();
    const bool automatic = num_sms == physical_sms && !tail_safe && n % 16 == 0 && !overridden;
    auto pick = [&](int bm, int bn, int bk, int wm, int wn, int s, bool np = true) {
        return make_fp8_cute_free_config(bm, bn, bk, wm, wn, s, m, n, k, 1, num_sms, physical_sms, np);
    };

    auto allow_tuning = [&] {
        return automatic && !deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, deep_gemm::GemmType::Normal);
    };

    // Use three resident BN64 panels even when the last load is partial.
    if (m > 64 && fp8_half_panel(n, k, physical_sms)) {
        if (!allow_tuning()) return std::nullopt;
        return pick(cf_ceil_div(m, 32) * 32, 64, 128, 32, 32, m <= 96 ? 4 : 3);
    }
    if (k % 128 != 0) {
        // Beyond two BN128 panels per CU, check whether the full row can
        // still run in one wave. Otherwise use the compact fallback below.
        const bool half_step = k >= 768 && k <= 1152 && k % 64 == 0 && n % 128 == 0;
        const bool wide = half_step && m > 64 && n > 2LL * 128 * physical_sms;
        const bool pair = half_step && m <= 64 && n > 2LL * 192 * physical_sms && n <= 2LL * 224 * physical_sms;
        if (k % 16 || (!wide && !pair && k > (k % 64 ? 6 : 9) * 64) ||
            n < 32LL * physical_sms || !allow_tuning())
            return std::nullopt;
        // A fourth BN128 CTA forces a shallower ring. Merge the row when
        // one warp per 32 columns covers it in a single three-stage CTA.
        if (wide && n > 3LL * 128 * physical_sms && n <= 448LL * physical_sms) {
            const int bm = cf_ceil_div(m, 16) * 16;
            const int bn = cf_ceil_div(n, 32 * physical_sms) * 32;
            auto cfg = pick(bm, bn, 128, bm, 32, 3);
            if (cfg) cfg->b_cache_policy = 1;
            return cfg;
        }
        if (wide || pair) {
            // Two resident panels amortize a half-full BK128 load. Split BM64
            // into two warp rows to keep register pressure within that budget.
            const int bm = pair ? cf_ceil_div(m, 16) * 16 : 128;
            // A single warp row can fit three narrower panels without
            // exceeding the resident warp budget. Keep two on BM64.
            const bool triple = pair && bm < 64 && n <= 3LL * 144 * physical_sms;
            const int bn = triple ? 144 : (pair ? 224 : 128), bk = pair ? 128 : 64;
            const int wm = bm < 64 ? bm : 32, wn = bm < 64 ? 16 : bm / 2;
            const int needed = cf_ceil_div(cf_ceil_div(n, bn), physical_sms);
            const int stages = deep_gemm_int8::fp8_panel_stages(k, bm, bn, bk, needed);
            if (stages < 2 || deep_gemm_int8::fp8_panel_occupancy(
                    bm, bn, bk, wm, wn, stages * (bm + bn) * bk) < needed)
                return std::nullopt;
            auto cfg = pick(bm, bn, bk, wm, wn, stages);
            if (cfg && triple) cfg->b_cache_policy = 1;
            return cfg;
        }
        // Up to four BN64 CTAs per CU fit five stages. Include lighter
        // grids for partial BK64 loads, where the fallback wastes more work.
        if ((k % 64 || n > 2LL * 64 * physical_sms) && n <= 4LL * 64 * physical_sms) {
            // Use three BK128 loads instead of five or six BK64 loads.
            // The largest CTA needs 72 KiB, so three BN64 panels still fit.
            const int bk = k % 64 && k > 4 * 64 && n <= 3LL * 64 * physical_sms ? 128 : 64;
            if (m > 64) return pick(cf_ceil_div(m, 32) * 32, 64, bk, 32, 32, 5);
            const int bm = cf_ceil_div(m, 16) * 16;
            const int wm = bm > 48 ? 32 : 16;
            // For seven or nine BK64 steps, halve the number of loads if
            // the BN32 grid still fits one wave with at least four stages.
            if (k > 6 * 64 && n <= 6LL * 32 * physical_sms) {
                const int needed = cf_ceil_div(cf_ceil_div(n, 32), physical_sms);
                const int stages = kSmemPerCu / (needed * (bm + 32) * 128);
                if (stages >= 4) return pick(bm, 32, 128, wm, 16, std::min(5, stages));
            }
            return pick(bm, 32, bk, wm, 16, 5);
        }
        if (k % 64 || m > 16 || k > 5 * 64) return std::nullopt;
        constexpr int stage_bytes = (16 + 32) * 64;
        const int ctas_per_cu = cf_ceil_div(cf_ceil_div(n, 32), physical_sms);
        if (ctas_per_cu > cf_smem_occ(3 * stage_bytes)) return std::nullopt;
        // Preload the entire reduction on light grids. Beyond half the
        // five-stage capacity, three stages give better residency.
        const int stages = ctas_per_cu <= cf_smem_occ(5 * stage_bytes) / 2 ? k / 64 : 3;
        return pick(16, 32, 64, 16, 16, stages);
    }

    if (k <= 12 * 128 && n <= 3LL * 160 * physical_sms && allow_tuning()) {
        if (auto cfg = select_fp8_short_decode(m, n, k, physical_sms)) return cfg;
    }

    const bool preload = m <= 64 && k == 4 * 512;
    // Keep BK512 on long, full K tiles. Otherwise use a four-stage BK256
    // ring on BM96 so a half step does not need a padded BK512 load.
    const bool stream_bk512 = m > 64 && m <= 96 && k >= 10 * 512 && k % 512 == 0 &&
                              (k < 6 * 1024 || n <= 64LL * (physical_sms - 1));
    const bool stream_bk256 = m > 64 && n % 64 == 0 && n < 64LL * physical_sms &&
                              k >= 4096 && k % 256 == 0;
    if (n > 48LL * physical_sms && n <= 64LL * physical_sms && (preload || stream_bk512 || stream_bk256) &&
        allow_tuning()) {
        if (stream_bk512) return pick(96, 64, 512, 32, 16, 3);
        if (stream_bk256) return m <= 96 ? pick(96, 64, 256, 32, 32, 4) : pick(128, 64, 256, 32, 32, 5);
        const int bm = cf_ceil_div(m, 16) * 16;
        return pick(bm, 64, 512, 16, 16, k / 512);
    }

    if (m <= 64) {
        const int bm = (m <= 16) ? 16 : (m <= 32 ? 32 : (m <= 48 ? 48 : 64));
        auto try_1wave = [&](int bn, int bk, int wm, int wn, int s) -> std::optional<Fp8CuteFreeConfig> {
            if (auto c = pick(bm, bn, bk, wm, wn, s);
                c && cf_ceil_div(n, bn) <= physical_sms * cf_smem_occ(c->smem_bytes))
                return c;
            return std::nullopt;
        };

        // Restricted-SM tile widening keeps persistent waves well-saturated.
        if (restricted_sm) {
            const int tiles_n128 = cf_ceil_div(n, 128);
            if (tiles_n128 >= num_sms * 3) {
                int s = 3;
                if (bm <= 32) {
                    const int occ3 = cf_smem_occ(cf_clamped_stages(3, k, 128) * (bm + 128) * 128);
                    const int occ4 = cf_smem_occ(cf_clamped_stages(4, k, 128) * (bm + 128) * 128);
                    if (cf_ceil_div(tiles_n128, num_sms * occ4) * occ4 < cf_ceil_div(tiles_n128, num_sms * occ3) * occ3)
                        s = 4;
                }
                return pick(bm, 128, 128, (bm == 64) ? 32 : 16, 32, s, false);
            }
            if (bm <= 32 && cf_ceil_div(n, 64) >= num_sms * 4) return pick(bm, 64, 128, 16, 32, 4, false);
        }

        // With at most one BN32 CTA per CU, spend TSM on up to six
        // BK256 loads before the first refill.
        if (n > 16LL * physical_sms && n <= 32LL * physical_sms &&
            k > 12 * 128 && k <= 8 * 256 && k % 256 == 0 && allow_tuning())
            return pick(bm, 32, 256, 16, 16, 6);

        // For short reductions, reuse the adaptive M/N partition.
        if (!restricted_sm && n >= 16384 && k <= 2048) {
            if (tail_safe) return pick(bm, 64, 128, (bm == 64) ? 32 : 16, 32, 3, false);
            if (k >= 512 && allow_tuning()) {
                const auto tile = deep_gemm_adaptive::select_tile_memory_bound(n, m, k, physical_sms, false, false);
                const int64_t max_waves = k < 1024 ? 1 : 2;
                // Keep one CTA per CU and refill every 128 elements.
                // Taller warp tiles preload scales up to 30 warp columns.
                if (k >= 5 * 256 && k % 256 == 0 && tile.warp_k == tile.block_k && tile.warp_n == 16 &&
                    n <= tile.block_n * physical_sms &&
                    (bm <= 32 ? tile.block_k == 128 && tile.num_stages == 2 : tile.block_n <= 30 * tile.warp_n)) {
                    // Split short panels across BN64 CTAs only when even BM32
                    // fits one wave. Each three-stage CTA needs at most 36 KiB.
                    if (bm <= 32 && k < 2048 && n % 64 == 0 &&
                        cf_ceil_div(n / 64, physical_sms) <= cf_smem_occ((32 + 64) * 128 * 3))
                        return pick(bm, 64, 128, 16, 32, 3);
                    const int stages = std::min(4, kSmemPerCu / ((bm + tile.block_n) * 128));
                    return pick(bm, tile.block_n, 128, tile.warp_m, tile.warp_n, stages);
                }
                if (bm == 16 && tile.warp_k == tile.block_k && tile.warp_n <= 32 &&
                    n <= max_waves * tile.block_n * physical_sms)
                    return pick(bm, tile.block_n, 2 * tile.block_k, tile.warp_m, tile.warp_n, tile.num_stages);
                // Amortize a wide warp grid over at least eight BK128 loads.
                if (k >= 8 * 128 && tile.warp_n == 32 && tile.warp_k == tile.block_k) {
                    if (n <= int64_t(tile.block_n) * physical_sms) {
                        const int stages = kSmemPerCu / ((bm + tile.block_n) * 128);
                        if (stages >= 2) return pick(bm, tile.block_n, 128, bm, 32, stages);
                    }
                    // Short warp rows can preload the scales. Balance two wide waves
                    // only if the narrow double buffer would need a third wave.
                    if (bm <= 32 && k >= 5 * 256 && n <= max_waves * tile.block_n * physical_sms) {
                        const int occ = deep_gemm_int8::fp8_panel_occupancy(bm, 64, 128, 16, 32, (bm + 64) * 128 * 2);
                        if (cf_ceil_div(n, 64) > max_waves * physical_sms * occ) {
                            const int bn = cf_ceil_div(cf_ceil_div(n, physical_sms * max_waves), 32) * 32;
                            return pick(bm, bn, 128, bm, 32, 2);
                        }
                    }
                }
            }
            return std::nullopt;
        }

        // BN80 needs four passes through the six-stage pipeline. With multiple
        // warp rows, fill every CU for BN80 or use three rows of six warps for BN96.
        if (!restricted_sm && !tail_safe && n % 16 == 0 && k >= 5120 && k % 512 == 0 &&
            n > 64LL * physical_sms && n <= 96LL * physical_sms) {
            const int bn = n <= 80LL * physical_sms ? 80 : 96;
            const bool fits = bn == 80 ? cf_ceil_div(n, bn) == physical_sms : bm == 48;
            const bool multi_row = bm > 16 && fits && allow_tuning();
            if ((bm == 16 || multi_row) && (bn == 96 || k >= 4 * 6 * 256))
                return pick(bm, bn, 256, bm == 64 ? 32 : 16, 16, 6);
        }

        // Narrow-N long-K: size the N tile and K depth for one wave.
        if (!restricted_sm && n <= 3072 && k >= 4096 && (k % 256) == 0) {
            const int wm = (bm == 64) ? 32 : 16;
            const int s_hi = (bm <= 32) ? 5 : 4;
            // With at most one CTA per CU, trade spare SMEM for fewer K iterations.
            if (!tail_safe && n % 16 == 0 && k % 512 == 0) {
                // Use four warp rows on BM64 so a single resident CTA has eight warps.
                if (cf_ceil_div(n, 32) <= physical_sms)
                    return pick(bm, 32, 512, 16, 16, s_hi);
                // Round N up to whole warp columns so one CTA covers each CU's share.
                if (k >= 5120 && cf_ceil_div(n, 64) <= physical_sms) {
                    const int bn = cf_ceil_div(cf_ceil_div(n, physical_sms), 16) * 16;
                    // A single resident 64x48 CTA can use four warp rows.
                    // Each of its twelve warps accumulates one 16x16 fragment.
                    const int warp_m = (bm == 64 && bn == 48) ? 16 : wm;
                    return pick(bm, bn, 512, warp_m, 16, s_hi);
                }
            }
            if (auto c = try_1wave(32, 256, wm, 16, s_hi)) return c;
            if (bm == 64) { if (auto c = try_1wave(32, 256, 32, 16, 3)) return c; }
        }

        // Reuse BF16's warp grid to spread N evenly across fewer waves. Keep
        // BK=128 for FP8 and spend the saved SMEM on a deeper pipeline.
        auto balance_waves = [&](std::optional<Fp8CuteFreeConfig> base) {
            if (!base || restricted_sm || tail_safe || n % 16) return base;
            const int capacity = physical_sms * cf_smem_occ(base->smem_bytes);

            // For 17 to 24 K tiles, replace two BN64 waves with one CTA per CU.
            if (k < 4096) {
                if (bm != 16 || k <= 2048 || k > 3072 ||
                    base->grid_x <= capacity || base->grid_x > 2 * capacity || !allow_tuning())
                    return base;
                const auto tile = deep_gemm_adaptive::select_tile_memory_bound(n, m, k, physical_sms, false, false);
                const int stages = std::min(4, kSmemPerCu / ((bm + tile.block_n) * 128));
                return pick(bm, tile.block_n, 128, tile.warp_m, tile.warp_n, stages);
            }
            // On BM64, replace up to three resident BN128 CTAs with one
            // five-stage CTA. Widen by one MMA column to avoid a second wave.
            const int64_t panel = 320LL * physical_sms;
            if (bm == 64 && k >= 6144 && k % 512 == 0 && 100LL * n >= 98 * panel &&
                n <= 336LL * physical_sms && !overridden &&
                !deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, deep_gemm::GemmType::Normal))
                return n <= panel ? pick(bm, 320, 128, 32, 32, 5) : pick(bm, 336, 128, 32, 48, 5);

            // Fuse two panels into one double-buffered CTA to reuse A.
            if (bm >= 32 && n > 2 * panel && n <= 2LL * 336 * physical_sms &&
                k >= 6144 && k % 512 == 0 && allow_tuning())
                return pick(bm, 672, 128, bm, 32, 2);

            const int tail = (base->grid_x - 1) % capacity + 1;
            // The BN128 baseline (BM64) benefits through a 3/4-full tail.
            // With BN64, keep the higher residency above half a wave.
            if (base->grid_x <= capacity) return base;
            // For BM16 a 24 KiB two-warp CTA doubles residency from 5 to 10.
            // Halving BN keeps the same 320 columns per CU per wave.
            if (bm == 16 && 2 * tail > capacity) {
                // Three stages fit fourteen CTAs per CU. Only shorten the ring
                // when this turns three waves into two nearly full waves.
                const int blocks = cf_ceil_div(n, 32);
                const int slots = 2 * physical_sms * cf_smem_occ(3 * (bm + 32) * 128);
                const int stages = k <= 64 * 128 && blocks <= slots && 8LL * blocks >= 7LL * slots && allow_tuning() ? 3 : 4;
                return pick(bm, 32, 128, 16, 16, stages);
            }
            // On long grids with a busy tail, let a warp cover all 32 rows.
            // Preserve the partial-wave rebalance below.
            if (bm == 32 && k >= 5120 && base->grid_x >= 4 * capacity && 2 * tail > capacity)
                return pick(32, 64, 128, 32, 32, 5);
            if (4 * tail > (bm == 64 ? 3 : 2) * capacity) return base;

            const auto tile = deep_gemm_adaptive::select_tile_memory_bound(n, m, k, physical_sms, false, false);
            // Split a wide two-stage panel in half when both halves fill the
            // grid. Five stages hide more K latency at the same warp width.
            if (bm >= 48 && tile.block_n == 640 && k >= 6144 && k % 512 == 0) {
                const int64_t wave_n = int64_t(physical_sms) * 640;
                const auto padded_n = (n + wave_n - 1) / wave_n * wave_n;
                if (n <= 2 * wave_n && 100LL * n >= 98 * padded_n)
                    return pick(bm, 320, 128, bm == 64 ? 32 : 16, 32, 5);
            }
            // Wider warps need a longer K loop to amortize pipeline startup.
            if (tile.warp_n > 16 && k / 128 <= 32) return base;
            const int stages = std::min(5, kSmemPerCu / ((bm + tile.block_n) * 128));
            if (stages < 2) return base;
            auto wide = pick(bm, tile.block_n, 128, tile.warp_m, tile.warp_n, stages);
            if (wide && cf_ceil_div(wide->grid_x, physical_sms) < cf_ceil_div(base->grid_x, capacity)) {
                // If the wide grid still needs multiple waves at two stages,
                // use eight two-warp CTAs per CU when their tail is at least
                // 3/4 full. Very long reductions favor the wider load.
                if (bm == 16 && stages == 2 && wide->grid_x > physical_sms &&
                    k >= 5120 && k < 8192 && k % 512 == 0) {
                    const int64_t wave_n = 32LL * physical_sms * cf_smem_occ(5 * (16 + 32) * 128);
                    if (4 * ((n - 1) % wave_n + 1) >= 3 * wave_n && allow_tuning())
                        return pick(bm, 32, 128, 16, 16, 5);
                }
                return wide;
            }
            return base;
        };

        // Even a single wave of narrow CTAs reloads A for each N tile.
        // Keep balanced BN64 waves. Otherwise fit one panel per CU if
        // the K loop can amortize its larger warp grid.
        const int cols = cf_ceil_div(n, physical_sms);
        const bool narrow = 10LL * n >= 9LL * 112 * physical_sms && cols <= 112 && k % 256 == 0 &&
                            k >= (bm == 16 ? 8 : bm == 32 ? 16 : 24) * 256 && k <= 32 * 256;
        const bool wide = cols > 192 && cols <= 288 && n % (64LL * physical_sms) != 0 &&
                          k > 32 * 128 && k < 12288;
        const bool single = bm == 16 && cols > 5 * 32 && cols <= 11 * 16 &&
                            k >= 16 * 128 && k <= 64 * 128;
        if ((narrow || wide || single) && allow_tuning()) {
            const int bn = cf_ceil_div(cols, 16) * 16;
            const int bk = narrow ? 256 : 128;
            const int wm = narrow ? (bm == 64 ? 32 : 16) : bm;
            const int stages = std::min(narrow || single ? 6 : 5, kSmemPerCu / ((bm + bn) * bk));
            return pick(bm, bn, bk, wm, 16, stages);
        }

        // Deep-K specialization + single-wave SMEM-occupancy BN ladder.
        if (bm <= 32) {
            // Just past four BN32 CTAs per CU, replace the lightly loaded
            // fifth CTA with three BN48 panels.
            if (bm == 16 && k >= 2048 && k < 8192 && k % 256 == 0 &&
                n > 4LL * 32 * physical_sms && n <= 3LL * 48 * physical_sms && allow_tuning())
                return pick(16, 48, k >= 4096 ? 256 : 128, 16, 16, 5);
            if (k >= 8192 && k < 12288 && n >= 4096 && cf_ceil_div(n, 16) <= physical_sms * 9)
                return pick(bm, 16, 128, 16, 16, 4);
            if (k >= 12288 && n >= 4096 && n < 16384) return pick(bm, 32, 128, 16, 16, 4);
            // At BM32 the sixth stage drops residency from six to five CTAs.
            const bool compact = bm == 32 && k <= 64 * 128 && cols > 4 * 32 && cols <= 6 * 32 && allow_tuning();
            if (auto c = try_1wave(32, 128, 16, 16, k >= 4096 && !compact ? 6 : 5)) return c;
            return balance_waves(pick(bm, 64, 128, 16, 32, 5));
        }
        if (bm == 48) {
            if (auto c = try_1wave(32, 128, 16, 16, 5)) return c;
            return balance_waves(pick(48, 64, 128, 16, 32, 4));
        }
        // Seven 36 KiB CTAs cover more than three BN64 panels without
        // leaving a sparsely populated fourth panel on each CU.
        if (k >= 1024 && k < 2048 && n > 3LL * 64 * physical_sms && n <= 7LL * 32 * physical_sms &&
            allow_tuning())
            return pick(64, 32, 128, 32, 16, 3);
        for (int bn : {32, 64})
            for (int s : {5, 4})
                if (auto c = try_1wave(bn, 128, 32, 16, s)) return c;
        return balance_waves(pick(64, 128, 128, 32, 32, 3));
    }

    const int mma_m = cf_ceil_div(m, 16) * 16;
    const int panel_m = cf_ceil_div(m, 32) * 32;
    // Size the grid for one wave before falling back to the shared INT8 table.
    // Explicit runtime LUTs and user configurations bypass this selector.
    if (automatic) {
        const int cols = cf_ceil_div(n, physical_sms);
        const bool deep = k >= 8 * 512 && k % 512 == 0 && cols > 64 && cols <= 96 && m <= 96;
        // Split deep K panels into two warp columns when a BK512
        // ring would leave fewer than three stages or too few active CUs.
        if ((deep || k <= 4 * 128) && allow_tuning()) {
            if (!deep) {
                if (auto cfg = select_fp8_short_grid(m, n, k, physical_sms)) return cfg;
            } else if (4LL * n >= 3LL * 96 * physical_sms) {
                return pick(mma_m, 96, 256, 16, 48, 5);
            } else if (3 * (mma_m + 80) * 512 > kSmemPerCu) {
                return pick(mma_m, 80, 256, 32, 16, 5);
            }
        }
        // A fourth BK512 stage that only preloads the last tile delays the drain.
        if (k == 4 * 512 && cols > 16 && cols <= 32 && m <= 96)
            return pick(mma_m, 32, 512, 16, 16, 3);
        // Split a tall panel into two rows while both rows still fit on the device.
        if (m > 96 && cols > 32 && 2 * cf_ceil_div(n, 96) <= physical_sms &&
            k >= 16 * 256 && k <= 32 * 256 && k % 256 == 0)
            return pick(64, 96, 256, 32, 32, 5, false);
        // One CTA per CU avoids reading the same B panel on two M rows.
        if (m > 96 && cols > 288 && cols <= 320 && n % 64 == 0 &&
            k >= 28 * 128 && k <= 40 * 128)
            return pick(128, 320, 128, 32, 64, 4);
    }
    // Keep four BK256 stages for deep reductions. If the last warp row
    // no longer fits, three 48-column warp groups can use six BK128 stages.
    const bool long_panel = k >= 4096 && k <= 8192 && k % 512 == 0;
    const int max_columns = std::min(160, kSmemPerCu / (4 * 256) - (k < 6144 ? mma_m : panel_m));
    if (long_panel && k >= 6144 && n % 64 == 0 && n > int64_t(max_columns) * physical_sms &&
        n <= 3LL * 48 * physical_sms && allow_tuning())
        return pick(panel_m, 144, 128, 32, 48, 6);
    // Two BN64 panels per CU can be replaced by a single aligned BN128
    // panel. Use three stages for eight K steps to shorten the drain.
    const bool short_panel = m > 96 && n % 128 == 0 && n > 96LL * physical_sms && n <= 128LL * physical_sms &&
                             k >= 2048 && k <= 3072 && k % 256 == 0;
    if ((short_panel || long_panel) && n > (m <= 96 ? 96LL : 64LL) * physical_sms &&
        n <= int64_t(max_columns) * physical_sms && allow_tuning()) {
        const int bn = cf_ceil_div(cf_ceil_div(n, physical_sms), 32) * 32;
        // Keep the dense eight-warp tile on aligned BN128 grids below 90% fill.
        // BK256 pays off on long reductions or when it merges two BN64 tiles.
        if (!short_panel && !deep_gemm::fp8_dense_long_k(k) && bn == 128 &&
            n % bn == 0 && 10LL * n <= 9LL * physical_sms * bn)
            return std::nullopt;
        const int stages = k == 8 * 256 ? 3 : kSmemPerCu / ((panel_m + bn) * 256);
        return pick(panel_m, bn, 256, 32, 32, stages);
    }

    // Replace two resident BN128 panels with one five-stage panel. On an
    // N tail, five 48-column warp groups still fit in one wave up to BN240.
    if (k >= 4096 && k <= 5120 && n > 192LL * physical_sms && n <= 256LL * physical_sms &&
        allow_tuning()) {
        // Spread aligned warp columns across more CUs while they still fit one wave.
        if (n % 32 == 0 && n <= 224LL * physical_sms)
            return pick(128, 224, 128, 64, 32, 5);
        if (n % 256 == 0) return pick(128, 256, 128, 32, 64, 5);
        // Trim one unused MMA row, retaining the tail predicate for partially filled rows.
        if (m > 96 && mma_m < panel_m && cf_ceil_div(n, 240) == physical_sms && n % 240 != 0)
            return pick(mma_m, 240, 128, mma_m, 16, 5);
        if (n <= 240LL * physical_sms) return pick(128, 240, 128, 32, 48, 5);
    }

    // Avoid paying for a sparse last wave with a wide N tile.
    if (!restricted_sm && !tail_safe && n % 16 == 0 && k >= 6144 && k % 512 == 0) {
        const int64_t wave_n = int64_t(physical_sms) * (m <= 96 ? 320 : 256);
        const auto padded_n = (n + wave_n - 1) / wave_n * wave_n;
        if (m <= 96 && n <= 2 * wave_n && 100LL * n >= 98 * padded_n)
            return m <= 80 ? pick(80, 320, 128, 16, 64, 5) : pick(96, 320, 128, 32, 64, 4);
        // Widen by one MMA column if the tail would force a second wave.
        // BM80 and BM96 both use 21 warps, with four stages fitting in 256 KiB.
        const int64_t panel = 320LL * physical_sms;
        if (n <= 3 * panel) {
            const auto padded = (n + panel - 1) / panel * panel;
            const bool full = m > 96 && 100LL * n >= 98 * padded;
            const bool short_tail = n > panel && n <= 336LL * physical_sms;
            if ((full || short_tail) && !overridden &&
                !deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, deep_gemm::GemmType::Normal)) {
                if (m <= 80) return pick(80, 336, 128, 80, 16, 4);
                if (m <= 96) return pick(96, 336, 128, 32, 48, 4);
                return full ? pick(128, 320, 128, 32, 80, 4) : pick(128, 336, 128, 32, 48, 4);
            }
        }
        if (m > 96 && n >= 4 * wave_n && 100LL * n >= 96 * padded_n) {
            // Two 128 KiB CTAs keep 16 warps per CU. Split when the last
            // wave has room for another BN128 tile. Keep five stages for longer K.
            if (padded_n - n >= 128 && k < 8192) return pick(128, 128, 128, 32, 64, 4);
            return pick(128, 256, 128, 32, 64, 5);
        }
    }

    // Two BN128 CTAs per CU. Let the adaptive panel cover a sparse last wave.
    const int64_t wave_n = 2LL * physical_sms * 128;
    if (m <= 96 && !restricted_sm && !tail_safe && n % 16 == 0 &&
        n >= 4 * wave_n && k >= 5120 && k % 512 == 0 && (n - 1) % wave_n >= wave_n / 2)
        return m <= 80 ? pick(80, 128, 128, 16, 64, 4) : pick(96, 128, 128, 32, 32, 4);

    // Fit a single wave using three BN64 CTAs per CU, or two BN128
    // CTAs when BM96 can cover M without another row of warps.
    const auto narrow_limit = 3LL * physical_sms * 64;
    const bool three_ctas = n <= narrow_limit &&
        ((k >= 384 && k < 2048 && n >= 4096) ||
         (long_panel && n % 64 == 0 && n > (panel_m <= 96 ? 160LL : 176LL) * physical_sms));
    const bool two_ctas = m <= 96 && k >= 512 && k <= 3072 && n > narrow_limit && n <= 2LL * physical_sms * 128;
    // Four BN64 CTAs duplicate A. A single panel can use five stages instead.
    const bool merge_ctas = m > 96 && k >= 1024 && k < 2048 && n % 64 == 0 &&
                           n > narrow_limit && n <= 4LL * physical_sms * 64;
    const bool one_wave = (three_ctas || two_ctas || merge_ctas) && allow_tuning();
    if (one_wave && merge_ctas)
        return pick(128, cf_ceil_div(n, 32 * physical_sms) * 32, 128, 64, 32, 5);
    if (one_wave && two_ctas && mma_m < panel_m && k >= 1024 && k < 2048 && n <= 224LL * physical_sms)
        return pick(mma_m, 224, 128, mma_m, 16, 6);
    if (one_wave && two_ctas) return pick(96, 128, 128, 32, 32, 4);
    if (one_wave || (n >= 4096 && n <= 7168 && k >= 2048 && k <= 3072)) {
        // BM128 needs 96 KiB at four stages. Use the extra stage beyond eight
        // K steps only when two resident CTAs per CU still cover the grid.
        const bool deeper = one_wave && n <= 2LL * physical_sms * 64 && k > 8 * 128;
        return pick(m <= 96 ? 96 : 128, 64, 128, 32, 32, (m <= 96 || deeper) ? 4 : 3);
    }
    // On the fallback path two resident BN64 CTAs can cover each CU.
    // Keep the FP8 K loop short even when the built-in INT8 table uses BK64.
    if (automatic && n > 64LL * physical_sms && n <= 2LL * 64 * physical_sms &&
        k >= 4 * 256 && k < 8 * 256 && k % 256 == 0) {
        const auto lut = deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, deep_gemm::GemmType::Normal);
        if (!lut || std::get<2>(*lut) == 64)
            return m <= 96 ? pick(96, 64, 256, 32, 32, 3) : pick(128, 64, 256, 32, 32, 2);
    }
    if (tail_safe) return pick((m <= 96) ? 96 : 128, 64, 128, 32, 32, 3);
    return std::nullopt;
}

inline std::optional<Fp8CuteFreeConfig> fp8_decode_fallback(
    int m, int n, int k, int physical_sms, bool require_tail_safe) {
    const int cols = cf_ceil_div(n, physical_sms);
    const int bm = cf_ceil_div(m, 16) * 16;
    // Reuse the dense tile when BN64 needs multiple waves or a single BK512
    // panel cannot fit three stages. Preserve its warp shape on wide panels.
    const bool shallow = cols <= 64 && k >= 4 * 512 &&
                         3 * (bm + cf_ceil_div(cols, 16) * 16) * 512 > kSmemPerCu;
    // On short reductions, keep the dense selector's M split if a single
    // row of BN64 tiles would leave at least half of the CUs idle.
    const bool split_m = 2LL * cf_ceil_div(n, 64) <= physical_sms && k > 3 * 128 && k < 4 * 512 && k % 128 == 0;
    if (m > 64 && (cols > 64 || shallow || split_m) && n % 16 == 0) {
        int wk = 0;
        const bool adaptive = deep_gemm_adaptive::int8_adaptive_enabled(m, n, k);
        auto tile = adaptive ? deep_gemm_int8::get_adaptive_configs_int8(m, n, k, physical_sms)
                             : deep_gemm_int8::get_best_configs_dense_ppu1v5(m, n, k, 1, physical_sms);
        deep_gemm_int8::refine_fp8_dense_panel(m, n, k, physical_sms, adaptive, tile, wk);
        auto& [sms, block_m, bn, bk, wm, wn, stages, smem] = tile;
        if (stages == 2 && bk == 128 && !wk)
            deep_gemm::apply_fp8_s2_two_rows(m, n, k, sms, block_m, bn, wm, wn);
        // For short K, two BK256 stages expose the drain. Keep the same
        // warp columns and allow one more refill in the same TSM budget.
        if (!wk && bk == 256 && stages == 2 && block_m == wm && wn == 16 &&
            bn > 256 && k >= 1024 && k <= 2048 && k % 256 == 0) {
            bk = 128;
            stages = 3;
        }
        const bool fits_grid = split_m && block_m < m &&
            int64_t(cf_ceil_div(m, block_m)) * cf_ceil_div(n, bn) <= physical_sms;
        // Split a wide two-stage panel into two narrower waves when the
        // extra alignment saves columns. Prefetch the second during writeback.
        if (!wk && block_m == wm && m <= wm && stages == 2 && bk == 128 && wn > 32 &&
            cols > 512 && cols <= bn && k >= 16 * bk && k % bk == 0) {
            const int width = cf_ceil_div(cols, 2 * 32) * 32;
            if (2 * width < bn && 4 * (block_m + width) * bk <= kSmemPerCu)
                return make_fp8_cute_free_config(block_m, width, bk, wm, 32, 4, m, n, k, 1,
                                                 physical_sms, physical_sms, false);
        }
        // Balance the columns over three-stage panels when the final
        // wave leaves less than one warp column of padding per CU on average.
        if (!wk && block_m >= m && bm > 80 && bn > 512 && stages == 2 && bk == 128 &&
            !require_tail_safe && k >= 8 * bk && k <= 12 * bk && k % bk == 0 && n % 64 == 0) {
            constexpr int wn = 32, max_bn = 14 * wn;
            const int waves = cf_ceil_div(cols, max_bn);
            if (cols > (max_bn - wn) * waves && deep_gemm_int8::fp8_panel_occupancy(
                    bm, max_bn, bk, bm, wn, 3 * (bm + max_bn) * bk) > 0)
                return make_fp8_cute_free_config(bm, max_bn, bk, bm, wn, 3, m, n, k, 1, physical_sms, physical_sms);
        }
        if ((split_m ? fits_grid : (block_m >= m || shallow)) && bk <= 512) {
            auto cfg = make_fp8_cute_free_config(block_m, bn, bk, wm, wn, stages, m, n, k, 1, physical_sms, physical_sms,
                                                 true, wk ? bk / wk : 1);
            // Wide panels already consume a full CU. Keep the dense selector's
            // launch bounds even if the register estimate rounds below one CTA.
            const bool wide = !wk && bn > 512;
            if (cfg && (wide || deep_gemm_int8::fp8_panel_occupancy(block_m, bn, bk, wm, wn, cfg->smem_bytes) > 0)) {
                // Keep B's default cache hint for multi-wave grids. Stage scales
                // on short grids with a steady K loop, and for partial K loads.
                const bool stage_scales = cfg->grid_x <= physical_sms && k > cfg->num_stages * bk;
                if ((cfg->warps_k == 2 && cfg->num_stages == 2) ||
                    (wide && stage_scales && block_m == wm && wn == 32 && cfg->num_stages == 2 && k >= 16 * bk) ||
                    (!wk && block_m / wm >= 4 && wn >= 64 && (stage_scales || k % bk)))
                    cfg->b_cache_policy = 1;
                return cfg;
            }
        }
    }
    auto pick = [&](int bn, int bk, int wm, int wn, int stages, int b_policy = 3) {
        auto cfg = make_fp8_cute_free_config(bm, bn, bk, wm, wn, stages, m, n, k, 1, physical_sms, physical_sms);
        if (cfg) cfg->b_cache_policy = b_policy;
        return cfg;
    };
    if (cols <= 3 * 64) {
        // A single K load needs little parallelism per CTA. Use ordinary
        // cached loads for compact weights instead of the .rt hint.
        if (k < 128) return pick(32, 128, 16, 16, 2, 1);
        if (k <= 3 * 128) return pick(32, 128, 16, 16, 3);
        // One CTA per CU can use the full ring to shorten a long reduction.
        if (cols <= 64 && k >= 4 * 512) {
            const int bn = cf_ceil_div(cols, 16) * 16;
            // Merge pairs of warp rows when a narrow full-K panel would
            // otherwise need more than sixteen warps to read the same B tile.
            const bool merge = bm % 32 == 0 && (bm / 16) * (bn / 16) > 16 &&
                               k >= 8 * 512 && k <= 16 * 512 && k % 512 == 0;
            return pick(bn, 512, merge ? 32 : 16, 16, std::min(5, kSmemPerCu / ((bm + bn) * 512)));
        }
        if (cols <= 2 * 64) {
            if (bm == 16) return pick(64, 256, 16, 16, 4, 1);
            return pick(64, 128, 16, 32, bm == 64 ? 4 : 5, 1);
        }
        // Two BN96 panels avoid a lightly loaded third BN64 panel.
        return pick(96, 128, 16, bm == 16 ? 16 : 32, 5);
    }
    // Spend TSM on a deeper pipeline while the N grid still fits in one wave.
    const int needed = cf_ceil_div(cols, 64);
    auto fits = [&](int bk, int wm, int stages) {
        return deep_gemm_int8::fp8_panel_occupancy(bm, 64, bk, wm, 32, stages * (bm + 64) * bk) >= needed;
    };
    if (fits(128, 16, 3)) return pick(64, 128, 16, 32, 3);
    const int wm = bm == 64 ? 32 : 16;
    if (!fits(128, 16, 2) && fits(64, wm, 3)) return pick(64, 64, wm, 32, 3);
    return pick(64, 128, 16, 32, 2);
}

// Reuse the adaptive panel before falling back to compact full-device decode tiles.
inline std::optional<Fp8CuteFreeConfig> select_fp8_dense_cute_free_config(
    int m, int n, int k, int num_sms, int physical_sms, bool require_tail_safe = false) {
    if (auto cfg = preferred_fp8_dense_cute_free_config(m, n, k, num_sms, physical_sms, require_tail_safe))
        return cfg;
    const bool restricted = num_sms > 0 && num_sms < physical_sms;
    const bool adaptive_override = deep_gemm_adaptive::int8_adaptive_override().has_value();
    if (!require_tail_safe && !(n & 1) && (restricted || adaptive_override))
        return refine_fp8_dense_wave(m, n, k, num_sms, physical_sms, std::nullopt);
    if (m <= 0 || m > 128 || n <= 0 || k <= 0 || k % 16 || physical_sms <= 0)
        return std::nullopt;
    // A restricted grid can miss the preferred panel on a partial K tile.
    // Keep scalar BF16 stores when CUTLASS3's paired stores would be unaligned.
    if (restricted)
        return make_fp8_cute_free_config(cf_ceil_div(m, 16) * 16, 64, 128, 16, 32, 3,
                                         m, n, k, 1, num_sms, physical_sms);
    if (num_sms != physical_sms || adaptive_override) return std::nullopt;

    // Preserve the built-in tile. Only the persistent scheduler handles multiple M tiles.
    if (auto lut = deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, deep_gemm::GemmType::Normal)) {
        const auto& [bm, bn, bk, wm, wn, stages] = *lut;
        return make_fp8_cute_free_config(bm, bn, bk, wm, wn, stages, m, n, k, 1, num_sms, physical_sms);
    }
    auto panel = fp8_decode_fallback(m, n, k, num_sms, require_tail_safe);
    return require_tail_safe ? panel : refine_fp8_dense_wave(m, n, k, num_sms, physical_sms, panel);
}

// Select Cute-Free FP8 PTPC config for batched (G > 1, fp8_einsum) small/medium-M.
inline std::optional<Fp8CuteFreeConfig> select_fp8_batched_cute_free_config(
    int m, int n, int k, int groups, int num_sms, int physical_sms, bool require_tail_safe = false) {
    if (groups <= 0 || m <= 0 || m > 256 || n < 64 || k < 128 || (k % 128) != 0 || physical_sms <= 0)
        return std::nullopt;

    auto pick = [&](int bm, int bn, int wm, int wn, int s) {
        return make_fp8_cute_free_config(bm, bn, 128, wm, wn, (k <= 512) ? 2 : s,
                                         m, n, k, groups, num_sms, physical_sms, true);
    };
    if (m <= 16) return pick(16, 64, 16, 32, 4);
    if (m <= 32) {
        if (k > 512 && k <= 2048 && n >= 128 && (n % 128) == 0 &&
            static_cast<int64_t>(groups) * (n / 128) >= physical_sms)
            return pick(32, 128, 16, 32, 6);
        return pick(32, 64, 16, 16, 4);
    }
    if (m <= 48) return pick(48, 64, 16, 32, 4);
    if (m <= 64) {
        if (k <= 512) return pick(64, 64, 32, 32, 2);
        if (n >= 256 && k >= 1024 &&
            static_cast<int64_t>(groups) * cf_ceil_div(n, 128) > static_cast<int64_t>(physical_sms) * 2 &&
            static_cast<int64_t>(groups) * cf_ceil_div(n, 256) <= static_cast<int64_t>(physical_sms) * 2)
            return pick(64, 256, 32, 64, 3);
        return pick(64, (n >= 128) ? 128 : 64, 32, 32, 4);
    }
    if (m <= 128) {
        const int bn = (n >= 256) ? 256 : ((n >= 128) ? 128 : 64);
        return pick(128, bn, 32, (bn >= 128) ? 64 : 32, 4);
    }
    if ((n & 1) != 0 || require_tail_safe) return pick(128, 64, 32, 32, 3);
    return std::nullopt;  // Even-N M > 128: Cutlass3 is faster.
}

} // namespace deep_gemm_fp8_cf
