#pragma once

#include <algorithm>
#include <cstdint>

namespace deep_gemm_bf16_common {

constexpr int buffered_ctas = 39;

constexpr int buffered_tn_group(int m, int n, int k) {
    if (k < 4096) return 2;
    if (m >= 4LL * n) return 1;
    if (m < 4096 || m > n || k >= 16384) return 7;
    // Three rows evenly divide the wave. Keep larger groups for paired
    // loads when eight subtiles per tail tile spill into a second wave.
    const int tail = (1LL * (m / 256) * (n / 256)) % buffered_ctas;
    return 2LL * k >= n && 4 * tail <= buffered_ctas && 8 * tail > buffered_ctas ? 7 : 3;
}

// Four full stages can carry an entire weight panel across output tiles.
constexpr bool wide_nt_pipeline(int m, int n, int k) {
    // Buffered NT can run a standalone M tail with four 48-row warps.
    const int tail = m % (2 * 256);
    if (tail > 0 && tail <= 192 && m / 256 + 1 < buffered_ctas && k % 512 == 0) return false;
    return k >= 4096 && k % 256 == 0 && n % 256 == 0 && n >= 4LL * k;
}

// TN masks the final K tile along the row dimension. The epilogue writes eight
// BF16 values per vector, including the last (possibly partial) N tile.
constexpr int buffered_output_shape_stages(int m, int n, int k, bool tn = false) {
    if (m <= 0 || n <= 0 || n % 8 || (tn && (m % 256 || n % 256)) || k < 192 || (!tn && k % 64)) return 0;
    // Four stages spill registers on deep transposed reductions.
    if (tn && k >= 2048) return 3;
    // Prefer a complete ring for cross-tile prefetch. Otherwise drain and
    // restart the three-stage pipeline between output tiles.
    const int tiles = 1 + (k - 1) / 64;
    return tiles % 3 == 0 ? 3 : tiles % 4 == 0 ? 4 : 3;
}

// The 256x256 buffered kernel uses 39 persistent CTAs on M890P. Keep
// the existing tile selector unless there are at least three full tile
// columns and two full waves of complete tiles to amortize startup and tails.
// Long-K NT has an additional tile comparison beyond K = 2M.
constexpr bool buffered_output_automatic(int m, int n, int k, bool tn = false, bool nn = false,
                                         bool nt_long_k = false) {
    constexpr int tile_size = 256;
    const bool shape_ok = tn ? (m % tile_size == 0 && n % tile_size == 0)
        : nn ? (n % tile_size == 0 && k % 64 == 0)
             : (k <= m || (nt_long_k && k <= 2LL * m));
    return m >= 1024 && n / tile_size >= 3 && shape_ok &&
           1LL * (m / tile_size) * (n / tile_size) >= 2 * buffered_ctas;
}

constexpr int buffered_output_stages(int m, int n, int k, int scheduled_cus,
                                    int physical_cus, bool m890, bool eligible, bool tn = false) {
    return eligible && m890 && scheduled_cus == buffered_ctas && physical_cus == buffered_ctas
        ? buffered_output_shape_stages(m, n, k, tn) : 0;
}

// Long-K NT/NN benefit from the fourth ring slot when the K tile count fills
// both three- and four-stage rings. Prefer expanding NN grids with no split tail.
constexpr int buffered_output_ring_stages(int k, int stages, bool prefer_full_ring) {
    if (!stages) return 0;
    return prefer_full_ring && k >= 4096 && ((k - 1) / 64 + 1) % 12 == 0 ? 4 : stages;
}

constexpr int64_t output_tiles(int m, int n, int rows, int cols) {
    return ((m + int64_t(rows) - 1) / rows) * ((n + int64_t(cols) - 1) / cols);
}

constexpr int64_t output_waves(int m, int n, int rows, int cols, int sms) {
    const auto tiles = output_tiles(m, n, rows, cols);
    return (tiles + sms - 1) / sms;
}

struct Bf16TailTile {
    int bm = 0, bn = 0, wm = 0, wn = 0, stages = 0, bk = 64;
    int strip_group = 0;

    constexpr bool enabled() const { return bm != 0; }
    constexpr int split_m() const { return bm ? (256 + bm - 1) / bm : 0; }
    constexpr int split_n() const { return bn ? 256 / bn : 0; }
};

// Keep the cost model and the launcher's last wave on the same tile.
constexpr Bf16TailTile bf16_tail_tile(int m, int n, int k, int sms, bool nn,
                                      bool tn = false, bool square_ring = false,
                                      int group = 1) {
    if (sms <= 0 || n % 256 || (tn && group <= 0)) return {};
    const int rows = 1 + (m - 1) / 256, cols = n / 256;
    const int64_t blocks = int64_t(rows) * cols;
    const int tail = blocks % sms;
    if (!tail || 2 * tail > sms || tail > cols) return {};
    // For shorter TN reductions, keep all eight subtiles per parent in one wave.
    if (k < 4096 && !square_ring && !(tn && k >= 2048 && 8 * tail <= sms)) return {};
    const bool small = 4 * tail <= sms;
    if (tn) {
        // Fill idle CUs on sparse serpentine tails with narrower subtiles.
        if (k >= 4096 && 8 * tail <= sms && 16 * tail > sms)
            return {64, 64, 32, 32, 6};
        // Use contiguous row strips when the last column can absorb the excess CTAs.
        if (square_ring && !small) {
            // Three parent rows span four strips and divide a 39-CTA wave evenly.
            constexpr int strip = 192;
            for (int g : {k >= 4096 ? 3 : group, group}) {
                const int last = std::min(tail, 1 + (rows - 1) % g);
                const int needed = (256 * last + strip - 1) / strip;
                if (4 * (tail - last) + 2 * needed <= sms)
                    return {strip, 128, 48, 64, 3, 128, g};
            }
        }
        const bool reversed = ((rows - 1) / group) & 1;
        // Keep long forward-order TN tails within one wave of subtiles.
        if (!reversed && 8 * tail > sms && int64_t(k) * n > 384LL * 1024 * 1024)
            return small ? Bf16TailTile{128, 128, 64, 32, 4} : Bf16TailTile{};
    } else if (nn && m % 256) {
        if (n > 2LL * k || (n < k && (m < 2048 || 2LL * n < k))) return {};
        // Deep grids hide the unpaired row.
        if ((rows & 1) && !small && blocks >= 8LL * sms) return {};
    } else if (!nn && k > n && k < 2LL * n && rows >= 64 && !small) {
        return {};
    }
    if (small && (!nn || m % 256 || blocks <= 21LL * sms)) {
        // Only TN masks the final K strip. Keep two resident CTAs for multiple waves.
        const bool deep = 8 * tail <= sms && (tn || k % 128 == 0);
        // Use more warps when a single wave cannot hide load latency.
        return {64, 128, deep ? 32 : 64, 32, 4, deep ? 128 : 64};
    }
    const bool square = square_ring || (!tn && (!nn || m % 256));
    return {128, square ? 128 : 256, 64, 64, 4};
}

struct BufferedOutputPlan {
    Bf16TailTile tail;
    int main_m, group, stages;
    bool wide, carry, aligned_m, any_m, write_through, serpentine;
    bool short_row, pack_row, idle_row = false;

    constexpr bool split_tail() const { return !short_row && tail.enabled(); }
    constexpr int split_m() const { return short_row ? 1 : tail.split_m(); }
};

// Apply after selecting the persistent 256x256 kernel on M890P.
template <bool RowBias, bool TN, bool NN>
constexpr BufferedOutputPlan buffered_output_plan(int m, int n, int k, int ring_stages) {
    constexpr int sms = buffered_ctas;
    const int k_tiles = 1 + (k - 1) / 64;
    const bool carry = TN && !RowBias && k_tiles <= 31 && ring_stages == 3 &&
                       k_tiles % 3 != 0 && k >= 257;
    const int default_group = TN ? buffered_tn_group(m, n, k)
        : (!NN && k >= 2LL * n && m > 16384 ? 1 : 2);
    const bool nt_mid_aspect = !TN && !NN && k > n && k < 2LL * n;
    const bool serpentine = k >= 4096 && !nt_mid_aspect && !(NN && n >= 2LL * k);
    const bool wide = !RowBias && !TN && !NN && k <= m && wide_nt_pipeline(m, n, k);
    const bool long_grid = m > 63 * 256;
    // Estimate the extra waves needed for the final partial row.
    const int cols = n / 256, rem = m % 256;
    const int full_wave_tail = int64_t(m / 256) * cols % sms;
    // Each idle CTA can process two half-height tiles in the last wave.
    const int idle = sms - full_wave_tail;
    const bool partial = m >= 2048 && rem && n % 256 == 0 && k >= 4096;
    // A narrow NT tail can use the idle CTAs without a separate split kernel.
    const bool narrow_nt = !NN && !RowBias && k > 2LL * n && n % 256 == 0 &&
                           rem && rem <= 64 && (m / 256 / default_group) % 2 == 0;
    if (!TN && ((long_grid && k == n && partial && rem <= 128) || narrow_nt) &&
        ring_stages && k_tiles % ring_stages == 0 &&
        cols <= sms && cols > idle && cols <= 2 * idle) {
        const int stages = buffered_output_ring_stages(k, ring_stages, !NN);
        return {{}, m, default_group, stages, false, false, false, false, false,
                serpentine, false, false, true};
    }
    const bool extra_wave = full_wave_tail == 0 ||
        (2 * full_wave_tail >= sms && full_wave_tail + cols > sms);
    const bool square_ring = TN && m == n && ring_stages == 3 && k >= 2048 && !carry;
    auto tail_plan = wide || (RowBias && m < 2048 && k <= 2LL * m)
        ? Bf16TailTile{}
        : bf16_tail_tile(m, n, k, sms, NN, TN, square_ring, default_group);
    const int scheduler_group = tail_plan.strip_group ? tail_plan.strip_group : default_group;
    // Preserve the existing tile split when it can already cover the last wave.
    const bool nt_row = !TN && !NN && !RowBias && !wide && !tail_plan.enabled() &&
                        m >= 4096 && rem <= 64;
    const bool single_wave = cols <= sms && extra_wave &&
        (RowBias || rem <= 64 || !full_wave_tail || 2 * full_wave_tail >= sms + cols ||
         (NN && m >= 4096 && !tail_plan.enabled()));
    // A wide NN row can require two extra waves even with a full main grid.
    const bool two_waves = NN && n >= 2LL * k && cols > sms && cols <= 2 * sms &&
                           (!full_wave_tail || full_wave_tail + cols > 2 * sms);
    // A separate 192-row strip can save one quarter of the final NN wave.
    const bool strip = NN && m >= 4096 && !tail_plan.enabled() && rem > 128 && rem <= 192;
    const bool short_row = (NN || RowBias || nt_row) && !long_grid && partial &&
                           (rem <= 128 || strip) && (single_wave || two_waves);
    // Two resident CTAs can absorb an extra NT wave without splitting columns.
    const int packed_tiles = 2 * full_wave_tail + cols;
    const bool spill = cols < sms && full_wave_tail + cols > sms;
    const bool dual_cta = !NN && !RowBias && tail_plan.bm == 128 && tail_plan.bn == 128 &&
        spill && packed_tiles <= 2 * sms;
    const bool fold_tail = !TN && !RowBias && tail_plan.bm == 64 && tail_plan.bn == 128 &&
        spill && 2 * packed_tiles <= 3 * sms;
    const bool pack_nn = NN && long_grid && k > 2LL * n && !tail_plan.enabled() &&
        cols < sms && extra_wave && packed_tiles <= 2 * sms;
    const bool pack_long = long_grid && 2 * cols >= sms && packed_tiles <= sms && k % 128 == 0;
    const bool pack_row = !TN && !wide && partial && rem <= 128 && full_wave_tail &&
        (pack_long || pack_nn || (!long_grid && (packed_tiles <= sms || dual_cta || fold_tail)));
    const int main_m = short_row || pack_row ? m - rem : m;
    const bool aligned_m = (TN || NN || pack_row || (nt_row && short_row)) &&
                           !carry && main_m % 256 == 0;
    if (pack_row) {
        tail_plan = fold_tail ? Bf16TailTile{128, 128, 64, 64, 2} :
            Bf16TailTile{128, 256, 64, pack_long ? 32 : 64, (dual_cta || pack_nn) ? 2 : 4};
    } else if (short_row && strip) {
        tail_plan = Bf16TailTile{192, 128, 48, 64, 3};
    } else if (short_row) {
        // Keep the wider tile only when one CTA per column fits a wave.
        const int width = NN && n > k && single_wave && 2 * cols > sms ? 256 : 128;
        tail_plan = rem <= 64 ? Bf16TailTile{64, 128, 64, 32, 4} : Bf16TailTile{128, width, 64, 64, 4};
    }
    const bool split_tail = !short_row && tail_plan.enabled();
    const bool compact_row = !split_tail && (m / 256) % 2 == 0 && rem <= 192;
    const bool any_m = !wide && main_m % 256 != 0 &&
                       (long_grid || (m >= 4096 && !compact_row));
    const bool write_through = TN && !RowBias && !carry && !wide &&
        !split_tail && k <= 12 * 64 && output_tiles(m, n, 256, 256) <= 16LL * sms;
    // Keep three stages for noncompact masked rows on short NN grids.
    const bool full_nn = n > k && (aligned_m || (n > 2LL * k && 2LL * m >= k &&
                                               !tail_plan.enabled() && (compact_row || any_m)));
    const int stages = wide ? 4 : buffered_output_ring_stages(k, ring_stages, !TN && (!NN || full_nn));

    return {tail_plan, main_m, scheduler_group, stages, wide, carry, aligned_m, any_m,
            write_through, serpentine, short_row, pack_row};
}

// Compare actual wave counts only when the selected tile saves rows.
constexpr bool buffered_nn_wave_prefer(int m, int n, int k, int sms, int bm, int bn,
                                       bool wave_region, bool prefer_buffered) {
    const bool tall = bm == 320 && bn == 256;
    if (tall && m >= 16384 && n <= 2LL * k) return true;
    if (!prefer_buffered || bm <= 256 || (!wave_region && (!tall || k <= n)))
        return prefer_buffered;
    const auto selected = output_waves(m, n, bm, bn, sms);
    const auto buffered = output_waves(m, n, 256, 256, sms);
    if (!wave_region) return buffered - selected < 20;
    const auto padded = [=](int rows) { return (1 + (m - 1LL) / rows) * rows; };
    // For equal wave work, keep the taller tile if it saves a wave and row padding.
    if (tall && n > k && buffered == selected + 1 && selected * bm == buffered * 256 &&
        padded(bm) < padded(256))
        return false;
    // At seven or eight waves, over 2% more padding erases the pipeline gain.
    return !(selected >= 7 && selected <= 8 && k >= n && buffered > selected &&
             padded(256) * 100 > padded(bm) * 102);
}

// Compare the selected tile with 256x256 buffering in GEMM coordinates.
constexpr bool buffered_nn_prefer(int m, int n, int k, int num_sms,
                                  int bm, int bn, int bk, int wm, int wn) {
    if (bm == 256 && bn == 256)
        return bk == 64 && wm == 64 && wn == 64;
    if (bk != 64 || num_sms <= 0) return false;
    if (bm == 320 && bn == 256 && (n > k || m % 256 == 0)) {
        // Keep the overlap pipeline on large, shallow grids.
        return !(n > k && k <= 6144 && buffered_output_shape_stages(m, n, k) == 3 &&
                 output_waves(m, n, bm, bn, num_sms) >= 50);
    }
    if (bm == 256 && bn == 320) return m >= 4LL * n;
    if (bn != 256 || (bm != 128 && bm != 320) || (bm == 320 && k > 2LL * n))
        return false;
    const auto selected = output_waves(m, n, bm, bn, num_sms);
    const auto buffered = output_waves(m, n, 256, 256, num_sms);
    return bm == 128 ? buffered < selected : buffered * 4 < selected * 5;
}

// Row bias can use a partial M tile to reach the two-wave minimum.
// Plain NT counts only complete M tiles and also accepts 192- and 256-row tiles.
constexpr bool buffered_nt_prefer(int m, int n, int k, int sms,
                                  int bm, int bn, int bk, bool row_bias) {
    if (bk != 64 || bn != 256 || sms <= 0 || m < 1024 || n < 3 * 256 || n % 256 || k % 64)
        return false;
    const auto blocks = row_bias ? output_tiles(m, n, 256, 256) : int64_t(m / 256) * (n / 256);
    if (blocks < 2 * buffered_ctas) return false;
    if (!row_bias && bm == 256) return true;
    return (bm == 128 || (!row_bias && bm == 192)) &&
           output_waves(m, n, 256, 256, sms) < output_waves(m, n, bm, bn, sms);
}

} // namespace deep_gemm_bf16_common
