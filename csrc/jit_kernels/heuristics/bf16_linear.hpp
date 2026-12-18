#pragma once

#include "../../utils/math.hpp"
#include <algorithm>
#include <cstdint>

namespace deep_gemm::linear {

struct Projection {
    int m, n, k;
    bool square = k == n, expand = n > k, contract = n < k;
    // Keep the measured width families here. Other projections use dense GEMM.
    bool video_in = k == 5120 && (square || n == 13824);
    bool joint_in = k == 5376 && (n == 7168 || n == 28672);
    bool video_out = k == 13824 && n == 5120;
    bool joint_out = n == 5376 && (k == 7168 || k == 14336);
    bool attention_in = joint_in && n < 2 * k;
    bool attention_out = joint_out && k < 2 * n;

    bool supported() const {
        return m >= 32 && m <= 131072 && (video_in || joint_in || video_out || joint_out);
    }
};

struct ForwardPlan {
    int m, n, wm, wn, stages, tail_rows;
    bool fixed_warp;
    int parts, column_rows;

    bool use_dense(const Projection& p, bool bias) const {
        return (!bias && p.attention_in && p.m == 512) ||
               (!m && (p.joint_in || p.joint_out) && p.m > 128 && p.m < 512);
    }
};

struct BackwardPlan {
    bool expansion;
    int group;
    bool split_wave, split_row, scaled;
    int tail_rows, short_dx, short_dn;
    bool one_ring;
    int last_steps;
    bool balance;
    int waves, head, tail_bonus;
};

inline ForwardPlan forward_plan(const Projection& p, bool bias) {
    const int m = p.m, n = p.n, rows = m % 256;
    struct Tile { int m, n, wm, wn, stages; };
    // 36-38 panels per wave; halve the count when two row tiles fit.
    const auto output_tile = [&]() -> Tile {
        // A single tall tile avoids a second wave on short projections.
        if (!bias && p.attention_in && m > 384 && m <= 448)
            return m <= 400 ? Tile{400, 192, 80, 64, 3} : Tile{448, 192, 112, 48, 3};
        if (p.expand || (bias && p.joint_out)) return {};
        if (m > 384 && m <= 400) return {400, 144, 80, 48, 3};
        if (p.contract && m > 256 && m <= 288) return {288, 160, 96, 32, 4};
        // 24 warps when two wide panels fit in one wave.
        if (m > 512 && m <= 576) return {288, 320, 48, 80, 3};
        if ((m > 480 && m <= 512) || (p.joint_out && m > 960 && m <= 1024))
            return {256, 288, 64, 48, 3};
        if (p.square && m > 320 && m <= 384)
            return m <= 336 ? Tile{336, 160, 112, 32, 4} : Tile{192, 288, 48, 48, 4};
        if (p.video_out && m > 320 && m <= 384) return {384, 144, 48, 48, 3};
        if (m > 192 && m <= 240) return {240, 144, 48, 48, 4};
        if ((m > 288 && m <= 320) || (m > 576 && m <= 640))
            return {320, 144, 64, 48, 4};
        if ((m > 384 && m <= 480) || (m > 768 && m <= 960))
            return {240, 288, 48, 96, 3};
        if (m > 640 && m <= 768) return {256, 224, 32, 112, 4};
        return {};
    }();
    // A 64-row tail avoids one wave of 128x512 tiles on 39 CUs.
    const int panels = n / 256;
    const int idle = 39 - (m / 256 * panels) % 39;
    const bool short_tail = rows > 0 && rows <= 64 && panels > 39 && panels % 2 == 0 &&
        ((panels > 2 * idle && panels <= idle + 39) ||
         (panels > 2 * (idle + 39) && panels <= 3 * 39));
    // Three CTAs per tile when four do not fit and the last wave has room.
    const int tail = (ceil_div(m, 256) * panels) % 39;
    const bool thirds = (rows == 0 || rows > 128) && 4 * tail > 39 && 3 * tail <= 39;
    // 21 panels and 12 full tiles left: 20 short panels and 17 stripes fit.
    const bool stripe = p.joint_out && m >= 4096 && m < 16384 && idle == 27 &&
                        rows > 0 && rows <= 128;
    // Short rows: match the output panel width on 39 CUs.
    auto tile = [&]() -> Tile {
        if (m <= 64 && !bias && (p.square || p.video_out)) return {64, 160, 16, 32, 4};
        if (m <= 64 && !bias && p.joint_out) return {64, 144, 16, 48, 6};
        if (m <= 128) {
            if (p.joint_out) return {128, 192, 32, 64, 4};
            if (p.attention_in) {
                if (bias) return {128, 128, 32, 32, 4};
                // One wave with a masked final panel.
                if (m <= 64) return {64, 192, 16, 64, 4};
                return {m <= 96 ? 96 : 128, 192, 32, 48, 4};
            }
            if (p.video_in && p.expand) return {128, 384, 64, 64, 4};
            if (p.joint_in) {
                if (m <= 64) return {64, 256, 32, 64, 2};
                if (m <= 96) return {96, 256, 32, 64, 4};
                return {128, 256, 32, 64, 4};
            }
        }
        if (output_tile.m) return output_tile;
        // Fit two or three rows into full waves, masking the final panel.
        if (!bias && p.attention_in &&
            ((m > 512 && m <= 960) || (m > 1024 && m <= 1152)))
            return m <= 640 || (m > 768 && m <= 960) ? Tile{320, 192, 80, 48, 4} : Tile{384, 192, 96, 48, 3};
        // Small up projections within one or two waves.
        if (p.expand && p.video_in) {
            if (m <= 192 || (m > 512 && m <= 576)) return {192, 384, 48, 96, 3};
            if ((m > 256 && m <= 320) || (m > 576 && m <= 640)) return {320, 192, 80, 48, 4};
            if (m > 320 && m <= 384) return {384, 192, 96, 48, 3};
        }
        if (!p.square && !p.video_out) return {};
        if (m <= 128) return {128, 160, 32, 80, 4};
        if (m <= 192) return {192, 160, 48, 80, 4};
        if (m <= 256) return {256, 160, 32, 80, 4};
        if (m <= 288) return {288, 160, 96, 32, 4};
        return {};
    }();
    // Merge up to 64 residual rows into the preceding 256-row strip.
    const int start = std::max(0, m / 256 - 1) * panels % 39;
    const int width = n >= 16384 ? 256 : p.joint_out && start + ceil_div(n, 192) > 39 ? 128 : 192;
    const bool same_waves = ceil_div(start + ceil_div(n, width), 39) ==
                            ceil_div(start + panels, 39);
    const bool output = !bias && p.joint_out && m >= 2048 && m < 8192;
    const int tall_width = start + ceil_div(n, 160) <= 39 ? 160 : 192;
    const bool tall_tail = output && rows > 64 && rows <= 128 &&
                           start + ceil_div(n, tall_width) <= 39;
    const bool wide_tail = output && rows > 128 && rows <= 192 &&
                           idle < panels && idle * 384 >= n;
    const bool merge = m >= 1024 && m < 8192 && rows && rows <= 64 &&
        ((p.joint_out && m >= 2048 && (width == 192 || (start + panels > 39 && same_waves))) ||
         (p.expand && same_waves));
    // Narrow the merged strip only when all panels still fit in the same waves.
    const bool narrow_merge = merge && width == 192 && rows <= 32 &&
        ceil_div(start + ceil_div(n, 160), 39) == ceil_div(start + panels, 39);
    if (merge) tile = {0, narrow_merge ? 160 : width, 0, 0, 0};
    else if (tall_tail) tile.n = tall_width;
    else if (wide_tail) tile.n = 384;
    // Use spare CTAs for a narrower final strip after splitting the full tiles.
    else if (!tile.m && bias && p.contract && panels % 2 == 0 && rows && rows <= 64 &&
             2 * (39 - idle) + ceil_div(n, 192) <= 39)
        tile.n = 192;
    // Fit one short biased row into the remaining CTAs without a new wave.
    else if (!tile.m && bias && (p.square || p.video_out) && m <= n && rows && rows <= 128 &&
             idle < panels && idle * 320 >= n)
        tile.n = 320;
    // Divide sparse final waves along both axes using the idle CTAs.
    const bool sparse = !tile.m && !wide_tail && m > 960 && m <= 8192 &&
                        (rows == 0 || rows > 128) && tail && tail * 4 <= 39 &&
                        (!p.expand || p.attention_in || p.video_in);
    const int parts = !sparse ? 0 : tail * 16 <= 39 ? 16 : tail * 8 <= 39 ? 8 : 4;
    // An unpaired column and its preceding pair can share the final wave.
    const int column_rows = [&]() {
        const int height = m / 256;
        // Repack the unpaired column when the whole remainder fits in one wave.
        if (narrow_merge && !bias && p.joint_out && start && start < height) {
            const int last = (start + 1) * 256 + rows;
            for (int rows : {160, 192})
                if ((n - 256) / 160 + ceil_div(last, rows) <= 39) return rows;
        }
        if (tile.m || rows || !p.joint_out || tail <= height || tail > 3 * height || sparse)
            return 0;
        const int rest = tail - height;
        auto blocks = [](int tiles, int rows) { return ceil_div(tiles * 256, rows); };
        for (int rows : {96, 192})
            if (blocks(height, rows) + blocks(rest / 2, rows) + blocks((rest + 1) / 2, rows) <= 39)
                return rows;
        return 0;
    }();
    const int tail_rows = wide_tail ? (rows <= 160 ? 160 : 192) :
                          tall_tail ? (rows <= 80 && tall_width == 160 ? 336 : 384) :
                          narrow_merge ? 288 : merge ? 320 : tile.m || column_rows ? 0 : stripe ? 192 :
                          thirds ? 96 : short_tail ? 64 : 0;
    // Alternate copy warps only on bias-free projections with compatible strides.
    const bool fixed_warp = bias || p.video_out;
    return {tile.m, tile.n, tile.wm, tile.wn, tile.stages, tail_rows, fixed_warp, parts, column_rows};
}

struct GroupedTail {
    int cols = 0, count = 0, credit = 0, bonus = 0;
};

inline GroupedTail grouped_tail(const Projection& p) {
    constexpr int cus = 39, tile = 256;
    const int m = p.m, n = p.n, k = p.k, panels = k / tile;
    const int cols = panels <= cus ? tile : 192;
    const int heavy = k / cols % cus;
    const int step = panels <= cus ? 2 : 4;
    // Reserve equal full waves, then give the first group extra dX tiles.
    const int x = (m / tile - 1) * panels, wtiles = panels * (n / tile);
    const int base = x / cus - step / 2;
    const int count = (x - base * cus) / step;
    if (k % cols || base < 0 || (x - base * cus) % step || count >= heavy) return {};
    // The other groups receive progressively more dW work.
    const int reduction = m + 64;
    const int cost = n * 5 * cols / (4 * tile);
    const int avg = (wtiles * reduction + x * n + heavy * cost) / cus;
    const int last = (avg - base * n + reduction / 2) / reduction;
    const int low = (avg - (base + step) * n - cost + reduction / 2) / reduction;
    const int rest = wtiles - low * count - last * (cus - heavy);
    const int mid = rest / (heavy - count);
    const int peak = base * n + std::max(last * reduction,
        cost + std::max(mid * reduction, low * reduction + step * n));
    if (low <= 0 || low >= mid || mid >= last || rest % (heavy - count) || peak - avg >= reduction / 3)
        return {};
    return {cols, count, mid - low, last - mid};
}

inline BackwardPlan backward_plan(const Projection& p) {
    constexpr int cus = 39, tile = 256;
    const int m = p.m, n = p.n, k = p.k;
    const bool two_stage = m <= 128;
    const bool expansion = n >= 2 * k;
    const bool contraction = k >= 2 * n;
    const bool wide = expansion || contraction;
    const int busy = (k / tile) * (n / tile) % cus;
    const int dx_tiles = ceil_div(m, tile) * (k / tile);
    const int light = cus - busy;
    int waves;
    if (expansion && n >= 16384) {
        const int shared = dx_tiles - light * int(m / n);
        waves = shared / cus + int(shared % cus > light);
    } else {
        waves = (dx_tiles - ceil_div(light * m, n)) / cus + int(wide);
    }
    const int tail = dx_tiles % cus;
    const bool split_wave = expansion && m < n && tail && 2 * tail <= cus &&
                            (n < 16384 ? tail <= light : m <= k && 2 * tail <= light);
    const int expansion_tail = (dx_tiles + busy * (m / n)) % cus;
    const bool short_quarter = split_wave && dx_tiles >= 2 * cus && 4 * tail <= light;
    const bool quarter_wave = short_quarter || (expansion && n < 16384 && n <= m && m <= 3 * n &&
                              expansion_tail && 4 * expansion_tail <= cus);
    const int panels = k / tile;
    const int idle = cus - (dx_tiles - panels + busy) % cus;
    const bool split_row = k >= n && !wide && 3 * m <= 4 * n && m % tile && m % tile <= tile / 2 &&
                           idle < panels && 2 * idle >= panels;
    const bool scaled = p.square && 6 * m > 7 * n && m <= 10 * n;
    const int lead = scaled ? (m + n / 2) / n : 1;
    const int remaining = (tail + busy * lead) % cus;
    const bool balanced_wave = !wide && !split_row && (6 * m <= 7 * n || scaled) &&
                               remaining && 2 * remaining <= cus &&
                               (4 * m >= 3 * n || remaining > busy || 2 * remaining <= busy);
    const int rows = m % tile;
    const bool short_tail = p.video_out && m <= 2 * n && rows <= tile / 4;
    const bool half_tail = p.joint_out && (p.attention_out || idle >= 4) &&
                         m <= n && rows <= tile / 2 && idle <= cus / 3 && !balanced_wave;
    const int tail_rows = !rows ? 0 : short_tail ? 64 : half_tail ? 128 : 0;
    struct Panel { int rows, cols; };
    struct Balance { int rows, cols, percent; };
    const auto plan = [&]() -> Balance {
        // On aligned rows, trade a missing dX tile for about N/M dW tiles.
        if (!rows && m >= 4 * tile && tail && 5 * tail <= 4 * cus) {
            const bool balance = p.expand
                ? m <= 8 * tile || (m <= 16 * tile && 6 * m < n && !split_wave)
                : 3 * m <= n && light > busy && (p.square || contraction || 3 * tail <= cus);
            if (balance) return {0, 0, 100};
        }
        if (m > 1152) return {};
        if (m <= tile) {
            const int height = align(m, 64);
            const int width = contraction && height == 128 ? 2 * tile : tile;
            const int weight = p.square && m <= 128 ? 115 : m <= 64 ? 135 : 100;
            return {height, width, weight};
        }
        if (p.square && m <= 768) {
            if (m <= 320) return {320, 256, 90};
            if (m <= 384) return {128, 512, 95};
            if (m <= 480) return {160, 512, 90};
            if (m <= 512 || m > 640) return {256, 320, 100};
            return {320, 256, 100};
        }
        if (m <= 320) {
            if (p.video_in) return {320, 256, 65};
            if (p.joint_in) return {320, 256, n >= 16384 ? 80 : 90};
            if (p.attention_out) return {160, 512, 90};
        } else if (m <= 384) {
            if (p.video_in) return {192, 320, 35};
            if (p.joint_in) return {192, 384, n >= 16384 ? 80 : 90};
            if (p.attention_out) return {192, 384, 90};
        } else if (m <= 512) {
            if (p.video_in)
                return m <= 480 ? Balance{160, 512, 35} : Balance{256, 320, 35};
            if (p.attention_in) return {0, 0, 90};
            if (m <= 448) return p.video_out ? Balance{0, 0, 90} : Balance{160, 512, 80};
        } else if (m <= 576) {
            if (p.video_in && p.expand) return {192, 256, 50};
            if (p.joint_in || p.attention_out) return {192, 384, 90};
        } else if (m <= 1024) {
            if (p.square && m <= 960)
                return m <= 896 ? Balance{128, 512, 75} : Balance{160, 512, 100};
            if (p.square && (rows > 128 || !rows)) return {0, 0, 100};
        } else if (p.square) {
            return {128, 512, 110};
        } else {
            if (p.video_out) return {192, 384, 100};
            if (p.joint_in && !p.attention_in) return {};
            if (m <= 1120) return {160, 512, p.joint_in ? 80 : 100};
            if (p.joint_in) return {192, 384, 100};
            if (p.video_in) return {128, 512, 100};
        }
        return {};
    }();
    // Assign extra dW tiles to CTAs that have fewer dX panels.
    int head = 0;
    if (plan.percent) {
        const int h = plan.rows ? plan.rows : tile, w = plan.cols ? plan.cols : tile;
        head = (ceil_div(m, h) * ceil_div(k, w)) % cus;
        if (head) {
            const bool short_square = p.square && m > tile && m <= 320;
            const int64_t reduction = m <= tile ? h : short_square ? align(m, 16) : m;
            const int overhead = !rows && m >= 4 * tile ? 0 : 64;
            const int64_t unit = int64_t(tile) * tile * (reduction + overhead) * 100;
            const int prefix = int((int64_t(n) * h * w * plan.percent + unit / 2) / unit);
            const int count = std::min(prefix, int((n / tile) * (k / tile)) / (cus - head));
            if (count) waves = count;
            else head = 0;
        }
    }
    // Keep regular dX panels if they already fill the remaining CTAs.
    const int full = m - rows;
    const int last_start = (full / tile * panels + busy * ceil_div(full, n)) % cus;
    const int available = cus - last_start;
    const bool free_wave = !last_start && k <= cus * 192;
    const bool short_panel = p.joint_out && rows && 4 * full >= 3 * n && k <= available * 448 &&
        (rows <= 64 ? last_start && p.attention_out && 3 * m <= 4 * n :
         m <= n && (free_wave ? rows <= 192 : panels > available && rows <= 160));
    // Fold a short dX tail into its preceding 256-row tile.
    const int start = std::max(0, m / tile - 1) * panels % cus;
    const bool crosses_wave = start + panels > cus;
    const bool merge = !short_panel && m > 1024 && m < 8192 && rows && rows <= 64 &&
        ((p.video_in && (p.square ? m >= 5 * tile && m < n && (m < 4096 || crosses_wave)
                                  : 2 * m <= k || m >= 4096)) ||
         p.video_out || (p.joint_in && (n < 16384 || m < k)) ||
         (p.joint_out && (k >= 8192 || m >= 1280)));
    const auto group = merge && p.contract && m < n && m >= 8 * tile ? grouped_tail(p) : GroupedTail{};
    int width = 192;
    if (group.cols) {
        width = group.cols;
        waves = group.credit;
        head = group.count;
    } else if (merge) {
        if (p.video_in && crosses_wave &&
            ((expansion && m >= 2048 && m < 4096) || (p.square && m >= 16 * tile)))
            width = 128;
        else if (p.attention_in && 3 * m > 2 * n) {
            // Fit dX before the next dW wave, or split the overflowing panels.
            if (start + panels >= cus && start < cus - busy)
                width = 128;
            else if (start + panels < cus && start + ceil_div(k, width) >= cus - busy)
                width = tile;
        } else if (p.attention_in && m >= 2048 && m < 4096)
            width = 256;
        else if (p.attention_out && (m < 2048 || m >= 4096))
            width = 256;
        else if (p.joint_out && !p.attention_out && m >= 2048 && m < 2560)
            width = 128;
        head = (start + ceil_div(k, width)) % cus;
        const int merge_lead = (n + (m + 64) / 2) / (m + 64);
        const int limit = (k / tile) * (n / tile) / (cus - head);
        // Zero waves would leave the leading weight tiles unassigned.
        waves = std::clamp(merge_lead, 1, limit);
    }
    const bool balance = merge || (head && waves > 0);
    const auto panel = [&]() -> Panel {
        if (short_panel) return {0, free_wave ? 192 : 448};
        if (merge) return {0, width};
        if (balance) return {plan.rows, plan.cols};
        if ((p.video_out || p.attention_out) && m <= 384)
            return m <= 320 ? Panel{320, 192} : Panel{192, 384};
        if (p.contract && m <= 384) return {192, 256};
        if (p.attention_out && m <= 768) {
            if (m <= 512) return {256, 192};
            return m <= 640 ? Panel{320, 192} : Panel{192, 384};
        }
        if (p.contract && m > 512 && m <= 640)
            return m <= 576 ? Panel{192, 384} : Panel{320, 256};
        if (p.joint_out && m > 1024 && m <= 1152) return {192, 384};
        if (!p.contract) {
            if (m > 576 && m <= 640 && !p.square) return {128, 384};
            if (m > 768 && m <= 896) return {128, 512};
            if (m > 1024 && m <= 1120) return {160, 512};
        }
        if (p.joint_in && m <= 512) return {256, 320};
        return {};
    }();
    const bool split_dx = !short_panel && !balance && !panel.rows;
    const int panel_rows = rows <= 64 ? 64 : rows <= 128 ? 128 : free_wave ? 192 : 160;
    const int dx_rows = merge ? 320 : short_panel ? panel_rows : split_dx ? tail_rows : 0;
    const bool partial = m > 64;
    return {expansion && !two_stage, contraction ? 32 : 1,
            split_dx && (split_wave || balanced_wave || quarter_wave), split_dx && split_row,
            split_dx && ((scaled && balanced_wave) || quarter_wave), dx_rows,
            panel.rows, panel.cols, m <= 256, partial && (m < 2048 || merge || short_panel) ? int((m - 1) % 64 / 16 + 1) : 4,
            balance, waves, balance ? head : busy, group.bonus};
}

} // namespace deep_gemm::linear
