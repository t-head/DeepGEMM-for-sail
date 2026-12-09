/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
 * SPDX-License-Identifier: MIT
 **************************************************************************************************/

#pragma once

#include "../apis/gemm.hpp"
#include "../jit_kernels/impls/ppu0015/fp8_gemm_segmented.hpp"

namespace deep_gemm::dense_fused {

static std::optional<ConfigTuple> get_segmented_channelwise_tile(int64_t m, int64_t n, int64_t k) {
    using namespace segmented_fp8_config;
    constexpr int kColumnPanel = 64;
    constexpr int kBaselineRows = 4 * kMmaRows;
    constexpr int kStageCount = 3;
    constexpr int kMaxNarrowColumns = 3;
    constexpr int kL2DecodeRows = 2 * kMmaRows;
    constexpr int kWideBaseRows = 128;
    constexpr int kWideTileRows = 192;
    constexpr int kWideTileColumns = 256;
    constexpr int kWideWarpRows = 48;
    constexpr int kNarrowWarpColumns = 16;
    const int sms = get_num_sms();
    const auto props = device_runtime->get_prop();
    const int64_t columns = ceil_div(n, int64_t(kColumnPanel));
    const auto config = [&](int bm, int bn, int bk, int wm, int wn) -> std::optional<ConfigTuple> {
        const auto smem = deep_gemm_int8::get_smem_config(kStageCount, k, bm, bn, bk, 1);
        if (std::get<0>(smem) > props->sharedMemPerMultiprocessor) return std::nullopt;
        return ConfigTuple{sms, bm, bn, bk, wm, wn, kStageCount, smem};
    };

    // When few columns can run concurrently, full K256 loads halve the
    // number of copies per segment. Smaller row tiles supply useful work
    // only while the 64-row panels would underfill the device.
    const int64_t baseline_rows = ceil_div(m, int64_t(kBaselineRows));
    const int64_t small_rows = ceil_div(m, int64_t(kMmaRows));
    if (columns >= 2 && columns <= kMaxNarrowColumns && k / kSegmentK >= 2 * kStageCount &&
        (m <= kMmaRows || (baseline_rows * columns < sms && small_rows * columns >= sms))) {
        return config(kMmaRows, kColumnPanel, kSegmentK, kMmaRows, kNarrowWarpColumns);
    }

    // With A, B and D resident in L2, a finer grid can improve decode
    // parallelism without a proportional increase in HBM traffic.
    if (m <= kL2DecodeRows && n % kColumnPanel == 0 && small_rows * columns >= sms &&
        k / kBlockScaleK > kStageCount) {
        const int64_t cache_bytes = m * (k / kSegmentK) * kSegmentStrideBytes + n * k +
            m * n * sizeof(uint16_t) + (m + n) * sizeof(float);
        if (cache_bytes <= props->l2CacheSize)
            return config(kMmaRows, kColumnPanel, kBlockScaleK, kMmaRows, kNarrowWarpColumns);
    }

    // Channel scales have no N128 boundary. A 4x4 warp grid can use
    // 192 or 320 columns to remove a partial wave, or reduce its work
    // while keeping the number of waves unchanged.
    constexpr int kWarpGrid = 4;
    constexpr int kMainStages = 4;
    constexpr int kLargeRows = 256;
    if (sms > 0 && k / kBlockScaleK >= 2 * kMainStages &&
        m > kWideBaseRows && m <= 3 * kWideTileRows && n % kWideTileColumns == 0 &&
        2 * (n / kWideTileColumns) >= sms) {
        const auto waves = [&](int bm, int bn) {
            return ceil_div(ceil_div(m, int64_t(bm)) * ceil_div(n, int64_t(bn)), int64_t(sms));
        };
        // Choose the fewest padded rows, favoring a taller tile on ties.
        const int bm = ceil_div(m, int64_t(kLargeRows)) * kLargeRows <=
                       ceil_div(m, int64_t(kWideTileRows)) * kWideTileRows ? kLargeRows : kWideTileRows;
        const auto base = waves(bm, kWideTileColumns);
        constexpr int kSlim = kWideTileColumns - kColumnPanel;
        constexpr int kBroad = kWideTileColumns + kColumnPanel;
        const int broad_m = bm == kLargeRows ? kLargeRows / 2 : bm;
        auto panel = [&](int rows, int cols) -> std::optional<ConfigTuple> {
            const auto smem = deep_gemm_int8::get_smem_config(kMainStages, k, rows, cols, kBlockScaleK, 1);
            if (std::get<0>(smem) > props->sharedMemPerMultiprocessor) return std::nullopt;
            return ConfigTuple{sms, rows, cols, kBlockScaleK, rows / kWarpGrid, cols / kWarpGrid,
                               kMainStages, smem};
        };
        // A wider tile pays off if the saved wave covers the extra
        // operand loads. Require complete column panels on this path.
        if (n % kBroad == 0 && waves(broad_m, kBroad) * broad_m * kBroad * 4 <=
                                  base * bm * kWideTileColumns * 3)
            return panel(broad_m, kBroad);
        if (waves(bm, kSlim) == base && base <= 3)
            return panel(bm, kSlim);
        if (bm == kLargeRows && waves(bm, kSlim) * kSlim * 8 <= base * kWideTileColumns * 7 &&
            n * k > 2 * props->l2CacheSize)
            return panel(bm, kSlim);
    }

    // A single row tile avoids loading the wide B panel again for an
    // M tail when N already supplies at least half a wave of CTAs.
    if (m > kWideBaseRows && m <= kWideTileRows && n % kWideTileColumns == 0 &&
        2 * (n / kWideTileColumns) >= sms && k / kBlockScaleK >= 2 * kStageCount) {
        return config(kWideTileRows, kWideTileColumns, kBlockScaleK, kWideWarpRows, kColumnPanel);
    }
    return std::nullopt;
}

// A single K segment has no interior gap. Copy the full segment for a
// short M grid, including both K128 scales. Each CU can then keep all
// of its panel work in flight without a second wave.
static std::optional<ConfigTuple> get_segmented_single_tile(int64_t m, int64_t n) {
    using namespace segmented_fp8_config;
    constexpr int kRows = 2 * kMmaRows;
    constexpr int kCols = 4 * kMmaColumns;
    constexpr int kStages = 2;
    const int sms = get_num_sms();
    const auto props = device_runtime->get_prop();
    const int64_t panels = ceil_div(n, int64_t(kCols));
    if (panels > sms || 2 * panels < sms) return std::nullopt;
    const auto plan = deep_gemm_fp8_common::make_config_result(
        sms, kSegmentK, kRows, kCols, kSegmentK, kMmaRows, kMmaColumns, kStages);
    constexpr int kWarps = (kRows / kMmaRows) * (kCols / kMmaColumns);
    const auto slots = std::min(props->maxThreadsPerMultiProcessor / (kWarps * props->warpSize),
                                int(props->sharedMemPerMultiprocessor / std::get<0>(std::get<7>(plan))));
    if (ceil_div(m, int64_t(kRows)) <= slots) return plan;
    // On a long grid keep A resident for four consecutive B panels
    // when N permits the N-stage pipeline. The same 8-warp CTA gives
    // multiple resident blocks when a partial N panel needs masking.
    using Pipeline = SegmentedNStageTile;
    const auto row_panels = ceil_div(m, int64_t(Pipeline::kRows));
    if (row_panels * (n / Pipeline::kColumnsPerCta) >= Pipeline::kTilesPerCu * sms)
        return deep_gemm_fp8_common::make_config_result(
            sms, kSegmentK, Pipeline::kRows, Pipeline::kColumns, Pipeline::kReduction,
            Pipeline::kWarpRows, Pipeline::kWarpColumns, Pipeline::kStages);
    return std::nullopt;
}

// In the dense heuristic, short M grids skip the wave model. For segmented
// A, compare a full wave of work on the busiest CU, including the cost of
// refilling both input panels. There is one K128 group per pipeline step.
static std::optional<ConfigTuple> get_segmented_prefill_tile(int64_t m, int64_t n, int64_t k) {
    using namespace segmented_fp8_config;
    constexpr int kRows = 128, kCols = 256;
    const auto props = device_runtime->get_prop();
    const int sms = get_num_sms();
    if (sms <= 0) return std::nullopt;
    auto tile = [&](int bm, int bn, int wm, int wn, int stages) -> std::optional<ConfigTuple> {
        const auto plan = deep_gemm_fp8_common::make_config_result(sms, k, bm, bn, kBlockScaleK, wm, wn, stages);
        if (std::get<0>(std::get<7>(plan)) > props->sharedMemPerMultiprocessor) return std::nullopt;
        return plan;
    };
    // When a short K projection has a partial column panel or more
    // than four K groups, reuse B across three 64-row strips per CTA.
    constexpr int kStreamStages = 3;
    if (k / kBlockScaleK >= kStreamStages && k / kBlockScaleK < 8 &&
        n / kCols >= 2 * sms && m >= 4 * kRows && (n % (2 * kCols) || k > 4 * kBlockScaleK))
        return tile(192, kCols, 48, 64, kStreamStages);
    // For a short reduction and a partial column pair, a tall CTA
    // reuses B over three 64-row strips. Require at least half of a
    // second wave to offset the extra padding at the M boundary.
    constexpr int kStreamRows = 192;
    if (k / kBlockScaleK >= kStreamStages && k / kBlockScaleK < 8 &&
        n >= kCols && n / kCols < sms && n % (2 * kCols) != 0 &&
        2 * ceil_div(m, int64_t(kStreamRows)) * ceil_div(n, int64_t(kCols)) >= 3LL * sms)
        return tile(kStreamRows, kCols, 48, 64, kStreamStages);
    if (k / kBlockScaleK < 8) return std::nullopt;
    // For short grids, avoid a second wave entirely. A taller CTA
    // covers three 128-row panels in two tiles. With just two panels,
    // widening N instead can fit the grid, including a masked N tail.
    constexpr int kWide = 3 * kBRowsPerBlockScale;
    const auto col_tiles = ceil_div(n, int64_t(kCols));
    if (m > 2 * kRows && m <= 2 * kStreamRows &&
        3 * col_tiles > sms && 2 * col_tiles <= sms)
        return tile(kStreamRows, kCols, 48, 64, 4);
    if (m > kStreamRows && m <= 2 * kRows &&
        2 * col_tiles > sms && 2 * ceil_div(n, int64_t(kWide)) <= sms)
        return tile(kRows, kWide, 32, 96, 3);
    if (n % kCols) return std::nullopt;
    const int64_t panels = n / kBRowsPerBlockScale;
    if (m > kMmaRows && m <= 4 * kMmaRows && panels >= sms && 2 * panels <= 3 * sms) {
        // Split the wide panel only when B fits in L2 and every CU can
        // hold the tail concurrently with the first CTA.
        const auto bytes = n * k + m * (k / kSegmentK) * kSegmentStrideBytes + m * n * 2 +
                           (m + panels) * (k / kBlockScaleK) * 4;
        if (bytes <= props->l2CacheSize && props->maxThreadsPerMultiProcessor >= 16 * props->warpSize) {
            const bool short_row = m <= 2 * kMmaRows;
            auto option = tile(short_row ? 32 : 64, 128, short_row ? 16 : 32, 32, short_row ? 4 : 3);
            if (option && 2 * std::get<0>(std::get<7>(*option)) <= props->sharedMemPerMultiprocessor)
                return option;
        }
    }
    if (m <= kRows || n / kCols < (sms + 1) / 2) return std::nullopt;
    // All shapes here use 16 warps. The operand weight follows the
    // dense wave model. Use 64-bit grid counts for large projections.
    const auto waves = [&](int bm, int bn) {
        return ceil_div(ceil_div(m, int64_t(bm)) * ceil_div(n, int64_t(bn)), int64_t(sms));
    };
    const auto work = [&](int bm, int bn) {
        constexpr int kTransferWeight = 64;
        return waves(bm, bn) * (bm * bn + kTransferWeight * (bm + bn));
    };
    // Repartition the same 16 warps into 2 rows of 8. Each row has
    // three 16-row MMA fragments; the N extent stays a multiple of the
    // scale granularity. Account for the masked tail at both boundaries.
    constexpr int kShortRows = 6 * kMmaRows;
    constexpr int kWidest = 4 * kBRowsPerBlockScale;
    constexpr int kMaxWaves = 3;
    if (m > kRows + 2 * kMmaRows && m <= 4 * 192) {
        const auto old = std::min({work(kRows, kCols), work(192, kCols), work(kRows, kWide)});
        const auto wide = work(kShortRows, kWide);
        const auto widest = work(kShortRows, kWidest);
        // The wider CTA gives up one prefetch stage. Use it only when
        // B is cacheable and a wave disappears compared with both
        // 128x256 and 96x384. Keep all four stages for streaming B.
        if (n * k <= props->l2CacheSize && waves(kShortRows, kWidest) < kMaxWaves &&
            waves(kShortRows, kWidest) < waves(kShortRows, kWide) &&
            waves(kShortRows, kWidest) < waves(kRows, kCols) && widest < old)
            return tile(kShortRows, kWidest, 48, 64, 3);
        if (waves(kShortRows, kWide) <= kMaxWaves && wide < old &&
            (m <= 2 * kRows || m > 3 * kShortRows || wide < work(kShortRows, kCols)))
            return tile(kShortRows, kWide, 48, 48, 4);
    }
    if (m <= 192) return std::nullopt;
    // A streaming B matrix favors a tall CTA when the last, partial
    // wave can share the remaining K work across resident CUs.
    if (k / kBlockScaleK >= 32 && m >= 6 * 192 && n * k > 2 * props->l2CacheSize &&
        n / kCols > sms && n / kCols < 2 * sms) {
        const auto count = ceil_div(m, int64_t(192)) * (n / kCols);
        const auto tail = count % sms;
        if (tail && 2 * tail <= sms && count / sms <= 12 &&
            count / sms <= waves(kRows, kWide))
            return tile(192, kCols, 48, 64, 4);
    }
    // The scheduler pairs row tiles. A four-stage ring can carry three
    // groups across the store, but only if the panels accessed by one
    // wave can remain in L2. Otherwise keep the dense tile's B reuse.
    // Count one B panel per pair of CUs, plus both logical A panels.
    constexpr int kRing = 4;
    const auto wave_bytes = (2LL * kRows + int64_t(ceil_div(sms, 2)) * kCols) * k;
    if (m >= 4 * kRows && k % (kRing * kBlockScaleK) == 0 &&
        n * k <= 2 * props->l2CacheSize && wave_bytes <= props->l2CacheSize) {
        const auto current = deep_gemm_fp8_common::get_best_configs(int(m), int(n), int(k), 1, sms);
        const int bm = std::get<1>(current), bn = std::get<2>(current);
        const auto short_waves = waves(kRows, kCols);
        const auto original_waves = waves(bm, bn);
        const bool no_more_work = short_waves * kRows * kCols <= original_waves * bm * bn;
        const bool better_reuse = bm > kRows && short_waves * kRows <= original_waves * bm;
        if (no_more_work && (bn > kCols || better_reuse))
            return tile(kRows, kCols, 32, 64, kRing);
    }
    if (m < 4 * kRows) {
        // Three 96-row panels remove the padded tail of the third
        // 128-row panel while keeping the original number of N loads.
        if (m > 2 * kRows && m <= 3 * 96 && work(96, kCols) < work(192, kCols))
            return tile(96, kCols, 48, 32, 5);
        const auto base = work(kRows, kCols);
        const auto taller = work(192, kCols);
        const auto wider = work(kRows, 384);
        if (taller < base && taller <= wider) return tile(192, kCols, 48, 64, 4);
        if (wider < base && waves(kRows, 384) * 384 < waves(kRows, kCols) * kCols)
            return tile(kRows, 384, 32, 96, 3);
    } else if (n * k > 2 * props->l2CacheSize && m >= 2 * 3 * 192) {
        // For streaming B, the taller tile saves a third of the B
        // reads. Allow up to ten percent more padded work per CU.
        const auto original = deep_gemm_fp8_common::get_best_configs(int(m), int(n), int(k), 1, sms);
        if (std::get<1>(original) == kRows && std::get<2>(original) == kCols &&
            waves(192, kCols) * 192 * 10 <= waves(kRows, kCols) * kRows * 11)
            return tile(192, kCols, 48, 64, 4);
    }
    return std::nullopt;
}

static std::optional<ConfigTuple> get_segmented_blockwise_tile(int64_t m, int64_t n, int64_t k) {
    using namespace segmented_fp8_config;
    if (k == kSegmentK) {
        if (auto tile = get_segmented_single_tile(m, n)) return tile;
    }
    if (auto preferred = get_segmented_prefill_tile(m, n, k)) return preferred;
    constexpr int kBaseTileRows = 128;
    constexpr int kSingleTileRows = 192;
    constexpr int kSingleTileColumns = 2 * kBRowsPerBlockScale;
    constexpr int kSingleTileWarpRows = 48;
    constexpr int kSingleTileWarpColumns = 64;
    constexpr int kPipelineStages = 3;
    const int sms = get_num_sms();
    constexpr int kDecodeColumns = 64;
    constexpr int kDecodeWarpColumns = 16;
    constexpr int kDecodeStages = 4;
    constexpr int kDecodeMinWaves = 2;
    const int64_t decode_tiles = n / kDecodeColumns;
    const auto props = device_runtime->get_prop();
    // When B streams from HBM, a square four-warp tile can issue
    // more concurrent weight requests. Count the resident CTA slots
    // and compare the number of columns on the busiest CU.
    constexpr int kSquare = 2 * kMmaRows;
    if (m <= kSquare && sms > 0 && n % kDecodeColumns == 0 &&
        k / kBlockScaleK >= 2 * kDecodeStages && n * k > props->l2CacheSize) {
        auto panel_bytes = [&](int rows, int cols, int stages) -> int64_t {
            const auto smem = deep_gemm_fp8_common::get_smem_config(stages, k, rows, cols, kBlockScaleK);
            const int warps = (rows / kMmaRows) * (cols / kDecodeWarpColumns);
            const int resident = std::min(props->maxThreadsPerMultiProcessor / (props->warpSize * warps),
                int(props->sharedMemPerMultiprocessor / std::get<0>(smem)));
            if (resident <= 0) return int64_t(INT64_MAX);
            return ceil_div(n / cols, int64_t(resident) * sms) * resident * cols * k;
        };
        const bool one_row = m <= kMmaRows;
        if (panel_bytes(kSquare, kSquare, kDecodeStages) <
            panel_bytes(one_row ? kMmaRows : kSquare, kDecodeColumns,
                        one_row ? kDecodeStages : kPipelineStages))
            return deep_gemm_fp8_common::make_config_result(
                sms, k, kSquare, kSquare, kBlockScaleK, kMmaRows, kDecodeWarpColumns, kDecodeStages);
    }
    // Decode with few rows has little opportunity for A reuse. Use more N
    // tiles if the whole working set fits L2 and it supplies enough CTAs.
    if (m <= kMmaRows && n % kDecodeColumns == 0 && decode_tiles >= kDecodeMinWaves * sms &&
        k / kBlockScaleK >= 2 * kDecodeStages) {
        const int64_t working_set = (m + n) * k + m * n * sizeof(uint16_t) +
            (m + ceil_div(n, int64_t(kBRowsPerBlockScale))) * (k / kBlockScaleK) * sizeof(float);
        if (working_set <= props->l2CacheSize) {
            return deep_gemm_fp8_common::make_config_result(
                sms, k, kMmaRows, kDecodeColumns, kBlockScaleK,
                kMmaRows, kDecodeWarpColumns, kDecodeStages);
        }

        // A cold B stream only gets one pass through the device. Use finer
        // column panels if the dense tile's tail leaves at least a quarter
        // of the CUs without a load. Prefer the wider of the finer panels
        // when it fills the same fraction of the available CTA slots.
        const int base_cus = std::get<0>(
            deep_gemm_fp8_common::get_best_configs_dense(int(m), int(n), int(k), 1, sms));
        constexpr int kCuQuarters = 4;
        constexpr int kMinimumBusyCuQuarters = 3;
        if (base_cus * kCuQuarters <= sms * kMinimumBusyCuQuarters) {
            constexpr int kWideDecodeColumns = 2 * kDecodeColumns;
            const auto wide_panels = ceil_div(n, int64_t(kWideDecodeColumns));
            const auto wide_slots = ceil_div(wide_panels, int64_t(sms)) * sms;
            const auto narrow_slots = ceil_div(decode_tiles, int64_t(sms)) * sms;
            const bool use_wide = n % kWideDecodeColumns == 0 &&
                wide_panels * narrow_slots >= decode_tiles * wide_slots;
            const int tile_columns = use_wide ? kWideDecodeColumns : kDecodeColumns;
            const int warp_columns = use_wide ? 2 * kDecodeWarpColumns : kDecodeWarpColumns;
            return deep_gemm_fp8_common::make_config_result(
                sms, k, kMmaRows, tile_columns, kBlockScaleK,
                kMmaRows, warp_columns, kDecodeStages);
        }
    }
    constexpr int kTwoMmaRows = 2 * kMmaRows;
    constexpr int kTallDecodeStages = kDecodeStages + 1;
    const int cold_stages = m <= kMmaRows ? kDecodeStages : kTallDecodeStages;
    if (m <= kTwoMmaRows && n % kDecodeColumns == 0 && decode_tiles >= kDecodeMinWaves * sms &&
        k / kBlockScaleK >= 2 * cold_stages) {
        const auto props = device_runtime->get_prop();
        if (n * k > props->l2CacheSize) {
            const auto original = deep_gemm_fp8_common::get_best_configs(int(m), int(n), int(k), 1, sms);
            const int original_cus = std::get<0>(original);
            const int original_rows = std::get<1>(original);
            const int original_columns = std::get<2>(original);
            const auto original_tsm = std::get<0>(std::get<7>(original));
            if (original_rows >= m && original_columns >= kSingleTileColumns &&
                n % original_columns == 0 && original_tsm > props->sharedMemPerMultiprocessor / 2) {
                const auto original_columns_per_cu =
                    ceil_div(n / original_columns, int64_t(original_cus)) * original_columns;
                const auto narrow_columns_per_cu = ceil_div(decode_tiles, int64_t(sms)) * kDecodeColumns;
                const int rows = m <= kMmaRows ? kMmaRows : kTwoMmaRows;
                if (narrow_columns_per_cu < original_columns_per_cu) {
                    const int threads = rows / kMmaRows * (kDecodeColumns / kDecodeWarpColumns) * props->warpSize;
                    const int thread_slots = props->maxThreadsPerMultiProcessor / threads;
                    int selected_stages = 0;
                    int64_t selected_waves = decode_tiles;
                    // Shorten the prefetch ring only when it saves an entire
                    // wave of resident CTAs. Keep deeper prefetch in a tie.
                    for (int stages = cold_stages; stages >= kPipelineStages; --stages) {
                        const auto smem = deep_gemm_fp8_common::get_smem_config(
                            stages, k, rows, kDecodeColumns, kBlockScaleK);
                        const int residents = std::min(thread_slots,
                            int(props->sharedMemPerMultiprocessor / std::get<0>(smem)));
                        if (residents < 2) continue;
                        const auto waves = ceil_div(decode_tiles, int64_t(sms) * residents);
                        if (waves >= selected_waves) continue;
                        selected_waves = waves;
                        selected_stages = stages;
                    }
                    if (selected_stages > 0)
                        return deep_gemm_fp8_common::make_config_result(
                            sms, k, rows, kDecodeColumns, kBlockScaleK,
                            kMmaRows, kDecodeWarpColumns, selected_stages);
                }
            }
        }
    }
    constexpr int kWarmupRings = 2;
    constexpr int kSmallPrefillRows = 4 * kMmaRows;
    constexpr int kMaxSingleRowTile = 6 * kMmaRows;
    constexpr int kColdPrefillColumns = kBRowsPerBlockScale;
    if (m > kTwoMmaRows && m <= kMaxSingleRowTile && n % kColdPrefillColumns == 0 &&
        k / kBlockScaleK >= kWarmupRings * kPipelineStages) {
        const auto props = device_runtime->get_prop();
        if (n * k > props->l2CacheSize) {
            const auto original = deep_gemm_fp8_common::get_best_configs(int(m), int(n), int(k), 1, sms);
            const int original_cus = std::get<0>(original);
            const int original_rows = std::get<1>(original);
            const int original_columns = std::get<2>(original);
            const auto tsm_per_cu = props->sharedMemPerMultiprocessor;
            const auto original_tsm = std::get<0>(std::get<7>(original));
            if (original_rows >= m && original_columns >= 2 * kColdPrefillColumns &&
                n % original_columns == 0 && original_tsm > tsm_per_cu / 2) {
                const bool use_tall_warps = m > kSmallPrefillRows;
                const int rows = use_tall_warps ? kMaxSingleRowTile : int(ceil_div(m, int64_t(kMmaRows))) * kMmaRows;
                const bool has_even_row_pairs = (rows / kMmaRows) % 2 == 0;
                const int grouped_rows = use_tall_warps ? rows / 2 : kTwoMmaRows;
                const int warp_rows = has_even_row_pairs ? grouped_rows : rows;
                const int warp_columns = has_even_row_pairs ? 2 * kDecodeWarpColumns : kDecodeWarpColumns;
                const auto tsm = deep_gemm_fp8_common::get_smem_config(
                    kPipelineStages, k, rows, kColdPrefillColumns, kBlockScaleK);
                const int threads = rows / warp_rows * (kColdPrefillColumns / warp_columns) * props->warpSize;
                const int residents = std::min(int(tsm_per_cu / std::get<0>(tsm)),
                    props->maxThreadsPerMultiProcessor / threads);
                const int64_t original_waves = ceil_div(n / original_columns, int64_t(original_cus));
                const int64_t candidate_panels = n / kColdPrefillColumns;
                // Keep one M tile for each B panel and shorten the resident grid
                // without increasing the maximum B bytes consumed by any CU.
                constexpr int kMaxPrefillWaves = 2;
                const int64_t candidate_waves = residents > 0
                    ? ceil_div(candidate_panels, int64_t(sms) * residents) : original_waves;
                // Keep the short K ring only while N fits into two resident
                // waves. Longer grids benefit from the original wider panel.
                if (residents >= 2 && candidate_waves <= kMaxPrefillWaves && candidate_waves < original_waves &&
                    ceil_div(candidate_panels, int64_t(sms)) * kColdPrefillColumns <= original_waves * original_columns)
                    return deep_gemm_fp8_common::make_config_result(sms, k, rows, kColdPrefillColumns,
                        kBlockScaleK, warp_rows, warp_columns, kPipelineStages);
            }
        }
    }
    constexpr int kCompactRows = 96;
    constexpr int kCompactWarpRows = kCompactRows / 2;
    constexpr int kCompactWarpColumns = 32;
    constexpr int kCompactStages = 4;
    const int64_t columns = n / kSingleTileColumns;
    // After a 64-row tile would start a second row tile, compact M avoids padding and leaves more registers
    // for the K pipeline. Restrict it to a short N grid, where it can
    // occupy all CUs without running several waves of the smaller tile.
    if (m > kBaseTileRows / 2 && m <= kCompactRows && n % kSingleTileColumns == 0 &&
        columns >= sms && columns < 2 * sms && k / kBlockScaleK >= 2 * kCompactStages) {
        const auto smem = deep_gemm_fp8_common::get_smem_config(kCompactStages, k,
            kCompactRows, kSingleTileColumns, kBlockScaleK);
        if (std::get<0>(smem) <= device_runtime->get_prop()->sharedMemPerMultiprocessor)
            return deep_gemm_fp8_common::make_config_result(sms, k, kCompactRows, kSingleTileColumns,
                kBlockScaleK, kCompactWarpRows, kCompactWarpColumns, kCompactStages);
    }
    constexpr int kSingleRowNarrowColumns = kBRowsPerBlockScale;
    const int64_t single_row_column_tiles = n / kSingleRowNarrowColumns;
    if (m > kBaseTileRows && m <= kSingleTileRows && n % kSingleRowNarrowColumns == 0 &&
        2 * columns < sms && 2 * single_row_column_tiles >= sms && single_row_column_tiles <= sms &&
        k / kBlockScaleK >= 2 * kPipelineStages) {
        const auto props = device_runtime->get_prop();
        const auto original = deep_gemm_fp8_common::get_best_configs(int(m), int(n), int(k), 1, sms);
        const int original_rows = std::get<1>(original);
        const int64_t original_padded_rows = ceil_div(m, int64_t(original_rows)) * original_rows;
        const int64_t weight_bytes = n * k;
        const int64_t input_bytes = m * (k / kSegmentK) * kSegmentStrideBytes + weight_bytes;
        const int64_t output_bytes = m * n * sizeof(uint16_t);
        const int64_t scale_bytes = (m + single_row_column_tiles) * (k / kBlockScaleK) * sizeof(float);
        constexpr int kNarrowWarpColumns = kSingleTileWarpColumns / 2;
        const int64_t weight_cache_headroom = weight_bytes * kNarrowWarpColumns / kSingleRowNarrowColumns;
        const int64_t working_bytes = input_bytes + output_bytes + scale_bytes;
        // Increase prefetch depth when a second B slice competes for L2.
        // The single M panel already keeps at most one useful CTA per CU.
        const int stages = working_bytes + weight_cache_headroom <= props->l2CacheSize
            ? kPipelineStages : kPipelineStages + 1;
        const auto smem = deep_gemm_fp8_common::get_smem_config(stages, k,
            kSingleTileRows, kSingleRowNarrowColumns, kBlockScaleK);
        if (single_row_column_tiles >= std::get<0>(original) && original_padded_rows > kSingleTileRows &&
            working_bytes <= props->l2CacheSize && k / kBlockScaleK >= 2 * stages &&
            std::get<0>(smem) <= props->sharedMemPerMultiprocessor)
            return deep_gemm_fp8_common::make_config_result(
                int(single_row_column_tiles), k, kSingleTileRows, kSingleRowNarrowColumns,
                kBlockScaleK, kSingleTileWarpRows, kNarrowWarpColumns, stages);
    }
    constexpr int kCompactTailWarpRows = kSingleTileWarpRows;
    constexpr int kCompactTailRows = 3 * kCompactTailWarpRows;
    constexpr int kCompactTailColumns = kBRowsPerBlockScale / 2;
    constexpr int kCompactTailWarpColumns = kCompactTailColumns / 2;
    constexpr int kRequiredColumnWaves = 2;
    if (m > kBaseTileRows && m <= kCompactTailRows && k / kBlockScaleK >= 2 * kPipelineStages &&
        n % kSingleTileColumns == 0 && 2 * columns >= sms && columns < sms) {
        const auto props = device_runtime->get_prop();
        const auto panels = n / kCompactTailColumns;
        const int64_t footprint = m * (k / kSegmentK) * kSegmentStrideBytes + n * k
            + m * n * sizeof(uint16_t)
            + (m + ceil_div(n, int64_t(kBRowsPerBlockScale))) * (k / kBlockScaleK) * sizeof(float);
        const auto smem = deep_gemm_fp8_common::get_smem_config(
            kPipelineStages, k, kCompactTailRows, kCompactTailColumns, kBlockScaleK);
        const int threads = (kCompactTailRows / kCompactTailWarpRows)
            * (kCompactTailColumns / kCompactTailWarpColumns) * props->warpSize;
        const int residents = std::min(int(props->sharedMemPerMultiprocessor / std::get<0>(smem)),
                                       props->maxThreadsPerMultiProcessor / threads);
        // Keep all M rows within a CTA. Narrow N increases the number of
        // participating CUs while the full grid remains simultaneously resident.
        if (footprint <= props->l2CacheSize && panels >= kRequiredColumnWaves * sms &&
            panels <= int64_t(sms) * residents &&
            ceil_div(panels, int64_t(sms)) * kCompactTailColumns < kSingleTileColumns)
            return deep_gemm_fp8_common::make_config_result(sms, k, kCompactTailRows, kCompactTailColumns,
                kBlockScaleK, kCompactTailWarpRows, kCompactTailWarpColumns, kPipelineStages);
    }
    // Keep B in the same CTA for all M rows when the width already supplies
    // at least half a wave and K has enough tiles to fill the pipeline.
    if (m > kBaseTileRows && m <= kSingleTileRows && n % kSingleTileColumns == 0 &&
        2 * columns >= sms && k / kBlockScaleK >= 2 * kPipelineStages) {
        const auto props = device_runtime->get_prop();
        const auto compact_row_tiles = ceil_div(m, int64_t(kCompactRows));
        const auto single_waves = ceil_div(columns, int64_t(sms));
        const auto compact_waves = ceil_div(compact_row_tiles * columns, int64_t(sms));
        // The additional B reads may pay off when splitting a sparsely
        // populated final wave still reduces the padded M work on the
        // most loaded CU. Keep B reuse when both tiles have equal work.
        if (columns > sms && k / kBlockScaleK >= 2 * kCompactStages &&
            compact_waves * kCompactRows < single_waves * kSingleTileRows) {
            const auto smem = deep_gemm_fp8_common::get_smem_config(kCompactStages, k,
                kCompactRows, kSingleTileColumns, kBlockScaleK);
            if (std::get<0>(smem) <= props->sharedMemPerMultiprocessor)
                return deep_gemm_fp8_common::make_config_result(sms, k, kCompactRows, kSingleTileColumns,
                    kBlockScaleK, kCompactWarpRows, kCompactWarpColumns, kCompactStages);
        }

        constexpr int kExtraStage = kPipelineStages + 1;
        const auto base_tsm = deep_gemm_fp8_common::get_smem_config(kPipelineStages, k,
            kSingleTileRows, kSingleTileColumns, kBlockScaleK);
        const auto deeper_tsm = deep_gemm_fp8_common::get_smem_config(kExtraStage, k,
            kSingleTileRows, kSingleTileColumns, kBlockScaleK);
        const auto tsm_per_cu = props->sharedMemPerMultiprocessor;
        // Extend prefetch only if the same number of CTAs can reside in
        // TSM and there are at least two complete rings of K tiles.
        const bool can_prefetch = k / kBlockScaleK >= 2 * kExtraStage &&
            std::get<0>(deeper_tsm) <= tsm_per_cu &&
            tsm_per_cu / std::get<0>(deeper_tsm) == tsm_per_cu / std::get<0>(base_tsm);
        return deep_gemm_fp8_common::make_config_result(
            int(std::min<int64_t>(sms, columns)), k, kSingleTileRows, kSingleTileColumns,
            kBlockScaleK, kSingleTileWarpRows, kSingleTileWarpColumns,
            can_prefetch ? kExtraStage : kPipelineStages);
    }
    // Narrow N offers few independent column tiles. Partition M into smaller
    // CTAs only when they can occupy the device, using taller CTAs when the
    // grid supplies two waves. Retain the normal B reuse once 64-row
    // panels already provide that much independent work.
    constexpr int kNarrowTileColumns = 64;
    constexpr int kNarrowWarpColumns = 16;
    constexpr int kMaxNarrowColumnTiles = 3;
    const int64_t narrow_columns = ceil_div(n, int64_t(kNarrowTileColumns));
    constexpr int kReferenceRowPanel = 4 * kMmaRows;
    constexpr int kResidentWavesForReuse = 2;
    const int64_t reference_grid = ceil_div(m, int64_t(kReferenceRowPanel)) * narrow_columns;
    if (narrow_columns >= 2 && narrow_columns <= kMaxNarrowColumnTiles &&
        reference_grid < int64_t(kResidentWavesForReuse) * sms &&
        k / kBlockScaleK >= 2 * kPipelineStages) {
        const int64_t short_grid = ceil_div(m, int64_t(kMmaRows)) * narrow_columns;
        if (short_grid >= sms) {
            constexpr int kTwoMmaRows = 2 * kMmaRows;
            const int64_t tall_grid = ceil_div(m, int64_t(kTwoMmaRows)) * narrow_columns;
            const int block_rows = tall_grid >= 2 * sms ? kTwoMmaRows : kMmaRows;
            return deep_gemm_fp8_common::make_config_result(
                sms, k, block_rows, kNarrowTileColumns, kBlockScaleK,
                kMmaRows, kNarrowWarpColumns, kPipelineStages);
        }
    }
    return std::nullopt;
}

// Each A segment contributes 256 logical FP8 elements to one NT product.
// The physical gap is skipped on load and never contributes to K or the scales.
static void fp8_gemm_nt_segmented_k(const Pair& a, const Pair& b, const Tensor& d) {
    using namespace segmented_fp8_config;
    check_current_ppu1v5_device(a.first);
    TORCH_CHECK(a.first.dim() == 3 && b.first.dim() == 2 && d.dim() == 2,
                "Expected segmented A [M, S, 256], B [N, K], and D [M, N]");
    const auto m = a.first.size(0);
    const auto n = b.first.size(0), k = b.first.size(1);
    const auto segments = a.first.size(1);
    TORCH_CHECK(segments > 0 && k % kSegmentK == 0 && k / kSegmentK == segments,
                "Expected K = 256 * S with S > 0, got K = ", k, ", S = ", segments);
    TORCH_CHECK(a.first.size(2) == kSegmentK && a.first.strides() ==
                    at::IntArrayRef({segments * kSegmentStrideBytes, kSegmentStrideBytes, 1}),
                "Expected A [M, S, 256] with strides (S * 384, 384, 1)");
    TORCH_CHECK(a.first.scalar_type() == torch::kFloat8_e4m3fn &&
                b.first.scalar_type() == torch::kFloat8_e4m3fn && b.first.stride(1) == 1,
                "Expected E4M3FN operands with K-major B");
    TORCH_CHECK(d.sizes() == at::IntArrayRef({m, n}) && d.scalar_type() == torch::kBFloat16 &&
                d.stride(1) == 1 && (m <= 1 || d.stride(0) >= n), "Expected row-major BF16 output D [M, N]");
    for (const auto& t : {a.second, b.first, b.second, d})
        TORCH_CHECK(t.device() == a.first.device(), "GEMM tensors must share a device");
    for (const auto& t : {a.first, a.second, b.first, b.second, d})
        TORCH_CHECK(!t.is_neg(), "Segmented FP8 GEMM tensors must not be lazy negative views");
    for (const auto& t : {a.first, a.second, b.first, b.second})
        TORCH_CHECK(!overlaps(d, t), "Output overlaps an input");

    TORCH_CHECK(m <= INT_MAX - kMmaRows && n <= INT_MAX - kTileColumns && k <= INT_MAX,
                "Segmented GEMM dimensions exceed the int32 tile range");
    TORCH_CHECK(a.second.scalar_type() == torch::kFloat && b.second.scalar_type() == torch::kFloat,
                "Segmented FP8 requires two FP32 scales (block-wise or channel-wise)");
    const bool channel_wise = a.second.sizes() == at::IntArrayRef({m, 1}) &&
                              b.second.sizes() == at::IntArrayRef({n, 1});
    const auto groups = k / kBlockScaleK;
    const auto b_rows = ceil_div(n, int64_t(kBRowsPerBlockScale));
    TORCH_CHECK(channel_wise || (a.second.sizes() == at::IntArrayRef({m, groups}) &&
                b.second.sizes() == at::IntArrayRef({b_rows, groups})),
                "Invalid block-wise or channel-wise FP8 scale shape");
    TORCH_CHECK((!channel_wise || a.second.is_contiguous()) && b.second.is_contiguous(),
                "Expected contiguous channel-wise scales or contiguous block-wise B scales");
    const int group_k = channel_wise ? static_cast<int>(k) : kBlockScaleK;
    const Scales sa{a.second.data_ptr<float>(), a.second.stride(0), a.second.stride(1), 1, group_k};
    const Scales sb{b.second.data_ptr<float>(), b.second.stride(0), b.second.stride(1),
                    channel_wise ? 1 : kBRowsPerBlockScale, group_k};
    if (m == 0 || n == 0) return;

    const auto aligned = [](const Tensor& t, unsigned bytes) {
        return reinterpret_cast<uintptr_t>(t.data_ptr()) % bytes == 0;
    };
    constexpr unsigned kAiuLineBytes = 128;
    constexpr unsigned kVectorBytes = 16;
    const bool vectors = aligned(d, kVectorBytes) &&
                         n % (kVectorBytes / sizeof(uint16_t)) == 0;
    const bool k_major_scales = a.second.is_contiguous();
    const bool mn_major_scales = a.second.stride(0) == 1 && a.second.stride(1) == m;
    const bool native = a.first.stride(0) <= INT_MAX && b.first.is_contiguous() && d.is_contiguous() &&
                        aligned(a.first, kAiuLineBytes) && aligned(b.first, kAiuLineBytes) && vectors &&
                        (channel_wise || k_major_scales || mn_major_scales);
    const auto profile_guard = [&] {
        if (!profiling_enabled()) return HgtxRangeGuard();
        DgProfParam profile;
        profile.set_dense_fused_params(channel_wise ? "segmented_k256_channelwise" : "segmented_k256_blockwise",
                                       m, n, k, current_stream());
        if (!aligned(a.first, kAiuLineBytes) || !aligned(b.first, kAiuLineBytes) || !aligned(d, kVectorBytes) ||
            !b.first.is_contiguous() || !d.is_contiguous() || (!channel_wise && !k_major_scales))
            profile.add_params("replayable", 0);
        return show_gemm_ut(profile);
    }();

    const int64_t tile_cols = ceil_div(n, int64_t(kMmaColumns));
    constexpr int kMaxSparseRings = 3;
    const auto k_per_warp = k / (kBlockScaleK * kWarpsPerBlock);
    if (native && !channel_wise && !heuristics_runtime->get_deterministic_algorithms() && m <= kMmaRows &&
        n % kMmaColumns == 0 &&
        k % (kBlockScaleK * kWarpsPerBlock) == 0 &&
        k_per_warp >= 2 * kSparseStages && k_per_warp <= kMaxSparseRings * kSparseStages &&
        2 * tile_cols <= get_num_sms()) {
        const auto prop = device_runtime->get_prop();
        const int64_t footprint = m * a.first.stride(0) + b.first.nbytes() + d.nbytes()
                                + a.second.nbytes() + b.second.nbytes();
        // Split a sparse one-row-tile launch across warps while each K
        // partition is short and the working set stays in L2.
        if (footprint <= prop->l2CacheSize && kSparseSharedBytes <= prop->sharedMemPerMultiprocessor &&
            kThreads <= prop->maxThreadsPerBlock) {
            const SegmentedFp8Args args{static_cast<const uint8_t*>(a.first.data_ptr()),
                                        static_cast<const uint8_t*>(b.first.data_ptr()), sa, sb, d.data_ptr(),
                                        a.first.stride(0), b.first.stride(0), d.stride(0),
                                        static_cast<int>(m), static_cast<int>(n), static_cast<int>(k)};
            DenseRuntime<SegmentedFp8Args>::run(
                {{dim3(tile_cols), dim3(kThreads), 0},
                 "segmented_fp8_sparse_split_k", "segmented_fp8_sparse_split_k", args});
            return;
        }
    }

    // Aligned rows use the existing FP8 pipeline with segmented A addressing.
    // B and the scales retain their logical K strides.
    if (native) {
        if (channel_wise) {
            const auto launch = [&](const std::optional<ConfigTuple>& tile) {
                return fp8_gemm_segmented_channelwise(a.first, a.second, b.first, b.second, d, m, n, k, tile);
            };
            const auto tile = get_segmented_channelwise_tile(m, n, k);
            if ((tile && launch(tile)) || launch(std::nullopt)) return;
        } else {
            const auto row_stride = a.first.stride(0);
            const auto launch = [&](const std::optional<ConfigTuple>& tile) {
                if (k_major_scales)
                    return fp8_gemm_segmented<true>(a.first, a.second, b.first, b.second, d, m, n, k, tile, row_stride);
                return fp8_gemm_segmented<false>(a.first, a.second, b.first, b.second, d, m, n, k, tile, row_stride);
            };
            using NStageTile = SegmentedNStageTile;
            const int num_sms = get_num_sms();
            const auto tile = get_segmented_blockwise_tile(m, n, k);
            if (NStageTile::has_work(m, n, k, num_sms)) {
                const auto original = tile ? *tile :
                    deep_gemm_fp8_common::get_best_configs(int(m), int(n), int(k), 1, num_sms);
                const int original_rows = std::get<1>(original);
                const auto original_panels = ceil_div(m, int64_t(original_rows));
                const auto short_panels = ceil_div(m, int64_t(NStageTile::kRows));
                // For two existing M panels, keep their B reuse unless the
                // narrow panel also removes padded M work.
                constexpr int kTwoInputPanels = 2;
                const bool keep_original = original_panels == kTwoInputPanels &&
                    short_panels > original_panels &&
                    short_panels * NStageTile::kRows >= original_panels * original_rows;
                if (!keep_original) {
                    // Traverse contiguous N panels in one CTA to reuse A's two
                    // physical K segments. Preserve enough independent CTAs for all CUs.
                    const auto smem = deep_gemm_fp8_common::get_smem_config(
                        NStageTile::kStages, k, NStageTile::kRows, NStageTile::kColumns, NStageTile::kReduction);
                    const ConfigTuple n_stage = {num_sms, NStageTile::kRows, NStageTile::kColumns,
                        NStageTile::kReduction, NStageTile::kWarpRows, NStageTile::kWarpColumns,
                        NStageTile::kStages, smem};
                    if (std::get<0>(smem) <= device_runtime->get_prop()->sharedMemPerMultiprocessor && launch(n_stage))
                        return;
                }
            }
            if ((tile && launch(tile)) || launch(std::nullopt)) return;
        }
    }

    // Fallback for layouts outside the AIU path.
    const SegmentedFp8Args args{static_cast<const uint8_t*>(a.first.data_ptr()),
                                static_cast<const uint8_t*>(b.first.data_ptr()), sa, sb, d.data_ptr(),
                                a.first.stride(0), b.first.stride(0), d.stride(0),
                                static_cast<int>(m), static_cast<int>(n), static_cast<int>(k)};
    const auto grid_rows = std::min(ceil_div(m, int64_t(kMmaRows)),
                                   int64_t(device_runtime->get_prop()->maxGridSize[1]));
    DenseRuntime<SegmentedFp8Args>::run({{dim3(ceil_div(n, int64_t(kTileColumns)), grid_rows), dim3(kThreads), 0},
        "segmented_fp8_gemm", fmt::format("segmented_fp8_gemm<{}>", channel_wise), args});
}

}  // namespace deep_gemm::dense_fused
