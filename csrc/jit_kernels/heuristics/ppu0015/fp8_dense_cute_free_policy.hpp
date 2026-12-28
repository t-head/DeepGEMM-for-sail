#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>

#include "../ppu0010/adaptive_tile_selector.hpp"
#include "../ppu0010/gemm_int8_lut.hpp"

namespace deep_gemm_fp8_cf {

struct Fp8CuteFreeConfig {
    int block_m = 32, block_n = 32, block_k = 128;
    int warp_m = 16, warp_n = 16;
    int num_stages = 4, b_cache_policy = 3;
    bool nonpersistent = true;
    int min_occ = 1, grid_x = 1, smem_bytes = 0;
};

constexpr int kSmemPerCu = 256 * 1024;
inline int cf_ceil_div(int a, int b) { return (a + b - 1) / b; }
inline int cf_clamped_stages(int stages, int k, int bk) { return std::min(stages, std::max(2, k / bk)); }
inline int cf_smem_occ(int smem_bytes) { return std::max(1, kSmemPerCu / smem_bytes); }

// Validate and finalize SMEM, occupancy, restricted-SM safety, and launch grid.
// All FP8 Cute-Free configs accumulate sequentially along K (warp_k == block_k) to preserve
// MMA accumulation-order parity with Cutlass3 / V41fProjection.
inline std::optional<Fp8CuteFreeConfig> make_fp8_cute_free_config(
    int bm, int bn, int bk, int wm, int wn, int stages,
    int m, int n, int k, int groups, int num_sms, int physical_sms, bool nonpersistent = true) {
    if (k < bk || (k % bk) != 0) return std::nullopt;
    const int clamped_stages = cf_clamped_stages(stages, k, bk);
    const int smem_bytes = clamped_stages * (bm + bn) * bk;
    if (smem_bytes <= 0 || smem_bytes > kSmemPerCu) return std::nullopt;

    const int warps_m = bm / wm, warps_n = bn / wn;
    const int total_warps = warps_m * warps_n;
    if (total_warps <= 0 || total_warps * 32 > 1024) return std::nullopt;

    const int blocks_per_cu = cf_smem_occ(smem_bytes);
    const int tiles_m = cf_ceil_div(m, bm), tiles_n = cf_ceil_div(n, bn);
    const int64_t total_tiles_64 = static_cast<int64_t>(groups) * tiles_m * tiles_n;
    if (total_tiles_64 <= 0 || total_tiles_64 > std::numeric_limits<int>::max()) return std::nullopt;
    const int total_tiles = static_cast<int>(total_tiles_64);

    // Restricted-SM guardrail: switch to persistent scheduling whenever tiles exceed SM budget.
    if (num_sms > 0 && num_sms < physical_sms && total_tiles > num_sms) nonpersistent = false;

    Fp8CuteFreeConfig cfg{bm, bn, bk, wm, wn, clamped_stages, (tiles_m == 1) ? 3 : 1, nonpersistent};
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

// Select Cute-Free FP8 PTPC config for dense (G == 1) small/medium-M Decode shapes.
// When `require_tail_safe` is set (odd N or 2B-aligned D), all in-scope M <= 128 shapes stay on
// Cute-Free's scalar-safe epilogue instead of falling back to Cutlass3's 32-bit vector store.
inline std::optional<Fp8CuteFreeConfig> select_fp8_dense_cute_free_config(
    int m, int n, int k, int num_sms, int physical_sms, bool require_tail_safe = false) {
    if (m <= 0 || m > 128 || n < 64 || k < 128 || physical_sms <= 0) return std::nullopt;

    const bool restricted_sm = (num_sms > 0 && num_sms < physical_sms);
    const bool tail_safe = ((n & 1) != 0) || require_tail_safe;
    auto pick = [&](int bm, int bn, int bk, int wm, int wn, int s, bool np = true) {
        // Nonpersistent dense CTAs index only N. Keep any multi-row grid on the scheduler.
        // AIU zero-pads the final short-K load. Size the pipeline for all
        // issued tiles and keep the logical K and row strides at launch.
        const int load_k = k % 128 != 0 ? cf_ceil_div(k, bk) * bk : k;
        return make_fp8_cute_free_config(bm, bn, bk, wm, wn, s, m, n, load_k, 1, num_sms, physical_sms, np && m <= bm);
    };

    // Limit partial BK64 loads to one refill of a five-stage pipeline.
    if (k % 128 != 0) {
        if (k % 16 || k > (k % 64 ? 6 : 9) * 64 || num_sms != physical_sms || tail_safe || n % 16 ||
            n < 32LL * physical_sms || std::getenv("DG_INT8_ADAPTIVE") ||
            deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, deep_gemm::GemmType::Normal))
            return std::nullopt;
        // Up to four BN64 CTAs per CU fit five stages. Include lighter
        // grids for partial BK64 loads, where the fallback wastes more work.
        if ((k % 64 || n > 2LL * 64 * physical_sms) && n <= 4LL * 64 * physical_sms) {
            // Use three BK128 loads instead of five or six BK64 loads.
            // The largest CTA needs 72 KiB, so three BN64 panels still fit.
            const int bk = k % 64 && k > 4 * 64 && n <= 3LL * 64 * physical_sms ? 128 : 64;
            if (m > 64) return pick(cf_ceil_div(m, 32) * 32, 64, bk, 32, 32, 5);
            return pick(cf_ceil_div(m, 16) * 16, 32, bk, m > 48 ? 32 : 16, 16, 5);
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

    // One BN64 CTA covers each CU's share. Preload short reductions
    // entirely or stream long ones through three 80 KiB stages on BM96.
    const bool preload = k == 3 * 512 || (m <= 64 && k == 4 * 512);
    // Keep the existing warp-on-K reduction when BN64 fills the grid.
    const bool stream_bm96 = m > 64 && k >= 10 * 512 && k % 512 == 0 &&
                             (k < 6 * 1024 || n <= 64LL * (physical_sms - 1));
    if (m <= 96 && n > 48LL * physical_sms && n <= 64LL * physical_sms && (preload || stream_bm96) &&
        num_sms == physical_sms && !tail_safe && n % 16 == 0 && !std::getenv("DG_INT8_ADAPTIVE") &&
        !deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, deep_gemm::GemmType::Normal)) {
        if (stream_bm96) return pick(96, 64, 512, 32, 16, 3);
        const int bm = cf_ceil_div(m, 16) * 16;
        const int bk = bm <= 64 ? 512 : 256;
        return pick(bm, 64, bk, bm == 96 ? 32 : 16, 16, k / bk);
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

        // For short reductions, reuse the adaptive M/N partition.
        if (!restricted_sm && n >= 16384 && k <= 2048) {
            if (tail_safe) return pick(bm, 64, 128, (bm == 64) ? 32 : 16, 32, 3, false);
            if (k >= 512 && n % 16 == 0 && num_sms == physical_sms &&
                !std::getenv("DG_INT8_ADAPTIVE") &&
                !deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, deep_gemm::GemmType::Normal)) {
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
            }
            return std::nullopt;
        }

        // BN80 needs four passes through the six-stage pipeline. With multiple
        // warp rows, fill every CU for BN80 or use three rows of six warps for BN96.
        if (!restricted_sm && !tail_safe && n % 16 == 0 && k >= 5120 && k % 512 == 0 &&
            n > 64LL * physical_sms && n <= 96LL * physical_sms) {
            const int bn = n <= 80LL * physical_sms ? 80 : 96;
            const bool fits = bn == 80 ? cf_ceil_div(n, bn) == physical_sms : bm == 48;
            const bool multi_row = bm > 16 && fits && num_sms == physical_sms &&
                !std::getenv("DG_INT8_ADAPTIVE") &&
                !deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, deep_gemm::GemmType::Normal);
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
                if (bm != 16 || k <= 2048 || k > 3072 || num_sms != physical_sms ||
                    base->grid_x <= capacity || base->grid_x > 2 * capacity || std::getenv("DG_INT8_ADAPTIVE") ||
                    deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, deep_gemm::GemmType::Normal))
                    return base;
                const auto tile = deep_gemm_adaptive::select_tile_memory_bound(n, m, k, physical_sms, false, false);
                const int stages = std::min(4, kSmemPerCu / ((bm + tile.block_n) * 128));
                return pick(bm, tile.block_n, 128, tile.warp_m, tile.warp_n, stages);
            }
            // On BM64, replace up to three resident BN128 CTAs with one
            // five-stage CTA. Widen by one MMA column to avoid a second wave.
            const int64_t panel = 320LL * physical_sms;
            if (bm == 64 && k >= 6144 && k % 512 == 0 && 100LL * n >= 98 * panel &&
                n <= 336LL * physical_sms && !std::getenv("DG_INT8_ADAPTIVE") &&
                !deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, deep_gemm::GemmType::Normal))
                return n <= panel ? pick(bm, 320, 128, 32, 32, 5) : pick(bm, 336, 128, 32, 48, 5);

            // Just beyond two BN320 panels, widen each by one MMA column.
            // BM32 can fuse both panels into one CTA. Keep three stages
            // and narrower warp accumulators for taller rows.
            if (bm >= 32 && n > 2 * panel && n <= 2LL * 336 * physical_sms &&
                k >= 6144 && k % 512 == 0 && num_sms == physical_sms &&
                !std::getenv("DG_INT8_ADAPTIVE") &&
                !deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, deep_gemm::GemmType::Normal))
                return bm == 32 ? pick(bm, 672, 128, bm, 32, 2) : pick(bm, 336, 128, bm, 16, 3);

            const int tail = (base->grid_x - 1) % capacity + 1;
            // The BN128 baseline (BM64) benefits through a 3/4-full tail.
            // With BN64, keep the higher residency above half a wave.
            if (base->grid_x <= capacity) return base;
            // For BM16 a 24 KiB two-warp CTA doubles residency from 5 to 10.
            // Halving BN keeps the same 320 columns per CU per wave.
            if (bm == 16 && 2 * tail > capacity) return pick(bm, 32, 128, 16, 16, 4);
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
                    k >= 5120 && k < 8192 && k % 512 == 0 && num_sms == physical_sms) {
                    const int64_t wave_n = 32LL * physical_sms * cf_smem_occ(5 * (16 + 32) * 128);
                    if (4 * ((n - 1) % wave_n + 1) >= 3 * wave_n && !std::getenv("DG_INT8_ADAPTIVE") &&
                        !deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, deep_gemm::GemmType::Normal))
                        return pick(bm, 32, 128, 16, 16, 5);
                }
                // Beyond 24 warps, a 64x32 warp has only 128 registers per thread
                // and spills the extra FP32 accumulator. Keep eight warps and use
                // the spare shared memory for two more pipeline stages.
                if (tile.warp_m == 64 && tile.warp_n == 32 && tile.block_n > 24 * tile.warp_n)
                    return pick(bm, 128, 128, 32, 32, 5);
                return wide;
            }
            return base;
        };

        // Deep-K specialization + single-wave SMEM-occupancy BN ladder.
        if (bm <= 32) {
            // Just past four BN32 CTAs per CU, avoid a lightly loaded fifth
            // CTA. Three 80 KiB CTAs cover the panel with half the K steps.
            if (bm == 16 && num_sms == physical_sms && !tail_safe && n % 16 == 0 &&
                k >= 4096 && k < 8192 && k % 512 == 0 &&
                n > 4LL * 32 * physical_sms && n <= 3LL * 48 * physical_sms &&
                !std::getenv("DG_INT8_ADAPTIVE") &&
                !deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, deep_gemm::GemmType::Normal))
                return pick(16, 48, 256, 16, 16, 5);
            if (k >= 8192 && k < 12288 && n >= 4096 && cf_ceil_div(n, 16) <= physical_sms * 9)
                return pick(bm, 16, 128, 16, 16, 4);
            if (k >= 12288 && n >= 4096 && n < 16384) return pick(bm, 32, 128, 16, 16, 4);
            if (auto c = try_1wave(32, 128, 16, 16, (k >= 4096) ? 6 : 5)) return c;
            return balance_waves(pick(bm, 64, 128, 16, 32, 5));
        }
        if (bm == 48) {
            if (auto c = try_1wave(32, 128, 16, 16, 5)) return c;
            return balance_waves(pick(48, 64, 128, 16, 32, 4));
        }
        // Seven 36 KiB CTAs cover more than three BN64 panels without
        // leaving a sparsely populated fourth panel on each CU.
        if (num_sms == physical_sms && !tail_safe && n % 16 == 0 &&
            k >= 1024 && k < 2048 && n > 3LL * 64 * physical_sms && n <= 7LL * 32 * physical_sms &&
            !std::getenv("DG_INT8_ADAPTIVE") &&
            !deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, deep_gemm::GemmType::Normal))
            return pick(64, 32, 128, 32, 16, 3);
        for (int bn : {32, 64})
            for (int s : {5, 4})
                if (auto c = try_1wave(bn, 128, 32, 16, s)) return c;
        return balance_waves(pick(64, 128, 128, 32, 32, 3));
    }

    // Give each CU one panel with 3 to 5 warp columns and a 256-element
    // K step. Leave narrow panels with spare M warps on the K-split path.
    // Preserve the adaptive path above a 256-element M+N panel.
    const int max_columns = k < 6144 ? std::min(160, 256 - cf_ceil_div(m, 16) * 16) : 128;
    if (num_sms == physical_sms && !tail_safe && n % 16 == 0 &&
        k >= 4096 && k <= 8192 && k % 512 == 0 &&
        n > (m <= 96 ? 96LL : 64LL) * physical_sms &&
        n <= int64_t(max_columns) * physical_sms &&
        !std::getenv("DG_INT8_ADAPTIVE") &&
        !deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, deep_gemm::GemmType::Normal)) {
        const int bm = cf_ceil_div(m, 32) * 32;
        const int bn = cf_ceil_div(cf_ceil_div(n, physical_sms), 32) * 32;
        return pick(bm, bn, 256, 32, 32, kSmemPerCu / ((bm + bn) * 256));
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
            if ((full || short_tail) && !std::getenv("DG_INT8_ADAPTIVE") &&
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

    // With four full waves at two CTAs per CU, trim M padding while
    // keeping a four-stage pipeline and the 512-element promotion interval.
    if (m <= 96 && !restricted_sm && !tail_safe && n % 16 == 0 &&
        n >= 4LL * physical_sms * 2 * 128 && k >= 5120 && k % 512 == 0)
        return m <= 80 ? pick(80, 128, 128, 16, 64, 4) : pick(96, 128, 128, 32, 32, 4);

    // Fit a single wave using three BN64 CTAs per CU, or two BN128
    // CTAs when BM96 can cover M without another row of warps.
    const auto narrow_limit = 3LL * physical_sms * 64;
    const bool three_ctas = k >= 384 && k < 2048 && n >= 4096 && n <= narrow_limit;
    const bool two_ctas = m <= 96 && k >= 512 && k <= 3072 && n > narrow_limit && n <= 2LL * physical_sms * 128;
    // Four 48 KiB BN64 CTAs keep 32 warps resident on tall, short-K panels.
    const bool four_ctas = m > 96 && k >= 1024 && k < 2048 && n % 64 == 0 &&
                           n > narrow_limit && n <= 4LL * physical_sms * 64;
    const bool one_wave = (three_ctas || two_ctas || four_ctas) && num_sms == physical_sms && !tail_safe && n % 16 == 0 &&
        !std::getenv("DG_INT8_ADAPTIVE") &&
        !deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, deep_gemm::GemmType::Normal);
    if (one_wave && four_ctas) return pick(128, 64, 128, 32, 32, 2);
    if (one_wave && two_ctas) return pick(96, 128, 128, 32, 32, 4);
    if (one_wave || (n >= 4096 && n <= 7168 && k >= 2048 && k <= 3072))
        return pick((m <= 96) ? 96 : 128, 64, 128, 32, 32, (m <= 96) ? 4 : 3);
    // On the fallback path two resident BN64 CTAs can cover each CU.
    // Keep the FP8 K loop short even when the built-in INT8 table uses BK64.
    if (num_sms == physical_sms && !tail_safe && n % 16 == 0 &&
        n > 64LL * physical_sms && n <= 2LL * 64 * physical_sms &&
        k >= 4 * 256 && k < 8 * 256 && k % 256 == 0 && !std::getenv("DG_INT8_ADAPTIVE")) {
        const auto lut = deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, deep_gemm::GemmType::Normal);
        if (!lut || std::get<2>(*lut) == 64)
            return m <= 96 ? pick(96, 64, 256, 32, 32, 3) : pick(128, 64, 256, 32, 32, 2);
    }
    if (tail_safe) return pick((m <= 96) ? 96 : 128, 64, 128, 32, 32, 3);
    return std::nullopt;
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
