#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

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

// Default automatic gate for extended-M single-wave tiles, tuned from cold-L2 A/B sweeps.
// Cute-Free wins when one wave of wide tiles amortizes its prologue over enough K work:
// - one M tile: wide BN (>=160) or a well-occupied BN128 wave wins at any K; otherwise
//   K >= 2048, or K >= 1536 when the BM96 A tile or >=24 N tiles keep the wave busy;
//   BM96 BN128 tiles also win from K >= 1024; BN144 K-depth acceptances need the same
//   >=80% SM occupancy floor as BN128 (half-occupied BN144 waves lose to Cutlass3);
// - two M tiles: only the wide BN160 tiles win, and only once K >= 1024;
// - three M tiles: narrow N (<=8 N tiles) always wins; wider N needs the M extent to fill
//   its tiles (>=90%), otherwise the padded rows waste the single wave;
// - four M tiles: only narrow-N BN128 with deep K (>=1536) wins, unless Cutlass3's
//   BM64/BN128 tiling already fits one wave with zero M padding (m % 64 == 0), where
//   its 64x128x256 path reaches ~90% occupancy and beats the coarser Cute-Free wave;
// - deeper M tilings keep the Cutlass3 path.
inline bool cf_med_m_single_wave_auto(int m, int k, int bm, int bn, int tiles_m, int tiles_n, int physical_sms) {
    const int64_t total_tiles = static_cast<int64_t>(tiles_m) * tiles_n;
    const bool high_occ = total_tiles * 5 >= static_cast<int64_t>(physical_sms) * 4;
    const bool m_well_filled = m * 10 >= tiles_m * bm * 9;
    switch (tiles_m) {
        case 1:
            if (bn >= 160 || (bn == 128 && high_occ)) return true;
            if (bn == 144 && !high_occ) return false;
            if (k >= 2048) return true;
            if (k >= 1536 && (bm <= 96 || tiles_n >= 24)) return true;
            return k >= 1024 && bm <= 96 && bn == 128;
        case 2:
            return bn >= 160 && k >= 1024;
        case 3:
            return tiles_n <= 8 || m_well_filled;
        case 4:
            if (static_cast<int64_t>(cf_ceil_div(m, 64)) * tiles_n <= physical_sms && m % 64 == 0)
                return false;
            return bn == 128 && tiles_n <= 8 && k >= 1536;
        default:
            return false;
    }
}

// Select Cute-Free FP8 PTPC config for dense (G == 1) small/medium-M Decode shapes.
// When `require_tail_safe` is set (odd N or 2B-aligned D), all in-scope M <= 128 shapes stay on
// Cute-Free's scalar-safe epilogue instead of falling back to Cutlass3's 32-bit vector store.
// Extended-M single-wave tiles are selected purely by the measured shape gate below,
// with no runtime environment lookup.
inline std::optional<Fp8CuteFreeConfig> select_fp8_dense_cute_free_config(
    int m, int n, int k, int num_sms, int physical_sms, bool require_tail_safe = false) {
    if (m <= 0 || n < 64 || k < 128 || (k % 128) != 0 || physical_sms <= 0) return std::nullopt;

    const bool restricted_sm = (num_sms > 0 && num_sms < physical_sms);
    const bool tail_safe = ((n & 1) != 0) || require_tail_safe;
    auto pick = [&](int bm, int bn, int bk, int wm, int wn, int s, bool np = true) {
        return make_fp8_cute_free_config(bm, bn, bk, wm, wn, s, m, n, k, 1, num_sms, physical_sms, np);
    };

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

        // Wide-N short-K at full SM: Cutlass3 is faster unless scalar-safe epilogue is required.
        if (!restricted_sm && n >= 16384 && k <= 2048) {
            return tail_safe ? pick(bm, 64, 128, (bm == 64) ? 32 : 16, 32, 3, false) : std::nullopt;
        }

        // Narrow-N long-K: BN=32, BK=256 maximizes K-slice reuse in a single wave.
        if (!restricted_sm && n <= 3072 && k >= 4096 && (k % 256) == 0) {
            const int wm = (bm == 64) ? 32 : 16;
            const int s_hi = (bm <= 32) ? 5 : 4;
            if (auto c = try_1wave(32, 256, wm, 16, s_hi)) return c;
            if (bm == 64) { if (auto c = try_1wave(32, 256, 32, 16, 3)) return c; }
        }

        // Deep-K specialization + single-wave SMEM-occupancy BN ladder.
        if (bm <= 32) {
            if (k >= 8192 && k < 12288 && n >= 4096 && cf_ceil_div(n, 16) <= physical_sms * 9)
                return pick(bm, 16, 128, 16, 16, 4);
            if (k >= 12288 && n >= 4096 && n < 16384) return pick(bm, 32, 128, 16, 16, 4);
            if (auto c = try_1wave(32, 128, 16, 16, (k >= 4096) ? 6 : 5)) return c;
            return pick(bm, 64, 128, 16, 32, 5);
        }
        if (bm == 48) {
            if (auto c = try_1wave(32, 128, 16, 16, 5)) return c;
            return pick(48, 64, 128, 16, 32, 4);
        }
        for (int bn : {32, 64})
            for (int s : {5, 4})
                if (auto c = try_1wave(bn, 128, 32, 16, s)) return c;
        return pick(64, 128, 128, 32, 32, 3);
    }

    // Medium/extended-M (M > 64): short-K shapes keep the nonpersistent BN=64 tiling.
    const int bm = (m <= 96) ? 96 : 128;
    if (m <= 128 && n >= 4096 && n <= 7168 && k >= 2048 && k <= 3072)
        return pick(bm, 64, 128, 32, 32, (m <= 96) ? 4 : 3);

    // Extended-M single-wave candidates are gated by hardware feasibility (tiles_m * tiles_n
    // fits one physical-SM wave with an SM utilization floor) plus a measured shape gate.
    // The small-M and short-K hot paths above return before reaching this loop.
    if (!tail_safe && m > 64) {
        const int tiles_m = cf_ceil_div(m, bm);
        for (int bn : {128, 144, 160}) {
            if ((n % bn) != 0) continue;
            const int64_t total_tiles = static_cast<int64_t>(tiles_m) * cf_ceil_div(n, bn);
            if (total_tiles > physical_sms || total_tiles * 2 < physical_sms) continue;
            int wm = 32, wn = 16;
            for (int cand : {64, 48, 32, 16}) {
                if ((bn % cand) != 0) continue;
                // 512-thread WN32 fills the CTA better than 256-thread WN64 and
                // shortens the Shared W1 -> SiLU -> W2 chain at M=128.
                if (bm == 128 && bn == 128 && cand == 64) continue;
                const int warps = (bm / wm) * (bn / cand);
                if (warps >= 8 || cand == 16) { wn = cand; break; }
            }
            auto c = pick(bm, bn, 128, wm, wn, 4);
            if (!c) continue;
            if (cf_med_m_single_wave_auto(m, k, bm, bn, tiles_m, n / bn, physical_sms)) return c;
            break;
        }
    }
    // Keep the scalar-safe fallback for tail-unsafe outputs at M <= 128.
    if (m <= 128 && tail_safe) return pick(bm, 64, 128, 32, 32, 3);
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
