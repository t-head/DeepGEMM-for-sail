#pragma once

#include "common_int8.hpp"
#include <deep_gemm/layout/v41f_qkv_lora.cuh>

namespace deep_gemm::experimental {

using ConfigTuple = std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>;
using WorkConfigTuple = std::tuple<int, int, int, int, int, int, int, int, bool, std::tuple<int, int, int>>;

inline WorkConfigTuple select_v41f_qkv_tile(int m, int n, int k, int num_sms,
                                           const std::optional<ConfigTuple>& config,
                                           bool use_s2_for_explicit_config, bool tuned) {
    if (config) {
        const auto [ns, bm, bn, bk, wm, wn, stages, unused_smem] = *config;
        const auto smem = deep_gemm_int8::get_smem_config(stages, k, bm, bn, bk, 1);
        return {ns, bm, bn, bk, wm, wn, bk, stages, use_s2_for_explicit_config, smem};
    }

    const bool adaptive = deep_gemm_adaptive::int8_adaptive_enabled(m, n, k);
    bool from_runtime_lut = false;
    const auto [ns, bm, bn, bk, wm, wn, stages, smem] = [&] {
        if (tuned) {
            return deep_gemm_int8::get_best_configs(m, n, k, 1, num_sms, GemmType::Normal, 256,
                deep_gemm_lut::RuntimeLutKind::FP8Channelwise, &from_runtime_lut);
        }
        // QKV is M890-only. Use the existing dense fallback order directly to skip both LUTs.
        if (adaptive)
            return deep_gemm_int8::get_adaptive_configs_int8(m, n, k, num_sms);
        return deep_gemm_int8::get_best_configs_dense_ppu1v5(m, n, k, 1, num_sms);
    }();
    return {ns, bm, bn, bk, wm, wn, bk, stages, adaptive && !from_runtime_lut, smem};
}

struct V41fProjectionSchedule {
    bool prefetch_next_tile = false;
    int m_blocks_per_group = 2;
    bool fuse_scale_store = false;
    bool packed_scale_multiply = false;
};

struct V41fProjectionPlan {
    WorkConfigTuple tile;
    V41fProjectionSchedule schedule;
};

struct V41fQkvPlan {
    V41fProjectionPlan projection;
    V41fProjectionPlan q_b;
    bool cooperative_rows;
};

inline V41fProjectionPlan plan_v41f_projection(int m, int num_sms, bool prefill,
                                              bool cooperative_rows, bool tuned) {
    constexpr int n = kV41QRank + kV41KVRank;
    std::optional<ConfigTuple> projection_config;
    V41fProjectionSchedule projection_schedule;
    const bool projection_use_s2 = tuned && !cooperative_rows && num_sms == 39 && m >= 257 && m <= 320;
    if (cooperative_rows) {
        const bool wider_tile = m > 192;
        int block_m = wider_tile ? 128 : 96;
        int warp_m = 32;
        if (m > 384) {
            block_m = 256;
            warp_m = 64;
        } else if (m > 288) {
            block_m = 160;
            warp_m = 80;
        } else if (m > 256) {
            block_m = 144;
            warp_m = 48;
        }
        const int block_n = wider_tile ? 128 : 64;
        const int block_k = m > 384 ? 128 : 256;
        projection_config = ConfigTuple{num_sms, block_m, block_n, block_k, warp_m, 32, 3, {0, 0, 0}};
        projection_schedule.prefetch_next_tile = m <= 160 || wider_tile;
        projection_schedule.fuse_scale_store = projection_schedule.prefetch_next_tile;
    } else {
        if (projection_use_s2 || (tuned && num_sms == 39 && m >= 176 && m <= 192)) {
            projection_config = ConfigTuple{num_sms, 96, 64, 256, 48, 32, projection_use_s2 ? 2 : 3, {0, 0, 0}};
        }
        if (prefill && m >= 1008 && m <= 4096 && (m % 256 == 0 || m % 256 >= 240)) {
            const int tiles = (m + 255) / 256 * ((kV41QRank + kV41KVRank) / 256);
            const int waves = (tiles + num_sms - 1) / num_sms;
            // The larger A tile pays off when enough CU slots are filled across its waves.
            if (waves == 1 || 4 * tiles >= 3 * waves * num_sms) {
                projection_config = ConfigTuple{num_sms, 256, 256, 128, 64, 64, 3, {0, 0, 0}};
            }
        }
        if (projection_config) {
            projection_schedule.prefetch_next_tile = true;
            projection_schedule.m_blocks_per_group = 2;
            projection_schedule.fuse_scale_store = true;
        }
        // Two narrow row tiles and BK256 give the small A projection enough CTAs.
        if (num_sms == 39 && (tuned ? m == 64 : m > 32 && m <= 64))
            projection_config = ConfigTuple{num_sms, 32, 32, 256, 32, 16, 3, {0, 0, 0}};
        // At the start of prefill, balance two wide M tiles with narrower N
        // tiles so the three-stage A pipeline still has enough work per wave.
        else if (prefill && m <= 2 * 256)
            projection_config = ConfigTuple{num_sms, 256, 128, 128, 64, 32, 3, {0, 0, 0}};
        if (tuned && prefill && (m == 2048 || m == 2049))
            projection_schedule.m_blocks_per_group = 16;
    }
    return {select_v41f_qkv_tile(m, n, kV41Hidden, num_sms, projection_config, projection_use_s2, tuned),
            projection_schedule};
}

inline V41fProjectionPlan plan_v41f_q_b_general(int m, int n, int num_sms) {
    V41fProjectionSchedule schedule;
    // M890's FP8 peak divided by twice its HBM bandwidth is 156 rows for
    // an FP8 weight tile. Round to the candidate tile granularity.
    constexpr int kBandwidthRows = 160;
    if (m <= 128) {
        return {select_v41f_qkv_tile(m, n, kV41QRank, num_sms, std::nullopt, false, false), schedule};
    }
    if (m <= kBandwidthRows) {
        // A single M tile avoids reloading weights. The 160-row tile can use
        // 512 columns at three stages while still filling the device along N.
        const int rows = ceil_div(m, 16) * 16;
        const bool wide = rows == kBandwidthRows && n / 512 >= num_sms;
        const ConfigTuple tile{num_sms, rows, wide ? 512 : 128, 128,
                               rows == 144 ? 48 : 80, wide ? 64 : 32, 3, {0, 0, 0}};
        schedule.prefetch_next_tile = schedule.fuse_scale_store = true;
        return {select_v41f_qkv_tile(m, n, kV41QRank, num_sms, tile, false, false), schedule};
    }

    // Compare padded tensor work with the cost of loading the weight tile
    // once per M tile. Larger tiles win ties to reduce weight re-reads.
    const auto cost = [m, kBandwidthRows](int rows) {
        return ceil_div<int64_t>(m, rows) * std::max(rows, kBandwidthRows);
    };
    int block_m = 256;
    for (const int rows : {224, 192, 160}) {
        if (cost(rows) < cost(block_m))
            block_m = rows;
    }

    const bool fits_n192 = n % 192 == 0;
    if (fits_n192 && m >= 3 * 192 && m <= 6 * 256 && cost(192) <= cost(block_m))
        block_m = 192;
    // At low M, prefer the shallow 128x256 tile if it covers the same rows
    // as a 256-row tile or a 192x128 tile. Keep the wider 192x192 tile when N fits.
    if (m > 192 && m <= 3 * 128 && (block_m == 256 || (block_m == 192 && !fits_n192)) &&
        ceil_div(m, 128) * 128 == ceil_div(m, block_m) * block_m)
        block_m = 128;

    int block_n = 256;
    if (block_m == 160 && m <= 2 * block_m)
        block_n = 128;
    else if (block_m == 192 || block_m == 224)
        block_n = fits_n192 ? 192 : 128;
    constexpr int kBlockK = 128;
    const int warp_m = block_m / (block_m >= 192 && block_m % 64 == 0 ? 4 : 2);
    const int warp_n = block_n == 128 ? 32 : (block_n == 192 && block_m == 224 ? 48 : 64);
    const int stages = block_m == 256 ? 3 : 2;
    const auto smem = deep_gemm_int8::get_smem_config(stages, kV41QRank, block_m, block_n, kBlockK, 1);
    schedule.prefetch_next_tile = true;
    schedule.fuse_scale_store = true;
    schedule.m_blocks_per_group = block_m == 192 && fits_n192 ? 2 : std::min(4, ceil_div(m, block_m));
    schedule.packed_scale_multiply = block_m == 192 && block_n == 192 && m <= block_m;
    return {{num_sms, block_m, block_n, kBlockK, warp_m, warp_n, kBlockK, stages, stages == 2, smem}, schedule};
}

inline V41fProjectionPlan plan_v41f_q_b(int m, int n, int num_sms, bool prefill, bool tuned) {
    if (!tuned)
        return plan_v41f_q_b_general(m, n, num_sms);

    V41fProjectionSchedule q_b_schedule;
    std::optional<ConfigTuple> q_b_config;
    if (num_sms == 39 && m > 128 && m <= 160) {
        // Each tile covers all M rows and fits both supported N widths.
        q_b_config = m <= 144
            ? ConfigTuple{num_sms, 144, 128, 128, 48, 32, 3, {0, 0, 0}}
            : ConfigTuple{num_sms, 160, 512, 128, 80, 64, 3, {0, 0, 0}};
        q_b_schedule.prefetch_next_tile = true;
        q_b_schedule.fuse_scale_store = true;
    }
    const int tail_rows = m % 256;
    const bool tune_q_b_prefill = prefill && m <= 4096 && (m >= 640 || n == 36864);
    const int alternate_tile_m = m < 1536 ? 128 : 256;
    // The indexer width fits BN192, including the aligned prefill sizes that favor this tile.
    const bool indexer_m192 = n == 36864 &&
        ((m >= 257 && m <= 384) ||
         (prefill && (m == 768 || m == 1536)) ||
         (tune_q_b_prefill && m <= 2816 && tail_rows != 0 &&
          ceil_div(m, 192) * 192 <= ceil_div(m, alternate_tile_m) * alternate_tile_m));
    const bool main_mid_m224 = n == 32768 && m >= 433 && m <= 448;
    const bool main_prefill_m224 = prefill && n == 32768 && m >= 641 && m <= 672;
    const bool main_q_b_m144 = n == 32768 &&
        ((m >= 257 && m <= 288) || (m >= 385 && m <= 432) ||
         (prefill && ((m >= 801 && m <= 864) || (m >= 1121 && m <= 1152) ||
                      (m >= 1281 && m <= 1296))));
    const bool narrow_q_b = num_sms == 39 &&
        ((m >= 161 && m <= 511) || indexer_m192 || main_prefill_m224 ||
         (tune_q_b_prefill && m < 1536 && tail_rows > 0 && tail_rows <= 128));
    // Four 160-row tiles cover this prefill interval with at most 63 padded rows.
    const bool shallow_prefill_m160 = prefill && m >= 577 && m <= 640;
    // These prefill intervals need fewer padded rows with 160-row tiles.
    const bool tail_prefill_m160 = prefill &&
        ((m >= 769 && m <= 800) ||
         (n == 32768 && ((m >= 897 && m <= 960) || (m >= 1025 && m <= 1120))));
    const bool mid_m160 = m >= 257 && m <= 320 && (n == 36864 || m >= 289);
    const bool use_q_b_m160 = num_sms == 39 &&
        (mid_m160 || (n == 32768 && m >= 449 && m <= 480) || shallow_prefill_m160 || tail_prefill_m160);
    bool q_b_use_s2 = narrow_q_b;
    if (use_q_b_m160) {
        q_b_schedule.prefetch_next_tile = true;
        q_b_schedule.fuse_scale_store = true;
        q_b_schedule.m_blocks_per_group = ceil_div(m, 160);
        q_b_use_s2 = mid_m160 || tail_prefill_m160 || (shallow_prefill_m160 && n == 36864);
        if (mid_m160)
            q_b_config = ConfigTuple{num_sms, 160, 128, 128, 80, 32, 2, {0, 0, 0}};
        else if (q_b_use_s2)
            q_b_config = ConfigTuple{num_sms, 160, 256, 128, 80, 64, 2, {0, 0, 0}};
        else
            q_b_config = ConfigTuple{num_sms, 160, 512, 128, 80, 64, 3, {0, 0, 0}};
    } else if (narrow_q_b) {
        q_b_schedule.prefetch_next_tile = true;
        q_b_schedule.fuse_scale_store = true;
        q_b_schedule.packed_scale_multiply = n == 36864 && m >= 161 && m <= 192;
        if (indexer_m192 || (n == 36864 && m <= 192)) {
            q_b_config = ConfigTuple{num_sms, 192, 192, 128, 48, 64, 2, {0, 0, 0}};
            q_b_schedule.m_blocks_per_group = 2;
        } else if (m <= 192) {
            q_b_config = ConfigTuple{num_sms, 192, 128, 128, 48, 32, 2, {0, 0, 0}};
            q_b_schedule.m_blocks_per_group = 2;
        } else if (n == 32768 && m > 320 && m <= 336) {
            q_b_config = ConfigTuple{num_sms, 112, 512, 128, 112, 32, 3, {0, 0, 0}};
            q_b_schedule.m_blocks_per_group = 3;
            q_b_use_s2 = false;
        } else if (main_q_b_m144) {
            q_b_config = ConfigTuple{num_sms, 144, 256, 128, 48, 64, 2, {0, 0, 0}};
            q_b_schedule.m_blocks_per_group = ceil_div(m, 144);
        } else if (n == 36864 && m > 384 && m <= 448) {
            q_b_config = ConfigTuple{num_sms, 224, 192, 128, 112, 48, 2, {0, 0, 0}};
            q_b_schedule.m_blocks_per_group = 2;
        } else if (main_mid_m224 || main_prefill_m224) {
            q_b_config = ConfigTuple{num_sms, 224, 128, 128, 112, 32, 2, {0, 0, 0}};
            q_b_schedule.m_blocks_per_group = main_mid_m224 ? 2 : 3;
        } else {
            q_b_config = ConfigTuple{num_sms, 128, 256, 128, 64, 64, 2, {0, 0, 0}};
            q_b_schedule.m_blocks_per_group = m <= 256 ? 2 : 4;
        }
    } else if (prefill) {
        q_b_schedule.prefetch_next_tile = true;
        if (tail_rows == 0 || tune_q_b_prefill || (m >= 1024 && tail_rows >= 240)) {
            q_b_config = ConfigTuple{num_sms, 256, 256, 128, 64, 64, 3, {0, 0, 0}};
            q_b_schedule.m_blocks_per_group = 2;
            q_b_schedule.fuse_scale_store = true;
        } else {
            q_b_schedule.m_blocks_per_group = 1;
        }
    }
    return {select_v41f_qkv_tile(m, n, kV41QRank, num_sms, q_b_config, q_b_use_s2, tuned), q_b_schedule};
}

inline V41fQkvPlan select_v41f_qkv_plan(int m, int n, int num_sms, bool cooperative_supported, bool tuned) {
    // Cooperate when two A tiles can cover the rows in the low-M pipeline,
    // or when the wider 256-row A tile replaces a third 192-row tile.
    const bool native_cooperative_shape = num_sms == 39 &&
        ((m > 2 * 64 && m <= 2 * 160) || (m > 2 * 192 && m < 2 * 256));
    const bool m890l_cooperative_probe = num_sms == 36 && m == 256 &&
        get_env<int>("DG_V41F_QKV_M890L_COOPERATIVE_PROBE", 1) == 1;
    const bool cooperative_rows = cooperative_supported &&
        (native_cooperative_shape || m890l_cooperative_probe);
    const bool prefill = m >= 512 && num_sms == 39;
    return {plan_v41f_projection(m, num_sms, prefill, cooperative_rows, tuned),
            plan_v41f_q_b(m, n, num_sms, prefill, tuned), cooperative_rows};
}

} // namespace deep_gemm::experimental
