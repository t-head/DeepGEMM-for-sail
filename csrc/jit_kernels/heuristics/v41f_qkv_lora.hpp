#pragma once

#include "common_int8.hpp"
#include <deep_gemm/layout/v41f_qkv_lora.cuh>

namespace deep_gemm::experimental {

struct V41fProjectionTile {
    int m, n, k, warp_m, warp_n, stages;
};

struct V41fProjectionSchedule {
    enum class Pipeline { Standard, Prefetch, PrefetchAndFuseScaleStore };

    Pipeline pipeline = Pipeline::Standard;
    int m_blocks_per_group = 2;
    bool packed_scale_multiply = false;
};

struct V41fProjectionPlan {
    V41fProjectionTile tile;
    V41fProjectionSchedule schedule;
    int num_sms, smem;
    bool dense_s2;
};

struct V41fQkvPlan {
    V41fProjectionPlan projection;
    V41fProjectionPlan q_b;
    bool cooperative_rows;
};

inline V41fProjectionPlan make_v41f_projection_plan(
        int k, int num_sms, V41fProjectionTile tile, V41fProjectionSchedule schedule) {
    const auto smem = deep_gemm_int8::get_smem_config(tile.stages, k, tile.m, tile.n, tile.k, 1);
    // Explicit two-stage tiles use the dense S2 pipeline.
    return {tile, schedule, num_sms, std::get<0>(smem), tile.stages == 2};
}

inline V41fProjectionPlan select_v41f_qkv_tile(int m, int n, int k, int num_sms, bool tuned,
                                              V41fProjectionSchedule schedule = {}) {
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
    return {{bm, bn, bk, wm, wn, stages}, schedule, ns, std::get<0>(smem), adaptive && !from_runtime_lut};
}

inline V41fProjectionPlan plan_v41f_projection(int m, int num_sms, bool prefill,
                                              bool cooperative_rows, bool tuned) {
    using Pipeline = V41fProjectionSchedule::Pipeline;
    constexpr int n = kV41QRank + kV41KVRank;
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
        const auto pipeline = m <= 160 || wider_tile ? Pipeline::PrefetchAndFuseScaleStore : Pipeline::Standard;
        return make_v41f_projection_plan(kV41Hidden, num_sms, {block_m, block_n, block_k, warp_m, 32, 3},
                                         {pipeline});
    }
    // Two narrow row tiles and BK256 give the small A projection enough CTAs.
    if (num_sms == 39 && (tuned ? m == 64 : m > 32 && m <= 64))
        return make_v41f_projection_plan(kV41Hidden, num_sms, {32, 32, 256, 32, 16, 3}, {});
    // At the start of prefill, balance two wide M tiles with narrower N tiles.
    if (prefill && m <= 2 * 256)
        return make_v41f_projection_plan(kV41Hidden, num_sms, {256, 128, 128, 64, 32, 3}, {});
    if (tuned && num_sms == 39) {
        const bool use_s2 = m >= 257 && m <= 320;
        if (use_s2 || (m >= 176 && m <= 192))
            return make_v41f_projection_plan(kV41Hidden, num_sms, {96, 64, 256, 48, 32, use_s2 ? 2 : 3},
                                             {Pipeline::PrefetchAndFuseScaleStore});
    }
    const int group_tiles = tuned && prefill && (m == 2048 || m == 2049) ? 16 : 2;
    if (prefill && m >= 1008 && m <= 4096 && (m % 256 == 0 || m % 256 >= 240)) {
        const int tiles = ceil_div(m, 256) * (n / 256);
        const int waves = ceil_div(tiles, num_sms);
        // The larger A tile pays off when enough CU slots are filled across its waves.
        if (waves == 1 || 4 * tiles >= 3 * waves * num_sms)
            return make_v41f_projection_plan(kV41Hidden, num_sms, {256, 256, 128, 64, 64, 3},
                                             {Pipeline::PrefetchAndFuseScaleStore, group_tiles});
    }
    return select_v41f_qkv_tile(m, n, kV41Hidden, num_sms, tuned, {Pipeline::Standard, group_tiles});
}

inline V41fProjectionPlan make_v41f_q_b_plan(
        int num_sms, V41fProjectionTile tile, int group_tiles = 2, bool packed_scale_multiply = false) {
    return make_v41f_projection_plan(kV41QRank, num_sms, tile,
        {V41fProjectionSchedule::Pipeline::PrefetchAndFuseScaleStore, group_tiles, packed_scale_multiply});
}

inline V41fProjectionPlan plan_v41f_q_b_general(int m, int n, int num_sms) {
    // M890's FP8 peak divided by twice its HBM bandwidth is 156 rows for
    // an FP8 weight tile. Round to the candidate tile granularity.
    constexpr int kBandwidthRows = 160;
    if (m <= 128)
        return select_v41f_qkv_tile(m, n, kV41QRank, num_sms, false);
    if (m <= kBandwidthRows) {
        // A single M tile avoids reloading weights. The 160-row tile can use
        // 512 columns at three stages while still filling the device along N.
        const int rows = ceil_div(m, 16) * 16;
        const bool wide = rows == kBandwidthRows && n / 512 >= num_sms;
        return make_v41f_q_b_plan(num_sms, {rows, wide ? 512 : 128, 128, rows == 144 ? 48 : 80, wide ? 64 : 32, 3});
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
    const int warp_m = block_m / (block_m >= 192 && block_m % 64 == 0 ? 4 : 2);
    const int warp_n = block_n == 128 ? 32 : (block_n == 192 && block_m == 224 ? 48 : 64);
    const int stages = block_m == 256 ? 3 : 2;
    const int group_tiles = block_m == 192 && fits_n192 ? 2 : std::min(4, ceil_div(m, block_m));
    const bool packed_scale_multiply = block_m == 192 && block_n == 192 && m <= block_m;
    return make_v41f_q_b_plan(num_sms, {block_m, block_n, 128, warp_m, warp_n, stages},
                            group_tiles, packed_scale_multiply);
}

inline V41fProjectionPlan plan_v41f_q_b(int m, int n, int num_sms, bool prefill, bool tuned) {
    // The 224-row general tile covers M in one pass on the full M890 grid.
    if (!tuned || (num_sms == 39 && m == 224))
        return plan_v41f_q_b_general(m, n, num_sms);

    if (num_sms == 39 && m > 128 && m <= 160) {
        // Each tile covers all M rows and fits both supported N widths.
        if (m <= 144)
            return make_v41f_q_b_plan(num_sms, {144, 128, 128, 48, 32, 3});
        return make_v41f_q_b_plan(num_sms, {160, 512, 128, 80, 64, 3});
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
    if (use_q_b_m160) {
        const int group_tiles = ceil_div(m, 160);
        if (mid_m160)
            return make_v41f_q_b_plan(num_sms, {160, 128, 128, 80, 32, 2}, group_tiles);
        if (tail_prefill_m160 || (shallow_prefill_m160 && n == 36864))
            return make_v41f_q_b_plan(num_sms, {160, 256, 128, 80, 64, 2}, group_tiles);
        return make_v41f_q_b_plan(num_sms, {160, 512, 128, 80, 64, 3}, group_tiles);
    }
    if (narrow_q_b) {
        if (indexer_m192 || (n == 36864 && m <= 192))
            return make_v41f_q_b_plan(num_sms, {192, 192, 128, 48, 64, 2}, 2, m <= 192);
        if (m <= 192) {
            const bool use_wide_warp = m == 192 && n == 32768;
            return make_v41f_q_b_plan(num_sms, {192, 128, 128, 48, use_wide_warp ? 64 : 32, use_wide_warp ? 3 : 2});
        }
        if (n == 32768 && m > 320 && m <= 336)
            return make_v41f_q_b_plan(num_sms, {112, 512, 128, 112, 32, 3}, 3);
        if (main_q_b_m144)
            return make_v41f_q_b_plan(num_sms, {144, 256, 128, 48, 64, 2}, ceil_div(m, 144));
        if (n == 36864 && m > 384 && m <= 448)
            return make_v41f_q_b_plan(num_sms, {224, 192, 128, 112, 48, 2});
        if (main_mid_m224 || main_prefill_m224)
            return make_v41f_q_b_plan(num_sms, {224, 128, 128, 112, 32, 2}, main_mid_m224 ? 2 : 3);
        return make_v41f_q_b_plan(num_sms, {128, 256, 128, 64, 64, 2}, m <= 256 ? 2 : 4);
    }
    if (!prefill)
        return select_v41f_qkv_tile(m, n, kV41QRank, num_sms, true);
    if (tail_rows == 0 || tune_q_b_prefill || (m >= 1024 && tail_rows >= 240))
        return make_v41f_q_b_plan(num_sms, {256, 256, 128, 64, 64, 3});
    return select_v41f_qkv_tile(m, n, kV41QRank, num_sms, true, {V41fProjectionSchedule::Pipeline::Prefetch, 1});
}

inline V41fQkvPlan select_v41f_qkv_plan(int m, int n, int num_sms, bool cooperative_supported, bool tuned) {
    // Cooperate when two A tiles can cover the rows in the low-M pipeline,
    // or when the wider 256-row A tile replaces a third 192-row tile.
    const bool native_cooperative_shape = num_sms == 39 &&
        ((m > 2 * 64 && m <= 2 * 160) || (m > 2 * 192 && m < 2 * 256));
    const bool shape_cooperative_probe = num_sms == 36 && m == 256 &&
        get_env<int>("DG_V41F_QKV_COOPERATIVE_PROBE", 1) == 1;
    const bool cooperative_rows = cooperative_supported &&
        (native_cooperative_shape || shape_cooperative_probe);
    const bool prefill = m >= 512 && num_sms == 39;
    return {plan_v41f_projection(m, num_sms, prefill, cooperative_rows, tuned),
            plan_v41f_q_b(m, n, num_sms, prefill, tuned), cooperative_rows};
}

} // namespace deep_gemm::experimental
