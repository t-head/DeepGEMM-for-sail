/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
 * SPDX-License-Identifier: MIT
 **************************************************************************************************/

#pragma once

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>

#include "../../../jit/device_runtime.hpp"
#include "../../../utils/math.hpp"
#include "../../../utils/system.hpp"
#include "../../../utils/utils.hpp"
#include "../ppu0010/common_int8.hpp"
#include <deep_gemm/common/gemm_occ_model.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/scheduler/densegemm_scheduler_cutlass3.cuh>

namespace deep_gemm_fp8_cutlass3 {

// 8-element public boundary ConfigTuple; 10-element internal WorkConfigTuple (+warp_k, dense_s2_opt).
using ConfigTuple = std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>;
using WorkConfigTuple = std::tuple<int, int, int, int, int, int, int, int, bool, std::tuple<int, int, int>>;
// Extended dense tile: (block_m, block_n, block_k, warp_m, warp_n, num_stages, dense_s2_opt), warp_k == block_k.
using DenseExtTile = std::tuple<int, int, int, int, int, int, bool>;

struct Cutlass3HwLimits {
    int physical_sms = 0, tsm_per_cu = 0, max_warps_per_cu = 0;
    bool is_ppu1v5 = false;
};

inline Cutlass3HwLimits current_cutlass3_hw_limits() {
    const auto& hw = deep_gemm::PpuHwParams::instance();
    const auto prop = deep_gemm::device_runtime->get_prop();
    return {prop ? prop->multiProcessorCount : 0, hw.tsm_per_cu, hw.max_warps_per_cu, deep_gemm::is_ppu1v5_device()};
}

// Unified output of all Cutlass3 A8W8/FP8 scheduling layers.
struct DenseA8W8Cutlass3Schedule {
    int num_sms = 0, block_m = 0, block_n = 0, block_k = 0;
    int warp_m = 0, warp_n = 0, warp_k = 0, num_stages = 0;
    bool dense_s2_opt = false;
    std::tuple<int, int, int> smem_config{0, 0, 0};

    bool use_overlap = false, use_stream_k = false, use_wi = false, fixup_grid_stride = false;
    uint32_t tail_tiles = 0, split_k = 1, fixup_grid = 0;

    int smem_size() const { return std::get<0>(smem_config); }
    int block_threads() const { return (block_m / warp_m) * (block_n / warp_n) * (block_k / warp_k) * 32; }
    WorkConfigTuple to_work_config() const {
        return {num_sms, block_m, block_n, block_k, warp_m, warp_n, warp_k, num_stages, dense_s2_opt, smem_config};
    }
    ConfigTuple to_legacy_config() const {
        return {num_sms, block_m, block_n, block_k, warp_m, warp_n, num_stages, smem_config};
    }
};

inline DenseA8W8Cutlass3Schedule make_schedule_from_config(const ConfigTuple& cfg, int k, bool recalc_smem) {
    auto [ns, bm, bn, bk, wm, wn, nst, sc] = cfg;
    if (recalc_smem) sc = deep_gemm_int8::get_smem_config(nst, k, bm, bn, bk, 1);
    return {ns, bm, bn, bk, wm, wn, bk, nst, false, sc};
}

// PPU 1.5 (ZW-M890P, 39 SM) FP8-only M >= 192 PTPC dense GEMM LUT (all warp_k == block_k).
inline const std::array<std::pair<std::tuple<int, int, int>, DenseExtTile>, 24>& get_fp8_dense_ext_lut_1v5() {
    static constexpr std::array<std::pair<std::tuple<int, int, int>, DenseExtTile>, 24> table = {{
        {{ 192,  1792,  5120}, {128, 128, 256, 32, 64, 3, false}},
        {{ 192,  5120,  2304}, { 96, 128, 128, 48, 32, 3, false}},
        {{ 192,  5120,  8192}, { 96, 128, 128, 48, 32, 3, false}},
        {{ 192, 32768,  1280}, { 96, 192, 128, 48, 48, 2, true }},
        {{ 256,  5120,  2304}, {128,  64, 128, 64, 32, 2, true }},
        {{ 256,  5120,  8192}, {256, 160, 128, 64, 32, 4, false}},
        {{ 256,  5120, 15360}, {256, 160, 128, 64, 32, 3, false}},
        {{ 256, 32768,  1280}, {128, 192, 128, 64, 48, 2, true }},
        {{ 256, 36864,  1280}, {128, 128, 128, 64, 64, 2, true }},
        {{ 384,  5120,  2304}, {128, 128, 128, 64, 64, 2, true }},
        {{ 384,  5120,  8192}, {128, 128, 128, 32, 64, 2, true }},
        {{ 384, 32768,  1280}, {192, 128, 128, 48, 64, 2, true }},
        {{ 512,  5120,  2304}, {128, 192, 128, 64, 48, 2, true }},
        {{ 512, 32768,  1280}, {256, 128, 128, 64, 64, 2, true }},
        {{ 512, 36864,  1280}, {256, 128, 128, 64, 64, 2, true }},
        {{ 768,  1792,  5120}, {256, 160, 128, 64, 32, 3, false}},
        {{ 768,  5120,  2304}, {128, 128, 128, 32, 64, 2, true }},
        {{ 768,  5120,  8192}, {256, 192, 128, 64, 48, 3, false}},
        {{ 768, 32768,  1280}, {192, 128, 128, 48, 64, 2, true }},
        {{1024,  4096,  1280}, {192, 128, 128, 48, 64, 2, true }},
        {{1024,  5120,  2304}, {256, 192, 128, 64, 48, 3, false}},
        {{1024,  5120,  8192}, {256, 192, 128, 64, 48, 3, false}},
        {{1024, 32768,  1280}, {256, 128, 128, 64, 64, 2, true }},
        {{1024, 36864,  1280}, {256, 128, 128, 64, 64, 2, true }},
    }};
    return table;
}

inline std::optional<DenseExtTile> get_best_fp8_dense_ext_from_lut(
    int m, int n, int k, bool is_ppu1v5 = deep_gemm::is_ppu1v5_device()) {
    if (!is_ppu1v5 || m < 192) return std::nullopt;
    const auto key = std::make_tuple(((m + 15) / 16) * 16, n, k);
    for (const auto& [entry_key, tile] : get_fp8_dense_ext_lut_1v5()) {
        if (entry_key == key) return tile;
    }
    return std::nullopt;
}

inline bool should_enable_dense_overlap_prologue(
    int m, int n, int groups, int bm, int bn, int bk, int wk,
    int block_threads, int smem_size, int num_sms, const Cutlass3HwLimits& hw) {
    if (wk != bk || num_sms <= 0 || block_threads <= 0) return false;
    int max_ctas = (hw.max_warps_per_cu * 32) / block_threads;
    if (smem_size > 0) max_ctas = std::min(max_ctas, hw.tsm_per_cu / smem_size);
    if (max_ctas <= 0) return false;
    const int64_t total_tiles = int64_t(groups) * deep_gemm::ceil_div(m, bm) * deep_gemm::ceil_div(n, bn);
    return total_tiles > int64_t(num_sms) * max_ctas;
}

inline std::pair<uint32_t, uint32_t> get_dense_tail_splitk(
    at::ScalarType dtype, int m, int n, int k, int groups,
    int bm, int bn, int bk, int wk, int num_stages, int smem_size, int num_sms,
    const Cutlass3HwLimits& hw) {
    if (!hw.is_ppu1v5 || dtype != at::ScalarType::Float8_e4m3fn || m < 192 ||
        wk != bk || smem_size <= hw.tsm_per_cu / 2 ||
        (bm % 8) != 0 || (bn % 8) != 0 || k <= 0 || (k % bk) != 0 || num_sms <= 1) return {0u, 1u};
    const int k_tiles = k / bk;
    const int64_t total_tiles = int64_t(groups) * deep_gemm::ceil_div(m, bm) * deep_gemm::ceil_div(n, bn);
    if (total_tiles > INT32_MAX || total_tiles < num_sms) return {0u, 1u};
    const int64_t tail_tiles = total_tiles % num_sms;
    if (tail_tiles < 1) return {0u, 1u};
    const uint32_t split_k = deep_gemm::tail_splitk_factor(
        uint32_t(tail_tiles), uint32_t(num_sms), uint32_t(k_tiles), uint32_t(num_stages));
    if (split_k < 2u) return {0u, 1u};
    const int saved_k_tiles = k_tiles - deep_gemm::ceil_div(k_tiles, int(split_k));
    if (saved_k_tiles < ((split_k == 2u) ? 32 : 20)) return {0u, 1u};
    return {uint32_t(tail_tiles), split_k};
}

inline void finalize_large_m_execution_policy(
    DenseA8W8Cutlass3Schedule& sched, at::ScalarType dtype, bool is_batched,
    int groups, int m, int n, int k, bool enable_large_m_opt,
    const Cutlass3HwLimits& hw,
    std::optional<std::pair<uint32_t, uint32_t>> precomputed_splitk = std::nullopt) {
    sched.use_overlap = sched.use_stream_k = sched.use_wi = sched.fixup_grid_stride = false;
    sched.tail_tiles = sched.fixup_grid = 0u;
    sched.split_k = 1u;
    if (!enable_large_m_opt) return;

    const auto [tail_tiles, split_k] = precomputed_splitk.value_or(get_dense_tail_splitk(
        dtype, m, n, k, groups, sched.block_m, sched.block_n, sched.block_k, sched.warp_k,
        sched.num_stages, sched.smem_size(), sched.num_sms, hw));
    sched.tail_tiles = tail_tiles;
    sched.split_k = split_k;
    sched.use_stream_k = (split_k >= 2u);
    if (is_batched && !sched.use_stream_k) return;

    sched.use_overlap = sched.use_stream_k || should_enable_dense_overlap_prologue(
        m, n, groups, sched.block_m, sched.block_n, sched.block_k, sched.warp_k,
        sched.block_threads(), sched.smem_size(), sched.num_sms, hw);
    sched.use_wi = !is_batched && sched.use_overlap &&
                   sched.block_m >= 128 && sched.block_n >= 128 && sched.block_k == 128 &&
                   m >= 256 && n >= 2048;
    if (sched.use_stream_k) {
        const uint32_t chunks = sched.tail_tiles * uint32_t(sched.block_m / 8);
        sched.fixup_grid_stride = hw.physical_sms > 0 && sched.num_sms < hw.physical_sms &&
                                  chunks > static_cast<uint32_t>(sched.num_sms);
        sched.fixup_grid = sched.fixup_grid_stride ? static_cast<uint32_t>(sched.num_sms) : chunks;
    }
}

// Unified dense A8W8/FP8 schedule selector: explicit configs -> baseline/Runtime LUT ->
// FP8 long-K promotion guard -> 39-SM FP8 Ext LUT -> Adaptive s2 -> 256x256 Tail-Split-K -> policy.
inline DenseA8W8Cutlass3Schedule select_dense_a8w8_cutlass3_schedule(
    at::ScalarType dtype, int m, int n, int k, int num_sms,
    const std::optional<ConfigTuple>& configs,
    bool allow_large_m_opt = true,
    std::optional<Cutlass3HwLimits> hw_override = std::nullopt,
    std::optional<bool> fp8_promotion_override = std::nullopt) {
    if (configs.has_value()) return make_schedule_from_config(*configs, k, /*recalc_smem=*/true);

    const Cutlass3HwLimits hw = hw_override.value_or(current_cutlass3_hw_limits());
    const bool is_fp8 = (dtype == at::ScalarType::Float8_e4m3fn);
    const bool use_fp8_promotion = hw.is_ppu1v5 && is_fp8 &&
        fp8_promotion_override.value_or(deep_gemm::dense_fp8_promotion_enabled()) &&
        deep_gemm::fp8_dense_needs_promotion(k);

    bool from_runtime_lut = false;
    auto base_config = deep_gemm_int8::get_best_configs(
        m, n, k, 1, num_sms, deep_gemm::GemmType::Normal, 256,
        deep_gemm_int8::get_a8w8_lut_kind(dtype), &from_runtime_lut);
    bool promotion_tile_adjusted = false;
    if (use_fp8_promotion && !from_runtime_lut) {
        const auto adjusted = deep_gemm::constrain_fp8_promotion_config(base_config, k, m, n);
        promotion_tile_adjusted = (adjusted != base_config);
        base_config = adjusted;
    }

    auto sched = make_schedule_from_config(base_config, k, /*recalc_smem=*/false);
    const bool enable_large_m_opt =
        allow_large_m_opt && hw.is_ppu1v5 && is_fp8 && !from_runtime_lut && !use_fp8_promotion && (m >= 192);
    bool from_fp8_ext_lut = false;
    std::optional<std::pair<uint32_t, uint32_t>> promoted_splitk;

    if (!from_runtime_lut && hw.is_ppu1v5) {
        if (enable_large_m_opt && num_sms == 39) {
            if (auto ext = get_best_fp8_dense_ext_from_lut(m, n, k, hw.is_ppu1v5)) {
                std::tie(sched.block_m, sched.block_n, sched.block_k, sched.warp_m, sched.warp_n,
                         sched.num_stages, sched.dense_s2_opt) = *ext;
                sched.warp_k = sched.block_k;
                sched.num_sms = num_sms;
                sched.smem_config = deep_gemm_int8::get_smem_config(
                    sched.num_stages, k, sched.block_m, sched.block_n, sched.block_k, 1);
                from_fp8_ext_lut = true;
            }
        }
        if (!from_fp8_ext_lut && !promotion_tile_adjusted &&
            deep_gemm_adaptive::int8_adaptive_enabled(m, n, k)) {
            sched.dense_s2_opt = true;
        }
        // Promote BM < 256 -> 256x256x128 S=4 + Tail-Split-K when effective M makespan stays within +15%.
        if (enable_large_m_opt && !from_fp8_ext_lut &&
            m >= 512 && n >= 2048 && k >= 4096 && (k % 128) == 0 &&
            sched.block_n == 256 && sched.block_m < 256 && sched.num_sms > 1) {
            const auto sc_256 = deep_gemm_int8::get_smem_config(4, k, 256, 256, 128, 1);
            if (std::get<0>(sc_256) <= hw.tsm_per_cu) {
                const auto splitk_256 = get_dense_tail_splitk(
                    dtype, m, n, k, 1, 256, 256, 128, 128, 4, std::get<0>(sc_256), sched.num_sms, hw);
                if (splitk_256.second >= 3u) {
                    const int waves_cur = deep_gemm::ceil_div(
                        deep_gemm::ceil_div(m, sched.block_m) * deep_gemm::ceil_div(n, sched.block_n), sched.num_sms);
                    const int full_256 = (deep_gemm::ceil_div(m, 256) * deep_gemm::ceil_div(n, 256)) / sched.num_sms;
                    const int eff_m_256 = full_256 * 256 + deep_gemm::ceil_div(256, int(splitk_256.second));
                    if (eff_m_256 * 20 <= waves_cur * sched.block_m * 23) {
                        sched = {sched.num_sms, 256, 256, 128, 64, 64, 128, 4, false, sc_256};
                        promoted_splitk = splitk_256;
                    }
                }
            }
        }
    }

    finalize_large_m_execution_policy(sched, dtype, false, 1, m, n, k, enable_large_m_opt, hw, promoted_splitk);
    return sched;
}

inline DenseA8W8Cutlass3Schedule select_batched_a8w8_cutlass3_schedule(
    at::ScalarType dtype, int groups, int m, int n, int k, int num_sms,
    const std::optional<ConfigTuple>& configs,
    bool allow_stream_k = true,
    std::optional<Cutlass3HwLimits> hw_override = std::nullopt) {
    if (configs.has_value()) return make_schedule_from_config(*configs, k, /*recalc_smem=*/true);

    const Cutlass3HwLimits hw = hw_override.value_or(current_cutlass3_hw_limits());
    const ConfigTuple base = hw.is_ppu1v5
        ? deep_gemm_int8::get_best_configs_dense_ppu1v5(m, n, k, groups, num_sms)
        : deep_gemm_int8::get_best_configs(m, n, k, groups, num_sms, deep_gemm::GemmType::Batched);
    auto sched = make_schedule_from_config(base, k, /*recalc_smem=*/false);
    const bool enable_stream_k =
        allow_stream_k && hw.is_ppu1v5 && (dtype == at::ScalarType::Float8_e4m3fn) && (m >= 512);
    finalize_large_m_execution_policy(sched, dtype, true, groups, m, n, k, enable_stream_k, hw);
    return sched;
}

} // namespace deep_gemm_fp8_cutlass3
