/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
 * SPDX-License-Identifier: MIT
 **************************************************************************************************/

#pragma once

#include <algorithm>
#include <climits>
#include <cstdint>
#include <map>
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

// 8-element public boundary ConfigTuple (matches Python/vLLM stable contract).
using ConfigTuple = std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>;
// 10-element internal working config: adds warp_k and dense_s2_opt (never exposed via pybind).
using WorkConfigTuple = std::tuple<int, int, int, int, int, int, int, int, bool, std::tuple<int, int, int>>;
// 7-tuple extended dense tile: (block_m, block_n, block_k, warp_m, warp_n, num_stages, dense_s2_opt).
// Always runs with warp_k == block_k (WarpOnK=1).
using DenseExtTile = std::tuple<int, int, int, int, int, int, bool>;

// Hardware limits consumed by the Cutlass3 schedule policy (injectable for host unit tests).
struct Cutlass3HwLimits {
    int physical_sms = 0;
    int tsm_per_cu = 0;
    int max_warps_per_cu = 0;
    bool is_ppu1v5 = false;
};

inline Cutlass3HwLimits current_cutlass3_hw_limits() {
    const auto& hw = deep_gemm::PpuHwParams::instance();
    const auto prop = deep_gemm::device_runtime->get_prop();
    return Cutlass3HwLimits{
        prop ? prop->multiProcessorCount : 0,
        hw.tsm_per_cu,
        hw.max_warps_per_cu,
        deep_gemm::is_ppu1v5_device(),
    };
}

// Unified output of all Cutlass3 A8W8/FP8 scheduling layers (Runtime LUT, Static LUT,
// FP8 long-K promotion guard, FP8 39-SM Ext LUT, Adaptive config, 256x256 Tile Promotion,
// Overlap Prologue, Tail-Only Split-K, WI compiler flag gate, and Fixup grid sizing).
struct DenseA8W8Cutlass3Schedule {
    int num_sms = 0;
    int block_m = 0, block_n = 0, block_k = 0;
    int warp_m = 0, warp_n = 0, warp_k = 0;
    int num_stages = 0;
    bool dense_s2_opt = false;
    std::tuple<int, int, int> smem_config{0, 0, 0};

    // PPU 1.5 Cutlass3 FP8 execution policy (resolved once in heuristics).
    bool use_overlap = false;
    bool use_stream_k = false;
    bool use_wi = false;
    uint32_t tail_tiles = 0;
    uint32_t split_k = 1;
    bool fixup_grid_stride = false;
    uint32_t fixup_grid = 0;

    int smem_size() const { return std::get<0>(smem_config); }

    int block_threads() const {
        return (block_m / warp_m) * (block_n / warp_n) * (block_k / warp_k) * 32;
    }

    WorkConfigTuple to_work_config() const {
        return std::make_tuple(num_sms, block_m, block_n, block_k,
                               warp_m, warp_n, warp_k, num_stages,
                               dense_s2_opt, smem_config);
    }

    ConfigTuple to_legacy_config() const {
        return std::make_tuple(num_sms, block_m, block_n, block_k,
                               warp_m, warp_n, num_stages, smem_config);
    }
};

// PPU 1.5 (ZW-M890P, 39 SM) FP8-only large-M (M >= 192) PTPC dense GEMM LUT.
// Strictly isolated from INT8 and small/medium-M (M <= 128) paths; includes non-power-of-2
// 39-SM wave-aligned tiles (256x192, 256x160, 128x192, 192x128) and DenseS2Opt schedules.
inline const std::map<std::tuple<int, int, int>, DenseExtTile>& get_fp8_dense_ext_lut_1v5() {
    static const std::map<std::tuple<int, int, int>, DenseExtTile> table = {
        // M = 192 (bs=64 draft)
        {{ 192,  1792,  5120}, {128, 128, 256, 32, 64, 3, false}},
        {{ 192,  5120,  2304}, { 96, 128, 128, 48, 32, 3, false}},
        {{ 192,  5120,  8192}, { 96, 128, 128, 48, 32, 3, false}},
        {{ 192, 32768,  1280}, { 96, 192, 128, 48, 48, 2, true }},
        // M = 256 (bs=64 verify)
        {{ 256,  5120,  2304}, {128,  64, 128, 64, 32, 2, true }},
        {{ 256,  5120,  8192}, {256, 160, 128, 64, 32, 4, false}},
        {{ 256,  5120, 15360}, {256, 160, 128, 64, 32, 3, false}},
        {{ 256, 32768,  1280}, {128, 192, 128, 64, 48, 2, true }},
        {{ 256, 36864,  1280}, {128, 128, 128, 64, 64, 2, true }},
        // M = 384 (bs=128 draft)
        {{ 384,  5120,  2304}, {128, 128, 128, 64, 64, 2, true }},
        {{ 384,  5120,  8192}, {128, 128, 128, 32, 64, 2, true }},
        {{ 384, 32768,  1280}, {192, 128, 128, 48, 64, 2, true }},
        // M = 512 (bs=128 verify; 512x5120x8192 & 512x5120x15360 promoted analytically to 256x256 TailSplitK)
        {{ 512,  5120,  2304}, {128, 192, 128, 64, 48, 2, true }},
        {{ 512, 32768,  1280}, {256, 128, 128, 64, 64, 2, true }},
        {{ 512, 36864,  1280}, {256, 128, 128, 64, 64, 2, true }},
        // M = 768 (bs=256 draft)
        {{ 768,  1792,  5120}, {256, 160, 128, 64, 32, 3, false}},
        {{ 768,  5120,  2304}, {128, 128, 128, 32, 64, 2, true }},
        {{ 768,  5120,  8192}, {256, 192, 128, 64, 48, 3, false}}, // T=81=78+3 TailSplitK
        {{ 768, 32768,  1280}, {192, 128, 128, 48, 64, 2, true }},
        // M = 1024 (bs=256 verify; 1024x5120x15360 handled analytically by 256x256 TailSplitK)
        {{1024,  4096,  1280}, {192, 128, 128, 48, 64, 2, true }},
        {{1024,  5120,  2304}, {256, 192, 128, 64, 48, 3, false}},
        {{1024,  5120,  8192}, {256, 192, 128, 64, 48, 3, false}},
        {{1024, 32768,  1280}, {256, 128, 128, 64, 64, 2, true }},
        {{1024, 36864,  1280}, {256, 128, 128, 64, 64, 2, true }},
    };
    return table;
}

inline std::optional<DenseExtTile> get_best_fp8_dense_ext_from_lut(
    int m, int n, int k, bool is_ppu1v5 = deep_gemm::is_ppu1v5_device()) {
    if (!is_ppu1v5 || m < 192) return std::nullopt;
    const auto& table = get_fp8_dense_ext_lut_1v5();
    const int m_aligned = ((m + 15) / 16) * 16;
    const auto it = table.find(std::make_tuple(m_aligned, n, k));
    if (it == table.end()) return std::nullopt;
    return it->second;
}

// Enable cross-tile prologue/epilogue overlap only when at least one CTA executes multiple
// waves (bounded by hardware threads/SMEM capacity before JIT). Single-wave shapes stay on
// the zero-overhead baseline schedule so they pay no prologue-split or __ldg-scale latency.
inline bool should_enable_dense_overlap_prologue(
    int m, int n, int groups, int bm, int bn, int bk, int wk,
    int block_threads, int smem_size, int num_sms, const Cutlass3HwLimits& hw) {
    if (wk != bk || num_sms <= 0 || block_threads <= 0) return false;
    int max_ctas_per_cu = (hw.max_warps_per_cu * 32) / block_threads;
    if (smem_size > 0) {
        max_ctas_per_cu = std::min(max_ctas_per_cu, hw.tsm_per_cu / smem_size);
    }
    if (max_ctas_per_cu <= 0) return false;
    const int64_t total_tiles = int64_t(groups) * deep_gemm::ceil_div(m, bm) * deep_gemm::ceil_div(n, bn);
    return total_tiles > int64_t(num_sms) * max_ctas_per_cu;
}

// Returns (tail_tiles, split_k) if Tail-Only Split-K should run, else (0, 1).
inline std::pair<uint32_t, uint32_t> get_dense_tail_splitk(
    at::ScalarType dtype, int m, int n, int k, int groups,
    int bm, int bn, int bk, int wk, int num_stages, int smem_size, int num_sms,
    const Cutlass3HwLimits& hw) {
    if (!hw.is_ppu1v5 || dtype != at::ScalarType::Float8_e4m3fn || m < 192) return {0u, 1u};
    const int half_tsm = hw.tsm_per_cu / 2;
    if (wk != bk || smem_size <= half_tsm) return {0u, 1u};  // guarantees 1 CTA/CU and WarpOnK == 1
    if ((bm % 8) != 0 || (bn % 8) != 0 || k <= 0 || (k % bk) != 0 || num_sms <= 1) return {0u, 1u};
    const int k_tiles = k / bk;
    const int64_t total_tiles = int64_t(groups) * deep_gemm::ceil_div(m, bm) * deep_gemm::ceil_div(n, bn);
    if (total_tiles > INT32_MAX) return {0u, 1u};
    const int64_t full_waves = total_tiles / num_sms;
    const int64_t tail_tiles = total_tiles % num_sms;
    if (full_waves < 1 || tail_tiles < 1) return {0u, 1u};
    const uint32_t split_k = deep_gemm::tail_splitk_factor(
        uint32_t(tail_tiles), uint32_t(num_sms), uint32_t(k_tiles), uint32_t(num_stages));
    if (split_k < 2u) return {0u, 1u};
    const int saved_k_tiles = k_tiles - deep_gemm::ceil_div(k_tiles, int(split_k));
    const int min_saved_k_tiles = (split_k == 2u) ? 32 : 20;
    if (saved_k_tiles < min_saved_k_tiles) return {0u, 1u};
    return {uint32_t(tail_tiles), split_k};
}

// Resolve Overlap Prologue, Tail-Only Split-K, WI compiler flags, and Fixup grid sizing
// from the selected tile geometry and hardware limits.
inline void finalize_large_m_execution_policy(
    DenseA8W8Cutlass3Schedule& sched, at::ScalarType dtype, bool is_batched,
    int groups, int m, int n, int k, bool enable_large_m_opt,
    const Cutlass3HwLimits& hw,
    std::optional<std::pair<uint32_t, uint32_t>> precomputed_splitk = std::nullopt) {
    sched.use_overlap = false;
    sched.use_stream_k = false;
    sched.use_wi = false;
    sched.tail_tiles = 0u;
    sched.split_k = 1u;
    sched.fixup_grid_stride = false;
    sched.fixup_grid = 0u;

    if (!enable_large_m_opt) return;

    const auto [tail_tiles, split_k] = precomputed_splitk.has_value()
        ? *precomputed_splitk
        : get_dense_tail_splitk(
              dtype, m, n, k, groups,
              sched.block_m, sched.block_n, sched.block_k, sched.warp_k,
              sched.num_stages, sched.smem_size(), sched.num_sms, hw);
    sched.tail_tiles = tail_tiles;
    sched.split_k = split_k;
    sched.use_stream_k = (split_k >= 2u);

    // Batched einsum enters the PPU1.5 dense Cutlass3 path only when Tail-Only Split-K triggers;
    // non-Split-K batched shapes stay on legacy INT8BatchGemmCutlass3Runtime.
    if (is_batched && !sched.use_stream_k) return;

    sched.use_overlap = sched.use_stream_k ||
        should_enable_dense_overlap_prologue(
            m, n, groups, sched.block_m, sched.block_n, sched.block_k, sched.warp_k,
            sched.block_threads(), sched.smem_size(), sched.num_sms, hw);

    // Enable PPU 1.5 warp-interleaving flags only on multi-wave overlap / Tail-Only Split-K FP8
    // dense kernels (all single-wave ov:0 shapes stay on default compiler flags for 0-diff ISA).
    sched.use_wi = !is_batched && sched.use_overlap &&
                   (sched.block_m >= 128) && (sched.block_n >= 128) && (sched.block_k == 128) &&
                   (m >= 256) && (n >= 2048);

    if (sched.use_stream_k) {
        const uint32_t total_fixup_chunks = sched.tail_tiles * uint32_t(sched.block_m / 8);
        sched.fixup_grid_stride = (hw.physical_sms > 0) &&
            (sched.num_sms < hw.physical_sms) &&
            (total_fixup_chunks > static_cast<uint32_t>(sched.num_sms));
        sched.fixup_grid = sched.fixup_grid_stride
            ? static_cast<uint32_t>(sched.num_sms)
            : total_fixup_chunks;
    }
}

// Unified dense A8W8/FP8 Cutlass3 schedule selector.
// Precedence:
//   1. Explicit `configs` (no adaptive / LUT / large-M overrides)
//   2. Baseline `get_best_configs` (Runtime LUT -> Static INT8 LUT -> Adaptive -> Default Heuristic)
//   3. Upstream FP8 long-K promotion guard (`DG_FP8_CHANNELWISE_PROMOTION=1` & K > 4096)
//   4. PPU 1.5 FP8 39-SM Ext LUT (`allow_large_m_opt`, M >= 192, !from_runtime_lut, !use_fp8_promotion)
//   5. Adaptive `dense_s2_opt` (when not overridden by Ext LUT or promotion adjustment)
//   6. Analytical 256x256 Tail-Split-K tile promotion (compute-bound FP8 shapes not in Ext LUT)
//   7. Execution policy finalization (Overlap Prologue, Tail-Only Split-K, WI flags, Fixup grid)
inline DenseA8W8Cutlass3Schedule select_dense_a8w8_cutlass3_schedule(
    at::ScalarType dtype, int m, int n, int k, int num_sms,
    const std::optional<ConfigTuple>& configs,
    bool allow_large_m_opt = true,
    std::optional<Cutlass3HwLimits> hw_override = std::nullopt,
    std::optional<bool> fp8_promotion_override = std::nullopt) {
    DenseA8W8Cutlass3Schedule sched;
    if (configs.has_value()) {
        auto [ns, bm, bn, bk, wm, wn, nst, _sc] = *configs;
        sched.num_sms = ns;
        sched.block_m = bm; sched.block_n = bn; sched.block_k = bk;
        sched.warp_m = wm; sched.warp_n = wn; sched.warp_k = bk;
        sched.num_stages = nst;
        sched.dense_s2_opt = false;
        sched.smem_config = deep_gemm_int8::get_smem_config(nst, k, bm, bn, bk, 1);
        return sched;
    }

    const Cutlass3HwLimits hw = hw_override.value_or(current_cutlass3_hw_limits());
    const bool is_fp8 = (dtype == at::ScalarType::Float8_e4m3fn);
    const bool fp8_promotion_on = fp8_promotion_override.value_or(deep_gemm::dense_fp8_promotion_enabled());
    const bool use_fp8_promotion = hw.is_ppu1v5 && is_fp8 && fp8_promotion_on && deep_gemm::fp8_dense_needs_promotion(k);

    const auto lut_kind = deep_gemm_int8::get_a8w8_lut_kind(dtype);
    bool from_runtime_lut = false;
    auto base_config = deep_gemm_int8::get_best_configs(
        m, n, k, 1, num_sms, deep_gemm::GemmType::Normal, 256, lut_kind, &from_runtime_lut);

    bool promotion_tile_adjusted = false;
    if (use_fp8_promotion && !from_runtime_lut) {
        const auto adjusted = deep_gemm::constrain_fp8_promotion_config(base_config, k, m, n);
        promotion_tile_adjusted = (adjusted != base_config);
        base_config = adjusted;
    }

    auto [ns, bm, bn, bk, wm, wn, nst, sc] = base_config;
    int warp_k = bk;
    bool dense_s2_opt = false;
    bool from_fp8_ext_lut = false;
    std::optional<std::pair<uint32_t, uint32_t>> promoted_splitk;

    const bool enable_large_m_opt =
        allow_large_m_opt && hw.is_ppu1v5 && is_fp8 && !from_runtime_lut && !use_fp8_promotion && (m >= 192);

    if (!from_runtime_lut && hw.is_ppu1v5) {
        if (enable_large_m_opt && num_sms == 39) {
            if (auto ext = get_best_fp8_dense_ext_from_lut(m, n, k, hw.is_ppu1v5)) {
                std::tie(bm, bn, bk, wm, wn, nst, dense_s2_opt) = *ext;
                warp_k = bk;
                ns = num_sms;
                sc = deep_gemm_int8::get_smem_config(nst, k, bm, bn, bk, 1);
                from_fp8_ext_lut = true;
            }
        }
        if (!from_fp8_ext_lut && !promotion_tile_adjusted &&
            deep_gemm_adaptive::int8_adaptive_enabled(m, n, k)) {
            dense_s2_opt = true;
        }
        // Analytical Tail-Split-K promotion for compute-bound FP8 shapes: promote BM < 256
        // to 256x256x128 S=4 + Tail-Split-K when its effective M-row makespan stays within
        // 256x256's ~15% Tensor Core efficiency advantage over smaller-BM tiles (avoiding
        // heavily padded low-split promotions).
        if (enable_large_m_opt && !from_fp8_ext_lut &&
            m >= 512 && n >= 2048 && k >= 4096 && (k % 128) == 0 &&
            bn == 256 && bm < 256 && ns > 1) {
            const auto sc_256 = deep_gemm_int8::get_smem_config(4, k, 256, 256, 128, 1);
            const int smem_256 = std::get<0>(sc_256);
            if (smem_256 <= hw.tsm_per_cu) {
                const auto splitk_256 = get_dense_tail_splitk(
                    dtype, m, n, k, 1, 256, 256, 128, 128, 4, smem_256, ns, hw);
                const uint32_t split_256 = splitk_256.second;
                if (split_256 >= 3u) {
                    const int waves_cur = deep_gemm::ceil_div(
                        deep_gemm::ceil_div(m, bm) * deep_gemm::ceil_div(n, bn), ns);
                    const int full_256 = (deep_gemm::ceil_div(m, 256) * deep_gemm::ceil_div(n, 256)) / ns;
                    const int eff_m_cur = waves_cur * bm;
                    const int eff_m_256 = full_256 * 256 + deep_gemm::ceil_div(256, int(split_256));
                    if (eff_m_256 * 20 <= eff_m_cur * 23) {
                        bm = 256; bn = 256; bk = 128; wm = 64; wn = 64; warp_k = 128;
                        nst = 4; dense_s2_opt = false; sc = sc_256;
                        promoted_splitk = splitk_256;
                    }
                }
            }
        }
    }

    sched.num_sms = ns;
    sched.block_m = bm; sched.block_n = bn; sched.block_k = bk;
    sched.warp_m = wm; sched.warp_n = wn; sched.warp_k = warp_k;
    sched.num_stages = nst;
    sched.dense_s2_opt = dense_s2_opt;
    sched.smem_config = sc;

    finalize_large_m_execution_policy(
        sched, dtype, /*is_batched=*/false, 1, m, n, k, enable_large_m_opt, hw, promoted_splitk);
    return sched;
}

// Unified batched A8W8/FP8 Cutlass3 schedule selector (used by einsum.hpp).
inline DenseA8W8Cutlass3Schedule select_batched_a8w8_cutlass3_schedule(
    at::ScalarType dtype, int groups, int m, int n, int k, int num_sms,
    const std::optional<ConfigTuple>& configs,
    bool allow_stream_k = true,
    std::optional<Cutlass3HwLimits> hw_override = std::nullopt) {
    DenseA8W8Cutlass3Schedule sched;
    if (configs.has_value()) {
        auto [ns, bm, bn, bk, wm, wn, nst, _sc] = *configs;
        sched.num_sms = ns;
        sched.block_m = bm; sched.block_n = bn; sched.block_k = bk;
        sched.warp_m = wm; sched.warp_n = wn; sched.warp_k = bk;
        sched.num_stages = nst;
        sched.dense_s2_opt = false;
        sched.smem_config = deep_gemm_int8::get_smem_config(nst, k, bm, bn, bk, 1);
        return sched;
    }

    const Cutlass3HwLimits hw = hw_override.value_or(current_cutlass3_hw_limits());
    const ConfigTuple base = hw.is_ppu1v5
        ? deep_gemm_int8::get_best_configs_dense_ppu1v5(m, n, k, groups, num_sms)
        : deep_gemm_int8::get_best_configs(m, n, k, groups, num_sms, deep_gemm::GemmType::Batched);
    auto [ns, bm, bn, bk, wm, wn, nst, sc] = base;

    sched.num_sms = ns;
    sched.block_m = bm; sched.block_n = bn; sched.block_k = bk;
    sched.warp_m = wm; sched.warp_n = wn; sched.warp_k = bk;
    sched.num_stages = nst;
    sched.dense_s2_opt = false;
    sched.smem_config = sc;

    const bool enable_batched_stream_k =
        allow_stream_k && hw.is_ppu1v5 && (dtype == at::ScalarType::Float8_e4m3fn) && (m >= 512);
    finalize_large_m_execution_policy(
        sched, dtype, /*is_batched=*/true, groups, m, n, k, enable_batched_stream_k, hw);
    return sched;
}

} // namespace deep_gemm_fp8_cutlass3
