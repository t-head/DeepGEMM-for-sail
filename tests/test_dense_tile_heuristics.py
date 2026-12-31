"""Dense tile-heuristic regression: underfilled BF16 wave rescue and the
occupancy-derived FP8/INT8 BK64 K-tail rule.

Two layers:
  * selection assertions compile the real host selectors from the checkout and
    check the automatic choice, including the rejection boundaries;
  * accuracy checks run the public automatic-selection API on the device.

Run on an idle PPU: python tests/test_dense_tile_heuristics.py -v
Selection checks need the source checkout and the native PPU SDK.
"""
import functools
import os
import random
import shutil
import unittest
import unittest.mock
from pathlib import Path

import torch
from torch.utils.cpp_extension import load_inline


CPP_SOURCE = r'''
#include "jit_kernels/impls/ppu0010/bf16_gemm.hpp"
#include "jit_kernels/impls/ppu0010/int8_gemm.hpp"

#include <vector>

namespace {
using namespace deep_gemm;

// Final dense channelwise config: (bm, bn, bk, wm, wn, stages, smem_bytes).
std::vector<int> fp8_dense(int m, int n, int k, int sms) {
    auto [ns, bm, bn, bk, wm, wn, stages, smem] =
        deep_gemm_int8::get_best_configs_dense_ppu1v5(m, n, k, 1, sms);
    return {bm, bn, bk, wm, wn, stages, std::get<0>(smem)};
}

// Price an explicit tile at an explicit BK with the selector's own ladder,
// warp shape and residency model: (stages, smem_bytes, resident_ctas, waves).
std::vector<int> fp8_price(int m, int n, int k, int sms, int bm, int bn, int bk) {
    auto [wm, wn, effective_bn] = deep_gemm_int8::dense_warp_shape(bm, bn, n);
    auto [stages, smem] = deep_gemm_int8::dense_pick_stages(
        k, bm, effective_bn, bk,
        deep_gemm_int8::dense_stage_candidates(k, bm, bn, bk));
    if (stages == 0)
        return {0, 0, 0, 0};
    const int bytes = std::get<0>(smem);
    const int resident = deep_gemm_int8::dense_resident_ctas(
        bm, effective_bn, bk, wm, wn, stages, bytes);
    const auto waves = deep_gemm_int8::dense_wave_count(m, n, 1, sms, bm, effective_bn, resident);
    return {stages, bytes, resident, static_cast<int>(waves)};
}

// BK64 candidate for a tile, or an empty vector when it cannot be placed.
std::vector<int> fp8_bk64(int m, int n, int k, int sms, int bm, int bn) {
    auto cand = deep_gemm_int8::dense_bk64_candidate(m, n, k, 1, sms, bm, bn);
    if (!cand.has_value())
        return {};
    return {cand->block_m, cand->block_n, cand->warp_m, cand->warp_n, cand->num_stages,
            std::get<0>(cand->smem_config),
            deep_gemm_int8::dense_resident_ctas(cand->block_m, cand->block_n, 64,
                                                cand->warp_m, cand->warp_n, cand->num_stages,
                                                std::get<0>(cand->smem_config)),
            static_cast<int>(cand->waves)};
}

// Automatic dense BF16 NT choice: (bm, bn, bk, wm, wn, stages).
std::vector<int> bf16_dense(int m, int n, int k, int sms, bool allow_wave, bool allow_wide_n) {
    auto [ns, bm, bn, bk, wm, wn, stages, smem] =
        deep_gemm_bf16_common::get_adaptive_configs_bf16(
            m, n, k, sms, nullptr, deep_gemm_bf16_common::DenseBf16Policy{allow_wave, allow_wide_n});
    return {bm, bn, bk, wm, wn, stages};
}

// Full public entry point (honors DG_BF16_ADAPTIVE): (bm, bn, bk, wm, wn, stages).
std::vector<int> bf16_best(int m, int n, int k, int sms, bool allow_wave, bool allow_wide_n) {
    auto [ns, bm, bn, bk, wm, wn, stages, smem] =
        deep_gemm_bf16_common::get_best_configs(m, n, k, 1, sms, deep_gemm::GemmType::Normal,
                                                256, nullptr, nullptr,
                                                deep_gemm_bf16_common::DenseBf16Policy{allow_wave, allow_wide_n});
    return {bm, bn, bk, wm, wn, stages};
}

// General-adaptive NT config as the public 8-tuple, to force the non-wide tile
// through the explicit-config GEMM path: (sms, bm, bn, bk, wm, wn, stages, smem).
deep_gemm_bf16_common::ConfigResult bf16_general_configs(int m, int n, int k, int sms) {
    return deep_gemm_bf16_common::get_adaptive_configs_bf16(
        m, n, k, sms, nullptr, deep_gemm_bf16_common::DenseBf16Policy{true, false});
}

// Default policy fields, to pin the conservative opt-in defaults.
std::vector<int> bf16_policy_defaults() {
    deep_gemm_bf16_common::DenseBf16Policy policy{};
    return {policy.allow_wave, policy.allow_wide_n};
}

// The wide-N tile alone with its SMEM bytes, or an empty vector when rejected.
std::vector<int> bf16_wide(int m, int n, int k, int sms) {
    auto t = deep_gemm_bf16_common::select_bf16_wide_n_tile(m, n, k, sms);
    if (!t.has_value())
        return {};
    auto [ns, bm, bn, bk, wm, wn, wk, stages] = *t;
    return {bm, bn, bk, wm, wn, stages,
            std::get<0>(deep_gemm_bf16_common::get_smem_config(stages, k, bm, bn, bk))};
}

// The rescue tile alone, or an empty vector when the legacy pin holds.
std::vector<int> bf16_rescue(int m, int n, int sms, bool swizzle_m, bool swizzle_n) {
    auto t = deep_gemm_adaptive::select_underfilled_small_tile(m, n, sms, swizzle_m, swizzle_n);
    if (!t.has_value())
        return {};
    return {t->bm, t->bn, t->wm, t->wn};
}

// bf16_gemm_impl's wide-N NT gate per variant/output dtype, in the order
// (default, WithC, RowBias) x (bf16, fp32).
std::vector<int> bf16_wide_n_gate() {
    using cutlass::bfloat16_t;
    return {
        wide_n_nt_allowed<PPU0015_DenseBF16GemmCuteFreeRuntimeT<bfloat16_t, Bf16GemmVariant::kDefault>>(),
        wide_n_nt_allowed<PPU0015_DenseBF16GemmCuteFreeRuntimeT<float, Bf16GemmVariant::kDefault>>(),
        wide_n_nt_allowed<PPU0015_DenseBF16GemmCuteFreeRuntimeT<bfloat16_t, Bf16GemmVariant::kWithC>>(),
        wide_n_nt_allowed<PPU0015_DenseBF16GemmCuteFreeRuntimeT<float, Bf16GemmVariant::kWithC>>(),
        wide_n_nt_allowed<PPU0015_DenseBF16GemmCuteFreeRuntimeT<bfloat16_t, Bf16GemmVariant::kRowBias>>(),
        wide_n_nt_allowed<PPU0015_DenseBF16GemmCuteFreeRuntimeT<float, Bf16GemmVariant::kRowBias>>(),
    };
}

std::vector<int> hw() {
    const auto prop = device_runtime->get_prop();
    return {prop->multiProcessorCount, prop->sharedMemPerMultiprocessor,
            prop->maxThreadsPerBlock, prop->maxThreadsPerMultiProcessor / prop->warpSize,
            prop->regsPerMultiprocessor / prop->warpSize};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fp8_dense", &fp8_dense);
    m.def("fp8_price", &fp8_price);
    m.def("fp8_bk64", &fp8_bk64);
    m.def("bf16_dense", &bf16_dense, pybind11::arg("m"), pybind11::arg("n"),
          pybind11::arg("k"), pybind11::arg("sms"), pybind11::arg("allow_wave"),
          pybind11::arg("allow_wide_n") = false);
    m.def("bf16_wide", &bf16_wide);
    m.def("bf16_best", &bf16_best, pybind11::arg("m"), pybind11::arg("n"),
          pybind11::arg("k"), pybind11::arg("sms"), pybind11::arg("allow_wave"),
          pybind11::arg("allow_wide_n") = false);
    m.def("bf16_general_configs", &bf16_general_configs);
    m.def("bf16_policy_defaults", &bf16_policy_defaults);
    m.def("bf16_wide_n_gate", &bf16_wide_n_gate);
    m.def("bf16_tuned", [](int m, int n, int k, int sms, bool trans_a, bool trans_b, bool with_c) {
        return deep_gemm_bf16_common::select_tuned_bf16_tile(
            m, n, k, sms, {trans_a, trans_b}, device_runtime->get_prop()->l2CacheSize, with_c).has_value();
    });
    m.def("bf16_rescue", &bf16_rescue, pybind11::arg("m"), pybind11::arg("n"),
          pybind11::arg("sms"), pybind11::arg("swizzle_m") = false,
          pybind11::arg("swizzle_n") = false);
    m.def("hw", &hw);
}
'''


def ceil_div(a, b):
    return (a + b - 1) // b


# Full-CU M890P budget the measured boundaries were fitted on.
FULL_CUS = 39
LEGACY_PIN = (256, 256, 64, 64, 64, 4)

# (m, n, k, expected bm, bn, bk, wm, wn, stages, why)
BF16_CASES = [
    # Serving-trace MLA projections: the wide pin leaves most CUs idle.
    (672, 576, 4352, 128, 128, 128, 32, 32, 4, 'rescue: 30 of 39 CUs'),
    (896, 576, 4352, 128, 128, 128, 32, 32, 4, 'rescue: 35 of 39 CUs'),
    # The measured cliff: at M=897 the 128x128 grid needs 40 CTAs of 39, so the
    # square tile adds a wave and the pin costs 65.1us against 30.0us at M=896.
    # 160 rows keep the grid at 32 CTAs all the way to M=1152.
    (897, 576, 4352, 128, 160, 128, 32, 80, 3, 'rescue: first point past the cliff'),
    (960, 576, 4352, 128, 160, 128, 32, 80, 3, 'rescue: 32 CTAs, square needs 40'),
    (1024, 576, 4352, 128, 160, 128, 32, 80, 3, 'rescue: 32 CTAs, square needs 40'),
    (1056, 576, 4352, 128, 160, 128, 32, 80, 3, 'rescue: 36 CTAs, square needs 45'),
    (1088, 576, 4352, 128, 160, 128, 32, 80, 3, 'rescue: 36 CTAs, square needs 45'),
    (1152, 576, 4352, 128, 160, 128, 32, 80, 3, 'rescue: last M the 160-row tile fits'),
    # Past 1152 the 160-row tile also spills; the next geometry takes over
    # rather than falling back to the pin, so the cliff does not just move.
    (1280, 576, 4352, 128, 192, 128, 32, 48, 3, 'rescue: 192 columns, 30 CTAs'),
    # Swapped axes: the selector mirrors, so the same geometry comes back transposed.
    (576, 672, 4352, 128, 128, 128, 32, 32, 4, 'rescue: swapped axes'),
    (576, 896, 4352, 128, 128, 128, 32, 32, 4, 'rescue: swapped axes'),
    (576, 1088, 4352, 160, 128, 128, 80, 32, 3, 'rescue: swapped axes past the cliff'),
    (1208, 576, 4352, 128, 192, 128, 32, 48, 3, 'rescue: swapped axes, 192 columns'),
    # Real cross-model shapes from the OperatorsForge dense lists.
    (529, 768, 1536, 128, 128, 128, 32, 32, 4, 'rescue: Kimi-K2.5 q'),
    (624, 768, 1536, 128, 128, 128, 32, 32, 4, 'rescue: Kimi-K2.5 q'),
    (736, 768, 1536, 128, 128, 128, 32, 32, 4, 'rescue: Kimi-K2.5 q'),
    (529, 640, 2560, 128, 128, 128, 32, 32, 4, 'rescue: Qwen3.8-Flash-Next'),
    (868, 640, 2560, 128, 128, 128, 32, 32, 4, 'rescue: Qwen3.8-Flash-Next'),
    (529, 640, 4096, 128, 128, 128, 32, 32, 4, 'rescue: Step-3.5-Flash'),
    (868, 640, 4096, 128, 128, 128, 32, 32, 4, 'rescue: Step-3.5-Flash'),
    # Cross-model shapes the widened candidates newly reach: each was pinned to
    # 256x256 because the square tile needed 40-72 CTAs.
    (928, 640, 2560, 128, 160, 128, 32, 80, 3, 'rescue: Qwen3.8-Flash-Next mtp_fc_hidden'),
    (1024, 640, 2560, 128, 160, 128, 32, 80, 3, 'rescue: Qwen3.8-Flash-Next gate_up'),
    (1024, 640, 4096, 128, 160, 128, 32, 80, 3, 'rescue: Step-3.5-Flash gate_up'),
    (868, 768, 1536, 128, 160, 128, 32, 80, 3, 'rescue: Kimi-K2.5 q, 42 CTAs'),
    (1024, 768, 1536, 128, 192, 128, 32, 48, 3, 'rescue: Kimi-K2.5 q, 48 CTAs'),
    (1208, 640, 2560, 192, 128, 128, 48, 32, 3, 'rescue: Qwen3.8-Flash-Next, 50 CTAs'),
    (624, 1408, 4096, 256, 128, 64, 64, 32, 4, 'rescue: Step-3.5-Flash, 55 CTAs'),
    (1024, 1152, 4096, 256, 128, 64, 64, 32, 4, 'rescue: Step-5-Preview, 72 CTAs'),
    (529, 1728, 4096, 128, 256, 64, 32, 64, 4, 'rescue: Step-5-Preview, 70 CTAs'),
    # No candidate fits one wave even at 256x128: the pin holds.
    (1796, 640, 2560, *LEGACY_PIN, 'reject: every candidate exceeds one wave'),
]

# The candidate ordering is a work ordering, not a device-specific table: the
# same geometry argument holds at any CU budget, so a smaller device simply
# reaches further down the list. 576x672 in the selector's mirrored space.
BF16_REDUCED_CUS = [(19, 192, 128, 48, 32), (20, 192, 128, 48, 32),
                    (29, 160, 128, 80, 32), (30, 128, 128, 32, 32),
                    (39, 128, 128, 32, 32)]

# Raw gate inputs in mirrored (m<=n) space: (m, n, expected bm, bn, wm, wn, why).
# Each row is the first candidate whose grid fits one wave of 39 CUs.
BF16_GATE_CASES = [
    (576, 672, 128, 128, 32, 32, 'square fits: 30 CTAs'),
    (576, 896, 128, 128, 32, 32, 'square fits: 35 CTAs'),
    (576, 897, 160, 128, 80, 32, 'square needs 40, 160 rows keep 32'),
    (576, 1152, 160, 128, 80, 32, 'square needs 45, 160 rows keep 36'),
    (640, 1024, 160, 128, 80, 32, 'square needs 40, 160 rows keep 32'),
    (576, 1280, 192, 128, 48, 32, '160 rows need 40, 192 rows keep 30'),
    (768, 1024, 192, 128, 48, 32, '160 rows need 40, 192 rows keep 32'),
    (640, 1208, 128, 192, 32, 48, 'widening N beats widening M here: 35 CTAs'),
    (624, 1408, 256, 128, 64, 32, 'only the 256-row tile fits: 33 CTAs'),
    (529, 1728, 128, 256, 32, 64, 'only the 256-column tile fits: 35 CTAs'),
]

# FP8/INT8 dense K-tail cases (both dtypes share the dense selector). `base` is
# the tile the selector picks before the K-tail rule. The rule only halves BK on
# the SAME CTA tile (<=128x128): operand reuse is unchanged, so any saved wave is
# a pure win. Wide 256x256 tiles never switch — quartering them halves operand
# reuse, and independent paired A/B runs measured regressions up to +14.29%
# (K=960, 9->8 waves) that no wave-count guard separated from the wins.
# (m, n, k, base_bm, base_bn, expected_bm, expected_bn, expected_bk, why)
FP8_CASES = [
    # Serving-trace MLA family: BK128 pads every CTA's K tail by 64.
    (112, 16384, 960, 128, 128, 128, 128, 64, 'BK64 drops 2 waves to 1'),
    (224, 16384, 960, 128, 128, 128, 128, 64, 'BK64 drops 4 waves to 2'),
    # @tieshengyao K=960 aspect-ratio sweep: every row saves the same 9->8 waves
    # with identical guard arguments, yet the measured time change flips sign
    # with the M/N aspect ratio and the padded-M fraction (10.00% vs 1.43%).
    (1152, 16384, 960, 256, 256, 256, 256, 128, 'wide kept: downgrade measured -12.05% (10% padded-M trim)'),
    (1664, 12288, 960, 256, 256, 256, 256, 128, 'wide kept: downgrade measured -6.39%'),
    (3456, 5888, 960, 256, 256, 256, 256, 128, 'wide kept: downgrade measured +5.69% FP8 / +5.42% INT8'),
    (3712, 5376, 960, 256, 256, 256, 256, 128, 'wide kept: downgrade measured +3.88% FP8 / +8.51% INT8'),
    (4992, 4096, 960, 256, 256, 256, 256, 128, 'wide kept: downgrade measured +11.73% FP8 / +11.36% INT8'),
    (5248, 3840, 960, 256, 256, 256, 256, 128, 'wide kept: downgrade measured +10.95% FP8 / +11.27% INT8'),
    (8832, 2304, 960, 256, 256, 256, 256, 128, 'wide kept: same waves as 1152x16384, measured +14.15% FP8 / +14.29% INT8'),
    (896, 16384, 960, 256, 256, 256, 256, 128, 'wide kept: downgrade wins here but no guard separates it from the regressions'),
    # @fendrew M890P paired A/B (df602d35 vs 7c014fe7): the 10->9 wave downgrade
    # loses more operand reuse than the saved wave returns.
    (2432, 9216, 960, 256, 256, 256, 256, 128, 'wide kept: downgrade measured +1.90%'),
    (2432, 9216, 1088, 256, 256, 256, 256, 128, 'wide kept: downgrade measured +4.73%'),
    (2432, 9216, 1216, 256, 256, 256, 256, 128, 'wide kept: downgrade measured +11.51%'),
    (2432, 9216, 1344, 256, 256, 256, 256, 128, 'wide kept: downgrade measured +19.61%'),
    (2432, 9216, 1472, 256, 256, 256, 256, 128, 'wide kept: downgrade measured +26.11% FP8 / +21.06% INT8'),
    (2305, 9216, 1472, 256, 256, 256, 256, 128, 'wide kept: downgrade measured +19.42%'),
    (1664, 13824, 1472, 256, 256, 256, 256, 128, 'wide kept: downgrade measured +16.92% FP8 / +17.04% INT8'),
    (1152, 17664, 1472, 256, 256, 256, 256, 128, 'wide kept: downgrade measured +8.31%'),
    # Same grid, shallow K: the removed downgrade used to win here; keeping the
    # wide tile forgoes that win but stays flat against the baseline.
    (2432, 9216, 576, 256, 256, 256, 256, 128, 'wide kept: forgoes the measured -17.75% downgrade'),
    (2432, 9216, 704, 256, 256, 256, 256, 128, 'wide kept: forgoes the measured -3.97% downgrade'),
    (2432, 9216, 1600, 256, 256, 256, 256, 128, 'wide kept: deep K, measured flat'),
    # M neighbors of the 2432x9216x1472 regression: 128/256 pad M identically,
    # so a smaller tile could only lose reuse (measured -0.17% and +0.02%).
    (2304, 9216, 1472, 256, 256, 256, 256, 128, 'wide kept: 128/256 pad M identically'),
    (2433, 9216, 1472, 256, 256, 256, 256, 128, 'wide kept: 128/256 pad M identically'),
    (448, 16384, 960, 256, 256, 256, 256, 128, 'wide kept: 128/256 pad M identically'),
    (672, 16384, 960, 256, 256, 256, 256, 128, 'wide kept: 128/256 pad M identically'),
    (1024, 16384, 960, 256, 256, 256, 256, 128, 'wide kept: 128/256 pad M identically'),
    # 128-aligned K pays no tail, so the rule must not fire.
    (112, 16384, 1024, 128, 128, 128, 128, 128, 'reject: K is 128-aligned'),
    (224, 16384, 1024, 128, 128, 128, 128, 128, 'reject: K is 128-aligned'),
    (896, 16384, 1024, 256, 256, 256, 256, 128, 'reject: K is 128-aligned'),
    (224, 16384, 896, 128, 128, 128, 128, 128, 'reject: K is 128-aligned'),
    (224, 16384, 1920, 128, 128, 128, 128, 128, 'reject: K is 128-aligned'),
    (224, 16384, 2048, 256, 256, 256, 256, 128, 'reject: K is 128-aligned'),
    # Occupancy boundary: 128x128 BK128 places 2 CTAs/CU (78 slots), BK64 places
    # 4 (156 slots). 78 tiles fit both in one wave; 79 only fit BK64.
    (112, 9856, 960, 128, 128, 128, 128, 128, 'reject: 77 tiles fit one BK128 wave'),
    (112, 9984, 960, 128, 128, 128, 128, 128, 'reject: 78 tiles fit one BK128 wave'),
    (112, 10112, 960, 128, 128, 128, 128, 64, 'BK64: 79 tiles need the extra residency'),
    (112, 10240, 960, 128, 128, 128, 128, 64, 'BK64: 80 tiles need the extra residency'),
    # The same-size branch is bounded to short/medium K tails (k <= 1024): the
    # tail BK64 removes is a fixed 64 elements, so its share of the padded K loop
    # shrinks toward zero as K grows while the doubled mainloop trip count
    # persists. Deep K keeps BK128 even when BK64 would drop a wave.
    (224, 16384, 1984, 128, 128, 128, 128, 128, 'reject: deep K > 1024 keeps BK128'),
    (112, 20480, 960, 128, 128, 128, 128, 128, 'reject: square partial 3->2 drop at K=960 keeps BK128 (partial needs K<=768)'),
    # Small tiles and shallow pipelines already place more than two CTAs at
    # BK128, so a fixed two-CTA budget would switch them for no wave gain.
    (16, 7168, 960, 16, 64, 16, 64, 128, 'reject: BK128 already places 5 CTAs/CU'),
    (32, 7168, 960, 32, 64, 32, 64, 128, 'reject: BK128 already places 4 CTAs/CU'),
    (64, 7168, 960, 64, 64, 64, 64, 128, 'reject: BK128 already places 3 CTAs/CU'),
    (64, 12288, 960, 64, 128, 64, 128, 64, 'BK64 on the 64x128 tile drops 2 waves to 1'),
    # Real cross-model K-tail shapes (OperatorsForge dense lists).
    (197, 5120, 576, 128, 128, 128, 128, 64, 'DeepSeek-V4.1-Flash shared_expert_down'),
    (232, 5120, 576, 128, 128, 128, 128, 64, 'DeepSeek-V4.1-Flash shared_expert_down'),
    (2337, 5120, 576, 256, 256, 256, 256, 128, 'wide kept: forgoes the measured 1.254x downgrade'),
    (2337, 4096, 1344, 256, 256, 256, 256, 128, 'wide kept: forgoes the measured 1.014x downgrade'),
    (2337, 4096, 704, 256, 256, 256, 256, 128, 'wide kept: forgoes the measured 1.162x downgrade'),
    (2337, 4096, 320, 256, 256, 256, 256, 128, 'wide kept: forgoes the measured 1.343x downgrade'),
    # Deep grids: the wide tile holds at every K tail.
    (23556, 4096, 320, 256, 256, 256, 256, 128, 'wide kept: forgoes the measured 1.165x downgrade'),
    (23556, 4096, 704, 256, 256, 256, 256, 128, 'wide kept: deep grid, downgrade measured 0.82x'),
    (23556, 4096, 1344, 256, 256, 256, 256, 128, 'wide kept: deep grid, downgrade measured 0.63x'),
    (10321, 5120, 576, 256, 256, 256, 256, 128, 'wide kept: forgoes the measured 1.036x downgrade'),
    (14358, 5120, 576, 256, 256, 256, 256, 128, 'wide kept: forgoes the measured 1.019x downgrade'),
    # Deep K: the wide tile is MMA-throughput-bound and reuse dominates, even
    # when the grid is shallow. Downgrade measured 0.86x at K=2112, 0.95x at K=2880.
    (2337, 7168, 2112, 256, 256, 256, 256, 128, 'wide kept: deep K, reuse dominates'),
    (2337, 5120, 2880, 256, 256, 256, 256, 128, 'wide kept: deep K, reuse dominates'),
    (8751, 7168, 2112, 256, 256, 256, 256, 128, 'wide kept: deep K and deep grid'),
    (896, 16384, 1472, 256, 256, 256, 256, 128, 'wide kept: 7->6 waves at K=1472'),
    (896, 16384, 1600, 256, 256, 256, 256, 128, 'wide kept: deep K'),
    # Real decode shapes the fixed two-CTA gate would have switched needlessly.
    (1, 5120, 576, 16, 64, 16, 64, 128, 'reject: decode tile already resident'),
    (16, 5120, 576, 16, 64, 16, 64, 128, 'reject: decode tile already resident'),
    (32, 5120, 576, 32, 64, 32, 64, 128, 'reject: decode tile already resident'),
    (64, 5120, 576, 64, 64, 64, 64, 128, 'reject: decode tile already resident'),
]

# Wide-N NT projections: (m, n, k, expected bm, wm, stages, why). BN=256,
# BK=64, WM=WN=64 throughout. The square tile overrides the general streaming
# selector only in the two measured bands: full 256-row tiles, and 128-row
# tiles at short K with at least 8 full waves of 256-wide tiles. N must be a
# whole number of 256-wide tiles.
WIDE_N_CASES = [
    (193, 129280, 5120, 256, 64, 3, 'first M past the 192-row tile'),
    (256, 129280, 5120, 256, 64, 3, 'full 256-row tile'),
    (256, 65536, 2048, 256, 64, 3, 'gate lower N with short K'),
    (256, 65536, 7168, 256, 64, 3, 'long K keeps the 256-row win'),
    (256, 129280, 1024, 256, 64, 3, 'gate lower K bound'),
    (65, 129280, 2048, 128, 64, 4, 'first M past the 64-row tile, short K'),
    (96, 129280, 2048, 128, 64, 4, 'short-K prefill'),
    (128, 129280, 2048, 128, 64, 4, 'short-K prefill upper M'),
    (96, 79872, 2048, 128, 64, 4, 'short-K band at the N wave gate'),
    (256, 69888, 4096, 256, 64, 3, 'seven full BN256 waves beat six BN320 waves'),
    # N = 39*256*8 boundary: aligned K with <=33% M padding passes on a B
    # gain; heavier padding (BM 80 -> 128, +60%) needs the full K=2048.
    (96, 79872, 1024, 128, 64, 4, '33% M padding allowed at K=1024'),
    (65, 79872, 2048, 128, 64, 4, '60% M padding allowed at K=2048'),
    # A sub-margin B gain or an equal-B tie passes only against a <=2-stage
    # general tile, where the deeper pipeline adds latency hiding.
    (102, 124160, 2048, 128, 64, 4, 'sub-2% B gain vs a 2-stage general tile'),
    (86, 124160, 2048, 128, 64, 4, 'B tie vs a 2-stage general tile'),
]

# Band shapes where the wide candidate exists but the switch does not pay
# (measured regressions on M890P): more streamed B (or a sub-margin gain
# against a >=3-stage general tile), an unaligned K tail, or >33% M padding
# below K=2048. The gate must keep general.
WIDE_N_WAVE_REJECTS = [
    (232, 124160, 2048, '13 BN256 waves vs 10 BN320 waves'),
    (232, 81920, 7168, '9 BN256 waves vs 7 BN320 waves'),
    (256, 70144, 4096, '274 CTAs = 7 waves + 1 tail CTA, BN320 stays at 6 waves'),
    # N = 39*256*8: >33% M padding (BM 80 -> 128, +60%) below the full K=2048.
    (65, 79872, 1024, '60% M padding at K=1024 cannot amortize the padded rows'),
    (65, 79872, 1536, '60% M padding below the full K=2048'),
    (80, 79872, 1024, '60% M padding at K=1024 cannot amortize the padded rows'),
    # Unaligned K tails drain the 4-stage pipeline poorly.
    (65, 79872, 1032, 'unaligned K tail with 60% M padding'),
    (80, 79872, 1032, 'unaligned K tail with 60% M padding'),
    (96, 79872, 1032, 'unaligned K tail despite a 5% B gain'),
    (102, 79872, 1032, 'unaligned K tail despite a 5% B gain'),
    (120, 79872, 1032, 'unaligned K tail on a B tie vs a 3-stage general tile'),
    # A B tie vs a 3-stage general tile only adds waves.
    (128, 79872, 1024, 'B tie vs a 3-stage general tile only adds waves'),
    (128, 79872, 1536, 'B tie vs a 3-stage general tile only adds waves'),
    (128, 79872, 2048, 'B tie vs a 3-stage general tile only adds waves'),
]

# Shapes outside the two override bands: the NT choice must be identical with
# and without the wide-N path (100% legacy selection).
WIDE_N_REJECTS = [
    (1, 129280, 5120, 'decode single row keeps the general tile'),
    (32, 129280, 5120, 'decode batch keeps the general tile'),
    (64, 129280, 5120, 'M at the streaming region edge'),
    (128, 129280, 4096, 'K above the short-K band'),
    (129, 129280, 2048, 'M between the two bands'),
    (192, 129280, 5120, '192-row region keeps the general tile'),
    (257, 129280, 5120, 'M one past the 256-row band'),
    (512, 129280, 5120, 'multi-M-tile region keeps the general tile'),
    (1024, 129280, 5120, 'gate upper M bound'),
    (256, 151936, 5120, 'partial final N tile (N%256!=0)'),
    (128, 151936, 2048, 'partial N tile in the short-K band'),
    (64, 32768, 5120, 'N below the wide gate'),
    (64, 65280, 5120, 'N one 256-tile below the gate'),
    (1025, 129280, 5120, 'M one past the outer gate'),
    (2048, 129280, 5120, 'M far past the outer gate'),
    (64, 129280, 512, 'K below the gate'),
    (256, 129280, 960, 'K just below the gate'),
    (96, 65536, 1024, 'short-K band below the N wave gate'),
    (128, 65536, 2048, 'short-K band below the N wave gate'),
    (96, 79616, 2048, 'one 256-tile below the N wave gate'),
]


@functools.lru_cache(maxsize=None)
def _load_native():
    root = Path(__file__).resolve().parents[1]
    # Match the SDK flavour of this tree: a cudafy-converted tree builds
    # against the CUDA SDK, a pristine one against the native PPU SDK.
    # Detect positively on the CUDA include: conversion rewrites PPU tokens
    # even inside Python string literals, so a PPU-marker check would flip.
    converted = '#include <cuda_runtime_api.h>' in (root / 'csrc/jit/device_runtime.hpp').read_text()
    if converted:
        sdk = Path(os.environ.get('CUDA_HOME') or '/usr/local/PPU_SDK/CUDA_SDK')
        if not (sdk / 'include/cuda_runtime_api.h').is_file():
            raise unittest.SkipTest('requires the CUDA SDK headers')
        link = ['-lcuda', '-lcudart', '-lnvrtc', '-lcublas', '-lcublasLt']
    else:
        sdk = Path(os.environ.get('PPU_SDK') or os.environ.get('PPU_HOME') or '/usr/local/PPU_SDK')
        if not (sdk / 'bin/hgcc').is_file() and shutil.which('hgcc'):
            sdk = Path(shutil.which('hgcc')).resolve().parents[1]
        if not (sdk / 'bin/hgcc').is_file():
            raise unittest.SkipTest('requires the native PPU SDK')
        link = ['-lhggc', '-lhggcrt1', '-lhgrtc', '-lacblasLt']
    actlize = root / 'third-party/actlize_v1.0.0'
    includes = [sdk / 'targets/x86_64-linux/include', sdk / 'targets/aarch64-linux/include',
                sdk / 'include', sdk / 'include/cccl', root / 'csrc', root / 'deep_gemm/include',
                actlize, actlize / 'include', actlize / 'tools', root / 'third-party/fmt/include']
    library_dirs = [sdk / part for part in ('lib', 'lib64', 'lib64/stubs')]
    return load_inline(
        name='deep_gemm_dense_tile_heuristics',
        cpp_sources=CPP_SOURCE,
        extra_include_paths=[str(path) for path in includes if path.is_dir()],
        extra_cflags=['-O0', '-std=c++17', '-DUSE_HGGC'],
        extra_ldflags=[f'-L{path}' for path in library_dirs if path.is_dir()]
                      + link + ['-lc10_cuda', '-ltorch_cuda'],
        with_cuda=False)


class DenseTileSelectionTests(unittest.TestCase):
    """Automatic-selection assertions against the real host selectors."""

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest('requires a PPU-enabled PyTorch environment')
        cls.native = _load_native()
        cls.hw = cls.native.hw()
        if cls.hw[0] != FULL_CUS or torch.cuda.get_device_capability() != (8, 9):
            raise unittest.SkipTest('measured boundaries require a full-CU M890P')

    def test_bf16_measured_tiles_require_full_m890p(self):
        # Probe the selector directly. A reduced public budget bypasses it before the lookup.
        for m, n, k, layout in [(8192, 640, 2048, 'nt'), (4096, 8192, 256, 'nn'),
                                (8192, 8192, 256, 'nn'), (2048, 512, 4096, 'tn'), (2048, 512, 8192, 'tn')]:
            for sms in (32, FULL_CUS - 1, FULL_CUS):
                for with_c in ((False, True) if layout == 'tn' else (False,)):
                    with self.subTest(shape=(m, n, k), layout=layout, sms=sms, with_c=with_c):
                        tuned = self.native.bf16_tuned(m, n, k, sms, layout[0] == 't', layout[1] == 'n', with_c)
                        self.assertEqual(tuned, sms == FULL_CUS and torch.cuda.get_device_name() == 'ZW-M890P')

    def test_bf16_rescue_and_rejection_boundaries(self):
        for m, n, k, bm, bn, bk, wm, wn, stages, why in BF16_CASES:
            with self.subTest(shape=(m, n, k), why=why):
                self.assertEqual(self.native.bf16_dense(m, n, k, FULL_CUS, True),
                                 [bm, bn, bk, wm, wn, stages])

    def test_bf16_rescue_walks_the_candidates_in_work_order(self):
        """The gate sees mirrored (m<=n) axes; each row names the first tile that fits."""
        for m, n, bm, bn, wm, wn, why in BF16_GATE_CASES:
            with self.subTest(shape=(m, n), why=why):
                self.assertEqual(self.native.bf16_rescue(m, n, FULL_CUS), [bm, bn, wm, wn])

    def test_bf16_rescue_always_beats_the_pin_without_a_cost_model(self):
        """Every accepted tile is <=0.75x the pin's makespan at any cost ratio.

        Both grids fit one wave, the candidate's MMA work is at most half the
        pin's 65536 and its operand traffic at most 384 against 512, so
        max(work/R, traffic) <= 0.75x the pin for every positive R. That is why
        the gate needs no cost-model comparison and no DG_TILE_COST_RATIO read.
        """
        for m in range(513, 2049, 17):
            for n in range(513, 2049, 23):
                tile = self.native.bf16_rescue(m, n, FULL_CUS)
                if not tile:
                    continue
                bm, bn = tile[0], tile[1]
                blocks = ceil_div(m, bm) * ceil_div(n, bn)
                pin = ceil_div(m, 256) * ceil_div(n, 256)
                with self.subTest(shape=(m, n), tile=(bm, bn)):
                    self.assertLessEqual(blocks, FULL_CUS)
                    self.assertGreaterEqual(blocks * 2, FULL_CUS)
                    self.assertLessEqual(pin, blocks)
                    self.assertLessEqual(bm * bn, 256 * 256 / 2)
                    self.assertLessEqual(bm + bn, 512 * 0.75)

    def test_bf16_rescue_keeps_transposed_operands_swizzle_legal(self):
        """A major-axis operand needs whole 128-byte planes, so 160 is illegal there."""
        def legal(w):
            return w == 32 or w % 64 == 0

        for m in range(513, 2049, 17):
            for n in range(513, 2049, 23):
                for sm, sn in ((True, False), (False, True), (True, True)):
                    tile = self.native.bf16_rescue(m, n, FULL_CUS, sm, sn)
                    if not tile:
                        continue
                    with self.subTest(shape=(m, n), swizzle=(sm, sn), tile=tile[:2]):
                        if sm:
                            self.assertTrue(legal(tile[0]))
                        if sn:
                            self.assertTrue(legal(tile[1]))

    def test_bf16_rescue_gate_rejects_grids_it_cannot_fill(self):
        # Under half a wave: the pin's operand reuse beats the extra SM fill.
        # Only reachable through the gate itself, since the dispatch mirrors
        # n < m and a narrow-N shape lands on the small-M paths instead.
        for m, n in ((640, 256), (256, 640), (896, 256), (1024, 128)):
            with self.subTest(shape=(m, n), why='under half a wave'):
                self.assertEqual(self.native.bf16_rescue(m, n, FULL_CUS), [])
        # Over one wave for every candidate up to 256x128.
        for m, n in ((640, 1796), (1796, 640), (1024, 2048)):
            with self.subTest(shape=(m, n), why='no candidate fits one wave'):
                self.assertEqual(self.native.bf16_rescue(m, n, FULL_CUS), [])

    def test_bf16_dispatch_is_symmetric_in_the_axes(self):
        """The dispatch mirrors n<m, so both orders select the transposed tile."""
        for m, n, k, bm, bn, bk, wm, wn, stages, why in BF16_CASES:
            if m == n or m % 256 == 0 or n % 256 == 0:
                continue  # an aligned N hands the shape to the wave-tile path
            with self.subTest(shape=(m, n, k), why=why):
                self.assertEqual(self.native.bf16_dense(n, m, k, FULL_CUS, True),
                                 [bn, bm, bk, wn, wm, stages])

    def test_bf16_rescue_respects_reduced_cu_budgets(self):
        for sms, bm, bn, wm, wn in BF16_REDUCED_CUS:
            with self.subTest(num_sms=sms):
                self.assertEqual(self.native.bf16_rescue(576, 672, sms), [bm, bn, wm, wn])
                selected = self.native.bf16_dense(672, 576, 4352, sms, False)
                self.assertEqual(selected[:2], [bn, bm])

    def test_bf16_policy_defaults_are_conservative(self):
        self.assertEqual(self.native.bf16_policy_defaults(), [0, 0])

    def test_bf16_wide_n_selection(self):
        for m, n, k, bm, wm, stages, why in WIDE_N_CASES:
            for allow_wave in (True, False):
                with self.subTest(shape=(m, n, k), allow_wave=allow_wave, why=why):
                    self.assertEqual(self.native.bf16_dense(m, n, k, FULL_CUS, allow_wave, True),
                                     [bm, 256, 64, wm, 64, stages])

    def test_bf16_wide_n_boundaries_keep_default_path(self):
        for m, n, k, why in WIDE_N_REJECTS:
            for allow_wave in (True, False):
                with self.subTest(shape=(m, n, k), allow_wave=allow_wave, why=why):
                    self.assertEqual(self.native.bf16_dense(m, n, k, FULL_CUS, allow_wave, True),
                                     self.native.bf16_dense(m, n, k, FULL_CUS, allow_wave, False))
                    self.assertEqual(self.native.bf16_wide(m, n, k, FULL_CUS), [])

    def test_bf16_wide_n_wave_tail_keeps_general(self):
        # Inside the bands the candidate exists, but its wave grid streams
        # more B per SM than the general tile, so the override must not fire.
        for m, n, k, why in WIDE_N_WAVE_REJECTS:
            for allow_wave in (True, False):
                with self.subTest(shape=(m, n, k), allow_wave=allow_wave, why=why):
                    self.assertNotEqual(self.native.bf16_wide(m, n, k, FULL_CUS), [])
                    self.assertEqual(self.native.bf16_dense(m, n, k, FULL_CUS, allow_wave, True),
                                     self.native.bf16_dense(m, n, k, FULL_CUS, allow_wave, False))

    def test_bf16_wide_n_requires_full_cu_budget(self):
        for sms in (19, 20, 38):
            for m, n, k, *_ in WIDE_N_CASES[:4]:
                with self.subTest(shape=(m, n, k), num_sms=sms):
                    self.assertEqual(self.native.bf16_wide(m, n, k, sms), [])
                    self.assertEqual(self.native.bf16_dense(m, n, k, sms, False, True),
                                     self.native.bf16_dense(m, n, k, sms, False, False))

    def test_bf16_wide_n_global_adaptive_switch(self):
        # DG_BF16_ADAPTIVE is the single global switch for the adaptive
        # selector: enabling it picks the wide-N tile inside the bands, and
        # disabling it drops the whole selector (wide-N included) to legacy.
        m, n, k, bm, wm, stages, _ = WIDE_N_CASES[0]
        wide = [bm, 256, 64, wm, 64, stages]
        with unittest.mock.patch.dict(os.environ, {'DG_BF16_ADAPTIVE': '1'}):
            self.assertEqual(self.native.bf16_best(m, n, k, FULL_CUS, True, True), wide)
        with unittest.mock.patch.dict(os.environ, {'DG_BF16_ADAPTIVE': '0'}):
            self.assertNotEqual(self.native.bf16_best(m, n, k, FULL_CUS, True, True), wide)

    def test_bf16_wide_n_pure_nt_only(self):
        # bf16_gemm_impl enables the override only for pure NT GEMM: the
        # per-variant gate excludes WithC and RowBias, and allow_wide_n=False
        # keeps the general selector even inside the override bands.
        self.assertEqual(self.native.bf16_wide_n_gate(), [1, 1, 0, 0, 0, 0])
        for m, n, k, bm, wm, stages, _ in WIDE_N_CASES:
            for allow_wave in (True, False):
                with self.subTest(shape=(m, n, k), allow_wave=allow_wave):
                    self.assertNotEqual(self.native.bf16_dense(m, n, k, FULL_CUS, allow_wave, False),
                                        [bm, 256, 64, wm, 64, stages])

    def test_bf16_wide_n_default_stages_are_smem_legal(self):
        # The selector drops stages to 2 under SMEM pressure and returns no
        # candidate if even 2 stages overflow. On M890P the floor is legal
        # (2*(256+256)*64*2 = 128 KiB <= 256 KiB), so the guard is unreachable
        # here; every candidate must still fit the budget.
        for m, n, k, bm, wm, stages, _ in WIDE_N_CASES:
            with self.subTest(shape=(m, n, k)):
                tile = self.native.bf16_wide(m, n, k, FULL_CUS)
                self.assertEqual(tile[6], max(bm * 256 * 2, stages * (bm + 256) * 64 * 2))
                self.assertLessEqual(tile[6], 256 * 1024)

    def test_fp8_k_tail_selection(self):
        for m, n, k, _bbm, _bbn, bm, bn, bk, why in FP8_CASES:
            with self.subTest(shape=(m, n, k), why=why):
                selected = self.native.fp8_dense(m, n, k, FULL_CUS)
                self.assertEqual(selected[:3], [bm, bn, bk])

    def test_fp8_k_tail_rule_matches_the_residency_wave_comparison(self):
        """Re-derive every decision from the device's own occupancy model."""
        for m, n, k, bbm, bbn, bm, bn, bk, why in FP8_CASES:
            with self.subTest(shape=(m, n, k), why=why):
                base = self.native.fp8_price(m, n, k, FULL_CUS, bbm, bbn, 128)
                self.assertGreater(base[0], 0, 'baseline tile must be stageable')
                base_stages, _base_smem, base_resident, base_waves = base
                self.assertGreater(base_resident, 0)

                # Only the same CTA tile (<=128x128) at a short/medium K tail
                # (k <= 1024) is ever priced at BK64; wide tiles keep their
                # operand reuse and deep K keeps BK128, so neither switches.
                eligible = bbm <= 128 and bbn <= 128 and k <= 1024
                cand = self.native.fp8_bk64(m, n, k, FULL_CUS, bbm, bbn) if eligible else []

                # The rule only prices a BK64 candidate for a padded 64-aligned K.
                # Halving the waves keeps the doubled BK64 mainloop break-even, so
                # any tile may take a halving drop. A partial drop leaves the
                # mainloop worse: a square 128x128 tile may take it only at a short
                # tail (k <= 768); a narrow tile needs the full halving.
                k_tail = k % 128 != 0 and k % 64 == 0
                square_tile = bbm == 128 and bbn == 128
                should_fire = (k_tail and bool(cand) and cand[7] < base_waves
                               and (cand[7] * 2 <= base_waves
                                    or (square_tile and k <= 768)))
                self.assertEqual(should_fire, bk == 64, why)
                if should_fire:
                    self.assertEqual([bm, bn], cand[:2])
                    self.assertEqual(self.native.fp8_dense(m, n, k, FULL_CUS)[5], cand[4])
                else:
                    self.assertEqual([bm, bn, bk], [bbm, bbn, 128])
                    self.assertEqual(self.native.fp8_dense(m, n, k, FULL_CUS)[5], base_stages)

    def test_fp8_residency_is_not_a_fixed_two_cta_budget(self):
        """The counterexamples behind the review: BK128 residency varies by tile."""
        # 128x128 four-stage BK128 tile: 128 KB, so two CTAs per CU; BK64 halves
        # the footprint and doubles residency, which is what saves the wave.
        wide_bk128 = self.native.fp8_price(224, 16384, 960, FULL_CUS, 128, 128, 128)
        wide_bk64 = self.native.fp8_price(224, 16384, 960, FULL_CUS, 128, 128, 64)
        self.assertEqual(wide_bk128[2], 2)
        self.assertEqual(wide_bk64[2], 4)
        self.assertEqual(wide_bk128[3], 2 * wide_bk64[3])
        # A 256x256 tile is register-limited to one CTA at either BK, so halving
        # BK alone never saves a wave there.
        for bk in (128, 64):
            self.assertEqual(self.native.fp8_price(896, 16384, 960, FULL_CUS, 256, 256, bk)[2], 1)
        # Small tiles already place far more than two CTAs at BK128. BK64 raises
        # residency further, but the grid already fits one wave, so no wave is
        # saved and the rule must stay out of the way.
        for m, n, bm, bn in ((64, 7168, 64, 64), (16, 5120, 16, 64), (1, 5120, 16, 64)):
            k = 960 if n == 7168 else 576
            with self.subTest(shape=(m, n, k)):
                base = self.native.fp8_price(m, n, k, FULL_CUS, bm, bn, 128)
                cand = self.native.fp8_bk64(m, n, k, FULL_CUS, bm, bn)
                self.assertGreater(base[2], 2)
                self.assertGreater(cand[6], base[2])
                self.assertEqual(base[3], 1)
                self.assertEqual(cand[7], 1)
                self.assertEqual(self.native.fp8_dense(m, n, k, FULL_CUS)[2], 128)

    def test_fp8_wide_tiles_never_switch(self):
        """Quartering 256x256 halves operand reuse; independent paired A/B runs
        measured regressions up to +14.29% that no wave-count guard separated
        from the wins, so the K-tail rule must leave every wide tile untouched.
        """
        shapes = [(1152, 16384), (1664, 12288), (3456, 5888), (3712, 5376),
                  (4992, 4096), (5248, 3840), (8832, 2304), (896, 16384),
                  (2432, 9216), (2337, 5120), (2337, 4096), (23556, 4096),
                  (10321, 5120), (14358, 5120), (2337, 7168), (8751, 7168)]
        for m, n in shapes:
            for k in (320, 576, 704, 960, 1088, 1216, 1344, 1472, 1984, 2112, 2880):
                with self.subTest(shape=(m, n, k)):
                    self.assertEqual(self.native.fp8_dense(m, n, k, FULL_CUS)[:3],
                                     [256, 256, 128])

    def test_fp8_residency_counts_the_scale_copy_vregs(self):
        """H7: the host residency must count the same 6 scale-copy VREGs the
        device kernel passes to its launch-bounds model (kVregOverhead)."""
        # 32x32 warp tiles sit on the VREG tier boundary: 64 -> 70 VREGs/warp
        # drops warps/WE from 8 to 7, so 128x64 BK64 S2 places 7 CTAs, not 8.
        narrow = self.native.fp8_price(128, 8192, 960, FULL_CUS, 128, 64, 64)
        self.assertEqual(narrow[0], 2)
        self.assertEqual(narrow[2], 7)
        # Wide and square tiles stay on the same tier with or without the 6
        # VREGs, so their residency and wave counts are unchanged by the fix.
        self.assertEqual(self.native.fp8_price(896, 16384, 960, FULL_CUS, 256, 256, 128)[2], 1)
        self.assertEqual(self.native.fp8_price(224, 16384, 960, FULL_CUS, 128, 128, 64)[2], 4)

    def test_fp8_128_aligned_k_never_switches(self):
        for m in (112, 224, 448, 896, 2337):
            for n in (5120, 7168, 16384):
                for k in (1024, 2048, 4096, 7168):
                    with self.subTest(shape=(m, n, k)):
                        self.assertNotEqual(self.native.fp8_dense(m, n, k, FULL_CUS)[2], 64)

    def test_fp8_deep_k_never_switches(self):
        """The same-size BK64 branch is bounded to k <= 1024. The tail it removes
        is a fixed 64 elements, so its share of the padded K loop is
        64 / (ceil(k/128)*128): >= 6.25% for k <= 960 but shrinking toward zero as
        K grows, while the doubled mainloop trip count persists. Paired A/B
        measured up to ~1.7% slower at deep K, so every K >= 1088 tail keeps
        BK128 regardless of how many waves BK64 would save."""
        for m in (112, 224):
            for n in (16384, 20480):
                for k in (1088, 1472, 1984, 2880, 4160, 7104):
                    with self.subTest(shape=(m, n, k)):
                        self.assertEqual(self.native.fp8_dense(m, n, k, FULL_CUS)[2], 128)

    def test_fp8_k_tail_adversarial_boundaries(self):
        """156-CTA residency cliff and multi-wave overflow boundaries at K=960.
        128x128 BK128 places 2 CTAs/CU (78 slots/wave); BK64 places 4 (156).
        156 tiles fit one BK64 wave but two BK128 waves; 157 tiles overflow to a
        second BK64 wave (a single CTA). Halving the waves (2->1, 4->2) keeps the
        doubled BK64 mainloop break-even and switches on any tile. A partial drop
        (3->2, 5->3) leaves the mainloop worse: the square 128x128 tile takes it
        only at a short tail (K<=768), so at K=960 it keeps BK128 (a partial 3->2
        drop at K=832/960 measured up to ~1.4% slower). A narrow 64x128 tile needs
        the full halving even at short K. The wide 192x256 tile never switches."""
        cases = [
            (112, 19968, 960, 64),   # 156 tiles: 2->1 halving, exact cliff
            (112, 20096, 960, 128),  # 157 tiles: 3->2 partial at K=960 keeps BK128
            (112, 20480, 960, 128),  # 160 tiles: 3->2 partial at K=960 keeps BK128
            (112, 29952, 960, 128),  # 234 tiles: 3->2 partial at K=960 keeps BK128
            (112, 30080, 960, 64),   # 235 tiles: 4->2 halving (square)
            (224, 20096, 960, 128),  # 314 tiles: 5->3 partial at K=960 keeps BK128
            (224, 20480, 960, 128),  # 320 tiles: 5->3 partial at K=960 keeps BK128
            (64, 12288, 960, 64),    # 64x128 tile: 2->1 halves waves, switches
            (64, 16384, 960, 64),    # 128 tiles: 2->1 halves waves, switches
            (64, 20480, 960, 128),   # 160 tiles: 3->2 narrow, partial drop kept
            (64, 24576, 960, 128),   # 192 tiles: 3->2 narrow, partial drop kept
            (384, 10112, 960, 128),  # wide 192x256 tile: never switches
        ]
        for m, n, k, bk in cases:
            with self.subTest(shape=(m, n, k)):
                self.assertEqual(self.native.fp8_dense(m, n, k, FULL_CUS)[2], bk)
        # Short-K sweep across the 157-tile overflow cliff (square partial 3->2)
        # and the 128-tile grid (square halving 2->1). The halving grid switches at
        # every 64-aligned tail below 1024; the partial cliff switches only at the
        # short tails (K<=768) and keeps BK128 at K=832/960.
        for k in (320, 576, 704, 832, 960):
            partial_bk = 64 if k <= 768 else 128
            with self.subTest(shape=(112, 20096, k)):
                self.assertEqual(self.native.fp8_dense(112, 20096, k, FULL_CUS)[2], partial_bk)
            with self.subTest(shape=(112, 16384, k)):
                self.assertEqual(self.native.fp8_dense(112, 16384, k, FULL_CUS)[2], 64)

    def test_fp8_partial_drop_needs_halving_or_short_k(self):
        """Halving the waves keeps the doubled BK64 mainloop break-even, so any
        tile switches on a halving drop (2->1, 4->2). A partial drop (3->2) leaves
        the mainloop worse: a narrow 64x128 tile (operand-reuse intensity 42.7)
        keeps BK128 on a partial drop even at short K, while the square 128x128
        tile (intensity 64) takes a partial drop only at a short tail (K<=768).
        At K=960 the square partial 3->2 drop keeps BK128 (paired A/B measured up
        to ~1.4% slower on 112x20096x832); at K<=704 it switches and stays a win."""
        # Narrow 64x128 tile: partial 3->2 drop keeps BK128 at any K.
        for n in (20480, 24576, 28672):
            for k in (704, 960):
                with self.subTest(shape=(64, n, k)):
                    self.assertEqual(self.native.fp8_dense(64, n, k, FULL_CUS)[2], 128)
        # Narrow 64x128 tile: halving the waves (2->1, 4->2) switches.
        for n in (12288, 16384, 32768):
            with self.subTest(shape=(64, n, 960)):
                self.assertEqual(self.native.fp8_dense(64, n, 960, FULL_CUS)[2], 64)
        # Square 128x128 tile: partial 3->2 drop keeps BK128 at K=960 but switches
        # at the short tails (K<=768).
        for n in (20096, 20480, 29952):
            with self.subTest(shape=(112, n, 960)):
                self.assertEqual(self.native.fp8_dense(112, n, 960, FULL_CUS)[2], 128)
            with self.subTest(shape=(112, n, 704)):
                self.assertEqual(self.native.fp8_dense(112, n, 704, FULL_CUS)[2], 64)


class DenseTileAccuracyTests(unittest.TestCase):
    """Real-device accuracy through the public automatic-selection API."""

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest('requires a PPU-enabled PyTorch environment')
        if torch.cuda.get_device_capability() != (8, 9):
            raise unittest.SkipTest('dense channelwise selection requires PPU1.5')
        import deep_gemm  # noqa: F401  (fail early if the wheel is missing)
        from utils import set_acc_check
        set_acc_check(1)
        torch.manual_seed(0)
        random.seed(0)
        torch.backends.cuda.matmul.allow_tf32 = False

    def _run(self, m, n, k, dtype, quant_type='block'):
        from utils import test_gemm
        test_gemm({'m': m, 'n': n, 'k': k, 'data_type': dtype, 'quant_type': quant_type})

    def test_bf16_rescue_accuracy(self):
        for m, n, k, *_rest in BF16_CASES:
            if _rest[-1].startswith('reject'):
                continue
            with self.subTest(shape=(m, n, k)):
                self._run(m, n, k, torch.bfloat16)

    def test_bf16_rejected_shapes_stay_accurate(self):
        for m, n, k, *_rest in BF16_CASES:
            if not _rest[-1].startswith('reject'):
                continue
            with self.subTest(shape=(m, n, k)):
                self._run(m, n, k, torch.bfloat16)

    def test_bf16_wide_n_accuracy(self):
        for m, n, k in ((256, 129280, 5120), (193, 129280, 5120), (256, 65536, 7168),
                        (128, 129280, 2048), (65, 129280, 2048),
                        # N = 39*256*8 boundary: kept padded-M selections and
                        # gate-rejected shapes that fall back to general.
                        (96, 79872, 2048), (96, 79872, 1024), (65, 79872, 2048),
                        (65, 79872, 1032), (128, 79872, 1024), (128, 79872, 2048)):
            for dtype in (torch.bfloat16, 'bf16_bf16_fp32'):
                with self.subTest(shape=(m, n, k), dtype=dtype):
                    self._run(m, n, k, dtype)

    def test_bf16_wide_n_adaptive_disable_accuracy(self):
        # With the global adaptive switch off the GEMM falls back to the legacy
        # selector and must stay accurate on the override-band shapes.
        with unittest.mock.patch.dict(os.environ, {'DG_BF16_ADAPTIVE': '0'}):
            for m, n, k in ((256, 129280, 5120), (128, 129280, 2048)):
                with self.subTest(shape=(m, n, k)):
                    self._run(m, n, k, torch.bfloat16)

    def test_bf16_wide_n_matches_general_bitwise(self):
        # Same inputs through the general tile (forced via explicit configs)
        # and the wide-N tile (default selection): bitwise-identical for both
        # override bands and both output dtypes, because both accumulate K in
        # the same order at BK=64 (max_abs_diff = 0, mismatch fraction = 0).
        import deep_gemm
        native = _load_native()
        if native.hw()[0] != FULL_CUS:
            self.skipTest('bitwise tile comparison requires the full CU budget')
        # Keep external overrides away from the bitwise assertion: no runtime
        # LUT, and the adaptive selector must not be disabled.
        with unittest.mock.patch.dict(os.environ):
            os.environ.pop('SAIL_DEEPGEMM_LUT_PATH', None)
            os.environ.pop('DG_BF16_ADAPTIVE', None)
            for m, n, k in ((256, 129280, 5120), (128, 129280, 2048), (256, 69888, 4096),
                            (96, 79872, 2048), (96, 79872, 1024), (65, 79872, 2048)):
                general = native.bf16_general_configs(m, n, k, FULL_CUS)
                wide = native.bf16_dense(m, n, k, FULL_CUS, True, True)
                gen6 = native.bf16_dense(m, n, k, FULL_CUS, True, False)
                self.assertNotEqual(wide, gen6)  # the two tiles actually differ
                a = torch.randn(m, k, device='cuda', dtype=torch.bfloat16)
                b = torch.randn(n, k, device='cuda', dtype=torch.bfloat16)
                for dtype in (torch.bfloat16, torch.float32):
                    with self.subTest(shape=(m, n, k), dtype=dtype):
                        out_general = torch.empty(m, n, device='cuda', dtype=dtype)
                        deep_gemm.bf16_gemm_nt(a, b, out_general, configs=general)
                        out_wide = torch.empty(m, n, device='cuda', dtype=dtype)
                        deep_gemm.bf16_gemm_nt(a, b, out_wide)
                        self.assertTrue(torch.equal(out_general, out_wide))

    def test_fp8_channelwise_k_tail_accuracy(self):
        for m, n, k, *_rest in FP8_CASES:
            with self.subTest(shape=(m, n, k), why=_rest[-1]):
                self._run(m, n, k, torch.float8_e4m3fn, quant_type='channel')

    def test_int8_k_tail_accuracy(self):
        for m, n, k in ((224, 16384, 960), (896, 16384, 960), (448, 16384, 960),
                        (2337, 7168, 2112), (2337, 4096, 320),
                        # @fendrew regression + boundary shapes (INT8 shares the
                        # dense selector with FP8 channelwise).
                        (2432, 9216, 1472), (2305, 9216, 1472),
                        (1664, 13824, 1472), (1152, 17664, 1472),
                        (2432, 9216, 576), (2432, 9216, 704),
                        # @tieshengyao K=960 aspect-ratio sweep.
                        (1152, 16384, 960), (1664, 12288, 960),
                        (3456, 5888, 960), (3712, 5376, 960),
                        (4992, 4096, 960), (5248, 3840, 960),
                        (8832, 2304, 960)):
            with self.subTest(shape=(m, n, k)):
                self._run(m, n, k, torch.int8)


if __name__ == '__main__':
    unittest.main(verbosity=2)