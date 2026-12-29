"""Dense tile-heuristic regression: underfilled BF16 wave rescue and the
occupancy-derived FP8/INT8 BK64 K-tail rule.

Two layers:
  * selection assertions compile the real host selectors from the checkout and
    check the automatic choice, including the rejection boundaries;
  * accuracy checks run the public automatic-selection API on the device.

Run on an idle PPU: python tests/test_dense_tile_heuristics.py -v
Selection checks need the source checkout and the native PPU SDK.
"""
import os
import random
import shutil
import unittest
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

// Whether a wide-tile downgrade is worth its lost operand reuse.
bool fp8_wide_guard(int k, int base_waves) {
    return deep_gemm_int8::dense_wide_downgrade_worthwhile(k, base_waves);
}

// Automatic dense BF16 NT choice: (bm, bn, bk, wm, wn, stages).
std::vector<int> bf16_dense(int m, int n, int k, int sms, bool allow_wave) {
    // The clean Stage 4 base excludes df602d35's allow_wave hook, while the
    // selector under test still applies the PR #479 underfilled-wave rescue.
    (void)allow_wave;
    auto [ns, bm, bn, bk, wm, wn, stages, smem] =
        deep_gemm_bf16_common::get_adaptive_configs_bf16(m, n, k, sms, nullptr);
    return {bm, bn, bk, wm, wn, stages};
}

// The rescue tile alone, or an empty vector when the legacy pin holds.
std::vector<int> bf16_rescue(int m, int n, int sms, bool swizzle_m, bool swizzle_n) {
    auto t = deep_gemm_adaptive::select_underfilled_small_tile(m, n, sms, swizzle_m, swizzle_n);
    if (!t.has_value())
        return {};
    return {t->bm, t->bn, t->wm, t->wn};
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
    m.def("fp8_wide_guard", &fp8_wide_guard);
    m.def("bf16_dense", &bf16_dense);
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

# FP8/INT8 dense K-tail cases. `base` is the tile the selector picks before the
# K-tail rule. Halving BK on a tile <=128x128 keeps operand reuse, so any saved
# wave wins; downgrading a wide 256x256 tile must additionally trim padded M rows
# and pass the reuse guard (short K loop plus a shallow wave count or K tail).
# (m, n, k, base_bm, base_bn, expected_bm, expected_bn, expected_bk, why)
FP8_CASES = [
    # Serving-trace MLA family: BK128 pads every CTA's K tail by 64.
    (112, 16384, 960, 128, 128, 128, 128, 64, 'BK64 drops 2 waves to 1'),
    (224, 16384, 960, 128, 128, 128, 128, 64, 'BK64 drops 4 waves to 2'),
    (896, 16384, 960, 256, 256, 128, 128, 64, 'wide downgrade: 7 waves, inside the cutoff'),
    (1152, 16384, 960, 256, 256, 128, 128, 64, 'wide downgrade: 9 waves, inside the cutoff'),
    # Downgrading must trim padded M rows, otherwise it only loses reuse.
    (448, 16384, 960, 256, 256, 256, 256, 128, 'reject: 128/256 pad M identically'),
    (672, 16384, 960, 256, 256, 256, 256, 128, 'reject: 128/256 pad M identically'),
    (1024, 16384, 960, 256, 256, 256, 256, 128, 'reject: 128/256 pad M identically'),
    # 128-aligned K pays no tail, so the rule must not fire.
    (112, 16384, 1024, 128, 128, 128, 128, 128, 'reject: K is 128-aligned'),
    (224, 16384, 1024, 128, 128, 128, 128, 128, 'reject: K is 128-aligned'),
    (896, 16384, 1024, 256, 256, 256, 256, 128, 'reject: K is 128-aligned'),
    # Occupancy boundary: 128x128 BK128 places 2 CTAs/CU (78 slots), BK64 places
    # 4 (156 slots). 78 tiles fit both in one wave; 79 only fit BK64.
    (112, 9984, 960, 128, 128, 128, 128, 128, 'reject: 78 tiles fit one BK128 wave'),
    (112, 10112, 960, 128, 128, 128, 128, 64, 'BK64: 79 tiles need the extra residency'),
    # Small tiles and shallow pipelines already place more than two CTAs at
    # BK128, so a fixed two-CTA budget would switch them for no wave gain.
    (16, 7168, 960, 16, 64, 16, 64, 128, 'reject: BK128 already places 5 CTAs/CU'),
    (32, 7168, 960, 32, 64, 32, 64, 128, 'reject: BK128 already places 4 CTAs/CU'),
    (64, 7168, 960, 64, 64, 64, 64, 128, 'reject: BK128 already places 3 CTAs/CU'),
    # Real cross-model K-tail shapes (OperatorsForge dense lists).
    (197, 5120, 576, 128, 128, 128, 128, 64, 'DeepSeek-V4.1-Flash shared_expert_down'),
    (232, 5120, 576, 128, 128, 128, 128, 64, 'DeepSeek-V4.1-Flash shared_expert_down'),
    (2337, 5120, 576, 256, 256, 128, 128, 64, 'DeepSeek-V4.1-Flash shared_expert_down'),
    (2337, 4096, 1344, 256, 256, 128, 128, 64, 'Nemotron-3-Super mlp_down'),
    (2337, 4096, 704, 256, 256, 128, 128, 64, 'Step-3.5-Flash dense_down'),
    (2337, 4096, 320, 256, 256, 128, 128, 64, 'Step-3.5-Flash shared_expert_down'),
    # Deep grids: past the wave cutoff only a wide K tail justifies losing
    # reuse. Measured 1.18x at K=320, 0.82x at K=704, 0.63x at K=1344.
    (23556, 4096, 320, 256, 256, 128, 128, 64, 'deep grid, K tail wastes 17%'),
    (23556, 4096, 704, 256, 256, 256, 256, 128, 'reject: deep grid, K tail only 8%'),
    (23556, 4096, 1344, 256, 256, 256, 256, 128, 'reject: deep grid, K tail only 4%'),
    (10321, 5120, 576, 256, 256, 128, 128, 64, 'deep grid, K tail wastes 10%'),
    # Deep K: the wide tile is MMA-throughput-bound and reuse dominates, even
    # when the grid is shallow. Measured 0.86x at K=2112 and 0.95x at K=2880.
    (2337, 7168, 2112, 256, 256, 256, 256, 128, 'reject: deep K, reuse dominates'),
    (2337, 5120, 2880, 256, 256, 256, 256, 128, 'reject: deep K, reuse dominates'),
    (8751, 7168, 2112, 256, 256, 256, 256, 128, 'reject: deep K and deep grid'),
    # K-depth boundary of the guard at a fixed shallow grid (7 waves).
    (896, 16384, 1472, 256, 256, 128, 128, 64, 'K=1472 still inside the shallow-K bound'),
    (896, 16384, 1600, 256, 256, 256, 256, 128, 'reject: K=1600 past the shallow-K bound'),
    # Real decode shapes the fixed two-CTA gate would have switched needlessly.
    (1, 5120, 576, 16, 64, 16, 64, 128, 'reject: decode tile already resident'),
    (16, 5120, 576, 16, 64, 16, 64, 128, 'reject: decode tile already resident'),
    (32, 5120, 576, 32, 64, 32, 64, 128, 'reject: decode tile already resident'),
    (64, 5120, 576, 64, 64, 64, 64, 128, 'reject: decode tile already resident'),
]


class DenseTileSelectionTests(unittest.TestCase):
    """Automatic-selection assertions against the real host selectors."""

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest('requires a PPU-enabled PyTorch environment')
        root = Path(__file__).resolve().parents[1]
        sdk = Path(os.environ.get('PPU_SDK') or os.environ.get('PPU_HOME') or '/usr/local/PPU_SDK')
        if not (sdk / 'bin/hgcc').is_file() and shutil.which('hgcc'):
            sdk = Path(shutil.which('hgcc')).resolve().parents[1]
        if not (sdk / 'bin/hgcc').is_file():
            raise unittest.SkipTest('requires the native PPU SDK')
        actlize = root / 'third-party/actlize_v1.0.0'
        includes = [sdk / 'targets/x86_64-linux/include', sdk / 'targets/aarch64-linux/include',
                    sdk / 'include', sdk / 'include/cccl', root / 'csrc', root / 'deep_gemm/include',
                    actlize, actlize / 'include', actlize / 'tools', root / 'third-party/fmt/include']
        library_dirs = [sdk / part for part in ('lib', 'lib64', 'lib64/stubs')]
        cls.native = load_inline(
            name='deep_gemm_dense_tile_heuristics',
            cpp_sources=CPP_SOURCE,
            extra_include_paths=[str(path) for path in includes if path.is_dir()],
            extra_cflags=['-O0', '-std=c++17', '-DUSE_HGGC'],
            extra_ldflags=[f'-L{path}' for path in library_dirs if path.is_dir()]
                          + ['-lhggc', '-lhggcrt1', '-lhgrtc', '-lacblasLt', '-lc10_cuda', '-ltorch_cuda'],
            with_cuda=False)
        cls.hw = cls.native.hw()
        if cls.hw[0] != FULL_CUS or torch.cuda.get_device_capability() != (8, 9):
            raise unittest.SkipTest('measured boundaries require a full-CU M890P')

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

                wide = bbm == 256 and bbn == 256
                trims_m = ceil_div(m, 128) * 128 < ceil_div(m, 256) * 256
                cand_bm, cand_bn = (128, 128) if wide else (bbm, bbn)
                eligible = (bbm <= 128 and bbn <= 128) or (
                    wide and trims_m and self.native.fp8_wide_guard(k, base_waves))
                cand = self.native.fp8_bk64(m, n, k, FULL_CUS, cand_bm, cand_bn) if eligible else []

                # The rule only prices a BK64 candidate for a padded 64-aligned K.
                k_tail = k % 128 != 0 and k % 64 == 0
                should_fire = k_tail and bool(cand) and cand[7] < base_waves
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

    def test_fp8_wide_downgrade_guard_follows_the_measured_boundaries(self):
        """A wide-tile downgrade only pays while reuse is not the bottleneck.

        Every row below is a measured A/B point: the guard must keep the wins and
        reject the shapes where quartering the tile lost throughput.
        """
        # (k, base_waves, expected, why)
        cases = [
            (320, 39, True, 'deep grid but a 17% K tail: measured 1.18x'),
            (576, 22, True, 'deep grid but a 10% K tail: measured 1.08x'),
            (576, 30, True, 'deep grid but a 10% K tail: measured 1.06x'),
            (704, 39, False, 'deep grid, 8% K tail: measured 0.82x'),
            (1344, 39, False, 'deep grid, 4% K tail: measured 0.63x'),
            (960, 7, True, 'shallow grid inside the wave cutoff: measured 1.16x'),
            (960, 9, True, 'shallow grid inside the wave cutoff: measured 1.14x'),
            (1472, 7, True, 'last K inside the shallow-K bound'),
            (1600, 7, False, 'first K past the shallow-K bound'),
            (1984, 7, False, 'past the shallow-K bound: forgoes a measured 1.03x'),
            (2112, 8, False, 'deep K: measured 0.86x'),
            (2112, 26, False, 'deep K and deep grid: measured 0.61x'),
            (2112, 49, False, 'deep K and deep grid: measured 0.56x'),
            (2880, 6, False, 'deep K: measured 0.95x'),
            (2880, 22, False, 'deep K and deep grid: measured 0.60x'),
            (2880, 30, False, 'deep K and deep grid: measured 0.57x'),
            # The wave cutoff is a wave count, not a wasted-capacity fraction:
            # 40 and 78 CTAs both take two waves at 39 slots but waste 38/78 and
            # 0/78 of the capacity. Only the wave count is priced here.
            (960, 10, True, 'last wave count inside the cutoff (6% K tail)'),
            (960, 11, False, 'first wave count past the cutoff (6% K tail)'),
            (1472, 10, True, 'cutoff boundary at a 4% K tail'),
            (1472, 11, False, 'past the cutoff at a 4% K tail'),
            (320, 11, True, 'past the cutoff but the 17% K tail carries it'),
        ]
        # A single-wave baseline is never priced: waves cannot drop below one, so
        # the wave comparison already rejects it regardless of the guard.
        for k, waves, expected, why in cases:
            with self.subTest(k=k, base_waves=waves, why=why):
                self.assertEqual(self.native.fp8_wide_guard(k, waves), expected)

    def test_fp8_128_aligned_k_never_switches(self):
        for m in (112, 224, 448, 896, 2337):
            for n in (5120, 7168, 16384):
                for k in (1024, 2048, 4096, 7168):
                    with self.subTest(shape=(m, n, k)):
                        self.assertNotEqual(self.native.fp8_dense(m, n, k, FULL_CUS)[2], 64)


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

    def test_fp8_channelwise_k_tail_accuracy(self):
        for m, n, k, *_rest in FP8_CASES:
            with self.subTest(shape=(m, n, k), why=_rest[-1]):
                self._run(m, n, k, torch.float8_e4m3fn, quant_type='channel')

    def test_int8_k_tail_accuracy(self):
        for m, n, k in ((224, 16384, 960), (896, 16384, 960), (448, 16384, 960),
                        (2337, 7168, 2112), (2337, 4096, 320)):
            with self.subTest(shape=(m, n, k)):
                self._run(m, n, k, torch.int8)


if __name__ == '__main__':
    unittest.main(verbosity=2)
