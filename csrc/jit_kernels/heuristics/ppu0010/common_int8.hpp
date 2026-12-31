#pragma once
#include <optional>
#include <tuple>
#include <algorithm>
#include <unordered_map>
#include <utility>
#include "../../../utils/math.hpp"
#include "../../../utils/layout.hpp"
#include "../../../utils/system.hpp"
#include "../../../utils/utils.hpp"
#include "../runtime.hpp"
#include "gemm_int8_lut.hpp"
#include "runtime_lut.hpp"
#include "adaptive_tile_selector.hpp"
#include <deep_gemm/common/gemm_occ_model.cuh>
#include <deep_gemm/common/types.cuh>
using namespace deep_gemm;
namespace deep_gemm_int8 {

inline deep_gemm_lut::RuntimeLutKind get_a8w8_lut_kind(at::ScalarType dtype) {
    return dtype == at::ScalarType::Float8_e4m3fn
        ? deep_gemm_lut::RuntimeLutKind::FP8Channelwise
        : deep_gemm_lut::RuntimeLutKind::INT8;
}

std::tuple<int, int, int> get_smem_config(int num_stages, int k, int block_m, int block_n, int block_k = 128,
                                          int bpp = 1, int element_b_bits = 8) {
    DG_HOST_ASSERT(element_b_bits == 4 || element_b_bits == 8);
    // Try swizzle first
    int swizzle_mode = 128;
    // int block_n_padding = (swizzle_mode == 0) ? get_block_n_padding_for_smem_d(block_n) : 0;
    int block_n_padding = 0;

    int smem_d = block_m * (block_n + block_n_padding);
    int smem_a_per_stage = block_m * block_k;
    int smem_b_per_stage = block_n * block_k;

    int smem_size_d = smem_d * 2;
    int smem_size_a = num_stages * smem_a_per_stage * bpp;
    int smem_size_b = num_stages * smem_b_per_stage * bpp * element_b_bits / 8;

    int smem_size = std::max(smem_size_d, smem_size_a + smem_size_b);

    // Swizzle and padding are mutually exclusive
    assert((swizzle_mode > 0) + (block_n_padding > 0) <= 1);

    return std::make_tuple(smem_size, swizzle_mode, block_n_padding);
}

std::tuple<int> get_num_occ(int block_m, int block_n, int block_k, int num_stages) {
    const int ppu_capacity = 262144;
    const int bpp = 1;

    int smem_d = block_m * block_n;
    int smem_a_per_stage = block_m * block_k;
    int smem_b_per_stage = block_n * block_k;

    int smem_size_d = smem_d * 2;
    int smem_size_a = num_stages * smem_a_per_stage * bpp;
    int smem_size_b = num_stages * smem_b_per_stage * bpp;

    int smem_size = std::max(smem_size_d, smem_size_a + smem_size_b);
    int smem_occ = ppu_capacity / smem_size;

    // Create lookup table
    std::unordered_map<long long, int> vreg_occ_lut = {
        {16LL * 100000 + 256, 3}, {32LL * 100000 + 128, 3}, {32LL * 100000 + 256, 2}, {64LL * 100000 + 64, 2},
        {64LL * 100000 + 128, 2}, {64LL * 100000 + 256, 2}, {128LL * 100000 + 128, 2}};

    long long key = static_cast<long long>(block_m) * 100000 + block_n;
    int vreg_occ = 1;

    // Lookup
    auto it = vreg_occ_lut.find(key);
    if (it != vreg_occ_lut.end()) {
        vreg_occ = it->second;
    }

    return std::make_tuple(std::min(smem_occ, vreg_occ));
}

int get_smem_occ(int block_m, int block_n, int block_k, int num_stages) {
    if (block_m == 0) {
        return 0;
    }

    // use static suppose.
    const int ppu_capacity = 262144;
    const int bpp = 1;

    int smem_d = block_m * block_n;
    int smem_a_per_stage = block_m * block_k;
    int smem_b_per_stage = block_n * block_k;

    int smem_size_d = smem_d * 2;
    int smem_size_a = num_stages * smem_a_per_stage * bpp;
    int smem_size_b = num_stages * smem_b_per_stage * bpp;

    int smem_size = std::max(smem_size_d, smem_size_a + smem_size_b);

    return ppu_capacity / smem_size;
}

// Stage ladder for a dense channelwise tile. Shared by the selected tile and
// any K-tail candidate so both are priced at their own pipeline depth.
inline std::vector<int> dense_stage_candidates(int k, int block_m, int block_n, int block_k) {
    std::vector<int> stage_candidates;
    const int max_stages = k / block_k;
    for (int stages = 5; stages >= 2; --stages) {
        if (stages <= max_stages)
            stage_candidates.push_back(stages);
    }
    if (stage_candidates.empty() || (128 % block_n != 0 && 128 / gcd(128, block_n) <= 4))
        stage_candidates = {3, 2};
    if (block_m >= 128 && block_n >= 128)
        stage_candidates = {4};
    return stage_candidates;
}

// Warp tile for a dense CTA tile. The BM16 narrow-N pin also narrows BN, so the
// effective BN is returned alongside the warp shape.
inline std::tuple<int, int, int> dense_warp_shape(int block_m, int block_n, int n) {
    int warp_m = block_m / 2;
    int warp_n = block_n / 2;
    if (block_m >= 128 && block_n == 256) {
        warp_m = block_m / 4;
        warp_n = block_n / 4;
    } else if (block_m == 32 && block_n >= 64) {
        warp_m = 32;
        warp_n = block_n / 4;
    } else if (block_n == 32 && n <= 128 && block_m >= 64) {
        warp_m = block_m / 4;
        warp_n = 32;
    } else if ((block_m == 128 || block_m == 256 || block_m == 192) && block_n >= 32) {
        warp_m = block_m / 4;
        warp_n = (block_n != 32) ? block_n / 2 : block_n;
    } else if (block_m == 16) {
        warp_m = 16;
        block_n = (n < 512) ? 64 : block_n;
        warp_n = (block_n <= 128) ? block_n / 4 : block_n / 8;
    } else if (block_n == 128 || block_n == 256) {
        warp_m = (block_m != 32) ? block_m / 2 : block_m;
        warp_n = block_n / 4;
    }
    return std::make_tuple(warp_m, warp_n, block_n);
}

// Pipeline depth and SMEM footprint picked from the ladder.
inline std::pair<int, std::tuple<int, int, int>> dense_pick_stages(
        int k, int block_m, int block_n, int block_k, const std::vector<int>& stage_candidates) {
    const int ppu_capacity = 262144;
    int best_num_stages = 0, best_occ = 0;
    std::tuple<int, int, int> best_smem_config{};
    for (int num_stages : stage_candidates) {
        const auto smem_config = get_smem_config(num_stages, k, block_m, block_n, block_k, 1);
        const int smem_size = std::get<0>(smem_config);
        if (smem_size <= ppu_capacity) {
            const int occ = ppu_capacity / smem_size;
            best_smem_config = smem_config;
            if (k < 512 || (block_m > 64 && block_n >= 64) && occ >= best_occ) {
                // compute block use higher occ rather than large stage
                best_num_stages = num_stages;
                best_occ = occ;
            } else {
                best_num_stages = num_stages;
                break;
            }
        }
    }
    return std::make_pair(best_num_stages, best_smem_config);
}

// Two cp.async scale streams each keep a global pointer and a TSM offset.
// Use the same register budget as the channelwise JIT launch bounds.
inline constexpr int kChannelScaleRegs = 2 * (2 + 1);

inline auto dense_occupancy(int bm, int bn, int bk, int wm, int wn, int smem) {
    const auto& hw = PpuHwParams::instance();
    return estimate_gemm_occupancy(
        bm, bn, bk, wm, wn, bk, smem, 8, 8, 32, hw.tsm_per_cu, hw.max_threads_per_cta,
        hw.max_warps_per_cu, hw.total_vreg_per_cu, false, kChannelScaleRegs);
}

inline int64_t dense_wave_count(int m, int n, int num_groups, int num_sms,
                                int block_m, int block_n, int resident_ctas) {
    const int64_t tiles = ceil_div<int64_t>(m, block_m) * ceil_div<int64_t>(n, block_n) * num_groups;
    return ceil_div<int64_t>(tiles, static_cast<int64_t>(num_sms) * std::max(resident_ctas, 1));
}

struct DenseBK64Candidate {
    int block_m, block_n, warp_m, warp_n, num_stages;
    std::tuple<int, int, int> smem_config;
    int64_t waves;
};

// Price a BK64 version of `block_m x block_n` with its own ladder, warp shape
// and residency. Nullopt when the candidate cannot be staged or placed.
inline std::optional<DenseBK64Candidate> dense_bk64_candidate(
        int m, int n, int k, int num_groups, int num_sms, int block_m, int block_n) {
    const auto [warp_m, warp_n, bn] = dense_warp_shape(block_m, block_n, n);
    const auto [num_stages, smem_config] = dense_pick_stages(
        k, block_m, bn, 64, dense_stage_candidates(k, block_m, block_n, 64));
    if (num_stages == 0)
        return std::nullopt;
    const int resident = dense_occupancy(block_m, bn, 64, warp_m, warp_n, std::get<0>(smem_config)).occ;
    if (resident <= 0)
        return std::nullopt;
    return DenseBK64Candidate{block_m, bn, warp_m, warp_n, num_stages, smem_config,
                              dense_wave_count(m, n, num_groups, num_sms, block_m, bn, resident)};
}

std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>
get_best_configs_dense_ppu1v5(int m, int n, int k, int num_groups, int num_sms) {
    // FIXME: block m can add 16, and blockM/N could be 512, and 48, 96 blockM.
    std::vector<int> block_ms = {256, 192, 128, 64, 32, 16};
    std::vector<int> block_ns = {256, 128, 64, 32};

    auto fix_wave_saturate = [num_sms](int x) -> int {
        return (x == 0) ? num_sms : x;
    };

    auto get_num_waves = [m, n, num_groups, num_sms](int bm, int bn) -> int {
        if (bm == 0)
            return 0;
        return ceil_div(ceil_div(m, bm) * ceil_div(n, bn) * num_groups, num_sms);
    };

    auto get_last_wave_util = [m, n, num_groups, num_sms, fix_wave_saturate](int bm, int bn) -> int {
        int waves = ceil_div(m, bm) * ceil_div(n, bn) * num_groups;
        return fix_wave_saturate(waves % num_sms);
    };

    // All candidates have the same useful area. Compare padded areas
    // exactly, so equal grids never change order through FP rounding.
    auto padded_area = [m, n](int bm, int bn) {
        return int64_t(ceil_div(m, bm)) * bm * ceil_div(n, bn) * bn;
    };

    auto get_block_ai = [](int block_m, int block_n) -> double {
        return static_cast<double>(block_m * block_n) / (block_m + block_n);
    };

    // Decide block sizes by waves
    int best_block_m = 0, best_block_n = 0;

    for (int block_m : block_ms) {
        // NOTES:
        // for PPU1.0: the block sizes can not be too large, so at least one dim less than 128
        // for PPU1.5: the tile 256x256 is good for many compute bound case

        std::vector<int> block_ns_after_filter;
        if ((m >= 128 && k >= 2048) || m >= 256) {
            // block_ns_after_filter = filter(lambda bn: (bn != n and n >= 1), block_ns)
            for (int bn : block_ns) {
                if (bn != n && n >= 1) {
                    block_ns_after_filter.push_back(bn);
                }
            }
        } else {
            // block_ns_after_filter = filter(lambda bn: ((block_m <= 128 or bn <= 128) and (bn != n and n >= 1) and not
            // (block_m == 16 and bn == 32)), block_ns)
            for (int bn : block_ns) {
                if ((block_m <= 128 || bn <= 128) && (bn != n && n >= 1) && !(block_m == 16 && bn == 32)) {
                    block_ns_after_filter.push_back(bn);
                }
            }
        }

        for (int block_n : block_ns_after_filter) {
            bool success = false;
            int num_waves = get_num_waves(block_m, block_n);
            int best_num_waves = (best_block_m == 0) ? 0 : get_num_waves(best_block_m, best_block_n);

            int num_occ = get_smem_occ(block_m, block_n, 128, 2);
            int best_num_occ = (best_block_m == 0) ? 0 : get_smem_occ(best_block_m, best_block_n, 128, 2);

            if (best_block_m == 0 || best_block_n == 0) {
                success = true;
            } else if (m <= 256 || n < 512) {
                // if single group block is small, balance wave, utils and occ
                double occ_wave = static_cast<double>(num_waves) / num_occ;
                double best_occ_wave = static_cast<double>(best_num_waves) / best_num_occ;
                double ai_util = get_block_ai(block_m, block_n);
                double best_ai_util = get_block_ai(best_block_m, best_block_n);

                bool valid_occ = (static_cast<double>(num_occ) / best_num_occ) >= 1;
                bool valid_wave = (occ_wave / best_occ_wave) <= 1;
                bool valid_util = padded_area(block_m, block_n) <= padded_area(best_block_m, best_block_n);
                bool valid_ai = (ai_util / best_ai_util) >= 1;

                int valid_count =
                    (valid_wave ? 1 : 0) + (valid_util ? 1 : 0) + (valid_occ ? 1 : 0) + (valid_ai ? 1 : 0);
                success = valid_count >= 3;
            } else if (num_waves < best_num_waves) {
                success = true;
            } else if (num_waves == best_num_waves) {
                // Check last wave utilization
                int util = get_last_wave_util(block_m, block_n);
                int best_util = get_last_wave_util(best_block_m, best_block_n);
                success = util > best_util;

                if (util == best_util) {
                    // Case 1: same `block_m`, smaller `block_n` (wasted)
                    success |= (block_m == best_block_m && block_n < best_block_n);
                    // Case 2: same `block_n`, smaller `block_m` (wasted)
                    success |= (block_n == best_block_n && block_m < best_block_m);
                    // Case 3: different for both `block_m` and `block_n`, `block_n` larger is better
                    success |= (block_m != best_block_m && block_n > best_block_n);
                }
            }

            if (success) {
                best_block_m = block_m;
                best_block_n = block_n;
            }
        }
    }

    // small m hbm bound or latency bound, wave is not useful, for better occ for 810e hbm bound, use smallest blockN
    // for m16
    if (m < 20 && n < 512) {
        best_block_m = 16;
        best_block_n = 64;
    }

    assert(best_block_m != 0 && best_block_n != 0);

    int block_k = 128;
    if (k <= 256) {
        block_k = 64;
    }
    if (k >= 4096 && ((best_block_m <= 32 && best_block_n <= 64) || (best_block_m == 64 && best_block_n == 128))) {
        block_k = 256;
    }

    const auto stage_candidates = dense_stage_candidates(k, best_block_m, best_block_n, block_k);
    auto [warp_m, warp_n, warp_block_n] = dense_warp_shape(best_block_m, best_block_n, n);
    best_block_n = warp_block_n;
    // Always pick the longest one
    // NOTES: for double B scales, the best number of stages may be reduced
    auto [best_num_stages, best_smem_config] = dense_pick_stages(
        k, best_block_m, best_block_n, block_k, stage_candidates);
    assert(best_num_stages != 0);

    // A 64-aligned K that misses 128 alignment pays a padded BK128 tail on every
    // CTA. Halving BK to 64 removes that tail but doubles the mainloop trip
    // count, so it only pays when the smaller footprint buys enough residency to
    // actually drop a wave. Residency is derived per config from its own stages
    // and the SMEM/thread/VREG limits: a shallow pipeline or a small tile can
    // already place more than two CTAs per CU at BK128, and a register-limited
    // wide tile can place only one. The CTA tile is kept: quartering a 256x256
    // tile halves operand reuse, and the measured cost of that grows with K
    // depth and the M/N aspect ratio in ways no wave-count guard separated, so
    // wide tiles never switch here.
    //
    // The branch is also bounded to short/medium K tails (k <= 1024). The tail
    // BK64 removes is a fixed 64 elements, so its share of the padded K loop is
    // 64 / (ceil(k/128)*128): at least 6.25% for k <= 960 but shrinking toward
    // zero as K grows. Past that the doubled mainloop trip count outweighs the
    // vanishing tail saving at extreme aspect ratios (paired A/B measured up to
    // ~1.7% slower at deep K), so deep K keeps BK128 and never switches.
    if (block_k == 128 && k % 128 != 0 && k % 64 == 0 && k <= 1024 &&
        best_block_m <= 128 && best_block_n <= 128) {
        const int base_resident = dense_occupancy(best_block_m, best_block_n, block_k, warp_m, warp_n,
                                                  std::get<0>(best_smem_config)).occ;
        const int64_t base_waves = dense_wave_count(m, n, num_groups, num_sms,
                                                   best_block_m, best_block_n, base_resident);
        const auto candidate = dense_bk64_candidate(m, n, k, num_groups, num_sms, best_block_m, best_block_n);
        // Halving the wave count keeps the doubled BK64 mainloop break-even:
        // cand_waves * 2 BK64 trips cover the same K as base_waves BK128 trips,
        // so a halving drop (2 -> 1, 4 -> 2) is a win on any tile. A partial drop
        // (cand_waves * 2 > base_waves, e.g. 3 -> 2) leaves the mainloop strictly
        // worse and only amortizes when the padded-K tail saving is large enough:
        // a square 128x128 tile (operand-reuse intensity 64) wins on partial drops
        // only for short tails (k <= 768, tail fraction >= ~8%); a partial 3 -> 2
        // drop at k=832/960 measured up to ~1.4% slower. A narrow tile (intensity
        // 42.7) needs the full halving even at short K: its partial 3 -> 2 drop at
        // K=960 measured up to ~1.6% slower while its 2 -> 1 drop stayed a win.
        const bool square_tile = best_block_m == 128 && best_block_n == 128;
        if (candidate.has_value() && candidate->waves < base_waves &&
            (candidate->waves * 2 <= base_waves || (square_tile && k <= 768))) {
            best_block_m = candidate->block_m;
            best_block_n = candidate->block_n;
            block_k = 64;
            warp_m = candidate->warp_m;
            warp_n = candidate->warp_n;
            best_num_stages = candidate->num_stages;
            best_smem_config = candidate->smem_config;
        }
    }

    // Recompute the minimal number of SMs required
    // NOTES: less L2 cache usage and less GPU frequency drop
    int num_waves = get_num_waves(best_block_m, best_block_n);
    int num_min_sms;
    if (is_ppu1v5_device()) {
        num_min_sms = num_sms;
    } else {
        num_min_sms = ceil_div(ceil_div(m, best_block_m) * ceil_div(n, best_block_n) * num_groups, num_waves);
    }

    assert(num_min_sms <= num_sms);

    return std::make_tuple(std::min(num_min_sms, num_sms), best_block_m, best_block_n, block_k, warp_m, warp_n,
                           best_num_stages, best_smem_config);
}

std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>
get_best_configs_ppu1v5(int m, int n, int k, int num_groups, int num_sms,
                        GemmType gemm_type, int max_block_n = 256,
                        std::optional<int> fixed_block_n = std::nullopt,
                        const std::vector<int>* allowed_block_ms = nullptr) {
    if (gemm_type == GemmType::Normal || gemm_type == GemmType::Batched) {
        return get_best_configs_dense_ppu1v5(m, n, k, num_groups, num_sms);
    }

    // FIXME: block m can add 16, and blockM/N could be 512, and 48, 96 blockM.
    std::vector<int> block_ms;
    if (gemm_type != GemmType::MGroupedContiguous) {
        if (k >= 384) {
            block_ms = {256, 128, 64, 32, 16};
        } else {
            block_ms = {128, 64, 32, 16};
        }
    } else {
        block_ms = {heuristics_runtime->get_mk_alignment_for_contiguous_layout()};
    }

    if (allowed_block_ms) {
        TORCH_CHECK(!allowed_block_ms->empty(), "Grouped GEMM needs an allowed M tile");
        block_ms = *allowed_block_ms;
    }
    const auto allowed_m = [&](int bm) {
        return !allowed_block_ms || std::find(block_ms.begin(), block_ms.end(), bm) != block_ms.end();
    };

    // block_ns = (256, 128, 64, 32)
    assert(max_block_n > 0 && (max_block_n & (max_block_n - 1)) == 0);

    std::vector<int> block_ns;
    int bit_length = 0;
    int temp_n = max_block_n;
    while (temp_n > 0) {
        bit_length++;
        temp_n >>= 1;
    }

    int start_bit = (k >= 384) ? bit_length - 1 : bit_length - 2;
    for (int x = start_bit; x > 4; x--) {
        block_ns.push_back(1 << x);
    }
    // A fixed N tile is a caller constraint, including when small K would
    // normally restrict the search to narrower tiles. Derive the rest of the
    // configuration from this candidate rather than patching a selected tile.
    if (fixed_block_n)
        block_ns = {*fixed_block_n};

    auto fix_wave_saturate = [num_sms](int x) -> int {
        return (x == 0) ? num_sms : x;
    };

    auto get_num_waves = [m, n, num_groups, num_sms](int bm, int bn) -> int {
        if (bm == 0)
            return 0;
        return ceil_div(ceil_div(m, bm) * ceil_div(n, bn) * num_groups, num_sms);
    };

    auto get_last_wave_util = [m, n, num_groups, num_sms, fix_wave_saturate](int bm, int bn) -> int {
        int waves = ceil_div(m, bm) * ceil_div(n, bn) * num_groups;
        return fix_wave_saturate(waves % num_sms);
    };

    auto get_block_utils = [](int dim, int block_dim) -> double {
        if (block_dim == 0)
            return 0.0;
        if (dim % block_dim != 0) {
            int num_blocks = (dim + block_dim - 1) / block_dim;
            return (static_cast<double>(dim) / block_dim) / num_blocks;
        }
        return 1.0;
    };

    auto get_block_ai = [](int block_m, int block_n) -> double {
        return static_cast<double>(block_m * block_n) / (block_m + block_n);
    };

    // Decide block sizes by waves
    int best_block_m = 0, best_block_n = 0;

    for (int block_m : block_ms) {
        // NOTES:
        // for PPU1.0: the block sizes can not be too large, so at least one dim less than 128
        // for PPU1.5: the tile 256x256 is good for many compute bound case

        std::vector<int> block_ns_after_filter;
        if (is_ppu1v5_device() && ((m >= 128 && k > 2048) || (m >= 256 && k >= 512))) {
            // block_ns_after_filter = filter(lambda bn: (bn != n and n >= 32) and not (block_m == 16 and bn <= 32),
            // block_ns)
            for (int bn : block_ns) {
                if (((fixed_block_n || bn != n) && n >= 32) && !(block_m == 16 && bn <= 32)) {
                    block_ns_after_filter.push_back(bn);
                }
            }
        } else {
            // block_ns_after_filter = filter(lambda bn: ((block_m <= 128 or bn <= 128) and (bn != n and n >= 32) and
            // not (block_m == 16 and bn <= 32)), block_ns)
            for (int bn : block_ns) {
                if ((fixed_block_n || block_m <= 128 || bn <= 128) && ((fixed_block_n || bn != n) && n >= 32) && !(block_m == 16 && bn <= 32)) {
                    block_ns_after_filter.push_back(bn);
                }
            }
        }

        for (int block_n : block_ns_after_filter) {
            bool success = false;
            int num_waves = get_num_waves(block_m, block_n);
            int best_num_waves = (best_block_m == 0) ? 0 : get_num_waves(best_block_m, best_block_n);

            double num_utils = get_block_utils(m, block_m) * get_block_utils(n, block_n);
            double best_num_utils =
                (best_block_m == 0) ? 0.0 : get_block_utils(m, best_block_m) * get_block_utils(n, best_block_n);

            int num_occ = get_smem_occ(block_m, block_n, 128, 2);
            int best_num_occ = (best_block_m == 0) ? 0 : get_smem_occ(best_block_m, best_block_n, 128, 2);

            if (best_block_m == 0 || best_block_n == 0) {
                success = true;
            } else if (m < 512 || n < 512) {
                // if single group block is small, balance wave, utils and occ
                double occ_wave = static_cast<double>(num_waves) / num_occ;
                double best_occ_wave = static_cast<double>(best_num_waves) / best_num_occ;
                double ai_util = get_block_ai(block_m, block_n);
                double best_ai_util = get_block_ai(best_block_m, best_block_n);

                bool valid_occ = (static_cast<double>(num_occ) / best_num_occ) >= 1;
                bool valid_wave = (occ_wave / best_occ_wave) <= 1;
                bool valid_util = (num_utils / best_num_utils) >= 1;
                bool valid_ai = (ai_util / best_ai_util) >= 1;

                int valid_count =
                    (valid_wave ? 1 : 0) + (valid_util ? 1 : 0) + (valid_occ ? 1 : 0) + (valid_ai ? 1 : 0);
                success = valid_count >= 3;
            } else if (num_waves < best_num_waves) {
                success = true;
            } else if (num_waves == best_num_waves) {
                // Check last wave utilization
                int util = get_last_wave_util(block_m, block_n);
                int best_util = get_last_wave_util(best_block_m, best_block_n);
                success = util > best_util;

                if (util == best_util) {
                    // Case 1: same `block_m`, smaller `block_n` (wasted)
                    success |= (block_m == best_block_m && block_n < best_block_n);
                    // Case 2: same `block_n`, smaller `block_m` (wasted)
                    success |= (block_n == best_block_n && block_m < best_block_m);
                    // Case 3: different for both `block_m` and `block_n`, `block_n` larger is better
                    success |= (block_m != best_block_m && block_n > best_block_n);
                }
            }

            if (success) {
                best_block_m = block_m;
                best_block_n = block_n;
            }
        }
    }

    if (allowed_m(192) &&
        (!fixed_block_n || *fixed_block_n == 256) &&
        is_ppu1v5_device() && (m >= 96 && m < 128 && n > 2048 && k > 2048 && num_groups >= 8)) {
        best_block_m = 192;
        best_block_n = 256;
    }

    if ((best_block_m - 10 <= m && m <= best_block_m) && best_block_m == 16 && allowed_m(best_block_m * 2)) {
        best_block_m = best_block_m * 2;
    }

    // qwen3-next & deepseek gemm2 need to fix some issues
    if ((best_block_m - 10 <= m && m <= best_block_m) && (best_block_m == 32 || best_block_m == 64) &&
        k > 256 && allowed_m(best_block_m * 2)) {
        best_block_m = best_block_m * 2;
    }

    // small m hbm bound or latency bound, wave is not useful, for better occ for 810e hbm bound, use smallest blockN
    // for m16
    if (!fixed_block_n && allowed_m(16) && m < 10 && n < 512) {
        best_block_m = 16;
        best_block_n = 64;
    }

    assert(best_block_m != 0 && best_block_n != 0);

    // Always pick the longest one
    // NOTES: for double B scales, the best number of stages may be reduced
    int best_num_stages = 0;
    std::tuple<int, int, int> best_smem_config;
    const int ppu_capacity = 262144;

    int block_k = 128;
    if (k == 128) {
        block_k = 64;
    }
    if (k >= 4096 && (best_block_m <= 32 && best_block_n <= 64)) {
        block_k = 256;
    }

    std::vector<int> stage_candidates;
    int max_stages = k / block_k;
    if (8 <= max_stages)
        stage_candidates.push_back(8);
    if (7 <= max_stages)
        stage_candidates.push_back(7);
    if (6 <= max_stages)
        stage_candidates.push_back(6);
    if (5 <= max_stages)
        stage_candidates.push_back(5);
    if (4 <= max_stages)
        stage_candidates.push_back(4);
    if (3 <= max_stages)
        stage_candidates.push_back(3);
    if (2 <= max_stages)
        stage_candidates.push_back(2);

    // if not stage_candidates or (128 % best_block_n != 0 and 128 // gcd(128, best_block_n) <= 4) or best_block_m == 16
    // or best_block_m == 32:
    if (stage_candidates.empty() || (!fixed_block_n && 128 % best_block_n != 0 && 128 / gcd(128, best_block_n) <= 4) ||
        best_block_m == 16 || best_block_m == 32) {
        stage_candidates = {3, 2};
    }

    if (best_block_m > 128 && best_block_n == 256) {
        stage_candidates = {4};
    }

    // Recompute the minimal number of SMs required
    // NOTES: less L2 cache usage and less GPU frequency drop
    int num_waves = get_num_waves(best_block_m, best_block_n);
    int num_min_sms;
    if (is_ppu1v5_device()) {
        num_min_sms = num_sms;
    } else {
        num_min_sms = ceil_div(ceil_div(m, best_block_m) * ceil_div(n, best_block_n) * num_groups, num_waves);
    }

    assert(num_min_sms <= num_sms);

    int warp_m = best_block_m / 2;
    int warp_n = best_block_n / 2;

    // Fixed wide tiles use four M warps once M is large enough, keeping
    // each thread's accumulator footprint bounded as the CTA tile grows.
    if ((best_block_m > 128 || (fixed_block_n && best_block_m >= 128)) && best_block_n == 256) {
        warp_m = best_block_m / 4;
        warp_n = best_block_n / 4;
    } else if (best_block_m == 64 && best_block_n >= 128) {
        warp_m = (k < 256) ? 64 : 32;
        warp_n = 64;
    } else if (best_block_m == 32 && best_block_n >= 64) {
        warp_m = 32;
        warp_n = (best_block_n <= 128) ? best_block_n / 2 : best_block_n / 4;
    } else if (best_block_n == 32 && n <= 128 && best_block_m >= 64) {
        warp_m = best_block_m / 4;
        warp_n = 32;
    } else if ((best_block_m == 128 || best_block_m == 256) && best_block_n >= 32) {
        warp_m = 64;
        warp_n = (best_block_n <= 128) ? best_block_n / 2 : best_block_n / 4;
    } else if (best_block_m == 16) {
        warp_m = 16;
        best_block_n = (!fixed_block_n && n < 512) ? 64 : best_block_n;
        warp_n = (best_block_n < 128) ? best_block_n / 2 : best_block_n / 4;
    } else if (best_block_n == 128 || best_block_n == 256) {
        warp_m = (best_block_m != 32) ? best_block_m / 2 : best_block_m;
        warp_n = 64;
    }

    int best_occ = 0;
    for (int num_stages : stage_candidates) {
        const auto smem_config = get_smem_config(num_stages, k, best_block_m, best_block_n, block_k, 1);
        const int smem_size = std::get<0>(smem_config);
        if (smem_size <= ppu_capacity) {
            if (fixed_block_n) {
                // For a fixed wide N tile, register pressure can cap residency
                // before shared memory. Keep the deepest pipeline at the best
                // achievable occupancy instead of shortening it on a tie.
                const int occ = std::get<0>(get_num_occ(best_block_m, best_block_n, block_k, num_stages));
                if (occ > best_occ) {
                    best_occ = occ;
                    best_num_stages = num_stages;
                }
                continue;
            }
            const int occ = ppu_capacity / smem_size;
            best_smem_config = smem_config;
            if (k < 512 || (best_block_m > 32 && best_block_n >= 64) && occ >= best_occ) {
                // compute block use higher occ rather than large stage
                best_num_stages = num_stages;
                best_occ = occ;
            } else {
                best_num_stages = num_stages;
                break;
            }
        }
    }

    assert(best_num_stages != 0);
    if (fixed_block_n)
        best_smem_config = get_smem_config(best_num_stages, k, best_block_m, best_block_n, block_k, 1);

    return std::make_tuple(std::min(num_min_sms, num_sms), best_block_m, best_block_n, block_k, warp_m, warp_n,
                           best_num_stages, best_smem_config);
}

// Keep the shared eight-field config. Only plain FP8 dense requests a K split.
using DenseTile = std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>;

inline DenseTile make_dense_tile(int sms, int k, int bm, int bn, int bk, int wm, int wn, int stages) {
    return {sms, bm, bn, bk, wm, wn, stages, get_smem_config(stages, k, bm, bn, bk)};
}

DenseTile get_adaptive_configs_int8(int m, int n, int k, int num_sms, int* warp_k = nullptr) {
    auto [sms, bm, bn, bk, wm, wn, wk, stages] =
        deep_gemm_adaptive::get_adaptive_configs(m, n, k, num_sms);
    // Preserve the BF16 selector's byte footprint and K group count.
    if (warp_k) *warp_k = 2 * wk;
    return make_dense_tile(sms, k, bm, bn, 2 * bk, wm, wn, stages);
}

// Split K four ways on narrow grids. BN16 doubles the CTA count versus
// BN32, so use a shallower pipeline from a quarter wave up to one wave.
inline std::optional<DenseTile> fp8_dense_narrow_k(int m, int n, int k, int num_sms, int& warp_k) {
    const bool single = n <= 16LL * num_sms;
    if (m <= 0 || m > 16 || num_sms <= 0 || n < 4LL * num_sms || n > 32LL * num_sms || n % 32 ||
        k < (single ? 5 : 6) * 1024 || k % 1024 ||
        deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, GemmType::Normal))
        return std::nullopt;
    auto tile = get_adaptive_configs_int8(m, n, k, num_sms, &warp_k);
    auto& [sms, bm, bn, bk, wm, wn, stages, smem] = tile;
    stages = single ? 3 : 5;
    smem = get_smem_config(stages, k, bm, bn, bk, 1);
    if (std::get<0>(smem) > deep_gemm_adaptive::SMEM_SIZE || bk != 4 * warp_k)
        return std::nullopt;
    return tile;
}

// Compare padded MMA work plus A/B traffic in units of one K step.
// Keep the spill-tested 16-warp candidates from the BF16 selector.
inline std::optional<DenseTile> fp8_dense_compute_tile(int m, int n, int k, int num_sms, int bm, int bn) {
    constexpr int bk = 128;
    if (m <= 160 || n < 2048 || k < 12 * bk || (bn != 128 && bn != 256) || (bm != 192 && bm != 224 && bm != bn))
        return std::nullopt;
    auto cost = [&](int x, int y) {
        const auto waves = dense_wave_count(m, n, 1, num_sms, x, y, 1);
        return int64_t(waves) * (x * y + bk * (x + y));
    };
    const auto base = cost(bm, bn);
    auto best = base;
    const deep_gemm_adaptive::HardcodedTile* choice = nullptr;
    for (const auto& t : deep_gemm_adaptive::HARDCODED_COMPUTE_TILES) {
        if (2 * t.bk != bk || t.bn < 128 || (t.bm / t.wm) * (t.bn / t.wn) != 16)
            continue;
        const auto score = cost(t.bm, t.bn);
        if (score < best) {
            best = score;
            choice = &t;
        }
    }
    if (!choice) return std::nullopt;
    const auto& t = *choice;
    // A 128-square baseline can run two CTAs per CU. Widening a square
    // without reducing M tiles also needs headroom for the shorter pipeline.
    const bool widen_square = bm == bn && t.bm == bm && t.bn > bn;
    if (bm == 128 || (widen_square && k < 16 * bk)) {
        if (4 * best > 3 * base) return std::nullopt;
    } else if (widen_square || k < 24 * bk || m > 4 * 256) {
        // On deeper grids the last wave matters less. Require a 10% cost
        // reduction before giving up the resident square's throughput.
        if (10 * best > 9 * base) return std::nullopt;
    } else if (16 * best > 15 * base) {
        return std::nullopt;
    }
    return make_dense_tile(num_sms, k, t.bm, t.bn, bk, t.wm, t.wn, t.stages);
}

// Fill at least 80% of one wave with full N panels. Split the BK256 double
// buffer into four BK128 stages so each CTA can pipeline shorter loads.
inline std::optional<DenseTile> fp8_dense_adaptive_panel(int m, int n, int k, int num_sms) {
    constexpr int bm = 112, bn = 320, bk = 128, stages = 4;
    if (num_sms <= 0 || ceil_div(m, 16) * 16 != bm || n % bn || 5 * (n / bn) < 4 * num_sms || n > num_sms * bn ||
        k < 3840 || k > 8192 || k % 256 || deep_gemm_adaptive::int8_adaptive_override().has_value() ||
        deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, GemmType::Normal))
        return std::nullopt;
    return make_dense_tile(n / bn, k, bm, bn, bk, bm, 16, stages);
}

inline constexpr int kShortPanelWaves = 4;

inline int fp8_panel_occupancy(int bm, int bn, int bk, int wm, int wn, int smem) {
    const auto r = dense_occupancy(bm, bn, bk, wm, wn, smem);
    // Launch bounds round an over-budget CTA up to one. Skip it during selection.
    return r.warps_per_we * r.we_per_cu < r.warps_per_cta ? 0 : r.occ;
}

// Target at least four stages when TSM permits. Extend the pipeline only
// when the K loop has four or more passes through the current stages.
inline int fp8_panel_stages(int k, int bm, int bn, int bk, int occ) {
    if (occ <= 0) return 0;
    const int budget = PpuHwParams::instance().tsm_per_cu / occ;
    const int depth = std::min(budget / ((bm + bn) * bk), std::max(4, ceil_div(k / bk, 4)));
    // A lone CTA exposes its drain. Leave the deeper pipeline to resident peers.
    return occ == 1 ? std::min(depth, 4) : depth;
}

// One to two N waves per M tile. A half-full last BK128
// step can be replaced by complete BK64 steps on the short reduction path.
inline bool fp8_short_panels(int m, int n, int k, int sms) {
    constexpr int bk = deep_gemm_adaptive::BASE_BLOCK_K;
    return sms > 0 && m > 128 &&
           n > 256LL * sms && n <= 2LL * 256 * sms && n % 128 == 0 &&
           k >= 8 * bk && k < 24 * bk && k % (2 * bk) == bk;
}

// BN256 spills each row into another wave. Use 5x3 warps of 48x96
// when each CTA covers at least four full warp rows on average.
inline bool fp8_wide_panels(int m, int n, int k, int sms) {
    if (sms <= 0 || m <= 192 || m > 4 * 240 || n <= 256 * sms || n > 288 * sms || n % 32 ||
        k > 64 * 128 || k % 128)
        return false;
    const int rows = ceil_div(m, 240);
    // Keep the adaptive choice if a smaller 320x192 tile fits in the
    // same wave count by eliminating a row of CTAs.
    if (ceil_div(m, 320) * ceil_div(n, 192) <= rows * sms)
        return false;
    return m > rows * 192 && k >= (rows <= 2 ? 16 : 32) * 128;
}

inline std::optional<DenseTile> fp8_short_panel_tile(int m, int n, int k, int sms) {
    constexpr int bk = deep_gemm_adaptive::BASE_BLOCK_K;
    std::optional<DenseTile> best;
    std::tuple<int64_t, bool, bool, int, int64_t> rank;
    auto consider = [&](int bm, int bn, int wm, int wn) {
        const int smem = std::get<0>(get_smem_config(2, k, bm, bn, bk));
        const int occ = fp8_panel_occupancy(bm, bn, bk, wm, wn, smem);
        const int stages = fp8_panel_stages(k, bm, bn, bk, occ);
        if (stages < 2) return;
        const int64_t tiles = int64_t(ceil_div(m, bm)) * ceil_div(n, bn);
        const auto waves = ceil_div(tiles, int64_t(sms) * occ);
        // On shallow grids favor full stores, a second resident CTA and
        // fewer reads of each A row. On deeper grids minimize total A/B loads.
        const bool shallow = waves <= kShortPanelWaves;
        const auto cost = std::make_tuple(waves, shallow && n % bn != 0, shallow && occ == 1,
                                          shallow ? ceil_div(n, bn) : 0, tiles * (bm + bn));
        if (!best || cost < rank) {
            rank = cost;
            best = make_dense_tile(sms, k, bm, bn, bk, wm, wn, stages);
        }
    };
    // Round the panel to whole warp columns and fit a single M tile
    // on two rows of warps when the resident CTA can cover the row.
    if (m <= 160) consider(160, ceil_div(n, 64 * sms) * 64, 80, 64);
    for (int bn : {256, 128}) {
        for (int rows : {1, 2}) consider(rows * 112, bn, 112, 32);
        consider(2 * 64, bn, 64, 64);
    }
    return best;
}

// Reshape dense M panels when N fills at least 80% of a wave.
// Keep the ordinary compute selector for sparse or oversized grids.
inline std::optional<DenseTile> fp8_full_panel_tile(int m, int n, int k, int sms) {
    constexpr int wm = 112, bm = 2 * wm, bk = 128;
    if (sms <= 0 || m <= 192 || m > 4 * bm || n % 32 ||
        k < 16 * bk || k > 64 * bk || k % bk)
        return std::nullopt;
    const int rows = ceil_div(m, bm);
    if (m <= rows * 192) return std::nullopt;
    auto fills_wave = [&](int width) { return 5LL * n >= 4LL * sms * width && n <= sms * width; };
    auto panel = [&](int x, int y, int stages, int warp_m = 112, int warp_n = 32) {
        return make_dense_tile(sms, k, x, y, bk, warp_m, warp_n, stages);
    };

    // A single M row already fills the wave at BN64 in the merged-row path.
    if (rows > 1 && rows <= sms && fills_wave(64) && n % 128 == 0 && k >= 32 * bk) {
        const int cols = ceil_div(n, sms / rows);
        if (cols <= 128) return panel(bm, 128, 5);
        if (cols <= 160) return panel(bm, 160, 5, 32, 80);
    }

    // Pair M rows with twice the N width. Check the compute cost before
    // using extra CTAs for an unpaired row.
    if (rows > 1 && fills_wave(128) && n % 256 == 0) {
        if (rows % 2 == 0) return panel(bm, 256, k <= 32 * bk ? 3 : 4);
        if (ceil_div(m, 192) * (n / 256) <= ceil_div(rows, 2) * sms) {
            if (auto tile = fp8_dense_compute_tile(m, n, k, sms, 192, 256)) return tile;
            return panel(192, 256, 4, 48, 64);
        }
    }

    // Two rows can trade BN for BM to avoid a third wave. On deeper
    // grids retain a competing compute tile if its wave cost is lower.
    if (fills_wave(256) && k > 32 * bk) {
        if (rows == 2)
            return ceil_div(n, bm) <= sms ? panel(bm, bm, 3) : panel(2 * bm, 128, 3);
        if (rows > 2) {
            if (auto tile = fp8_dense_compute_tile(m, n, k, sms, bm, 256)) return tile;
        }
        return panel(bm, 256, rows == 1 || n % 256 == 0 ? 3 : 4);
    }
    return std::nullopt;
}

// Fit whole warp rows between the square tiles in the base search.
// Restrict the search to full K steps and panels with at least three stages.
inline std::optional<DenseTile> fp8_dense_rounded_panel(int m, int n, int k, int sms) {
    constexpr int bk = 128;
    if (sms <= 0 || m <= 192 || m > 4 * 224 || n <= 0 || n % 32 || k < 3 * bk || k % bk)
        return std::nullopt;
    auto panel = [&](int bm, int bn, int wm, int wn, int step, int stages = 4) -> std::optional<DenseTile> {
        const int depth = std::min(stages, fp8_panel_stages(k, bm, bn, step, 1));
        if (depth < 3) return std::nullopt;
        const auto smem = get_smem_config(depth, k, bm, bn, step);
        if (fp8_panel_occupancy(bm, bn, step, wm, wn, std::get<0>(smem)) <= 0)
            return std::nullopt;
        return DenseTile{sms, bm, bn, step, wm, wn, depth, smem};
    };

    const int cols = ceil_div(n, sms);
    // For short reductions, divide the CU budget among three M rows.
    // Round each panel to whole warp rows and limit the pipeline drain.
    if (m > 2 * 256) {
        if (k > 12 * bk || cols <= 96 || cols > 224) return std::nullopt;
        const int rows = ceil_div(m, 3 * 32) * 32;
        auto compact = [&](int bm, int bn, int wm, int wn) {
            return panel(bm, bn, wm, wn, bk / 2, 3);
        };
        const int columns = sms / 3;
        const bool single = n <= columns * 320;
        const bool paired = n > sms * 192 && n <= columns * 640 && k < 12 * bk;
        if (rows > 256) {
            // Halve BN to keep three M rows, or fit five rows of
            // BN384 into three waves when the grid is wider.
            if (paired && m <= 5 * 160) return compact(160, 384, 80, 48);
            if ((single || paired) && rows == 288) return compact(rows, 160, 96, 32);
            if (n <= (sms / 2) * 256) return compact(224, 256, 112, 32);
            return std::nullopt;
        }
        // Prefer three panels of four aligned warp rows. Otherwise
        // use the smallest two-panel tile that covers M in the same waves.
        if (single || paired) {
            if (rows % (4 * 16) == 0) return compact(rows, 320, rows / 4, 80);
            return m <= 2 * 320 ? compact(320, 256, 80, 64) : compact(336, 224, 48, 112);
        }
        if (cols <= 128) {
            // Preserve the narrower one-wave grid when BN384 suffices.
            if (rows == 192) return std::nullopt;
            if (rows == 256) return compact(rows, 192, 64, 48);
            if (m <= 2 * 320 && n <= (sms / 2) * 256) return compact(320, 256, 80, 64);
            return compact(rows, 384, 112, 48);
        }
        if (cols > 160 && cols <= 192) {
            if (m <= 2 * 320) return compact(320, 192, 80, 48);
            if (k < 12 * bk) return compact(384, 192, 96, 48);
            return std::nullopt;
        }
        if (rows > 224) return std::nullopt;
        if (cols <= 144) {
            if (rows == 192) {
                if (n <= columns * 400) return compact(rows, 400, 64, 80);
                return compact(rows, 224, 48, 112);
            }
            return m <= 2 * 320 ? compact(320, 144, 64, 48) : compact(336, 160, 112, 32);
        }
        if (cols <= 160) return compact(rows, 256, rows / 2, 32);
        return std::nullopt;
    }
    if (k < 8 * bk) return std::nullopt;

    // Split a narrow grid into two rows of 48-row warps. Widen BK if
    // both rows fill most of a wave without growing the 192x128 tile.
    if (m > 256 && m <= 320 && n <= (sms / 2) * 128 && k >= 16 * 256 && k % 256 == 0) {
        const int bm = ceil_div(m, 2 * 48) * 48;
        const int bn = ceil_div(n, (sms / 2) * 32) * 32;
        const int tiles = 2 * ceil_div(n, bn);
        if (bn >= 64 && bm * bn < 192 * 128 && 4 * tiles >= 3 * sms && tiles <= sms)
            return panel(bm, bn, 48, bn == 96 ? 48 : 32, 256);
    }

    // A full BN160 panel fits three warp rows at four stages. Keep
    // the existing half-width grid when BN144 already covers N.
    if (cols > 128 && cols <= 160) {
        if (m <= 224) return panel(224, 160, 32, 80, bk);
        if (m > 256 && (cols > 144 || k < 12 * bk)) {
            const int wm = ceil_div(m, 3 * 16) * 16;
            if (wm <= 112) return panel(3 * wm, 160, wm, 32, wm == 112 && k <= 12 * bk ? bk / 2 : bk);
            if (k < 12 * bk) {
                // Above eight warp rows halve BK to keep four stages.
                if (m <= 8 * 48) return panel(8 * 48, 160, 48, 80, bk);
                return panel(ceil_div(m, 64) * 64, 160, 64, 80, bk / 2);
            }
        }
    }

    // Trim the short-K panel only when it preserves the BN256 wave count.
    const int waves = ceil_div(cols, 256);
    if (k <= 12 * bk && cols > 192 && waves <= kShortPanelWaves) {
        const bool trim = waves <= 2 && cols > waves * 192;
        const bool fits = cols <= waves * 224;
        if (m <= 224 && k >= 10 * bk && trim)
            return panel(224, fits ? 224 : 256, 112, 32, bk);
        if (m > 256 && k < 12 * bk) {
            if (m <= 288) return panel(288, 256, 144, 32, bk);
            if (m <= 320) return panel(320, 256, 80, 64, bk);
            if (trim && fits) {
                if (m <= 8 * 48) return panel(ceil_div(m, 48) * 48, 224, 48, 112, bk / 2);
                if (m <= 2 * 224) return panel(224, 256, 112, 32, waves == 1 ? bk / 2 : bk);
            }
        }
    }
    return std::nullopt;
}

// Narrow grids can leave a large fraction of the last wave idle. Compare the
// padded work per CU only when the replacement fits the same wave budget.
inline std::optional<DenseTile> fp8_narrow_panel(int m, int n, int k, int sms, int bm, int bn) {
    if (sms <= 0 || m <= 2 * 192 || n <= 0 || n % 64 || k % 128) return std::nullopt;
    auto tiles = [&](int x, int y) { return int64_t(ceil_div(m, x)) * ceil_div(n, y); };
    const auto grid = tiles(bm, bn);
    if (grid > 2 * sms) return std::nullopt;

    // When K barely fills the ring, shorten the prologue. Transpose the
    // warp grid if that also saves an M panel without adding a wave.
    if (k >= 3 * 128 && k <= 4 * 128 && bm == 192 && bn == 256) {
        const bool flip = grid <= sms && n % bm == 0 && tiles(bn, bm) <= grid;
        const int x = flip ? bn : bm, y = flip ? bm : bn;
        return make_dense_tile(sms, k, x, y, 64, x / 4, y / 4, 3);
    }
    // Reserve the deeper BK256 candidates for more than four full passes
    // through a four-stage ring. Wider grids use the compute selector.
    if (n >= 2048 || k <= 4 * 4 * 256 || k % 256) return std::nullopt;

    // Preserve the existing balanced eight-warp fallback when it fits.
    if (bn == 256 && bm <= 64 && tiles(2 * bm, 128) <= sms) return std::nullopt;
    const int waves = grid > sms ? 2 : 1;
    auto cost = [](int x, int y) { return x * y + 128 * (x + y); };
    int best = waves * cost(bm, bn);
    std::optional<DenseTile> choice;
    auto consider = [&](int x, int y, int wm, int wn, int bk = 128) {
        // Split a wide CTA only with enough full N columns to form a
        // balanced grid. Otherwise trim MMA work.
        const auto count = tiles(x, y);
        if (n % y || count > waves * sms) return;
        const int candidate_waves = count > sms ? 2 : 1;
        const bool split = bn >= 2 * bm && x > bm && y < bn;
        const int cols = n / y;
        if (candidate_waves < waves) {
            // A square with two resident CTAs can already cover a single N column.
            if (cols == 1 && bm == bn) return;
        } else {
            if (split && (cols + 1) * (cols + 1) <= sms) return;
            const bool transpose = bm > bn && x == bn && y == bm && n % bn == 0 && count <= grid && m > 2 * n;
            if (!split && !transpose && 4 * x * y > 3 * bm * bn) return;
        }
        const int score = candidate_waves * cost(x, y);
        if (score > best || (choice && score == best)) return;
        int stages = fp8_panel_stages(k, x, y, bk, 1);
        if (candidate_waves == 1 && (x == y || x > 256)) stages = std::min(stages, 3);
        if (stages < 3) return;
        const auto smem = get_smem_config(stages, k, x, y, bk);
        if (!fp8_panel_occupancy(x, y, bk, wm, wn, std::get<0>(smem))) return;
        best = score;
        choice = DenseTile{sms, x, y, bk, wm, wn, stages, smem};
    };
    if (waves == 1) {
        consider(96, 64, 32, 32, 256);
        consider(128, 64, 32, 32, 256);
        consider(64, 192, 32, 48);
        consider(192, 96, 48, 32);
        if (bm > bn) consider(128, 192, 32, 48);
        consider(160, 128, 80, 32, 256);
        consider(224, 128, 112, 32);
        consider(256, 128, 64, 64);
    } else {
        consider(320, 192, 80, 48);
    }
    consider(192, 192, 48, 48);
    consider(256, 192, 64, 48);
    return choice;
}

// Compare dense tiles by wave cost. Keep LUT and environment overrides.
inline std::optional<DenseTile> fp8_dense_wave_fit(int m, int n, int k, DenseTile base, int& warp_k) {
    auto& [num_sms, bm, bn, base_bk, base_wm, base_wn, depth, storage] = base;
    const bool merge_rows = m > 192 && m <= 224 && bm == 128 && bn == 128 && base_bk == 128 && depth == 4;
    // Two BN224 CTAs per CU cover one row. For two rows, merge into BM224.
    const bool short_wide = k >= 768 && k <= 1152 && k % 64 == 0 && n > 384LL * num_sms &&
        ((merge_rows && n % 256 == 0 && n <= 512LL * num_sms) ||
         (m <= 128 && k % 128 && n % 128 == 0 && n <= 448LL * num_sms));
    const bool short_decode = m <= 128 && k >= 3 * 256 && k < 2048;
    if (m <= 64 || n % 16 || num_sms <= 0 || deep_gemm_adaptive::int8_adaptive_override().has_value() ||
        deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, GemmType::Normal))
        return std::nullopt;

    if (fp8_short_panels(m, n, k, num_sms)) return fp8_short_panel_tile(m, n, k, num_sms);
    if (auto panel = fp8_dense_rounded_panel(m, n, k, num_sms)) return panel;
    if (auto panel = fp8_narrow_panel(m, n, k, num_sms, bm, bn)) return panel;

    // The base search admits large squares at a full M tile. Use the same
    // choice for the entire last quarter of the tile. A wide panel needs
    // enough K steps and a busy grid to pay for its lower occupancy.
    if (m > 192 && m <= 256 && bm == bn && (bm == 128 || bm == 256) &&
        k >= 128 && k < 2048 && k % 16 == 0 && n > 128LL * num_sms && !short_wide) {
        if (k < 12 * 128 || k % 128) {
            const int cols = ceil_div(n, 256);
            const int capacity = ceil_div(cols, num_sms) * num_sms;
            const int side = k >= 4 * 128 && 4 * cols >= 3 * capacity ? 256 : 128;
            return make_dense_tile(num_sms, k, side, side, base_bk, side / 4, 64, 4);
        }
        // Longer reductions also have rectangular candidates. Give the
        // compute selector the same starting square for the whole band.
        base = make_dense_tile(num_sms, k, 128, 128, 128, 32, 64, 4);
    }
    if (!short_wide && (k % 128 || (!short_decode && k < (m <= 160 ? 4096 : 1536))))
        return std::nullopt;
    if (m > 1024)
        return fp8_dense_compute_tile(m, n, k, num_sms, bm, bn);

    const bool partial_wave = n > 128 * num_sms && n <= 192 * num_sms;
    const bool short_tail = m > 160 && n > 256 * num_sms && n <= 320 * num_sms;
    if (fp8_wide_panels(m, n, k, num_sms))
        return make_dense_tile(num_sms, k, 240, 288, 128, 48, 96, 3);

    if (auto panel = fp8_full_panel_tile(m, n, k, num_sms)) return panel;

    if (short_wide && m <= 128)
        return make_dense_tile(num_sms, k, 128, 224, 64, 32, 112, 5);

    // Merge the two M tiles without adding a wave. Halve BN on narrow
    // grids to keep the CUs busy and use the spare TSM for two more stages.
    if (merge_rows && n % 128 == 0) {
        auto merged = [sms = num_sms, k](int cols, int wm, int wn, int stages, int bk = 128) {
            return make_dense_tile(sms, k, 224, cols, bk, wm, wn, stages);
        };
        // BK64 avoids padding a half-full final K step.
        if (short_wide) return merged(256, 112, 32, 4, k % 128 ? 64 : 128);
        if (k >= 2048 && k <= 8192) {
            if (n > 48LL * num_sms && n <= 64LL * num_sms) return merged(64, 32, 64, 6);
            // A shorter K loop favors smaller warp tiles and a shallower pipeline.
            if (n > 96LL * num_sms && n < 128LL * num_sms)
                return k <= 4 * depth * base_bk ? merged(128, 32, 64, 3) : merged(128, 112, 32, 4);
        }
    }

    // Fit one row of BF16-derived tiles in a wave. Keep 16-column warp
    // groups paired. With no M padding saved, require two pipeline passes.
    if (short_decode) {
        if (!partial_wave || bm != 128 || bn != 128 || base_bk != 128 || depth != 4)
            return std::nullopt;
        auto tile = get_adaptive_configs_int8(m, n, k, num_sms);
        const auto& [sms, tm, tn, tk, wm, wn, stages, smem] = tile;
        const int min_steps = tm == bm ? 2 * stages : (4 * tm <= 3 * bm ? 3 : 4);
        if (tm < m || tn % 32 || ceil_div(n, tn) > num_sms || k % tk || k < min_steps * tk)
            return std::nullopt;
        return tile;
    }

    // Use a more balanced eight-warp tile for better A/B reuse. Avoid
    // a second wave when halving BN or rounding up the M grid.
    if (m > 160 && base_bk == 128 && depth == 3 && bn == 256 && bm <= 64 &&
        int64_t(ceil_div(m, bm)) * ceil_div(n, bn) <= num_sms) {
        const int tm = bm <= 32 ? 64 : 128;
        const int64_t cols = ceil_div(n, 128);
        const int64_t tiles = ceil_div(m, tm) * cols;
        // On narrow grids, splitting N duplicates A loads. Require fewer
        // CTAs to compensate, with at least 1/8 saved for long reductions.
        const int64_t original = int64_t(ceil_div(m, bm)) * ceil_div(n, bn);
        if ((cols + 1) * (cols + 1) <= num_sms &&
            (tiles >= original || (k > 16 * 256 && 8 * tiles > 7 * original)))
            return std::nullopt;
        if (tiles <= num_sms)
            return make_dense_tile(num_sms, k, tm, 128, base_bk, 32, tm / 2, 5);
    }

    // With at most one tile per CU, extra CTA residency cannot hide K latency.
    // Five stages of the largest eligible tile use 200 KiB of the 256 KiB TSM.
    if (m > 160 && base_bk == 128 && depth == 2 && bn == 64 && bm >= 128 && bm <= 256 &&
        int64_t(ceil_div(m, bm)) * ceil_div(n, bn) <= num_sms) {
        depth = 5;
        storage = get_smem_config(depth, k, bm, bn, base_bk, 1);
        return base;
    }

    // A single row of narrow CTAs has too few MN warps to cover K latency.
    // Budget six iterations at the largest FP8 BK after doubling the BF16 tile.
    constexpr int max_bk = 1024;
    if (m <= 160 && n > 16 * num_sms && n <= 96 * num_sms && base_bk == 128 && k >= 6 * max_bk) {
        int wk;
        auto tile = get_adaptive_configs_int8(m, n, k, num_sms, &wk);
        const auto& [sms, tm, tn, bk, wm, wn, stages, smem] = tile;
        // Avoid tall tiles with little A reuse. If M already fits, require
        // at least 25% less padded M work to pay for the K reduction.
        if (wk == bk || k % bk || tm > 4 * tn || (m <= bm && 4 * tm > 3 * bm))
            return std::nullopt;
        // The deepest tile needs at least three quarters of a wave.
        if (bk == max_bk && 4 * ceil_div(n, tn) < 3 * num_sms)
            return std::nullopt;
        warp_k = wk;
        return tile;
    }
    if (m > 512 || (!partial_wave && !short_tail)) {
        auto tile = fp8_dense_compute_tile(m, n, k, num_sms, bm, bn);
        const auto& [sms, tm, tn, tk, wm, wn, stages, smem] = tile ? *tile : base;
        // With one row of BN224 tiles, drop the padded eighth warp row.
        // The remaining 7 x 2 warps keep the same grid and K order.
        if (tm == 256 && tn == 224 && tk == 128 && m > 192 && m <= 224 &&
            n > 192LL * sms && n <= 224LL * sms && n % 128 == 0 && k >= 4096 && k <= 8192)
            return make_dense_tile(sms, k, 224, 224, tk, 32, 112, 3);
        // Trim a 32-row band only when the CTA grid stays unchanged.
        // A 2 x 8 warp grid keeps 16 warps and the original K pipeline.
        // On a single wave, short K loops do not reliably amortize this layout.
        if (m > 160 && tn == 256 && tk == 128 && (tm == 256 || tm == 320) &&
            ceil_div(m, tm - 32) == ceil_div(m, tm) &&
            (k > 4 * stages * tk || int64_t(ceil_div(m, tm)) * ceil_div(n, tn) > sms)) {
            const int rows = tm - 32;
            return make_dense_tile(sms, k, rows, tn, tk, rows / 2, 32, stages);
        }
        return tile;
    }
    auto tile = get_adaptive_configs_int8(m, n, k, num_sms);
    const auto& [sms, tm, tn, tk, wm, wn, stages, smem] = tile;
    // Trade one MMA row for a column to fit the last N tiles in one wave.
    // Halve BK and split it across two warps, keeping four stages in 256 KiB.
    if (bm == 128 && bn == 128 && base_bk == 128 && depth == 4 &&
        tm == bm - 16 && tn == bn + 16 && wm == tm && wn == 16 &&
        tk == 512 && stages == 2 && k >= 12 * tk && k % tk == 0 &&
        m <= tm && ceil_div(n, tn) <= num_sms) {
        warp_k = 128;
        return DenseTile{sms, tm, tn, 256, wm, wn, 4, smem};
    }
    // A two-stage pipeline needs enough K iterations and a measurable
    // reduction in padded work (at least 1/16) to offset lower residency.
    if (k < 12 * tk || (stages == 2 && 16 * tm * tn > 15 * bm * bn))
        return std::nullopt;
    // Rotating equal-area tiles only pays off if it eliminates a wave.
    auto waves = [m, n, sms = num_sms](int x, int y) { return dense_wave_count(m, n, 1, sms, x, y, 1); };
    if (tm * tn == bm * bn && waves(tm, tn) >= waves(bm, bn))
        return std::nullopt;
    return tile;
}

std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>
get_best_configs(int m, int n, int k, int num_groups, int num_sms,
                 GemmType gemm_type = GemmType::Normal, int max_block_n = 256,
                 std::optional<deep_gemm_lut::RuntimeLutKind> runtime_lut_kind = std::nullopt,
                 bool* from_runtime_lut = nullptr, std::optional<int> fixed_block_n = std::nullopt,
                 const std::vector<int>* allowed_block_ms = nullptr, int min_block_n = 0) {
    TORCH_CHECK(!fixed_block_n ||
        (is_ppu1v5_device() && gemm_type == GemmType::MGroupedNoPad &&
         *fixed_block_n >= 32 && *fixed_block_n <= max_block_n &&
         (*fixed_block_n & (*fixed_block_n - 1)) == 0 && n % *fixed_block_n == 0),
        "fixed_block_n requires PPU1.5 GroupedNoPad, a power-of-two tile in [32, max_block_n] dividing N");
    TORCH_CHECK(!allowed_block_ms || (is_ppu1v5_device() && gemm_type == GemmType::MGroupedNoPad &&
                    !allowed_block_ms->empty()), "M tile constraints require PPU1.5 GroupedNoPad");
    const auto allowed = [&](int bm) {
        return !allowed_block_ms || std::find(allowed_block_ms->begin(), allowed_block_ms->end(), bm) != allowed_block_ms->end();
    };
    if (from_runtime_lut) *from_runtime_lut = false;
    std::optional<deep_gemm_int8_lut::Tile> lut_result;
    if (runtime_lut_kind.has_value()) {
        lut_result = deep_gemm_lut::get_runtime_config(m, n, k, num_groups, gemm_type, *runtime_lut_kind);
        if (lut_result && (!allowed(std::get<0>(*lut_result)) ||
                           (fixed_block_n && std::get<1>(*lut_result) != *fixed_block_n)))
            lut_result.reset();
        if (from_runtime_lut) *from_runtime_lut = lut_result.has_value();
    }
    if (!lut_result.has_value()) {
        lut_result = deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, gemm_type);
        if (lut_result && (!allowed(std::get<0>(*lut_result)) ||
                           (fixed_block_n && std::get<1>(*lut_result) != *fixed_block_n)))
            lut_result.reset();
    }
    if (lut_result.has_value()) {
        int best_block_m, best_block_n, best_block_k, best_warp_m, best_warp_n, best_stages;
        std::tie(best_block_m, best_block_n, best_block_k,
                 best_warp_m, best_warp_n, best_stages) = lut_result.value();
        auto best_smem_config = get_smem_config(best_stages, k,
                                                best_block_m, best_block_n,
                                                best_block_k, 1);
        return std::make_tuple(num_sms, best_block_m, best_block_n, best_block_k,
                               best_warp_m, best_warp_n, best_stages, best_smem_config);
    }
    // Adaptive tile selection for DenseGemm (INT8). warp_k/dense_s2_opt are injected in the dense
    // impl; here we only apply the adaptive tile choice (incl. bk *= 2) and return the 8-tuple.
    if (gemm_type == GemmType::Normal && is_ppu1v5_device() &&
        deep_gemm_adaptive::int8_adaptive_enabled(m, n, k)) {
        return get_adaptive_configs_int8(m, n, k, num_sms);
    }
    if (is_ppu1v5_device()) {
        return get_best_configs_ppu1v5(m, n, k, num_groups, num_sms, gemm_type, max_block_n, fixed_block_n, allowed_block_ms);
    }
    // The PPU0010 MegaMoE caller's min_block_n also constrains the heuristic below.
    // FIXME: block m can add 16, and blockM/N could be 512, and 48, 96 blockM.
    std::vector<int> block_ms;
    if (gemm_type != GemmType::MGroupedContiguous) {
        if (k > 384) {
            block_ms = {256, 128, 64, 32, 16};
        } else {
            block_ms = {64, 32, 16};
        }
    } else {
        block_ms = {heuristics_runtime->get_mk_alignment_for_contiguous_layout()};
    }

    // block_ns = (256, 128, 64, 32)
    assert(max_block_n > 0 && (max_block_n & (max_block_n - 1)) == 0);

    std::vector<int> block_ns;
    int bit_length = 0;
    int temp_n = max_block_n;
    while (temp_n > 0) {
        bit_length++;
        temp_n >>= 1;
    }

    int start = (k > 384) ? (bit_length - 1) : (bit_length - 2);
    // MegaMoE PPU0010 Stage2 requires a wider scatter tile; other callers keep the native candidates.
    for (int x = start; x > 4 && (1 << x) >= min_block_n; --x) {
        block_ns.push_back(1 << x);
    }

    auto fix_wave_saturate = [num_sms](int x) -> int {
        return (x == 0) ? num_sms : x;
    };

    auto get_num_waves = [m, n, num_groups, num_sms](int bm, int bn) -> int {
        if (bm == 0)
            return 0;
        return ceil_div(ceil_div(m, bm) * ceil_div(n, bn) * num_groups, num_sms);
    };

    auto get_last_wave_util = [m, n, num_groups, num_sms, fix_wave_saturate](int bm, int bn) -> int {
        int waves = ceil_div(m, bm) * ceil_div(n, bn) * num_groups;
        return fix_wave_saturate(waves % num_sms);
    };

    auto get_block_utils = [](int dim, int block_dim) -> double {
        if (block_dim == 0)
            return 0.0;
        if (dim % block_dim != 0) {
            int num_blocks = (dim + block_dim - 1) / block_dim;
            return (static_cast<double>(dim) / block_dim) / num_blocks;
        }
        return 1.0;
    };

    auto get_block_ai = [](int block_m, int block_n) -> double {
        return static_cast<double>(block_m * block_n) / (block_m + block_n);
    };

    // Decide block sizes by waves
    int best_block_m = 0, best_block_n = 0;
    int min_n_threshold = gemm_type == GemmType::Normal ? 1 : 32;

    for (int block_m : block_ms) {
        // NOTES:
        // for PPU1.0: the block sizes can not be too large, so at least one dim less than 128
        // for PPU1.5: the tile 256x256 is good for many compute bound case

        std::vector<int> block_ns_after_filter;
        if (is_ppu1v5_device() && ((m >= 128 && k > 2048) || m >= 256)) {
            // block_ns_after_filter = filter(lambda bn: (bn != n and n >= min_n_threshold) and not (block_m == 16 and
            // bn <= 32), block_ns)
            for (int bn : block_ns) {
                if ((bn != n && n >= min_n_threshold) && !(block_m == 16 && bn <= 32)) {
                    block_ns_after_filter.push_back(bn);
                }
            }
        } else {
            // block_ns_after_filter = filter(lambda bn: ((block_m <= 128 or bn <= 128) and (bn != n and n >=
            // min_n_threshold) and not (block_m == 16 and bn <= 32)), block_ns)
            for (int bn : block_ns) {
                if ((block_m <= 128 || bn <= 128) && (bn != n && n >= min_n_threshold) &&
                    !(block_m == 16 && bn <= 32)) {
                    block_ns_after_filter.push_back(bn);
                }
            }
        }

        for (int block_n : block_ns_after_filter) {
            bool success = false;
            int num_waves = get_num_waves(block_m, block_n);
            int best_num_waves = (best_block_m == 0) ? 0 : get_num_waves(best_block_m, best_block_n);

            double num_utils = get_block_utils(m, block_m) * get_block_utils(n, block_n);
            double best_num_utils =
                (best_block_m == 0) ? 0.0 : get_block_utils(m, best_block_m) * get_block_utils(n, best_block_n);

            int num_occ = get_smem_occ(block_m, block_n, 128, 2);
            int best_num_occ = (best_block_m == 0) ? 0 : get_smem_occ(best_block_m, best_block_n, 128, 2);

            if (best_block_m == 0 || best_block_n == 0) {
                success = true;
            } else if (m < 512 || n < 512) {
                // if single group block is small, balance wave, utils and occ
                double occ_wave = static_cast<double>(num_waves) / num_occ;
                double best_occ_wave = static_cast<double>(best_num_waves) / best_num_occ;
                double ai_util = get_block_ai(block_m, block_n);
                double best_ai_util = get_block_ai(best_block_m, best_block_n);

                bool valid_occ = (static_cast<double>(num_occ) / best_num_occ) >= 1;
                bool valid_wave = (occ_wave / best_occ_wave) <= 1;
                bool valid_util = (num_utils / best_num_utils) >= 1;
                bool valid_ai = (ai_util / best_ai_util) >= 1;

                int valid_count =
                    (valid_wave ? 1 : 0) + (valid_util ? 1 : 0) + (valid_occ ? 1 : 0) + (valid_ai ? 1 : 0);
                success = valid_count >= 3;
            } else if (num_waves < best_num_waves) {
                success = true;
            } else if (num_waves == best_num_waves) {
                // Check last wave utilization
                int util = get_last_wave_util(block_m, block_n);
                int best_util = get_last_wave_util(best_block_m, best_block_n);
                success = util > best_util;

                if (util == best_util) {
                    // Case 1: same `block_m`, smaller `block_n` (wasted)
                    success |= (block_m == best_block_m && block_n < best_block_n);
                    // Case 2: same `block_n`, smaller `block_m` (wasted)
                    success |= (block_n == best_block_n && block_m < best_block_m);
                    // Case 3: different for both `block_m` and `block_n`, `block_n` larger is better
                    success |= (block_m != best_block_m && block_n > best_block_n);
                }
            }

            if (success) {
                best_block_m = block_m;
                best_block_n = block_n;
            }
        }
    }

    if (is_ppu1v5_device() && (m >= 96 && m < 128 && n > 2048 && k > 2048 && num_groups >= 8)) {
        best_block_m = 192;
        best_block_n = 256;
    }

    // small m hbm bound or latency bound, wave is not useful, for better occ for 810e hbm bound, use smallest blockN
    // for m16
    if (m < 6 && n < 512) {
        best_block_m = 16;
        best_block_n = std::max(64, min_block_n);
    }

    if ((best_block_m - 10 <= m && m <= best_block_m) && best_block_m == 16 && k > 384) {
        best_block_m = best_block_m * 2;
    }

    assert(best_block_m != 0 && best_block_n != 0);

    // Always pick the longest one
    // NOTES: for double B scales, the best number of stages may be reduced
    int best_num_stages = 0;
    std::tuple<int, int, int> best_smem_config;
    const int ppu_capacity = 262144;

    if (!is_ppu1v5_device() && 64 < m && m < 128) {
        best_block_m = 64;
    }

    int block_k = 128;
    if (k <= 256) {
        block_k = 64;
    }
    if (k >= 4096 && (best_block_m <= 32 && best_block_n <= 128)) {
        block_k = 256;
    }

    std::vector<int> stage_candidates;
    int max_stages = k / block_k;
    if (8 <= max_stages)
        stage_candidates.push_back(8);
    if (7 <= max_stages)
        stage_candidates.push_back(7);
    if (6 <= max_stages)
        stage_candidates.push_back(6);
    if (5 <= max_stages)
        stage_candidates.push_back(5);
    if (4 <= max_stages)
        stage_candidates.push_back(4);
    if (3 <= max_stages)
        stage_candidates.push_back(3);
    if (2 <= max_stages)
        stage_candidates.push_back(2);

    // Recompute the minimal number of SMs required
    // NOTES: less L2 cache usage and less GPU frequency drop
    int num_waves = get_num_waves(best_block_m, best_block_n);
    int num_min_sms;
    num_min_sms = num_sms;

    assert(num_min_sms <= num_sms);

    int warp_m = best_block_m / 2;
    int warp_n = best_block_n / 2;

    if (best_block_m > 128 && best_block_n == 256) {
        warp_m = best_block_m / 4;
        warp_n = best_block_n / 4;
    } else if (best_block_m == 32 && best_block_n >= 64) {
        warp_m = (k > 256) ? best_block_m / 2 : 32;
        warp_n = (best_block_n <= 128) ? best_block_n / 4 : best_block_n / 8;
    } else if (best_block_n == 32 && n <= 128 && best_block_m >= 64) {
        warp_m = best_block_m / 4;
        warp_n = 32;
    } else if ((best_block_m == 128) || ((best_block_m == 256) && best_block_n >= 32)) {
        warp_m = 64;
        warp_n = (best_block_n <= 128) ? best_block_n / 2 : best_block_n / 4;
    } else if (best_block_m == 16) {
        warp_m = 16;
        best_block_n = (n <= 512) ? std::max(64, min_block_n) : best_block_n;
        warp_n = (best_block_n <= 128) ? best_block_n / 4 : best_block_n / 8;
    } else if (best_block_n == 128 || best_block_n == 256) {
        warp_m = (best_block_m != 32) ? best_block_m / 2 : best_block_m;
        warp_n = best_block_n / 4;
    }

    if (stage_candidates.empty() || (128 % best_block_n != 0 && 128 / gcd(128, best_block_n) <= 4) ||
        best_block_m == 16 || best_block_m == 32) {
        stage_candidates = {3, 2};
    }

    if (best_block_m == 64 && best_block_n == 128) {
        stage_candidates = {3, 2};
    }

    if (best_block_m > 128 && best_block_n == 256) {
        stage_candidates = {4};
    }

    int best_occ = 0;
    for (int num_stages : stage_candidates) {
        best_smem_config = get_smem_config(num_stages, k, best_block_m, best_block_n, block_k, 1);
        if (std::get<0>(best_smem_config) <= ppu_capacity) {
            int occ = ppu_capacity / std::get<0>(best_smem_config);
            if (k < 512 || ((best_block_m > 64 && best_block_n >= 64) && occ >= best_occ)) {
                best_num_stages = num_stages;
                best_occ = occ;
            } else {
                best_num_stages = num_stages;
                break;
            }
        }
    }

    assert(best_num_stages != 0);
    return std::make_tuple(std::min(num_min_sms, num_sms), best_block_m, best_block_n, block_k, warp_m, warp_n,
                           best_num_stages, best_smem_config);
}

} // namespace deep_gemm_int8

namespace deep_gemm {

// 10-element internal working config: adds warp_k and dense_s2_opt (never exposed via pybind).
using WorkConfigTuple = std::tuple<int, int, int, int, int, int, int, int, bool, std::tuple<int, int, int>>;

// Standalone Dense (including TP1 RS) avoids the BM256 -> BM128 promotion
// penalty on M890P. Cancellation-heavy dots can lose accuracy.
inline bool dense_fp8_promotion_enabled() {
    static const bool enabled = get_env<std::string>("DG_FP8_CHANNELWISE_PROMOTION") == "1";
    return enabled;
}

// Multi-rank collectives still require the original long-K policy.
inline constexpr bool fp8_dense_needs_promotion(int k) { return k > 4096; }

inline bool use_dense_fp8_promotion(int k) {
    return dense_fp8_promotion_enabled() && fp8_dense_needs_promotion(k);
}

// These scheduling rules target long reductions regardless of accumulator precision.
inline constexpr bool fp8_dense_long_k(int k) { return k > 4096; }

// Reuse each 256-column B panel across a group of 16 M tiles.
// The caller excludes rotated tiles. Keep the default for small grids.
inline bool prefer_fp8_b_reuse(int m, int n, int k) {
    return m >= 16 * 128 && n % 16 == 0 && fp8_dense_long_k(k) && k % 512 == 0;
}

// One wave balanced over three FP8 B panels, including the shared A rows.
inline int64_t fp8_panel_wave_bytes(int k, int sms) {
    return (int64_t(ceil_div(sms, 3)) * 128 + 3 * 256) * k;
}

// Use the selected layout for store decisions. A three-stage pipeline
// benefits from vector stores on N tails or when there is a second wave.
inline bool prefer_fp8_panel_store(int m, int n, int k, int sms, int bm, int bn, int stages) {
    if (deep_gemm_int8::fp8_short_panels(m, n, k, sms)) return true;
    if (deep_gemm_int8::fp8_wide_panels(m, n, k, sms)) return m > bm;
    if (sms <= 0 || m > 4 * 224 || m <= ceil_div(m, 224) * 192 || bm < 192 || bn < 128 || n % 32 || k % 128 ||
        k < 16 * 128 || k > 64 * 128) return false;
    const int64_t tiles = int64_t(ceil_div(m, bm)) * ceil_div(n, bn);
    if (tiles > 2 * sms) return false;
    if (stages == 3) return tiles > sms || n % bn != 0;
    // Keep the same schedule for full and partial tiles in each M row.
    return stages == 4 && m > bm;
}

// A two-stage pipeline carries one A/B pair into the next N tile.
// On the aligned-N specialization, prefetch spills with 192 FP32 accumulators per lane.
inline bool prefer_fp8_s2_prefetch(int n, int k, int bn, int wm, int wn) {
    return k >= 1024 && k <= 2048 && (n % bn != 0 || wm * wn < 192 * 32);
}

// Three stages carry two A/B pairs into the next N tile. Amortize
// the handoff over a mostly full second wave of single-resident CTAs.
inline bool prefer_fp8_s3_prefetch(int n, int k, int sms, int bm, int bn, int wn) {
    return k >= 1024 && k <= 2048 && wn == 32 && bm > 96 && bm <= 128 &&
           3LL * (bm + bn) * 128 > (128 << 10) &&
           2LL * n > 3LL * sms * bn && n <= 2LL * sms * bn;
}

// For a predicated N tail, two rows of 12 warps fill all eight warp engines.
// Keep the aligned epilogue and shorter grids on the unpadded M tile.
inline bool apply_fp8_s2_two_rows(int m, int n, int k, int sms, int& bm, int bn, int& wm, int wn) {
    if (m > bm || bm != wm || wm != 112 || wn != 48 || bn != 12 * wn || sms <= 0 ||
        n <= 2LL * sms * bn || n > 3LL * sms * bn || n % bn == 0 || n % 16 || k % 128 ||
        !prefer_fp8_s2_prefetch(n, k, bn, wm, wn))
        return false;
    bm = 128;
    wm = 64;
    return true;
}

// Within the prefetch path, align three groups to a wave when two waves
// would exceed the 32 MiB reuse budget. Otherwise retain G16.
inline bool prefer_fp8_streamed_groups(int k, int sms) {
    return sms > 0 && sms % 3 == 0 && sms / 3 < 16 && fp8_panel_wave_bytes(k, sms) > (16 << 20);
}

// Short grids may not amortize the extra scheduling and staging of the next tile.
inline bool fp8_has_prefetch_waves(int64_t tiles, int stages, int sms) {
    return tiles > 3LL * stages * sms;
}

// G16 clamps to the actual M rows. Estimate one wave of A rows and
// streamed B panels before prefetching across a wide, single-group grid.
inline bool prefer_fp8_single_m_group(int m, int n, int k, int sms, int64_t tiles, int stages) {
    if (m <= 4 * 128 || m >= 16 * 128 || sms <= 0 || n % 16 || !fp8_dense_long_k(k) ||
        k % 512 || !fp8_has_prefetch_waves(tiles, stages, sms))
        return false;
    const int rows = ceil_div(m, 128);
    return (128LL * rows + 256LL * ceil_div(sms, rows)) * k <= (32 << 20);
}

// One full M group suffices when the wave fits the LLC budget. Larger
// working sets need balanced groups and either a tall or a long grid.
inline bool prefer_fp8_panel_prefetch(int m, int k, int sms, int64_t tiles, int stages) {
    if (sms <= 0 || m < 16 * 128)
        return false;
    if (fp8_panel_wave_bytes(k, sms) <= (32 << 20))
        return true;
    return prefer_fp8_streamed_groups(k, sms) && (m >= 3 * 16 * 128 || fp8_has_prefetch_waves(tiles, stages, sms));
}

// The scheduler clamps its 16-row group to the three actual rows. Keep a
// complete wave of A and B panels within the 32 MiB LLC reuse budget.
inline bool prefer_fp8_three_rows(int m, int n, int k, int sms, int bm, int bn) {
    return sms > 0 && sms % 3 == 0 && ceil_div(m, bm) == 3 && n > int64_t(sms) * 256 &&
           n % 16 == 0 && fp8_dense_long_k(k) && k % 512 == 0 &&
           (3LL * bm + int64_t(sms / 3) * bn) * k <= (32 << 20);
}

// With sms divisible by three, 3 rows of BN192 cover as many columns
// per full wave as 4 rows of BN256 without rounding up another wave.
inline bool prefer_fp8_compact_three_rows(int m, int n, int k, int sms) {
    return m > 3 * 128 && prefer_fp8_three_rows(m, n, k, sms, 160, 192);
}

// Compact tiles keep 15 warps and four BK128 stages. Prefer fewer waves,
// or fewer M tiles at the same wave count.
inline int compact_fp8_block_m(int m, int n, int k, int sms, int bm, int bn) {
    if (m <= 128 || m > 2 * 192 || sms <= 0 || !fp8_dense_long_k(k) || k % 128 || n % 16)
        return 0;
    // For a tail of 1-3 BK128 steps, compact only rotated grids with
    // multiple M tiles. Leave a single row to trim_tall_fp8_tile.
    if (k % 512 && (bm != 256 || m <= bm))
        return 0;
    const int rows = ceil_div(m, 192);
    const int tm = m <= rows * 160 ? 160 : 192;
    const int tn = tm == 160 ? 192 : 160;
    const int old_rows = ceil_div(m, bm);
    const auto waves = [=](int tiles_m, int tile_n) {
        return (int64_t(tiles_m) * ceil_div(n, tile_n) + sms - 1) / sms;
    };
    const auto before = waves(old_rows, bn);
    const auto after = waves(rows, tn);
    if (after > before || (after == before && rows >= old_rows))
        return 0;
    // Three 96-row tiles can use BN320 without reloading a B panel.
    if (old_rows == 3 && tm == 160 && prefer_fp8_three_rows(m, n, k, sms, 96, 320) && waves(3, 320) < after)
        return 96;
    return tm;
}

// The 128x256 and 256x128 orientations both use 16 warps and 192 KiB.
// With multiple M tiles the taller layout loses on large streamed B matrices.
inline bool prefer_tall_fp8_tile(int m, int n, int k, int sms) {
    // The final one to three BK128 tiles drain in the existing tile loop.
    // Only extend rotated grids in the transition range.
    if (m <= 128 || !fp8_dense_long_k(k) || k % 128 || n % 16 || sms <= 0)
        return false;
    if (k % 512 ? m >= 512 : m <= 160)
        return false;
    if (m > 256 && int64_t(n) * k > (64LL << 20))
        return false;
    const auto current = deep_gemm_int8::dense_wave_count(m, n, 1, sms, 128, 256, 1);
    return current > 1 && deep_gemm_int8::dense_wave_count(m, n, 1, sms, 256, 128, 1) <= current;
}

// For a grid eligible for rotation, keep the wide tile if three B panels
// can share a full wave without adding more than 1/8 extra waves.
inline bool prefer_fp8_three_panels(int m, int n, int k, int sms) {
    if (m < 3 * 16 * 128 || k % 512 || sms <= 0 || sms % 3)
        return false;
    // Keep full BN128 waves. An odd tail smaller than one panel group
    // leaves too few columns to amortize padding to BN256.
    const int columns = ceil_div(n, 128);
    const int tail = columns % sms;
    if (tail == 0 || (columns % 2 && tail < sms / 3))
        return false;
    const auto tall = deep_gemm_int8::dense_wave_count(m, n, 1, sms, 256, 128, 1);
    return tall > 2 && 8 * deep_gemm_int8::dense_wave_count(m, n, 1, sms, 128, 256, 1) <= 9 * tall;
}

// Refine a rotated 256x128 tile after compact selection. Prefer one wave,
// then fill two waves with narrower N tiles. Otherwise trim M without
// adding another pass over B.
inline std::pair<int, int> trim_tall_fp8_tile(int m, int n, int sms) {
    if (m >= 2 * 256 || sms <= 0)
        return {};
    const int rows = ceil_div(m, 256);
    const int tiles = rows * ceil_div(n, 128);
    if (tiles > sms && tiles <= 2 * sms) {
        if (ceil_div(m, 192) * ceil_div(n, 192) <= sms)
            return {192, 192};
        if (rows * ceil_div(n, 96) <= 2 * sms)
            return {m <= 224 ? 224 : 256, 96};
    }
    return ceil_div(m, 192) == rows ? std::pair{192, 128} : std::pair{0, 0};
}

// Two M tiles require two CTAs per N block. Widen only to remove a wave.
inline bool prefer_two_row_fp8_square(int m, int n, int sms, int bm, int bn) {
    if (bm != 192 || (bn != 128 && bn != 160) || ceil_div(m, bm) != 2 || sms <= 0)
        return false;
    const auto waves = [=](int tile_n) { return (2LL * ceil_div(n, tile_n) + sms - 1) / sms; };
    return waves(bm) < waves(bn);
}

// The 15-warp 240x144 grid costs more per wave. Require at least 1/8
// fewer waves than the current four-row or rotated two-row grid.
inline bool prefer_fp8_two_row_fit(int m, int n, int k, int sms, int bm, int bn) {
    if (m <= 3 * 128 || m > 2 * 240 || sms <= 0 || !fp8_dense_long_k(k) || k % 512 || n % 16)
        return false;
    if (!((bm == 128 && bn == 256) || (bm == 256 && bn == 128)))
        return false;
    const auto waves = [=](int rows, int cols) {
        return (int64_t(rows) * ceil_div(n, cols) + sms - 1) / sms;
    };
    return 8 * waves(2, 144) <= 7 * waves(ceil_div(m, bm), bn);
}

// The additional FP32 accumulator makes wide warp tiles spill on PPU0015.
inline constexpr int kFp8PromotionMaxWarpArea = 2048;

// Apply only to automatic FP8 selection; caller configs and runtime LUTs win.
template <typename Config>
inline Config constrain_fp8_promotion_config(Config config, int k, int m, int n) {
    const auto refine = [k](Config candidate) {
        auto& [sms, bm, bn, bk, wm, wn, stages, smem] = candidate;
        if (fp8_dense_needs_promotion(k) && wm * wn > kFp8PromotionMaxWarpArea) {
            bm = std::min(bm, 128);
            wm = bm % 32 == 0 ? 32 : 16;
            smem = deep_gemm_int8::get_smem_config(stages, k, bm, bn, bk, 1);
        }
        return candidate;
    };
    config = refine(config);
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    if ((bm / wm) * (bn / wn) > deep_gemm_adaptive::MAX_WARPS_PER_BLOCK) {
        // Reducing WM for FP32 promotion can invalidate an adaptive warp
        // grid. Reuse the ordinary dense selector for this automatic call.
        config = refine(deep_gemm_int8::get_best_configs_dense_ppu1v5(m, n, k, 1, get_num_sms()));
    }
    TORCH_CHECK((std::get<1>(config) / std::get<4>(config)) *
                (std::get<2>(config) / std::get<5>(config)) <= deep_gemm_adaptive::MAX_WARPS_PER_BLOCK,
                "automatic FP8 promotion tile exceeds the CTA thread limit");
    return config;
}

} // namespace deep_gemm

namespace deep_gemm_int8 {

// DenseTailKernel splits M in the last wave. Each part still loads all of B.
inline bool prefer_fp8_split_square(int m, int n, int k, const DenseTile& base, const DenseTile& panel) {
    const auto& [sms, bm, bn, bk, wm, wn, stages, storage] = base;
    const auto& [psms, x, y, z, pw, ph, depth, pstorage] = panel;
    if (bm != 256 || bn != 256 || bk != 128 || wm != 64 || wn != 64 || stages != 4 ||
        m <= bm || n % bn || k < 512 || sms <= 0 || psms != sms || z != bk ||
        use_dense_fp8_promotion(k))
        return false;
    const int64_t tiles = int64_t(ceil_div(m, bm)) * (n / bn);
    const auto rem = tiles % sms;
    if (!rem || 2 * rem > sms) return false;
    const int split = 4 * rem <= sms ? 4 : 2;
    const auto rows = (tiles / sms) * bm + bm / split;
    const auto waves = ceil_div(int64_t(ceil_div(m, x)) * ceil_div(n, y), int64_t(sms));
    // A narrower N tile can add a partial column. On equal MMA work,
    // keep it while A and one B panel per wave fit half the 32 MiB LLC.
    if (x == bm && y < bn && n % y) {
        const auto columns = waves * y;
        const auto split_columns = rows * bn / bm;
        return columns > split_columns ||
               (columns == split_columns && (m + waves * bn) * k > (16LL << 20));
    }
    if (depth >= stages || x * y <= bm * bn) return false;
    // On equal peak MMA work, avoid a partial N tile on short reductions
    // when the last M tile is more than half full.
    if (x == bm) {
        if (waves * x * y > rows * bn) return true;
        if (waves * x * y == rows * bn && n % y && k <= 24 * bk && (m - 1) % bm >= bm / 2)
            return true;
    }
    return waves * (x * y + bk * (x + y)) > rows * (bn + bk) + (tiles / sms + 1) * bk * bn;
}

inline bool refine_fp8_dense_panel(int m, int n, int k, int num_sms, bool adaptive, DenseTile& tile, int& warp_k) {
    const auto panel = adaptive ? fp8_dense_adaptive_panel(m, n, k, num_sms)
                                : fp8_dense_wave_fit(m, n, k, tile, warp_k);
    if (!panel) return false;
    if (!warp_k) {
        const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = *panel;
        if (!fp8_panel_occupancy(bm, bn, bk, wm, wn, std::get<0>(smem)) ||
            prefer_fp8_split_square(m, n, k, tile, *panel)) return false;
    }
    tile = *panel;
    return true;
}

} // namespace deep_gemm_int8
