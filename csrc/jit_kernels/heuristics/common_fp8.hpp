#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <tuple>

#include "../../utils/math.hpp"
#include "../../utils/layout.hpp"
#include "../../utils/system.hpp"
#include "../../utils/utils.hpp"
#include "runtime.hpp"
#include "gemm_fp8_lut.hpp"
#include "runtime_lut.hpp"

using namespace deep_gemm;
namespace deep_gemm_fp8_common {

struct MulticastConfig {
    int num_multicast;
    bool is_multicast_on_a;

    MulticastConfig(const int& num_multicast, const bool& is_multicast_on_a)
        : num_multicast(num_multicast), is_multicast_on_a(is_multicast_on_a) {
        DG_HOST_ASSERT(1 <= num_multicast and num_multicast <= 2);
    }
};

struct SharedMemoryConfig {
    int smem_size;
    int swizzle_a_mode;
    int swizzle_b_mode;
    int swizzle_cd_mode;
};

struct ThreadConfig {
    int num_threads;

    int num_tma_threads;
    int num_math_threads;

    int num_non_epilogue_threads;
    int num_epilogue_threads;

    static ThreadConfig with_tma_math_threads(const int& num_tma_threads, const int& num_math_threads) {
        auto config = ThreadConfig();
        config.num_threads = num_tma_threads + num_math_threads;
        config.num_tma_threads = num_tma_threads;
        config.num_math_threads = num_math_threads;
        return config;
    }

};

static bool is_multicast_legal(const int& shape_dim, const int& block_dim, const int& num_multicast, const int& num_sms,
                               const bool& require_divisible) {
    const bool& divisible = ceil_div(shape_dim, block_dim) % num_multicast == 0 or not require_divisible;
    return divisible and num_sms % num_multicast == 0;
}

template <typename size_type_t>
static int get_swizzle_mode(const int& block_size, const size_type_t& elem_size) {
    // `> 0` means interleaving
    // 16B actually means non-swizzling (but interleaving)
    for (const int& mode : {128, 64, 32, 16}) {
        if ((block_size * static_cast<int>(elem_size)) % mode == 0)
            return mode;
    }
    DG_HOST_UNREACHABLE("Unreachable");
}

std::tuple<int, int, int> get_smem_config(int num_stages, int k, int block_m, int block_n, int block_k = 128) {
    // Try swizzle first, as it does not waste shared memory
    int swizzle_mode = 128;
    int block_n_padding = 0;
    const int smem_operands = num_stages * (block_m + block_n) * block_k;
    const int scale_k = ceil_div(block_k, 128);
    const int smem_scales_a = num_stages * block_m * scale_k * sizeof(float);
    const int smem_scales_b = num_stages * ceil_div(block_n, 128) * scale_k * sizeof(float);
    // Match ACTLIZE's compact physical scale layouts. SFA and SFB each
    // start on a 128-byte boundary, as does the end of SharedStorage.
    // DefaultEpilogueNoTsm does not need a separate BF16 output tile.
    const int smem_size = ceil_div(smem_operands, 128) * 128 +
                          ceil_div(smem_scales_a, 128) * 128 +
                          ceil_div(smem_scales_b, 128) * 128;
    // Swizzle and padding are not compatible
    assert((swizzle_mode > 0) + (block_n_padding > 0) <= 1);
    return std::make_tuple(smem_size, swizzle_mode, block_n_padding);
}

int get_smem_occ(int block_m, int block_n, int block_k, int num_stages) {
    if (block_m == 0) { // Assuming 0 represents None in this context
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

using ConfigResult = std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>;
ConfigResult get_best_configs_dense(int m, int n, int k, int num_groups, int num_sms) {
    std::vector<int> block_ms = {256, 192, 128, 64};
    std::vector<int> block_ns = {256, 128, 64};

    auto fix_wave_saturate = [num_sms](int x) -> int {
        return x == 0 ? num_sms : x;
    };

    auto get_num_waves = [m, n, num_groups, num_sms](int bm, int bn) -> int {
        if (bm == 0)
            return 0;
        return ceil_div(ceil_div(m, bm) * ceil_div(n, bn) * num_groups, num_sms);
    };

    auto get_last_wave_util = [m, n, num_groups, num_sms, fix_wave_saturate](int bm, int bn) -> int {
        return fix_wave_saturate((ceil_div(m, bm) * ceil_div(n, bn) * num_groups) % num_sms);
    };

    auto get_block_utils = [](int dim, int bm) -> double {
        if (bm == 0)
            return 0.0;
        if (dim % bm != 0) {
            return ((dim / double(bm)) / ((dim + bm - 1) / bm));
        } else {
            return 1.0;
        }
    };

    int best_block_m = 0, best_block_n = 0;

    for (int block_m : block_ms) {
        for (int block_n : block_ns) {
            // Filter condition: ((block_m <= 128 or bn <= 128) and (bn != n and n >= 1) and not
            // (block_m == 128 and bn == 128))
            if (!((block_m <= 128 || block_n <= 128) && (block_n != n && n >= 1) &&
                  !(block_m == 128 && block_n == 128))) {
                continue;
            }

            bool success = false;
            int num_waves = get_num_waves(block_m, block_n);
            int best_num_waves = get_num_waves(best_block_m, best_block_n);
            // double num_utils = get_block_utils(m, block_m) * get_block_utils(n, block_n);
            // double best_num_utils = get_block_utils(m, best_block_m) * get_block_utils(n,
            // best_block_n); int num_occ = get_smem_occ(block_m, block_n, 128, 2); int best_num_occ
            // = get_smem_occ(best_block_m, best_block_n, 128, 2);

            if (best_block_m == 0 || best_block_n == 0) {
                success = true;
            } else if (num_waves < best_num_waves) {
                success = true;
            } else if (num_waves == best_num_waves) {
                int util = get_last_wave_util(block_m, block_n);
                int best_util = get_last_wave_util(best_block_m, best_block_n);
                success = util > best_util;
                if (util == best_util) {
                    success |= (block_m == best_block_m && block_n < best_block_n);
                    success |= (block_n == best_block_n && block_m < best_block_m);
                    success |= (block_m != best_block_m && block_n > best_block_n);
                }
            }

            if (success) {
                best_block_m = block_m;
                best_block_n = block_n;
            }
        }
    }

    if (m >= 2048 && n >= 2048 && k >= 2048) {
        best_block_m = 192;
        best_block_n = 256;
    }

    int best_num_stages = 0;
    std::tuple<int, int, int> best_smem_config;
    int ppu_capacity = 262144;
    int block_k = 128;

    std::vector<int> stage_candidates;
    for (int s : {4, 3, 2}) {
        if (s <= k / block_k) {
            stage_candidates.push_back(s);
        }
    }

    if (stage_candidates.empty() || (128 % best_block_n != 0 && 128 / gcd(128, best_block_n) <= 4)) {
        stage_candidates = {4, 3, 2};
    }

    int best_occ = 0;
    for (int num_stages : stage_candidates) {
        best_smem_config = get_smem_config(num_stages, k, best_block_m, best_block_n, block_k);
        if (std::get<0>(best_smem_config) < ppu_capacity) {
            // int occ = ppu_capacity / std::get<0>(best_smem_config);
            best_num_stages = num_stages;
            break;
        }
    }

    // assert best_num_stages is not None
    assert(std::get<0>(best_smem_config) != 0); // Check that best_smem_config is not null
    assert(best_num_stages != 0);
    int num_waves_final = get_num_waves(best_block_m, best_block_n);
    int num_min_sms = ceil_div(ceil_div(m, best_block_m) * ceil_div(n, best_block_n) * num_groups, num_waves_final);
    assert(num_min_sms <= num_sms);
    int warp_m = best_block_m / 4;
    int warp_n = best_block_n / 4;

    if (best_block_m == 64 && best_block_n == 256) {
        warp_m = 32;
        warp_n = 32;
    }

    ConfigResult result = std::make_tuple(num_min_sms, best_block_m, best_block_n, block_k, warp_m, warp_n,
                                          best_num_stages, best_smem_config);
    return result;
}

struct DenseWaveConfig {
    int num_sms;
    int block_m, block_n, block_k;
    int warp_m, warp_n;
    int stages;
};

// Geometry-based fallback for PPU1.5 dense blockwise FP8 GEMM. The caller checks
// the architecture and gives explicit configs and LUT entries higher priority.
// Shapes outside this domain continue through the existing dense heuristic.
inline std::optional<DenseWaveConfig> get_dense_wave_config(int m, int n, int k, int num_sms) {
    if (m < 512 || n < 1024 || k < 1024 || n % 128 || k % 128 || num_sms <= 0)
        return std::nullopt;

    struct Tile { int m, n, wm, wn, stages; };
    constexpr int block_k = 128;
    // Retain the existing heuristic unless a candidate has a meaningful margin.
    // In particular, do not introduce BM=256: its Scale-A AIU copy/synchronization
    // cost is not represented by the geometry score. Existing BM=256 choices
    // remain valid fallback configurations.
    const auto baseline = get_best_configs_dense(m, n, k, 1, num_sms);
    const auto& [baseline_sms, baseline_m, baseline_n, baseline_k,
                 baseline_wm, baseline_wn, baseline_stages, baseline_smem] = baseline;
    constexpr std::array<Tile, 3> base_tiles{{
        {128, 256, 32, 64, 4},
        {192, 256, 48, 64, 4},
        {128, 384, 32, 96, 3},
    }};
    // Empirical weight, not a cycle estimate: scale-copy policy and instruction
    // costs are not represented, so a lower score does not guarantee a speedup.
    constexpr int64_t transfer_weight = 64;
    auto div_up = [](int64_t x, int64_t y) { return (x + y - 1) / y; };
    using Score = std::tuple<int64_t, int64_t, int64_t, int64_t>;
    const int64_t baseline_blocks = div_up(m, baseline_m) * div_up(n, baseline_n);
    const int64_t baseline_rounds = div_up(baseline_blocks, num_sms);
    const int64_t baseline_critical = baseline_rounds * baseline_m * baseline_n;
    const int64_t baseline_operand = baseline_rounds * (baseline_m + baseline_n);
    const int64_t baseline_score = baseline_critical + transfer_weight * baseline_operand;
    Score best{baseline_score, baseline_critical,
               baseline_operand, baseline_blocks * baseline_m * baseline_n};
    DenseWaveConfig result{baseline_sms, baseline_m, baseline_n, baseline_k,
                           baseline_wm, baseline_wn, baseline_stages};
    bool selected_single_cta = false;
    auto consider = [&](const Tile& tile, int64_t blocks, int64_t rounds) {
        // Compare the busiest CU's work per K block, then break ties using
        // compute, operand traffic and total padded output, in that order.
        const int64_t critical_work = rounds * tile.m * tile.n;
        const int64_t operand_work = rounds * (tile.m + tile.n);
        const int64_t padded_output = blocks * tile.m * tile.n;
        const Score score{critical_work + transfer_weight * operand_work,
                          critical_work, operand_work, padded_output};
        // Four percent is an admission margin, not a predicted speedup. Keep the
        // legacy configuration when an apparent win only comes from tie-breaks.
        if (std::get<0>(score) <= baseline_score - div_up(baseline_score, 25) && score < best) {
            best = score;
            selected_single_cta = true;
            // Smallest scheduler CU count that preserves this round count.
            result = {static_cast<int>(div_up(blocks, rounds)),
                      tile.m, tile.n, block_k, tile.wm, tile.wn, tile.stages};
        }
    };

    for (const auto& tile : base_tiles) {
        const int64_t blocks = div_up(m, tile.m) * div_up(n, tile.n);
        consider(tile, blocks, div_up(blocks, num_sms));
    }

    if (!selected_single_cta && k <= 1536 && n >= 8192) {
        // This tile with three stages permits two resident CTAs per CU.
        // Keep an admitted single-CTA improvement. The small tile needs both a
        // short reduction and enough rounds to amortize extra scale/copy work;
        // residency alone did not prevent regressions near N=8192, K=2048.
        constexpr Tile tile{128, 128, 32, 64, 3};
        constexpr int resident_ctas = 2;
        const int64_t blocks = div_up(m, tile.m) * div_up(n, tile.n);
        const int64_t rounds = div_up(blocks, int64_t(num_sms) * resident_ctas);
        const int64_t critical_work = rounds * resident_ctas * tile.m * tile.n;
        if (rounds >= 8 && critical_work <= baseline_critical) {
            result = {static_cast<int>(div_up(blocks, rounds * resident_ctas)),
                      tile.m, tile.n, block_k, tile.wm, tile.wn, tile.stages};
        }
    }
    // Profiled full tiles with at least 12 M tiles, 16 N tiles and 32 K blocks use
    // three stages. Stage selection is validated separately from the geometry
    // score, which does not model pipeline startup or masked-copy costs.
    if (result.block_m == 192 && result.block_n == 256 &&
        m % 192 == 0 && n % 256 == 0 && m / 192 >= 12 && n / 256 >= 16 && k / block_k >= 32) {
        result.stages = 3;
    }
    return result;
}

static ConfigResult make_config_result(int num_sms, int k, int block_m, int block_n, int block_k,
                                       int warp_m, int warp_n, int stages) {
    auto smem_config = get_smem_config(stages, k, block_m, block_n, block_k);
    return std::make_tuple(num_sms, block_m, block_n, block_k,
                           warp_m, warp_n, stages, smem_config);
}

static ConfigResult get_best_configs(int m, int n, int k, int num_groups, int num_sms,
                                     GemmType gemm_type = GemmType::Normal, int max_block_n = 256) {
    const auto runtime_tile = deep_gemm_lut::get_runtime_config(
        m, n, k, num_groups, gemm_type, deep_gemm_lut::RuntimeLutKind::FP8Blockwise);
    const auto tile = runtime_tile
        ? runtime_tile
        : deep_gemm_fp8_lut::get_best_configs_from_lut(m, n, k, num_groups, gemm_type);
    if (tile) {
        auto [best_block_m, best_block_n, best_block_k, best_warp_m, best_warp_n, best_stages] = *tile;
        return make_config_result(num_sms, k, best_block_m, best_block_n, best_block_k,
                                  best_warp_m, best_warp_n, best_stages);
    }

    if (gemm_type == GemmType::Normal && num_groups == 1 && is_ppu1v5_device()) {
        if (const auto selected = get_dense_wave_config(m, n, k, num_sms)) {
            const auto& c = *selected;
            return make_config_result(c.num_sms, k, c.block_m, c.block_n, c.block_k,
                                      c.warp_m, c.warp_n, c.stages);
        }
    }

    if (gemm_type == GemmType::Normal || gemm_type == GemmType::Batched) {
        auto result = get_best_configs_dense(m, n, k, num_groups, num_sms);
        return result;
    }
    std::vector<int> block_ms;
    if (gemm_type != GemmType::MGroupedContiguous) {
        block_ms = (k > 384) ? std::vector<int>{256, 192, 128, 64, 32, 16} : std::vector<int>{64, 32, 16};
    } else {
        block_ms = {heuristics_runtime->get_mk_alignment_for_contiguous_layout()};
    }
    assert(max_block_n > 0 && (max_block_n & (max_block_n - 1)) == 0);
    int bit_length = 32 - __builtin_clz(static_cast<unsigned>(max_block_n));
    std::vector<int> block_ns;
    if (k > 384) {
        for (int exp = bit_length - 1; exp > 4; --exp) {
            block_ns.push_back(1 << exp);
        }
    } else {
        for (int exp = bit_length - 2; exp > 4; --exp) {
            block_ns.push_back(1 << exp);
        }
    }
    auto fix_wave_saturate = [num_sms](int x) -> int {
        return x == 0 ? num_sms : x;
    };

    auto get_num_waves = [m, n, num_groups, num_sms](int bm, int bn) -> int {
        if (bm == 0)
            return 0;
        return ceil_div(ceil_div(m, bm) * ceil_div(n, bn) * num_groups, num_sms);
    };

    auto get_last_wave_util = [m, n, num_groups, num_sms, fix_wave_saturate](int bm, int bn) -> int {
        return fix_wave_saturate((ceil_div(m, bm) * ceil_div(n, bn) * num_groups) % num_sms);
    };

    auto get_block_utils = [](int m, int bm) -> double {
        if (bm == 0)
            return 0.0;
        if (m % bm != 0) {
            return ((m / double(bm)) / ((m + bm - 1) / bm));
        } else {
            return 1.0;
        }
    };

    int best_block_m = 0, best_block_n = 0;
    // int best_num_occ = 1;

    for (int block_m : block_ms) {
        for (int block_n : block_ns) {
            // Filter condition: ((block_m <= 128 or bn <= 128) and (bn != n and n >= 32))
            if (!((block_m <= 128 || block_n <= 128) && (block_n != n && n >= 32)) ||
                (block_m == 16 and block_n <= 32)) {
                continue;
            }

            bool success = false;
            int num_waves = get_num_waves(block_m, block_n);
            int best_num_waves = get_num_waves(best_block_m, best_block_n);
            double num_utils = get_block_utils(m, block_m) * get_block_utils(n, block_n);
            double best_num_utils = get_block_utils(m, best_block_m) * get_block_utils(n, best_block_n);
            int num_occ = get_smem_occ(block_m, block_n, 128, 2);
            int best_num_occ_current = get_smem_occ(best_block_m, best_block_n, 128, 2);

            if (best_block_m == 0 || best_block_n == 0) {
                success = true;
            } else if (m < 64 || n < 512) {
                double occ_wave = (double)num_waves / num_occ;
                double best_occ_wave = (double)best_num_waves / best_num_occ_current;
                double ai_util = (double)(block_m * block_n) / (block_m + block_n);
                double best_ai_util = (double)(best_block_m * best_block_n) / (best_block_m + best_block_n);
                bool valid_occ = ((double)num_occ / best_num_occ_current) >= 1;
                bool valid_wave = (occ_wave / best_occ_wave) <= 1;
                bool valid_util = (num_utils / best_num_utils) >= 1;
                bool valid_ai = (ai_util / best_ai_util) >= 1;
                int score = (valid_wave ? 1 : 0) + (valid_util ? 1 : 0) + (valid_occ ? 1 : 0) + (valid_ai ? 1 : 0);
                success = score >= 3;
            } else if (num_waves < best_num_waves) {
                success = true;
            } else if (num_waves == best_num_waves) {
                int util = get_last_wave_util(block_m, block_n);
                int best_util = get_last_wave_util(best_block_m, best_block_n);
                success = util > best_util;
                if (util == best_util) {
                    success |= (block_m == best_block_m && block_n < best_block_n);
                    success |= (block_n == best_block_n && block_m < best_block_m);
                    success |= (block_m != best_block_m && block_n > best_block_n);
                }
            }

            if (success) {
                best_block_m = block_m;
                best_block_n = block_n;
            }
        }
    }

    if (gemm_type != GemmType::MGroupedContiguous) {
        if (m > 256 && n >= 256) {
            best_block_m = 192;
            best_block_n = 256;
        }
        if (m >= 128 && k <= 512) {
            best_block_m = 64;
            best_block_n = 128;
        }
        if ((best_block_m - 10 <= m && m <= best_block_m) && best_block_m == 16) {
            best_block_m = best_block_m * 2;
        }
        if ((best_block_m - 10 <= m && m <= best_block_m) && (best_block_m == 32) && k > 384) {
            best_block_m = best_block_m * 2;
        }
    }

    int num_waves_final = get_num_waves(best_block_m, best_block_n);
    int num_min_sms = ceil_div(ceil_div(m, best_block_m) * ceil_div(n, best_block_n) * num_groups, num_waves_final);

    int warp_m = best_block_m / 2;
    int warp_n = best_block_n / 2;

    if (best_block_m == 32 && best_block_n >= 64) {
        warp_m = best_block_m / 2;
        // best_block_n = best_block_n == 128 ? 64 : best_block_n;
        warp_n = best_block_n <= 128 ? best_block_n / 2 : best_block_n / 4;
    } else if (best_block_n == 32 && n <= 128 && best_block_m >= 64) {
        warp_m = best_block_m / 4;
        warp_n = 32;
    } else if (best_block_m == 192 && best_block_n == 128) {
        best_block_n = 256;
        warp_m = 48;
        warp_n = 64;
    } else if ((best_block_m == 128 || best_block_m == 192 || best_block_m == 256) && best_block_n >= 32) {
        warp_m = best_block_m / 4;
        warp_n = best_block_n <= 128 ? best_block_n / 2 : best_block_n / 4;
    } else if (best_block_m == 16) {
        warp_m = 16;
        best_block_n = n < 512 ? 64 : best_block_n;
        warp_n = best_block_n <= 128 ? best_block_n / 4 : best_block_n / 8;
    } else if (best_block_n == 128 || best_block_n == 256) {
        warp_m = best_block_m != 32 ? best_block_m / 2 : best_block_m;
        warp_n = best_block_n / 4;
    }

    int best_num_stages = 0;
    std::tuple<int, int, int> best_smem_config;
    int ppu_capacity = 262144;
    int block_k = 128;

    std::vector<int> stage_candidates;
    for (int s : {7, 6, 5, 4, 3, 2}) {
        if (s <= k / block_k) {
            stage_candidates.push_back(s);
        }
    }

    if (stage_candidates.empty() || (128 % best_block_n != 0 && 128 / gcd(128, best_block_n) <= 4) ||
        best_block_m == 16 || best_block_m == 32) {
        stage_candidates = {3, 2};
    }
    if (best_block_m >= 128 && best_block_n >= 128) {
        stage_candidates = {4};
    }
    if ((best_block_m == 128 || best_block_m == 64) && best_block_n == 128 && k > 384) {
        stage_candidates = {3};
    }

    int best_occ = 0;
    for (int num_stages : stage_candidates) {
        best_smem_config = get_smem_config(num_stages, k, best_block_m, best_block_n, block_k);
        if (std::get<0>(best_smem_config) < ppu_capacity) {
            int occ = ppu_capacity / std::get<0>(best_smem_config);
            if (k < 512 || (best_block_m > 64 && best_block_n >= 64) && occ >= best_occ) {
                // compute block and too small-k use higer occ rather than large stage
                best_num_stages = num_stages;
                best_occ = occ;
            } else {
                best_num_stages = num_stages;
                break;
            }
        }
    }

    ConfigResult result = std::make_tuple(num_min_sms, best_block_m, best_block_n, block_k, warp_m, warp_n,
                                          best_num_stages, best_smem_config);
    return result;
}
} // namespace deep_gemm_fp8_common

namespace deep_gemm::dense_fused::native_admission {

struct Tile { int m,n,wm,wn,stages,resident; };
struct Work { int64_t padded,critical,waves,b_panels; };
inline int64_t div_up(int64_t x,int64_t y) { return (x+y-1)/y; }
inline Work work(int64_t m,int64_t n,const Tile& t) {
    const int64_t blocks=div_up(m,t.m)*div_up(n,t.n),area=int64_t(t.m)*t.n;
    return {blocks*area,div_up(blocks,39)*area,
            div_up(blocks,39*t.resident)*t.resident*area,div_up(m,t.m)};
}

inline Tile choose(int64_t m,int64_t n,int64_t k,Tile selected) {
    if (k<768 || n%128) return selected;
    Work old=work(m,n,selected);
    if (selected.m==64 && selected.n==128 && selected.stages==3) {
        const Tile shallow{64,128,32,32,2,4};
        const Work next=work(m,n,shallow);
        if (next.waves<old.waves) { selected=shallow;old=next; }
    }
    constexpr double cache_bytes=32.0*1024*1024;
    const double b_working=9.0*double(n)*double(k)/8.0;
    if (b_working>cache_bytes) {
        bool found=false;
        std::tuple<int64_t,int64_t,int64_t,int64_t> best;
        for (const Tile candidate : {Tile{144,64,48,32,2,4},Tile{160,64,32,32,2,3}}) {
            const Work next=work(m,n,candidate);
            if (next.padded>old.padded || next.b_panels>=old.b_panels ||
                div_up(m,candidate.m)*div_up(n,candidate.n)<39) continue;
            // Discount an LLC-sized part of every avoided B panel. This is
            // a conservative model margin, not a strict cache-miss bound.
            const double saved=double(old.b_panels-next.b_panels)*(b_working-cache_bytes);
            const double extra=double(std::max(int64_t(0),next.waves-old.waves))*39*2*double(k);
            // Preserve the existing promotion work-rate proxy. It is not
            // the hardware's advertised FP32 peak or a fitted timing rate.
            if (saved/3276e3<=extra/207.6672e6) continue;
            const auto key=std::make_tuple(next.b_panels,next.critical,next.waves,next.padded);
            if (!found || key<best) { found=true;best=key;selected=candidate; }
        }
    }

    return selected;
}
// Reopen only the old prepared branch when a real native tile removes
// padded work without increasing critical per-CU work. The work rates are
// the pre-existing provisional family proxy, not fitted shape latencies.
inline std::optional<Tile> choose_joint_family(int64_t m,int64_t n,int64_t k) {
    if (m<=16 || k<768 || n%128) return std::nullopt;
    const Tile base{32,64,16,32,3,6};
    const Work old=work(m,n,base);
    const double input=double(m+n)*k,output=2.0*m*n;
    const double prepared=3.0*input/3276e3+
        std::max(2.0*m*n*k/415.3344e6,(2.0*input+output)/3276e3);
    const auto native_cost=[&](int64_t padded) {
        return 5.0*input/32.0/3276e3+
            std::max(2.0*double(padded)*k/207.6672e6,(1.125*input+output)/3276e3);
    };
    if (native_cost(old.padded)<prepared || 9.0*double(n)*k/8.0<=32.0*1024*1024)
        return std::nullopt;
    std::optional<Tile> selected;
    std::tuple<int64_t,int64_t,int64_t> best;
    for(const Tile candidate:{Tile{144,64,48,32,2,4},Tile{160,64,32,32,2,3}}) {
        const Work current=work(m,n,candidate);
        if(current.padded>=old.padded || current.critical>old.critical ||
           current.b_panels>=old.b_panels ||
           div_up(m,candidate.m)*div_up(n,candidate.n)<39*candidate.resident ||
           native_cost(current.padded)>=prepared) continue;
        const auto key=std::make_tuple(current.padded,current.critical,current.b_panels);
        if(!selected || key<best) { selected=candidate;best=key; }
    }
    return selected;
}
inline Tile choose_b_panel(int64_t m,int64_t n,int64_t k,Tile selected) {
    if(k<768 || n%128) return selected;
    constexpr double cache_bytes=32.0*1024*1024;
    const double b_working=9.0*double(n)*double(k)/8.0;
    if(b_working<=cache_bytes) return selected;
    const Work old=work(m,n,selected);
    // Preserve the cache/panel admission first. Inside its BM96 domain,
    // a second geometry comparison may choose BM80 without adding panel
    // reads, padded work, or critical per-CU work, and with fewer waves.
    for(const Tile candidate:{Tile{96,64,32,32,2,5},Tile{80,64,16,64,2,6}}) {
        const Work next=work(m,n,candidate);
        if(next.padded>old.padded || next.b_panels>=old.b_panels ||
           div_up(m,candidate.m)*div_up(n,candidate.n)<39) continue;
        const double saved=double(old.b_panels-next.b_panels)*(b_working-cache_bytes);
        const double extra=double(std::max(int64_t(0),next.waves-old.waves))*39*2*double(k);
        if(saved/3276e3>extra/207.6672e6) {
            if(candidate.m==96) {
                const Tile narrower{80,64,16,64,2,6};
                const Work narrow=work(m,n,narrower);
                if(narrow.b_panels<=next.b_panels && narrow.padded<=next.padded &&
                   narrow.critical<=next.critical && narrow.waves<next.waves)
                    return narrower;
            }
            return candidate;
        }
    }
    return selected;
}
} // namespace deep_gemm::dense_fused::native_admission

namespace deep_gemm::segmented_cache {
// Distinct B panels requested by consecutive four-work-item windows. The
// admission below guarantees nt>4, so a window cannot revisit a panel after
// wrapping the N dimension. Count panel transitions instead of scanning N.
inline int64_t panel_requests(int64_t mt,int64_t nt,int group) {
    int64_t aligned=0,offset=0;
    for(int64_t first=0;first<mt;first+=group) {
        const int64_t actual=std::min(int64_t(group),mt-first);
        const int64_t limit=nt-(first+actual==mt);
        for(int residue=0;residue<4;++residue)
            if((offset+residue*actual)%4==0)
                aligned+=(limit+(4-residue)%4)/4;
        offset+=nt*actual;
    }
    return (mt*nt+3)/4+((mt+group-1)/group)*nt-1-aligned;
}

inline int m_group(int64_t m,int64_t n,int64_t k,int bm,int bn,int num_cus) {
    if(num_cus!=39 || m<=0 || n<=0 || k<=0 || bm<=0 || bn<=0) return 2;
    const int64_t mt=(m+bm-1)/bm,nt=(n+bn-1)/bn;
    constexpr int64_t ce_bytes=512*1024;
    // 9/8 accounts for FP8 values plus the current FP32 K32 scale stream.
    // Account for all padded A rows and four B panels.
    if(mt*bm+4LL*bn>ce_bytes*8/(9*k) || nt<=4) return 2;
    if(9*n*k/8<=ce_bytes) return 2;
    return panel_requests(mt,nt,4)<panel_requests(mt,nt,2) ? 4 : 2;
}
inline int llc_m_group(int64_t m,int64_t n,int64_t k,int bm,int bn,
                       int wm,int wn,int stages,int num_cus,int64_t llc_bytes,int old) {
    if(num_cus!=39 || llc_bytes!=32LL*1024*1024 || m<=0 || n<=0 || k<=0 ||
       bm!=32 || bn!=64 || wm!=16 || wn!=32 || stages!=3) return old;
    const int64_t mt=(m+bm-1)/bm,nt=(n+bn-1)/bn;
    if(mt<3 || mt>8 || nt<=4 || mt*nt<39*6) return old;
    const int group=mt<=4?4:8;
    if(group<=old || (mt+group-1)/group>=(mt+old-1)/old) return old;
    // B must exceed LLC. Charge the entire padded A plus four B panels
    // against LLC before expanding the M group; 9/8 includes FP32 scales.
    if(double(n)*double(k)*1.125<=double(llc_bytes) ||
       double(mt*bm+4LL*bn)*double(k)*1.125>double(llc_bytes)) return old;
    return group;
}
} // namespace deep_gemm::segmented_cache
