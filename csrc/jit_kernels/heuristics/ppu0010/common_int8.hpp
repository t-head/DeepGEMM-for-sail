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

            double num_utils = get_block_utils(m, block_m) * get_block_utils(n, block_n);
            double best_num_utils =
                (best_block_m == 0) ? 0.0 : get_block_utils(m, best_block_m) * get_block_utils(n, best_block_n);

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

    // small m hbm bound or latency bound, wave is not useful, for better occ for 810e hbm bound, use smallest blockN
    // for m16
    if (m < 20 && n < 512) {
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
    if (k <= 256) {
        block_k = 64;
    }
    if (k >= 4096 && ((best_block_m <= 32 && best_block_n <= 64) || (best_block_m == 64 && best_block_n == 128))) {
        block_k = 256;
    }

    std::vector<int> stage_candidates;
    int max_stages = k / block_k;
    if (5 <= max_stages)
        stage_candidates.push_back(5);
    if (4 <= max_stages)
        stage_candidates.push_back(4);
    if (3 <= max_stages)
        stage_candidates.push_back(3);
    if (2 <= max_stages)
        stage_candidates.push_back(2);

    // if not stage_candidates or (128 % best_block_n != 0 and 128 // gcd(128, best_block_n) <= 4):
    if (stage_candidates.empty() || (128 % best_block_n != 0 && 128 / gcd(128, best_block_n) <= 4)) {
        stage_candidates = {3, 2};
    }

    if (best_block_m >= 128 && best_block_n >= 128) {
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

    if (best_block_m >= 128 && best_block_n == 256) {
        warp_m = best_block_m / 4;
        warp_n = best_block_n / 4;
    } else if (best_block_m == 32 && best_block_n >= 64) {
        warp_m = 32;
        warp_n = best_block_n / 4;
    } else if (best_block_n == 32 && n <= 128 && best_block_m >= 64) {
        warp_m = best_block_m / 4;
        warp_n = 32;
    } else if ((best_block_m == 128 || best_block_m == 256 || best_block_m == 192) && best_block_n >= 32) {
        warp_m = best_block_m / 4;
        warp_n = (best_block_n != 32) ? best_block_n / 2 : best_block_n;
    } else if (best_block_m == 16) {
        warp_m = 16;
        best_block_n = (n < 512) ? 64 : best_block_n;
        warp_n = (best_block_n <= 128) ? best_block_n / 4 : best_block_n / 8;
    } else if (best_block_n == 128 || best_block_n == 256) {
        warp_m = (best_block_m != 32) ? best_block_m / 2 : best_block_m;
        warp_n = best_block_n / 4;
    }

    int best_occ = 0;
    for (int num_stages : stage_candidates) {
        const auto smem_config = get_smem_config(num_stages, k, best_block_m, best_block_n, block_k, 1);
        const int smem_size = std::get<0>(smem_config);
        if (smem_size <= ppu_capacity) {
            const int occ = ppu_capacity / smem_size;
            best_smem_config = smem_config;
            if (k < 512 || (best_block_m > 64 && best_block_n >= 64) && occ >= best_occ) {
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

DenseTile get_adaptive_configs_int8(int m, int n, int k, int num_sms, int* warp_k = nullptr) {
    auto [sms, bm, bn, bk, wm, wn, wk, stages] =
        deep_gemm_adaptive::get_adaptive_configs(m, n, k, num_sms);
    // Preserve the BF16 selector's byte footprint and K group count.
    if (warp_k) *warp_k = 2 * wk;
    bk *= 2;
    auto smem = get_smem_config(stages, k, bm, bn, bk, 1);
    return std::make_tuple(sms, bm, bn, bk, wm, wn, stages, smem);
}

// Split K four ways on narrow grids. BN16 doubles the CTA count versus
// BN32, so use a shallower pipeline from a quarter wave up to one wave.
inline std::optional<DenseTile> fp8_dense_narrow_k(int m, int n, int k, int num_sms, int& warp_k) {
    const bool single = n <= 16LL * num_sms;
    if (m <= 0 || m > 16 || num_sms <= 0 || n < 4LL * num_sms || n > 32LL * num_sms || n % 32 ||
        k < (single ? 5 : 6) * 1024 || k % 1024 || std::getenv("DG_INT8_ADAPTIVE") ||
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
    if (m <= 160 || n < 2048 || k < 12 * bk || (bn != 128 && bn != 256) || (bm != 192 && bm != bn))
        return std::nullopt;
    auto cost = [&](int x, int y) {
        const auto waves = ceil_div(ceil_div(m, x) * ceil_div(n, y), num_sms);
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
    } else if (widen_square || k < 24 * bk) {
        if (10 * best > 9 * base) return std::nullopt;
    } else if (16 * best > 15 * base) {
        return std::nullopt;
    }
    return std::make_tuple(num_sms, t.bm, t.bn, bk, t.wm, t.wn, t.stages,
                           get_smem_config(t.stages, k, t.bm, t.bn, bk, 1));
}

// Limit adaptive search to shallow grids where a 256-column CTA leaves
// a partial wave or a short second wave. Keep LUT and environment overrides.
inline std::optional<DenseTile> fp8_dense_wave_fit(int m, int n, int k, DenseTile base, int& warp_k) {
    const bool short_decode = m <= 128 && k >= 3 * 256 && k < 2048;
    if (m <= 64 || m > 1024 || n % 16 || k % 128 || (!short_decode && k < (m <= 160 ? 4096 : 1536)))
        return std::nullopt;
    auto& [num_sms, bm, bn, base_bk, base_wm, base_wn, depth, storage] = base;
    const bool partial_wave = n > 128 * num_sms && n <= 192 * num_sms;
    const bool short_tail = m > 160 && n > 256 * num_sms && n <= 320 * num_sms;
    if (std::getenv("DG_INT8_ADAPTIVE") ||
        deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, GemmType::Normal))
        return std::nullopt;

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
        if (int64_t(ceil_div(m, tm)) * ceil_div(n, 128) <= num_sms)
            return DenseTile{num_sms, tm, 128, base_bk, 32, tm / 2, 5,
                             get_smem_config(5, k, tm, 128, base_bk, 1)};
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
        // Trim a 32-row band only when the CTA grid stays unchanged.
        // A 2 x 8 warp grid keeps 16 warps and the original K pipeline.
        // On a single wave, short K loops do not reliably amortize this layout.
        if (m > 160 && tn == 256 && tk == 128 && (tm == 256 || tm == 320) &&
            ceil_div(m, tm - 32) == ceil_div(m, tm) &&
            (k > 4 * stages * tk || int64_t(ceil_div(m, tm)) * ceil_div(n, tn) > sms)) {
            const int rows = tm - 32;
            return DenseTile{sms, rows, tn, tk, rows / 2, 32, stages,
                             get_smem_config(stages, k, rows, tn, tk, 1)};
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
    auto waves = [m, n, sms = num_sms](int x, int y) { return ceil_div(ceil_div(m, x) * ceil_div(n, y), sms); };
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

// Dense and collective Channelwise GEMMs share this accumulator budget.
inline constexpr bool fp8_dense_needs_promotion(int k) { return k > 4096; }

// Reuse each 256-column B panel across a group of 16 M tiles.
// The caller excludes rotated tiles. Keep the default for small grids.
inline bool prefer_fp8_b_reuse(int m, int n, int k) {
    return m >= 16 * 128 && n % 16 == 0 && fp8_dense_needs_promotion(k) && k % 512 == 0;
}

// One wave balanced over three FP8 B panels, including the shared A rows.
inline int64_t fp8_panel_wave_bytes(int k, int sms) {
    return (int64_t(ceil_div(sms, 3)) * 128 + 3 * 256) * k;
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
inline bool prefer_fp8_s2_two_rows(int n, int k, int sms, int bn, int wm, int wn) {
    return wm == 112 && wn == 48 && bn == 12 * wn && sms > 0 &&
           n > 2LL * sms * bn && n <= 3LL * sms * bn &&
           n % bn != 0 && n % 16 == 0 && k % 128 == 0 &&
           prefer_fp8_s2_prefetch(n, k, bn, wm, wn);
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
    if (m <= 4 * 128 || m >= 16 * 128 || sms <= 0 || n % 16 || !fp8_dense_needs_promotion(k) ||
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
           n % 16 == 0 && fp8_dense_needs_promotion(k) && k % 512 == 0 &&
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
    if (m <= 128 || m > 2 * 192 || sms <= 0 || !fp8_dense_needs_promotion(k) || k % 128 || n % 16)
        return 0;
    // For partial promotion groups, only compact a rotated grid with multiple
    // M tiles. Leave a single rotated row to trim_tall_fp8_tile.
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

// At four stages the 128x128 tile fits two CTAs per CU, the 128x256 tile one.
// Amortize the four-tile loop over more than two resident waves.
inline bool prefer_fp8_unroll(int m, int n, int k, int sms, int64_t tiles, int bn) {
    const int blocks_per_cu = bn == 128 ? 2 : 1;
    // A single row of square tiles can cover several waves along N.
    return m > (bn == 128 ? 0 : 128) && m <= 4 * 128 && sms > 0 && tiles > 2LL * sms * blocks_per_cu &&
           fp8_dense_needs_promotion(k) && k % 512 == 0 && n % 16 == 0;
}

// The 128x256 and 256x128 orientations both use 16 warps and 192 KiB.
// With multiple M tiles the taller layout loses on large streamed B matrices.
inline bool prefer_tall_fp8_tile(int m, int n, int k, int sms) {
    // The final one to three BK128 tiles drain in the existing tile loop.
    // Only extend rotated grids in the transition range.
    if (m <= 128 || !fp8_dense_needs_promotion(k) || k % 128 || n % 16 || sms <= 0)
        return false;
    if (k % 512 ? m >= 512 : m <= 160)
        return false;
    if (m > 256 && int64_t(n) * k > (64LL << 20))
        return false;
    auto waves = [&](int bm, int bn) {
        const int64_t tiles = int64_t(ceil_div(m, bm)) * ceil_div(n, bn);
        return (tiles + sms - 1) / sms;
    };
    const auto current = waves(128, 256);
    return current > 1 && waves(256, 128) <= current;
}

// For a grid eligible for rotation, keep the wide tile if three B panels
// can share a full wave without adding more than 1/8 extra waves.
inline bool prefer_fp8_three_panels(int m, int n, int k, int sms) {
    if (m < 3 * 16 * 128 || k % 512 || sms <= 0 || sms % 3)
        return false;
    const auto waves = [&](int bm, int bn) {
        const int64_t tiles = int64_t(ceil_div(m, bm)) * ceil_div(n, bn);
        return (tiles + sms - 1) / sms;
    };
    // Keep full BN128 waves. An odd tail smaller than one panel group
    // leaves too few columns to amortize padding to BN256.
    const int columns = ceil_div(n, 128);
    const int tail = columns % sms;
    if (tail == 0 || (columns % 2 && tail < sms / 3))
        return false;
    const auto tall = waves(256, 128);
    return tall > 2 && 8 * waves(128, 256) <= 9 * tall;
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
    if (m <= 3 * 128 || m > 2 * 240 || sms <= 0 || !fp8_dense_needs_promotion(k) || k % 512 || n % 16)
        return false;
    if (!((bm == 128 && bn == 256) || (bm == 256 && bn == 128)))
        return false;
    const auto waves = [=](int rows, int cols) {
        return (int64_t(rows) * ceil_div(n, cols) + sms - 1) / sms;
    };
    return 8 * waves(2, 144) <= 7 * waves(ceil_div(m, bm), bn);
}

// The additional FP32 accumulator makes wide warp tiles spill on PPU0015.
// Apply only to automatic FP8 selection; caller configs and runtime LUTs win.
template <typename Config>
inline Config constrain_fp8_promotion_config(Config config, int k, int m, int n, int dense_sms = 0) {
    const auto refine = [k](Config candidate) {
        auto& [sms, bm, bn, bk, wm, wn, stages, smem] = candidate;
        if (fp8_dense_needs_promotion(k) && wm * wn > 2048) {
            bm = std::min(bm, 128);
            wm = bm % 32 == 0 ? 32 : 16;
            smem = deep_gemm_int8::get_smem_config(stages, k, bm, bn, bk, 1);
        }
        return candidate;
    };
    config = refine(config);
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    const int warps = (bm / wm) * (bn / wn);
    // Above 24 warps the second accumulator spills. With double-buffered
    // BK256 the predicated N tail also increases stack usage. Keep the
    // wider grid for one wave or an aligned epilogue.
    const bool shallow_multiwave = bk == 256 && stages == 2 && n % bn != 0 && n > int64_t(bn) * dense_sms;
    const bool spills = dense_sms > 0 && fp8_dense_needs_promotion(k) && wm * wn == 2048 &&
        (warps > 24 || shallow_multiwave) &&
        !std::getenv("DG_INT8_ADAPTIVE") && !deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, GemmType::Normal);
    if (warps > deep_gemm_adaptive::MAX_WARPS_PER_BLOCK || spills) {
        const int budget = dense_sms > 0 ? dense_sms : get_num_sms();
        config = refine(deep_gemm_int8::get_best_configs_dense_ppu1v5(m, n, k, 1, budget));
    }
    TORCH_CHECK((std::get<1>(config) / std::get<4>(config)) *
                (std::get<2>(config) / std::get<5>(config)) <= deep_gemm_adaptive::MAX_WARPS_PER_BLOCK,
                "automatic FP8 promotion tile exceeds the CTA thread limit");
    return config;
}

} // namespace deep_gemm
