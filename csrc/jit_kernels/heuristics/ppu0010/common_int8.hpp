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
#include "mega_moe_int8_tile.hpp"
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

// Resident CTAs per CU for a dense channelwise tile: the shared occupancy model
// combines the SMEM, thread and VREG limits, so a shallow pipeline or a small
// tile is not forced to the two-CTA budget of a 128KB four-stage BK128 tile.
inline int dense_resident_ctas(int block_m, int block_n, int block_k, int warp_m, int warp_n,
                               int num_stages, int smem_bytes) {
    const auto prop = device_runtime->get_prop();
    // The dense channelwise kernel keeps 6 extra VREGs per warp for the
    // scale-A/B cp.async addresses (kVregOverhead in int8_gemm.hpp). Count
    // them here too so the host residency matches the device launch bounds.
    return estimate_gemm_occupancy(
        block_m, block_n, block_k, warp_m, warp_n, block_k, smem_bytes, 8, 8, 32,
        prop->sharedMemPerMultiprocessor, prop->maxThreadsPerBlock,
        prop->maxThreadsPerMultiProcessor / prop->warpSize,
        prop->regsPerMultiprocessor / prop->warpSize, false, 6).occ;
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
    const int resident = dense_resident_ctas(block_m, bn, 64, warp_m, warp_n,
                                             num_stages, std::get<0>(smem_config));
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
        const int base_resident = dense_resident_ctas(best_block_m, best_block_n, block_k, warp_m, warp_n,
                                                      best_num_stages, std::get<0>(best_smem_config));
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

// Returns 8-element tuple: (num_sms, block_m, block_n, block_k, warp_m, warp_n, num_stages, smem_config)
// NOTE: baseline 8-element contract. Adaptive warp_k/dense_s2_opt injection is done in the dense impl
// (ppu0010_int8_gemm.hpp), so MoE grouped callers unpack this tuple directly without narrowing.
// Adaptive tile selection for DenseGemm (INT8). warp_k/dense_s2_opt are injected in the dense
// impl; here we only apply the adaptive tile choice (incl. bk *= 2) and return the 8-tuple.
std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>
get_adaptive_configs_int8(int m, int n, int k, int num_sms) {
    auto [sms, bm, bn, bk, wm, wn, wk, stages] =
        deep_gemm_adaptive::get_adaptive_configs(m, n, k, num_sms);
    // INT8: double BK (bpp=1 vs bf16 bpp=2); WarpOnK=1, TODO: enable adaptive warp_k
    (void)wk;
    bk *= 2;
    auto smem = get_smem_config(stages, k, bm, bn, bk, 1);
    return std::make_tuple(sms, bm, bn, bk, wm, wn, stages, smem);
}

std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>
get_best_configs(int m, int n, int k, int num_groups, int num_sms,
                 GemmType gemm_type = GemmType::Normal, int max_block_n = 256,
                 std::optional<deep_gemm_lut::RuntimeLutKind> runtime_lut_kind = std::nullopt,
                 bool* from_runtime_lut = nullptr, std::optional<int> fixed_block_n = std::nullopt,
                 const std::vector<int>* allowed_block_ms = nullptr, int min_block_n = 0,
                 bool mega_moe_scatter = false) {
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
    // PPU0010 MegaMoE uses a BN128/WN32 tile to keep shared memory and register
    // pressure low enough for four resident blocks. Constrain the candidate
    // set here so the heuristic selects the final tile directly.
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
    const bool tuned_tile = gemm_type == GemmType::MegaMoE &&
        deep_gemm::mega::int8_mega_moe_heuristic_tuned_tile(device_runtime->get_prop()->name);
    const bool tuned_l1 = tuned_tile && !mega_moe_scatter && m >= 128;
    if (tuned_l1)
        block_ms = {128};

    // block_ns = (256, 128, 64, 32)
    assert(max_block_n > 0 && (max_block_n & (max_block_n - 1)) == 0);
    std::vector<int> block_ns;
    const int start = deep_gemm::mega::int8_mega_moe_heuristic_block_n_start(max_block_n, k);
    // MegaMoE PPU0010 Stage2 requires a wider scatter tile; other callers keep the native candidates.
    for (int x = start; x > 4 && (1 << x) >= min_block_n; --x) {
        const int block_n = 1 << x;
        if (!tuned_tile ||
            deep_gemm::mega::int8_mega_moe_heuristic_block_n_allowed(
                block_n, max_block_n, min_block_n, tuned_tile))
            block_ns.push_back(block_n);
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
    warp_n = deep_gemm::mega::int8_mega_moe_heuristic_warp_n(
        best_block_n, warp_n, tuned_tile && mega_moe_scatter);
    if (tuned_l1 && best_block_n == 128) {
        warp_m = 32;
        warp_n = 64;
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

// Standalone Dense (including TP1 RS) avoids the BM256 -> BM128 promotion
// penalty on M890P. Cancellation-heavy dots can lose accuracy.
inline bool dense_fp8_promotion_enabled() {
    static const bool enabled = get_env<std::string>("DG_FP8_CHANNELWISE_PROMOTION") == "1";
    return enabled;
}

// Multi-rank collectives still require the original long-K policy.
inline constexpr bool fp8_dense_needs_promotion(int k) { return k > 4096; }

// The additional FP32 accumulator makes wide warp tiles spill on PPU0015.
// Apply only to automatic FP8 selection; caller configs and runtime LUTs win.
template <typename Config>
inline Config constrain_fp8_promotion_config(Config config, int k, int m, int n) {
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
