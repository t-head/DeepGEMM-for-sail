#pragma once
#include <algorithm>
#include <iostream>
#include <deep_gemm/common/gemm_occ_model.cuh>
#include <deep_gemm/layout/mega_gate.cuh>
#include <numeric>
#include <mutex>
#include <unordered_set>
#include "common_bf16.hpp"
#include "../runtime.hpp"
#include "../../../utils/exception.hpp"
namespace deep_gemm {
struct MegaGateConfig {
    deep_gemm_bf16_common::ConfigResult gemm;
    int num_split_k, warp_k, aligned_experts, producers;
    int threads() const {
        const auto& [sms, m, n, k, wm, wn, stages, smem] = gemm;
        return m / wm * (n / wn) * warp_k * 32;
    }
};
inline void print_mega_gate_config_once(const std::string& message) {
    static std::unordered_set<std::string> printed;
    static std::mutex mutex;
    const std::lock_guard<std::mutex> lock(mutex);
    if (printed.insert(message).second) std::cout << message << std::endl;
}
namespace mega_gate {
namespace bf16 = deep_gemm_bf16_common;
// Wider routers normally distribute the expert dimension across CTAs.
constexpr int kMaxFullRowTileN = 512;
constexpr int group = mega_gate_layout::kExpertAlignment;
inline int padded_experts_for_tile(int experts, int n) {
    return align(experts, std::lcm(n, group));
}

struct TileGrid {
    int tokens, experts;
    int expert_tiles(int bn) const { return padded_experts_for_tile(experts, bn) / bn; }
    int64_t operator()(int bm, int bn, int sk) const { return int64_t(ceil_div(tokens, bm)) * sk * expert_tiles(bn); }
};

// Share BF16 resource validation between candidate selection and final launch. Zero bytes rejects a tile.
template <int Sm>
inline std::tuple<int, int, int> checked_tile_smem(int hidden, int bm, int bn, int bk,
                             int wm, int wn, int wk, int stages, int splits) {
    if (stages < 2 || stages > 4 || splits < 1 || bm <= 0 || bm > 512 || bn <= 0 ||
        wm < 16 || wn < 16 || wm > 256 || wn > 128 || wm % 16 || wn % 16 || bm % wm || bn % wn ||
        wk < 1 || bk <= 0 || hidden % bk || hidden / bk < splits) return {};
    if constexpr (Sm == 80) {
        if (bn > kMaxFullRowTileN || bk % (64 * wk) ||
            (wk - 1) * bm * bn * 4 > stages * (bm + bn) * bk * 2) return {};
    } else if (bk % (wk * std::min(bk, 64)) || hidden % (splits * bk)) return {};
    const int threads = bm / wm * (bn / wn) * wk * 32, values = bm * bn / threads;
    if (threads > PpuHwParams::instance().max_threads_per_cta || values <= 0 || values % std::min(values, 8)) return {};
    return bf16::get_smem_config(stages, hidden / splits, bm, bn, bk);
}

inline int fit_bf16_block_k(int bk, int bm, int bn, int hidden, int splits, int stages, int budget) {
    while (bk > 64 && (hidden % (splits * bk) ||
           std::get<0>(bf16::get_smem_config(stages, hidden / splits, bm, bn, bk)) > budget)) bk /= 2;
    return bk;
}

// Normalize the fallback BF16 tile, then fit its grid and pipeline to the CU budget.
template <int Sm>
inline auto normalize_dense_tile(int tokens, int hidden, int experts, int num_sms, int splits, bf16::ConfigResult base) {
    auto& [sms, m, n, k, wm, wn, stages, smem] = base;
    stages = std::clamp(stages, 2, 4);
    const auto& hw = PpuHwParams::instance();
    const int e = align(experts, group), base_warps = m / wm * (n / wn), base_warp_area = wm * wn;
    const int limit = Sm == 89 ? e : std::max(e, kMaxFullRowTileN);
    n = std::clamp(n / 16 * 16, 16, 512);
    if (padded_experts_for_tile(experts, n) > limit || (e == group && splits == 1)) n = group;
    const int padded_e = padded_experts_for_tile(experts, n), producers = splits * (padded_e / n);
    const auto grid = [&](int bm) { return int64_t(ceil_div(tokens, bm)) * producers; };
    const int max_m = n == padded_e && splits == 1 ? std::min(512, hw.tsm_per_cu / (padded_e * 4)) / 16 * 16 : 256;
    const int clipped_m = std::clamp(m / 16 * 16, 16, max_m), step = std::lcm(16, wm);
    m = Sm == 80 && clipped_m < m && clipped_m >= step ? clipped_m / step * step : clipped_m;
    wm = std::gcd(m, std::clamp(wm / 16 * 16, 16, 256)); wn = std::gcd(n, std::clamp(wn / 16 * 16, 16, 128));
    const int target_sms = m > 256 ? sms : num_sms;
    while (m > 16 && grid(m) < target_sms) {
        int smaller_m = std::max(m / 2 / 16 * 16, 16), smaller_wm = std::gcd(wm, smaller_m);
        if (smaller_m / smaller_wm > m / wm) {
            smaller_m = next_power_of_two(m / 2); smaller_wm = std::min(smaller_m, 64); stages = 3;
        }
        m = smaller_m; wm = smaller_wm;
    }
    while (m / wm * (n / wn) < std::min(base_warps, ceil_div(m * padded_e, base_warp_area)) && (wn > 16 || wm > 16))
        if (wn > 16) wn = std::gcd(n, wn - 16); else wm = std::gcd(m, wm - 16);
    const int budget = std::max(m * n * int(sizeof(float)), hw.tsm_per_cu / int(ceil_div(grid(m), int64_t(num_sms))));
    while (stages > 2 && std::get<0>(bf16::get_smem_config(stages, hidden / splits, m, n, k)) > budget) --stages;
    k = fit_bf16_block_k(k, m, n, hidden, splits, stages, budget);
    return std::tuple{m, n, k, wm, wn, stages};
}

template <int Sm>
inline MegaGateConfig finish_config(MegaGateConfig config, int tokens, int hidden, int experts,
        int num_sms, int topk, bool full_scores, bool deterministic) {
    auto& [sms, m, n, k, wm, wn, stages, smem] = config.gemm;
    const int sk = config.num_split_k, wk = config.warp_k, padded = config.aligned_experts;
    const int budget = PpuHwParams::instance().tsm_per_cu;
    DG_HOST_ASSERT((Sm == 89 && k == 32) || k == 64 || k == 128 || k == 256 || k == 512);
    DG_HOST_ASSERT(wk == 1 || wk == 2 || wk == 4 || wk == 8);
    DG_HOST_ASSERT(!deterministic || wk == 1);
    DG_HOST_ASSERT(experts <= padded && padded <= mega_gate_layout::kMaxRoutedExperts);
    DG_HOST_ASSERT(n <= mega_gate_layout::kMaxRoutedExperts);
    smem = checked_tile_smem<Sm>(hidden, m, n, k, wm, wn, wk, stages, sk);
    DG_HOST_ASSERT(std::get<0>(smem) > 0);
    config.producers = sk * (padded / n);
    const int64_t grid = int64_t(ceil_div(tokens, m)) * config.producers;
    sms = std::min<int64_t>(num_sms, grid);
    if (Sm == 89 && sk > 1 && padded == group && stages > 2) {
        const auto shorter = bf16::get_smem_config(2, hidden / sk, m, n, k);
        const auto needed = ceil_div(grid, int64_t(num_sms));
        if (std::get<0>(smem) * needed > budget && std::get<0>(shorter) * needed <= budget)
            stages = 2, smem = shorter;
    }
    if (config.producers == 1) {
        const int stride = Sm == 89 && n == experts ? n : padded;
        std::get<0>(smem) = std::max(std::get<0>(smem), m * stride * 4);
    }
    DG_HOST_ASSERT(std::get<0>(smem) <= budget);
    if (!get_env<int>("DG_PRINT_CONFIGS", 0)) return config;
    const auto& [bytes, swizzle, padding] = smem;
    if constexpr (Sm == 89)
        print_mega_gate_config_once(fmt::format("MegaGateConfig(tokens={}, hidden={}, experts={}, topk={}, deterministic={}): "
            "MegaGateConfig(tile={}x{}x{}, warp={}x{}, stages={}, split_k={}, warp_k={}, threads={}, smem={}, sms={})",
            tokens, hidden, experts, topk, int(deterministic), m, n, k, wm, wn, stages, sk, wk, config.threads(), bytes, sms));
    else
        print_mega_gate_config_once(fmt::format("MegaGateConfig(num_tokens={}, hidden={}, num_routed_experts={}, num_sms={}, "
            "topk={}, arch_path=810E/CuTe-free, allow_split_full_scores={}, deterministic={}): MegaGateConfig(block_m={}, "
            "block_n={}, block_k={}, warp_m={}, warp_n={}, warp_k={}, num_split_k={}, aligned_experts={}, producers={}, "
            "num_launch_sms={}, threads={}, num_stages={}, smem_size={}, swizzle_mode={}, padding={})",
            tokens, hidden, experts, num_sms, topk, int(full_scores), int(deterministic), m, n, k, wm, wn, wk, sk, padded,
            config.producers, sms, config.threads(), stages, bytes, swizzle, padding));
    return config;
}

inline MegaGateConfig get_ppu0015_mega_gate_config(int tokens, int hidden, int experts, int num_sms,
        int topk, bool single_producer, const mega_gate_layout::KernelArgs& a,
        mega_gate_layout::ScoreFunc score, bool round_logits_to_bf16) {
    const auto& hw = PpuHwParams::instance();
    DG_HOST_ASSERT(tokens > 0 && hidden > 0 && experts > 0 && experts <= mega_gate_layout::kMaxRoutedExperts);
    DG_HOST_ASSERT(num_sms > 0 && topk >= 0 && topk <= 32 && hidden % 64 == 0);
    const int e = align(experts, group), budget = hw.tsm_per_cu;
    const bool bias = a.bias || a.image_token_mask;
    const bool wide = e > kMaxFullRowTileN, has_physical_map = a.routing.to_physical_map != nullptr;
    const bool standard = !a.fix_routing_mask && !a.force_random && !a.routing.num_shared_experts;
    const bool full_scores = a.bias && (!a.image_token_mask || (standard && !single_producer));
    // Prefer more warps for FP32 ranking, even when four candidates fit per lane.
    const bool standard_softmax = standard && score == mega_gate_layout::kSoftmaxScore;
    const bool bias_softmax = standard_softmax && a.bias && !single_producer;
    const bool plain_softmax = standard_softmax && !bias, masked_softmax = plain_softmax && a.mask;
    const int items = plain_softmax && !round_logits_to_bf16 ? 3 : 8;
    const bool deterministic = heuristics_runtime->get_deterministic_algorithms() || single_producer;
    const bool can_split = !deterministic && hidden >= 2048 && hidden % 128 == 0;
    const TileGrid grid{tokens, experts};
    const auto rows = [&](int producers, int step = 32, int resident = 1) {
        return align(ceil_div(tokens, std::max(1, resident * num_sms / producers)), step);
    };
    const int two_group_rows = rows(2, 1), half_rows = align(two_group_rows, 32), half_rows16 = align(two_group_rows, 16);
    const int half_e = e / 2, half_wn = half_e / 8;
    const int groups = e / group, blocks = ceil_div(tokens, 16), per_cu = rows(1, 1), square = e / 8;
    const int square_rows = full_scores && experts == e ? budget / (4 * e) / square * square : 0;
    const bool can_halve = groups % 2 == 0;
    const bool full = !wide && groups > 2 && hidden >= 2048 && blocks * 4 >= num_sms * 3;
    const int split_m = blocks <= num_sms ? 32 : std::min(half_rows, std::max(square_rows, group));
    const bool split_full = full_scores && full && (blocks <= num_sms || grid(split_m, e, 2) <= num_sms);
    const bool small = blocks * groups <= 2 * num_sms || (e == group && rows(4) <= hw.max_threads_per_cta / 4);
    int splits = can_split && (small || split_full) ? 2 : 1;
    const auto base = bf16::get_best_configs(tokens, experts, hidden / splits, splits, num_sms, GemmType::Normal);
    int sms, m, n, k, wm, wn, stages, warp_k = 1;
    std::tuple<int, int, int> smem;
    std::tie(sms, m, n, k, wm, wn, stages, smem) = base;
    const int max_warps = hw.max_threads_per_cta / 32;
    const bool image_sqrt = full_scores && a.image_token_mask && a.mask && !wide && experts == e &&
                            score == mega_gate_layout::kSqrtSoftplusScore;
    const auto routing_warps = [&](int bm, int bn, int sk) {
        const int extent = padded_experts_for_tile(experts, bn);
        return ceil_div(bm, sk * (extent / bn)) * ceil_div(extent, 32 * items);
    };
    const auto current_warps = [&] { return m / wm * (n / wn) * warp_k; };
    const int base_warps = current_warps();
    auto layout = std::tie(m, n, k, wm, wn, warp_k, stages, splits);
    auto take = [&](int bm, int bn, int bk, int bwm, int bwn, int wk, int st, int sk,
                    int limit = PpuHwParams::instance().tsm_per_cu) {
        const int bytes = std::get<0>(checked_tile_smem<89>(hidden, bm, bn, bk, bwm, bwn, wk, st, sk));
        if (!bytes || bytes > limit) return false;
        layout = std::tuple{bm, bn, bk, bwm, bwn, wk, st, sk};
        return true;
    };
    constexpr int wave_bk = 128;
    const int split_depth = hidden / 4, pipeline_depth = 4 * 3 * wave_bk;
    const bool deep_split = split_depth >= pipeline_depth;
    const int wave_rows = rows(4 * groups, 16), bm_wave = align(wave_rows, 32);
    const auto finish = [&] {
        // Trim unused rows without adding another CTA wave.
        if (splits > 1 && n == group && n < e && m > group && warp_k == 1 && (wide || !can_halve)) {
            const bool trim = !wide && (k == 64 || experts < e || hidden / splits > 4 * stages * k);
            const int height = rows(splits * groups, trim ? 16 : 32);
            if ((k == 128 || k == 64) && height < m && height > m - group / 2)
                take(height, n, k, trim ? 48 : 32, wn, 1, stages, splits);
        }
        // Prefer a full expert row if it removes a second routing pass without adding a CTA wave.
        if (image_sqrt && n < e && splits > 1 && warp_k == 1 && m > current_warps() * splits * grid.expert_tiles(n)) {
            const int sk = 32 / (e / square), bm = rows(sk);
            if ((bm / 32) * (e / square) < max_warps && grid(bm, e, sk) <= num_sms && align(tokens, bm) <= align(tokens, m))
                take(bm, e, 64, 32, square, 1, 3, sk);
        }
        // Keep parallel routing while trimming a half-empty tile or combining two row tiles.
        if (bias_softmax && wide && splits == 2 && m == wm && warp_k > 1 && n < group && e % n == 0) {
            if (tokens <= m / 2 && (n / wn) * (warp_k / 2) >= routing_warps(m / 2, n, splits))
                take(m / 2, n, k, wm / 2, wn, warp_k / 2, stages, splits);
            else if (tokens > m && tokens <= 2 * m && grid(m, n, splits) <= num_sms &&
                     4 * (n / wn) >= routing_warps(2 * m, n, 4))
                take(2 * m, n, k, wm / 2, wn, 1, stages, 4);
        }
        // Keep enough output warps per row for parallel Top-k after repartitioning K.
        if ((masked_softmax && splits > 1 && warp_k > 1) || (bias_softmax && splits > 2)) {
            const int needed = routing_warps(m, n, splits), width = bias_softmax ? 32 : 16;
            if (current_warps() < needed && (m / 16) * (n / width) >= needed)
                take(m, n, k, 16, width, 1, stages, splits);
        }
        // Spread the on-chip softmax across more warps when a warp owns several rows.
        if (bias_softmax && splits == 1 && n == e && wm == wn && wm % 32 == 0 && m > 2 * current_warps())
            take(m, n, k, wm / 2, wn, warp_k, stages, splits);
        // Preserve the aligned Top-k template width when dropping whole padding warps from a single CTA row.
        const int padded = padded_experts_for_tile(experts, n);
        if (score == mega_gate_layout::kSigmoidScore && !round_logits_to_bf16 && splits == 1 && warp_k == 1 &&
            n == e && e >= 3 * group && experts < e && experts % wn == 0 && experts / wn < 32 &&
            take(m, experts, k, 32, wn, 1, stages, 1)) {
            // Swap the warp axes only if a taller tile reduces total rows scheduled per CU.
            const int side = wn, taller = align(m, side);
            const int capacity = budget / (n * int(sizeof(float))) / side * side;
            if (taller > m && taller * padded * int(sizeof(float)) <= budget &&
                align(per_cu, taller) < align(per_cu, m))
                take(taller, n, k, wn, wm, 1, stages, 1);
            // Compact scores can fit another warp row. Prefer it only when it saves a wave.
            if (capacity > m && ceil_div(per_cu, capacity) < ceil_div(per_cu, m))
                take(capacity, n, k, side, side, 1, stages, 1);
        }
        return finish_config<89>({{sms, m, n, k, wm, wn, stages, smem}, splits, warp_k, padded, 0},
                                 tokens, hidden, experts, num_sms, topk, full_scores, deterministic);
    };
    // Rank single-wave candidates by routing parallelism, breaking ties by tile area.
    if (standard && full_scores && score == mega_gate_layout::kSqrtSoftplusScore && !round_logits_to_bf16 &&
        (groups > 2 || experts == group) && !wide && can_split && blocks <= num_sms) {
        const int padded = align(tokens, (experts < e || split_depth > pipeline_depth) ? wave_rows : bm_wave);
        const int warp_budget = groups == 1 ? 3 * max_warps / 4 : max_warps;
        std::pair<int, int> best{};
        for (int bn = group / 2; bn <= 2 * group; bn += 16) {
            if (e % bn) continue;
            for (int sk : {8, 4}) {
                const int producers = sk * (e / bn), bm = rows(producers, 16);
                const auto count = grid(bm, bn, sk);
                if (count > num_sms || 4 * count < 3 * num_sms || hidden % (sk * wave_bk)) continue;
                const bool fits = std::get<0>(bf16::get_smem_config(4, hidden / sk, bm, bn, wave_bk)) <= budget;
                const int st = bn <= group && fits ? 4 : 3;
                if (hidden / sk < st * wave_bk) continue;
                if (st == 3 && (bn < group || wave_rows < group || align(tokens, bm) >= padded)) continue;
                // Reserve warp capacity for the longer single-group reduction.
                if (groups == 1 && (sk != 8 || bn == e || bm <= bn / 2 || st != 4)) continue;
                const int area = ceil_div(bm * bn, warp_budget), height = align(ceil_div(area, 16), 16);
                const int bwm = st == 4 ? 16 : (bm % height == 0 ? height : 32), bwn = align(ceil_div(area, bwm), 16);
                const int parallelism = blocks == 1 ? int(count) : bm / bwm * (bn / bwn) / ceil_div(bm, producers);
                const auto rank = std::pair{parallelism, -bm * bn};
                if (rank > best && take(bm, bn, wave_bk, bwm, bwn, 1, st, sk)) best = rank;
            }
        }
        // Shorten the K loop while keeping a single wave and enough warps for routing.
        if (best.first && groups > 2 && a.image_token_mask && wm == 16 && wn == 16) {
            constexpr int sk = 8;
            const int producers = sk * (e / n);
            if (n < group && n % producers == 0 && rows(producers) == n && grid(n, n, sk) <= num_sms &&
                hidden / sk >= stages * k) {
                take(n, n, k, wm, 2 * wn, 1, stages, sk);
            } else if (splits == 4 && 4 * current_warps() >= 3 * max_warps && hidden / sk >= 3 * wave_bk) {
                // Keep the expert groups if two CTAs can share the CU's pipeline budget.
                if (grid(m, n, sk) <= 2 * num_sms && take(m, n, wave_bk, wm, 2 * wn, 1, 3, sk, budget / 2))
                    return finish();
                const int bm = rows(2 * sk, 16), width = align(ceil_div((bm / wm) * half_e, max_warps), 16);
                if (grid(bm, half_e, sk) <= num_sms && align(tokens, bm) <= align(tokens, m))
                    take(bm, half_e, wave_bk, wm, width, 1, 3, sk);
            }
        }
        if (best.first) return finish();
    }
    // Fit a single wave first. Widen N only when the smaller expert tile runs out of rows.
    const auto balanced = [&] {
        for (int bn : {group, 2 * group, e}) {
            if (e % bn || 2 * (e / bn) > num_sms) continue;
            const int bm = rows(2 * (e / bn));
            // Keep narrow expert groups while a deeper M tile can still use BK128.
            if (bias_softmax && bn == group && bm > group && bm <= 3 * group / 2 &&
                take(bm, bn, wave_bk, 32, 32, 1, 3, 2)) return true;
            if (bm > group || (!wide && bm >= bn && 4 * bn <= e)) continue;
            const int bwn = bm * (bn / 32) > hw.max_threads_per_cta ? 64 : 32;
            if (take(bm, bn, fit_bf16_block_k(128, bm, bn, hidden, 2, 3, budget), 32, bwn, 1, 3, 2)) return true;
        }
        const int bn = std::gcd(e, 2 * group), tiles = e / bn;
        if (!wide || tiles > num_sms) return false;
        const int target = bn * 5 / 4, max_rows = bn * 3 / 2, split_rows = rows(2 * tiles, 1);
        const int sk = 2 * tiles <= num_sms && split_rows <= (bias_softmax ? max_rows : target) ? 2 : 1;
        const int count = sk == 2 ? split_rows : rows(tiles, 1);
        const int waves = count <= max_rows ? 1 : ceil_div(count, target);
        int bm = align(ceil_div(count, waves), 16);
        if (bm % 48) bm = align(bm, 32);
        const int larger = align(bm, 64);
        const bool paired = waves == 1 && (bias_softmax || masked_softmax);
        // Two resident CTAs share the CU budget. With split-K=2 the producer count also doubles.
        const auto take_pair = [&](int h, int split) { return take(h, bn, 64, h / 2, bn / 4, 1, 2, split, budget / 2); };
        const auto take_half = [&](int h, int wm) { return take(h, half_e, 64, wm, half_wn, 1, 3, sk); };
        const int half = rows(tiles), paired_height = rows(tiles, 32, 2);
        if (paired && (masked_softmax ? half >= bn / 2 : half > bn / 2) && half <= max_rows / 2 &&
            (sk == 1 || 2 * half < larger) && take_pair(half, 2)) return true;
        if (sk == 2) {
            if (bias_softmax && can_halve && bm > bn) {
                const int height = rows(4);
                if (height * half_e < larger * bn && take_half(height, 64)) return true;
                if (2 * half_rows16 < height && half_rows16 * e < larger * bn &&
                    take(half_rows16, half_e, 64, half_rows16, half_wn, 1, 2, sk, budget / 2)) return true;
            }
            if ((paired && bm > bn) || (bm % 32 == 0 && larger <= bn && align(tokens, larger) <= align(tokens, bm)))
                bm = larger;
        } else if (can_halve) {
            // Fit complete pairs of expert groups per wave before combining waves.
            const bool tall = waves == 1 && bm >= bn;
            if (masked_softmax && (tall || (waves == 2 && two_group_rows <= target))) {
                const int step = tall && half_rows <= half_e / 2 ? 32 : 16;
                const int height = align(ceil_div(two_group_rows, waves), step);
                if (height % 48 == 0 && height < bn && take_half(height, height / 3)) return true;
                if (!tall && take_half(height, height / 2)) return true;
                if (tall && bm % (6 * half_wn) == 0 && take(bm, bn, 64, half_wn, bn / 4, 1, 3, 1)) return true;
                if (tall && bm % 32 == 0 && 2 * paired_height <= larger && take_pair(paired_height, 1)) return true;
            }
            if (waves == 1 && bm % 64) {
                const bool narrow = paired && bm < bn;
                const int limit = masked_softmax && narrow ? larger : bm;
                if (narrow && half_rows16 * half_e <= bm * bn && take_half(half_rows16, half_wn)) return true;
                if (half_rows * half_e <= limit * bn && take_half(half_rows, half_rows / 2)) return true;
                if (narrow && paired_height <= bn / 2 && take_pair(bn / 2, 1)) return true;
            }
        }
        const int warps_m = bm % 64 == 0 ? 4 : bm % 32 == 0 ? 2 : 3;
        const int st = std::min(4, budget / (128 * (bm + bn)));
        return st >= 2 && take(bm, bn, 64, bm / warps_m, bn / (warps_m == 4 ? 4 : 8), 1, st, sk);
    };
    if (bias_softmax && can_split) {
        // Keep full softmax rows on chip when a second K slice would grow the tile.
        const int row_tile = rows(1);
        if (full && half_rows > 3 * group / 4 && row_tile < group) {
            // Split the expert row if it saves tile area and the groups still fit one wave.
            const int wn = row_tile / 32 * (e / 32) <= max_warps ? 32 : 64;
            if (can_halve && wn > 32 && half_rows16 < 2 * row_tile &&
                take(half_rows16, half_e, 64, 48, 32, 1, 4, 1)) return finish();
            if (take(row_tile, e, 64, 32, wn, 1, 3, 1)) return finish();
        }
        if (wide && num_sms >= 16) {
            const int bm = rows(16, 16), bn = e / 4;
            if (bm > bn / 2 && bm <= group && routing_warps(bm, bn, 4) <= max_warps &&
                take(bm, bn, wave_bk, 16, bn / 4, 1, 3, 4)) return finish();
        }
        if (!small && (wide || (full && rows(4) <= group)) && balanced()) return finish();
    }
    [&] {
        // Once paired CTAs overflow, fill one wave up to the last complete expert tile.
        if (can_split && splits == 1 && e == group && per_cu > group / 2 && per_cu <= group &&
            take(rows(1, 16), e, wave_bk, 16, 32, 1, 4, 1)) return;
        if (deterministic || (splits == 1 && e == group && blocks < num_sms * 8)) {
            const int bn = single_producer ? e : group;
            const bool paired = can_split && 2 * ceil_div(tokens, 32) >= num_sms && per_cu <= 64;
            const int bk = std::get<0>(bf16::get_smem_config(2, hidden, 16, bn, 64)) > budget ? 32 : 64;
            layout = std::tuple{paired ? 32 : 16, bn, paired ? 128 : bk, 16, 16, 1, paired ? 3 : 2, 1};
            return;
        }
        if (splits == 1 && !bias && groups > 2 && can_split && hidden % 256 == 0 && balanced()) return;
        if (splits == 1 && full) {
            // Bridge the last split-K wave and the first on-chip wave without rounding BM to a power of two.
            if (image_sqrt && can_split && square_rows > group && !round_logits_to_bf16) {
                if (half_rows <= budget / (4 * e) && grid(half_rows, e, 2) <= num_sms &&
                    take(half_rows, e, 64, half_rows / 2, 32, 1, 3, 2)) return;
                if (per_cu <= 2 * square && 2 * square <= square_rows && take(2 * square, e, 64, 32, square, 1, 3, 1)) return;
            }
            const int extent = next_power_of_two(std::clamp(per_cu, 16, 128));
            // Keep the BF16 warp count when the full row fits in shared memory.
            const int height = std::min(m, budget / (e * int(sizeof(float)))) / wm * wm;
            if (n == e && height > extent) {
                int width = wn;
                while (width % 32 == 0 && height / wm * (n / width) < base_warps) width /= 2;
                if (take(height, n, k, wm, width, 1, stages, 1)) {
                    if (square_rows > group && wm == wn && m < per_cu) m = std::min(m, align(ceil_div(per_cu, 2), wm));
                    return;
                }
            }
            const int waves = ceil_div(per_cu, extent);
            const int bm = !bias && extent >= 64 ? align(ceil_div(per_cu, waves), 32) : extent;
            layout = std::tuple{bm, e, 64, bm <= 32 ? bm : bm / 2, bm == 16 ? 32 : square, 1, 3, 1};
            int& width = wm >= wn && wm % 32 == 0 ? wm : wn;
            if (!bias && width % 32 == 0 && 2 * current_warps() <= max_warps) width /= 2;
            const int cols = e / (4 * wn);
            if (m < extent && waves > 1 && half_rows < 2 * waves * m && e % (4 * wn) == 0)
                take(half_rows, e / 2, k, half_rows % wm ? half_rows / cols : wm, 2 * wn, 1, stages, 1);
            return;
        }
        if (splits == 2) {
            // Small grids spread the input over expert and K partitions.
            const int producers = 4 * (e / 32), height4 = rows(producers, 16);
            const int sk = producers < num_sms && hidden % 1024 == 0 && hidden >= 3072 && height4 <= std::min(m, 32) ? 4 : 2;
            const int height = sk == 4 ? height4 : grid(16, 32, 2) > num_sms ? 32 : 16;
            const int depth = std::clamp(stages + (height < m), 2, 3);
            const int token_tile = wide && !bias ? std::min(height, align(tokens, 16)) : height;
            for (int bn = 32; bn <= e / 4; bn += 16) {
                if (e % bn || grid(height, bn, sk) > num_sms) continue;
                const bool deepen = !bias && !wide && bn >= group;
                const int limit = height > 16 && !deepen ? std::min(budget, std::get<0>(smem)) : budget;
                const int bk = fit_bf16_block_k(deepen ? std::max(k, 256) : k, height, bn, hidden, sk, depth, limit);
                if (take(token_tile, bn, bk, token_tile, 16, std::clamp(bk / 64, 1, 4), depth, sk, limit)) return;
            }
            if (split_full && square_rows > group && split_m >= group &&
                take(split_m, e, 64, split_m % 32 ? square : 32, split_m % 32 ? square : 64, 1, 3, 2)) return;
            if (split_full && n < e && e % n == 0 && k > 64 && grid(m, n, 2) <= num_sms &&
                take(m, n, k, wm, wn, 2, 2, 2)) return;
            const int bn = std::min(half_e, group), needed = rows(2 * (e / bn), 16);
            int bm = bn == group ? next_power_of_two(needed) : needed > 2 * bn ? align(needed, 32) : needed;
            const bool compact = !bias && bn == group && ceil_div(tokens, align(needed, 32)) > ceil_div(tokens, bm);
            if (compact) bm = align(needed, 32);
            const int st = std::clamp(stages, 2, 3), bk = fit_bf16_block_k(k, bm, bn, hidden, 2, st, budget);
            const int bwm = bn < group && bm <= 2 * bn ? 16 : std::gcd(bm, 32);
            if ((!split_full || bm <= 2 * split_m) && grid(bm, bn, 2) <= num_sms &&
                take(bm, bn, bk, bwm, bn / 4, bn < group || compact || bk < 128 ? 1 : 2, st, 2)) return;
            if (split_full) {
                // Repack the BF16 tile into one wave before falling back to a full row.
                const int slots = e % n ? 0 : num_sms / (splits * (e / n));
                const int row_m = slots ? align(ceil_div(tokens, slots), 16) : 0;
                if (row_m && row_m <= 2 * split_m && row_m * n <= split_m * e &&
                    take(row_m, n, 64, std::gcd(row_m, wm), wn, 1, std::min(stages, 2 * k / 64), splits)) return;
                layout = std::tuple{split_m, e, 64, std::gcd(split_m, split_m >= 128 ? 64 : 32),
                                    split_m == 32 ? 32 : square, 1, 3, splits};
                return;
            }
        }
        std::tie(m, n, k, wm, wn, stages) = normalize_dense_tile<89>(tokens, hidden, experts, num_sms, splits, base);
        if (!full_scores || splits != 1 || n != e || n == group) return;
        const int limit = budget / 2, capacity = limit / (n * 4) / 16 * 16, count = ceil_div(per_cu, 2);
        const int bm = align(ceil_div(count, ceil_div(count, capacity)), 16);
        if (m / wm != n / wn && m > capacity && take(bm, n, 64, bm, 32, 1, 2, 1, limit)) return;
        if (count <= capacity && wm == m && m >= 2 * wn && (stages < 3 || k > 64) && bm < m && grid(bm, n, 1) > num_sms)
            take(bm, n, 64, bm, wn, 1, 3, 1, limit);
    }();
    for (auto [width, tile, limit] : {std::tuple{&wn, n, 128}, std::tuple{&wm, m, 256}})
        for (int next = *width + 16; next <= std::min(tile, limit) && current_warps() > max_warps; next += 16)
            if (tile % next == 0) *width = next;
    const auto blocks_before = grid(m, n, splits);
    const bool overflow = splits == 1 && blocks_before > num_sms && (n < e || (!full && groups > 1));
    if (full_scores && can_split && !wide && overflow) {
        const int sk = n == e ? 2 : 4, bm = rows(sk);
        const bool large = sk == 4 && bm * (e / 32) > hw.max_threads_per_cta;
        const int st = large || sk == 2 ? 3 : std::clamp(bm / 32, 2, 4);
        if (sk <= num_sms) take(bm, e, 64, large && bm % 48 == 0 ? 48 : 32, large ? 64 : 32, 1, st, sk);
    }
    if (splits == 1) return finish();
    const bool pack_groups = full_scores && !wide && groups >= 2, one_wave = 4 * groups <= num_sms;
    const auto take_group = [&](int height, int warp_m, int wk, int depth, int sk = 4) {
        return take(height, group, wave_bk, warp_m, 32, wk, depth, sk);
    };
    const bool padded = bm_wave == group && experts < e && grid(group / 2, group, 2) <= num_sms;
    const bool packed = pack_groups && (padded || (one_wave && bm_wave >= group && bm_wave < 2 * group &&
                                                 (groups > 2 || bm_wave == group)));
    const auto try_wave = [&](int bm) {
        if (padded) return take_group(group / 2, 32, 2, 4, 2);
        if (bm > 3 * group / 2) return take(bm, group, 64, 32, 32, 1, 4, 4);
        if (bm == group && experts == e && split_depth > pipeline_depth)
            return align(tokens, bm) - tokens >= bm / 4 ? take_group(bm, bm / 2, 2, 3) : take_group(bm + 16, 48, 1, 3);
        const int height = align(bm, group / 2);
        return take_group(height, height / 4, 1, 3);
    };
    if (packed && try_wave(bm_wave)) return finish();
    // Doubling the shorter dimension minimizes operand traffic for the same CTA count.
    const bool one_warp_m = m == wm;
    if (full_scores && splits == 2 && (!one_warp_m || warp_k == 2) && blocks_before <= num_sms) {
        const int max_stages = std::min(4, stages + one_warp_m), depth = k * max_stages;
        for (bool grow_m : {m < n, m >= n}) {
            const int bm = grow_m ? 2 * m : m, bn = grow_m ? n : 2 * n;
            if (e % bn || grid(bm, bn, 4) != blocks_before) continue;
            if (bias_softmax && wide && routing_warps(bm, bn, 4) > max_warps) continue;
            const int bwn = one_warp_m ? wn : bn < group ? 16 : std::gcd(bn, 32);
            const int bwm = one_warp_m || (!grow_m && n < group) ? wm : std::gcd(bm, 32);
            const int min_stages = bn == e && bm <= 4 * std::max(base_warps, current_warps()) ? 4 : 3;
            for (int bk = k; bk >= 64; bk /= 2) {
                const int st = one_warp_m ? max_stages : std::clamp(depth / bk, min_stages, 4);
                if (st * bk <= std::min(depth, hidden / 8) && take(bm, bn, bk, bwm, bwn, 1, st, 4)) break;
            }
            if (splits == 4) break;
        }
    }
    // A parallel Top-k tile must cover every row within the CTA and shared memory budgets.
    const auto take_parallel = [&](int bm, int bn, int bk, int bwm, int bwn, int wk, int st, int sk) {
        if (wide && (e % bn || st > 4 || hidden / sk < 2 * st * bk)) return false;
        const int warps = bm / bwm * (bn / bwn) * wk;
        return grid(bm, bn, sk) <= 2 * num_sms && warps >= routing_warps(bm, bn, sk) &&
            take(bm, bn, bk, bwm, bwn, wk, st, sk, wide && tokens <= m ? budget : budget / 2);
    };
    if (wide && plain_softmax && splits == 2 && grid(m, n, 2) <= num_sms && (warp_k > 1 || (m > 2 * wm && m < n))) {
        const int bwm = warp_k == 1 ? m / 2 : wm;
        const bool grow = n > group && grid(2 * m, n, 4) == blocks_before;
        const bool tail = one_warp_m && !grow && tokens % m && 2 * (tokens % m) <= m;
        if (tokens <= m) take_parallel(m, n, k, bwm, wn, warp_k, stages + 1, 2);
        else if (!tail || !take_parallel(m, n / 2, 256, bwm, wn, 4, stages, 2))
            take_parallel(grow ? 2 * m : m, grow ? n / 2 : n, 128, bwm, wn, 2, one_warp_m ? stages : 2, 4);
    }
    // Repartition N only if the new grid fits in one wave.
    if (experts == e && groups > 2) {
        const bool halve = !bias && wide && splits == 2 && n == 2 * group && k == 64;
        const int bm = halve ? 2 * m : bm_wave, bwm = std::max(32, align(ceil_div(bm, 4), 16));
        const auto count = grid(bm, group, splits);
        if (halve && count <= num_sms) take(bm, group, m == group ? k : 128, bwm, 32, 1, m == group ? 4 : 3, splits);
        else if (full_scores && splits == 4 && n < e && !one_warp_m && bm * group <= m * n &&
                 count <= num_sms && count > grid(m, n, splits))
            take(bm, group, fit_bf16_block_k(128, bm, group, hidden, splits, 3, budget), bwm, 32, 1, 3, splits);
    }
    // Trade a deep K tile for another pipeline stage without losing CTA residency.
    if (warp_k > 1 && stages == 3 && hidden / splits / k > stages + 1) {
        const int step = 64 * warp_k;
        const bool row = full_scores && m == wm;
        const bool wide_row = row && splits == 2 && k == step && warp_k >= 4 &&
                              (n > 2 * m || (n == 2 * m && experts <= 4 * n));
        const bool narrow = row && k == 2 * step && tokens > m;
        const int sk = (wide_row && n == 2 * m) || (narrow && m == n && splits == 2) ? 4 : splits;
        const auto resident = ceil_div(grid(m, n, sk), int64_t(num_sms));
        if (narrow || k <= step || hidden / splits / k == stages + 2)
            take(m, n, (wide_row || narrow) ? k / 2 : k, wm, wn, wide_row ? warp_k / 2 : warp_k, stages + 1, sk,
                 std::min<int64_t>(budget - 1, budget / resident));
    }
    // Keep K parallelism across the transition to wider expert tiles.
    if (splits == 2 && warp_k == 2 && stages == 2 && k == 2 * n && n == group)
        take(m, n, k / 2, wm, wn, warp_k, 4, splits);
    if (full_scores && warp_k == 1 && m == wm && n >= 4 * m && groups <= 2 && grid(2 * m, e / 4, 2) <= 2 * num_sms)
        take(2 * m, e / 4, k, 2 * wm, 16, k / 64, 4, 2, budget / 2);
    // Spread an underfilled expert grid across two resident CTAs per CU.
    if (!bias && !wide && splits == 2 && warp_k > 1) {
        if (n == group && stages >= 3 && grid(m, n, splits) < num_sms) {
            const int height = rows(splits * groups), bn = 2 * wn;
            if (height < m && height > m / 2) take(height, n, k, height / 2, wn, warp_k, 4, splits);
            else if (e % bn == 0) {
                const bool single = m == wm;
                const int bm = single ? 2 * m : m + 16, sk = single ? splits : 2 * splits;
                const auto count = grid(bm, bn, sk);
                const bool fits = count <= 2 * num_sms;
                if (plain_softmax && (has_physical_map || !fits) &&
                    take_parallel(rows(sk * (e / bn), 16, 2), bn, k, 16, 16, 1, stages - 1, sk)) return finish();
                if (fits && count > num_sms) take(bm, bn, k, single ? wm : bm, wn, warp_k, stages - 1, sk, budget / 2);
                else if (!fits && plain_softmax && has_physical_map && wm % (16 * warp_k) == 0)
                    take(m, n, k, wm / warp_k, wn, 1, stages, splits);
            }
        }
        // Move K parallelism from warps to CTAs without changing the loop count.
        const int bn = std::max(n, 2 * wm), depth = std::min(4, budget / (2 * (m + bn) * k));
        if (splits == 2 && n < group && wm > wn && warp_k % 2 == 0 && k % 2 == 0 && depth >= 3 &&
            experts % bn == 0 && grid(m, bn, 2 * splits) <= 2 * num_sms)
            take(m, bn, k / 2, wm, wn, warp_k / 2, depth, 2 * splits, budget / 2);
    }
    // Four-way reductions can use a 4x4 warp grid without changing CTA coverage.
    if (splits == 4 && warp_k == 1 && k == 64 && m <= e) {
        if (m >= group && n >= group && current_warps() > 16) take(m, n, k, m / 4, n / 4, 1, stages, splits);
        else if (n == e && n >= 2 * m && stages == 3) take(m, n, k, wm, wn, 1, 4, splits);
    }
    // Narrow tiles depend on the warp layout selected above.
    if (pack_groups && !packed) {
        const int bm = wave_rows, half = group / 2;
        if (one_wave && groups > 2 && n > half && bm <= half) {
            const int bk = fit_bf16_block_k(bm < half ? 256 : 128, bm, half, hidden, 2, 4, budget);
            take(bm, half, bk, bm < half ? bm : bm / 2, 16, bk / 64, 4, 2);
        } else if (one_wave && bm >= half && bm_wave < group && (k < group || (bm > half && n == group && (bm != m || deep_split)))) {
            const int height = groups == 2 ? bm_wave : bm;
            take_group(height, height % 32 ? height : height / 2, 2, 4);
        }
        if (warp_k > 1 && experts == e && groups > 2 && m == n && n == half && bm_wave == m)
            take_group(m + 16, m + 16, 2, 4);
        else if (splits == 2 && n > group && n < 2 * group && k == 64 && grid(m, n, splits) <= num_sms) {
            // A deeper K tile amortizes the longer loop after split-K drops.
            const int height = rows(splits * groups, 16);
            const int rounded = experts < e || hidden / splits > 4 * stages * n ? align(m, 32) : m;
            if (height <= group + 32 && (experts < e || (rounded > m && align(tokens, rounded) < align(tokens, height))))
                take_group(height, height % 32 ? 48 : 32, 1, 3, splits);
            else
                take(rounded, n, 128, rounded % 32 ? wm : 32, n / 4, 1, 3, splits);
        }
    }
    if (!bias && !wide && m == group && n == 2 * group && splits == 2 && k == 64 && grid(m, n, splits) <= num_sms)
        take(m, n, k, wm, 64, 1, 4, splits);
    // Split a wide expert tile if four row blocks still fit in one wave.
    if (!wide && n == 2 * group && warp_k == 1 && experts == e) {
        const int bm = rows(splits * groups);
        const bool deep = bm <= 3 * group / 2;
        if (bm >= group && bm < 2 * group && bm <= 2 * m && (m > group / 2 || k == 128) && splits * groups <= num_sms)
            take(bm, group, deep ? 128 : 64, 32, 32, 1, deep ? 3 : 4, splits);
    }
    // Merge row tiles. Round the area-preserving width to whole warps and budget SMEM per resident CTA.
    if (plain_softmax && warp_k > 1 && tokens > m && e % n == 0) {
        const int bm = align(tokens, wm), width = align(ceil_div(m * n, bm), wn);
        const int bn = e % width ? n : width, count = splits * (e / bn), side = align(ceil_div(tokens, 2), wm);
        const auto current = grid(m, n, splits);
        if (bm <= 2 * bn && count < current && count <= 2 * num_sms)
            take(bm, bn, k, wm, wn, warp_k, stages, splits, budget / ceil_div(count, num_sms));
        else if (current > num_sms && m < side && side < n && e % side == 0 && grid(side, side, splits) < current)
            take(side, side, k, wm, wn, warp_k, stages, splits, budget / 2);
    }
    // Compare quarter-row and grouped tiles within one wave.
    if (full_scores && experts == e) {
        const int bn = e / 4, bm = rows(16);
        const auto count = grid(bm, bn, 4);
        if (count > num_sms) return finish();
        if (deep_split && bm > 64 && bn <= bm && 2 * bm <= 3 * bn && (n <= bn || count >= grid(m, n, splits))) {
            const auto compact = grid(bm / 2, group, 4);
            if (compact > count && compact <= num_sms) take_group(bm / 2, bm / 2, 2, 4);
            else take(bm, bn, wave_bk, bm / 2, 32, 2, 4, 4);
        } else if (warp_k > 1 && n <= bn && (deep_split || bm == 2 * bn) && bn <= 2 * bm &&
                   (std::max(bm, bn) < 2 * std::min(bm, bn) || 2 * tokens >= 3 * bm))
            take(bm, bn, wave_bk, 32, 16, 2, 4, 4);
    }
    return finish();
}

// PPU0010 derives routing flags once and keeps the BF16 fallback alongside the selected tile.
struct PPU0010_GateLayout {
    int tokens, hidden, experts, num_sms, topk;
    const mega_gate_layout::KernelArgs& args;
    mega_gate_layout::ScoreFunc score;
    const bool deterministic = heuristics_runtime->get_deterministic_algorithms();
    const bool allow_split_full_scores = args.bias && !args.image_token_mask;
    const bool use_sqrtsoftplus = score == mega_gate_layout::kSqrtSoftplusScore;
    const bool unbiased = !args.bias && !args.image_token_mask, masked_no_bias = unbiased && args.mask;
    const bool masked_softmax = masked_no_bias && score == mega_gate_layout::kSoftmaxScore;
    const bool plain_softmax = unbiased && score == mega_gate_layout::kSoftmaxScore && !args.mask &&
        !args.fix_routing_mask && !args.force_random && !args.routing.to_physical_map &&
        !args.routing.unmapped_topk_idx && !args.routing.num_shared_experts;

    const TileGrid grid{tokens, experts};
    int64_t ctas_per_cu(int bm, int bn, int sk) const { return ceil_div(grid(bm, bn, sk), int64_t(num_sms)); }
    int token_slots(int bn, int sk, int resident = 1) const { return resident * num_sms / (sk * grid.expert_tiles(bn)); }
    int rows_for_slots(int slots, int multiple = 16) const { return slots ? align(ceil_div(tokens, slots), multiple) : 0; }
    int shared_bytes(int m, int n, int k, int st, int sk) const {
        return std::get<0>(bf16::get_smem_config(st, hidden / sk, m, n, k));
    }

    // Large grids split K only when full-row routing fits in one wave.
    int full_split_rows() const {
        if (!allow_split_full_scores || e <= 2 * group || e > kMaxFullRowTileN) return 0;
        const int values = e / 32, r = ceil_div(32, values), m = rows_for_slots(num_sms / 2, 32);
        const int work = (2 * r + 1) * values + 2 * (r + 1) * topk;
        return work <= 5 * 32 && (m < group || (m == group && hidden >= 16 * e)) ? m : 0;
    }

    struct Tile { int m, n, k, wm, wn, wk, stages, splits; };
    bf16::ConfigResult dense{};
    const PpuHwParams& hw = PpuHwParams::instance();
    const int e = align(experts, group), rows = ceil_div(tokens, num_sms);
    const int quarter_sms = num_sms / 4, quarter_rows = rows_for_slots(quarter_sms), narrow = std::max(64, e / 4);
    const bool padded = e > experts, full_sqrt = use_sqrtsoftplus && !padded;
    Tile best{};
    bool trim_padding = false;
    int wave_m(int n, int sk, int blocks = 1) const { return rows_for_slots(token_slots(n, sk, blocks)); }

    enum class Partition { Exact, Balanced, Trimmed };
    bool consider(Tile t, int resident = 0, Partition mode = Partition::Exact, int wave_limit = 0) {
        auto& [m, n, k, wm, wn, wk, st, sk] = t;
        // Trim only the MMA width. Routing and FP32 scores keep the aligned row stride.
        const int width = mode == Partition::Trimmed ? experts : n;
        int bytes = std::get<0>(checked_tile_smem<80>(hidden, m, width, k, wm, wn, wk, st, sk));
        if (!bytes || (mode != Partition::Balanced && (hidden / k) % sk)) return false;
        const int aligned_n = padded_experts_for_tile(experts, n), groups = aligned_n / n;
        if (aligned_n > std::max(e, kMaxFullRowTileN)) return false;
        if (sk == 1 && groups == 1) bytes = std::max(bytes, 4 * m * n);
        const int warps = (m / wm) * (width / wn) * wk;
        const int blocks = std::min(hw.tsm_per_cu / bytes, hw.max_warps_per_cu / warps);
        const int64_t producers = groups * sk;
        if (wave_limit && ceil_div(tokens, m) * producers > int64_t(num_sms) * std::min(blocks, wave_limit)) return false;
        if (blocks < std::max(resident, 1) || (resident && producers > int64_t(blocks) * num_sms)) return false;
        best = t;
        trim_padding = mode == Partition::Trimmed;
        return true;
    }

    static Tile bk64(int m, int n, int sk, int wm = 32, int wn = 32, int stages = 0) {
        return {m, n, 64, wm, wn, 1, stages ? stages : (sk == 1 ? 3 : 2), sk};
    }
    static Tile bk128(int m, int n, int sk, int wm = 32, int wn = 32, int stages = 3) {
        return {m, n, 128, wm, wn, 2, stages, sk};
    }
    bool fits_wave(Tile t, int limit = 0, Partition mode = Partition::Exact) {
        return consider(t, 0, mode, limit ? limit : hw.max_warps_per_cu);
    }
    bool balanced_wave(Tile t, int limit = 0) { return fits_wave(t, limit, Partition::Balanced); }
    bool reserve_wave(Tile t, int slots, Partition mode = Partition::Exact) { return consider(t, slots, mode, slots); }

    void base(int sk) {
        auto [m, n, k, wm, wn, st] = normalize_dense_tile<80>(tokens, hidden, experts, num_sms, sk, dense);
        if (m / wm * (n / wn) * 32 > hw.max_threads_per_cta) m = wm;
        if (!consider({m, n, k, wm, wn, 1, st, sk})) consider(bk64(16, group, 1, 16, 16, 2));
    }
    // For a narrow expert row, trade K slices for M as the grid fills.
    bool narrow_rows() {
        const int m = quarter_rows;
        if (m <= 64 || hidden < 2048 || hidden % 512) return false;
        const int wm = std::gcd(m, 32);
        if (m <= 96) return fits_wave(bk64(64, 64, 8, 16, 32, 3), 5) || consider(bk128(m, 64, 4, wm, 512 / wm), 2);
        if (m <= group) {
            const int st = shared_bytes(group, e, 128, 4, 4) > hw.tsm_per_cu ? 3 : 4;
            if (masked_no_bias && fits_wave(bk64(64, 64, 5, 16, 32, 3), 5)) return true;
            return fits_wave(bk64(112, 64, 8, 16), 4) || consider(bk128(group, e, 4, 32, 32, st), 1);
        }
        if ((m <= 144 && consider(bk128(144, e, 4, 48), 1)) || fits_wave(bk64(96, 64, 8), 6)) return true;
        // Trade the second expert group for a deeper full-row split while it fits.
        const bool split_sqrt = allow_split_full_scores && use_sqrtsoftplus;
        if (split_sqrt && fits_wave(bk64(64, e, 5, 32, 32, 3), 3)) return true;
        if (ctas_per_cu(64, 64, 4) <= 5) return consider(bk64(64, 64, 4, 16, 32, 3), 5);
        if (fits_wave(bk64(64, e, 4, 32, 32, 3), 3)) return true;

        // Keep two K producers while the full row still fits in one wave.
        const int sk = ctas_per_cu(192, e, 2) == 1 ? 2 : 1, height = wave_m(e, sk);
        if (height <= 96) return consider({96, e, 128, 16, 32, 1, 3, sk}, 1);
        if (height <= 144) return consider(height > group ? bk128(144, e, sk, 48) : bk128(group, e, sk, 32, 32, 4), 1);
        // Larger rows can merge K inside a single CTA.
        if (split_sqrt && sk == 2 && fits_wave(bk128(96, e, 1, 32, 32, 4), 1)) return true;
        return sk == 2 && consider({align(height, 32), e, 128, 32, 32, 1, 3, sk}, 1);
    }
    // Fill one wave with K producers, increasing BM only when the smaller tiles no longer fit.
    bool producer_wave() {
        const int groups = e / group, sk = num_sms / groups;
        if (sk < 2 || hidden < 256 * sk) return false;
        // Two narrow producers per CU replace warp-K reduction. Taller tiles need longer K partitions.
        const bool narrow_grid = narrow % 64 && hidden % 512 == 0;
        const int height = align(tokens, 16), splits = token_slots(narrow, 1, 2);
        if (narrow_grid && height < group && splits > 1) {
            // At four BK128 steps per split, square tiles favor more warps and a shorter BK.
            if (height >= 32 && hidden == splits * 4 * 128) {
                const int bm = height <= 64 ? next_power_of_two(height) : height;
                const int wn = height > narrow ? narrow / 2 : 32;
                const Tile t = height == narrow ? bk64(bm, narrow, splits, 16, wn, 3)
                                                : Tile{bm, narrow, 128, 16, wn, 1, 2, splits};
                if (fits_wave(t, 2)) return true;
            }
            if (hidden >= splits * (height > narrow ? 640 : 384)) {
                const int wm = height == narrow ? 48 : 16;
                const int wn = height > narrow ? narrow / 2 : (height <= 32 || height == narrow ? 16 : 32);
                if (balanced_wave(bk64(height, narrow, splits, wm, wn, 4), 2)) return true;
            }
        }
        const int blocks = ctas_per_cu(32, group, sk);
        if (e == group && balanced_wave({16, 64, 128, 16, 16, 1, 4, sk / 2}, 1)) return true;
        if (e == 2 * group && blocks <= 2 && balanced_wave({32, group, 128, 16, 32, 1, 5 - blocks, sk})) return true;
        // Four BK64 steps per producer fill a second CTA slot without a warp-K merge.
        if (!masked_softmax && hidden == 2 * sk * 4 * 64 && fits_wave(bk64(16, group, 2 * sk, 16, 16, 4), 2)) return true;
        if (grid(16, group, sk) <= num_sms) return false;
        if (num_sms % groups == 0 && hidden < 1024 * sk) {
            if (blocks == 3 && e == group && balanced_wave({32, 64, 128, 16, 16, 1, 3, sk / 2})) return true;
            if (blocks == 3 && e == 2 * group && balanced_wave(bk64(32, group, sk, 16, 32, 4))) return true;
            for (int m : {16, 32}) if (fits_wave({m, group, 128, 16, m, 1, 2, sk})) return true;
            for (auto [m, wm, wn] : {std::tuple{32, 16, 32}, {48, 16, 32}, {64, 32, 32}, {80, 80, 16}, {group, 32, 32}})
                if ((m == 32 || e == 2 * group) && balanced_wave(bk64(m, group, sk, wm, wn, 3))) return true;
            return false;
        }
        if (!narrow_grid || quarter_sms < 2 || num_sms % 4 || (padded && ctas_per_cu(16, 64, 4) <= 4)) return false;
        if (balanced_wave(bk128(32, narrow, quarter_sms, 32, 16), 2) ||
            balanced_wave({80, narrow, 128, 16, 32, 1, 4, quarter_sms}, 1)) return true;
        if (padded && balanced_wave(bk128(64, narrow, quarter_sms), 2)) return true;
        return ctas_per_cu(64, narrow, quarter_sms) > 2 && balanced_wave(bk64(48, group, sk, 16, 32, 3), 3);
    }

    void grouped(int split_m) {
        if (producer_wave()) return;
        if (hidden % 1024 == 0 && e == group) {
            const int slices = num_sms / 2, blocks = ctas_per_cu(64, 64, slices);
            if (blocks >= 4 && reserve_wave(bk64(48, 64, 8, 16, 32, 4), 4)) return;
            if (blocks >= 6 && fits_wave(bk64(48, 64, 8, 16, 32, 3), 6)) return;
            if (slices > 1 && blocks > 1 && blocks < 8 && hidden / slices >= 512 &&
                consider(bk64(64, 64, slices, 16, 32, blocks < 4 ? 4 : blocks < 6 ? 3 : 2), blocks)) return;
            if (narrow_rows()) return;
        }
        if (fits_wave({16, 32, 256, 16, 16, 4, 3, 2}, 2)) return;
        if (e >= 2 * group) {
            const int m = rows_for_slots(2), wm = std::gcd(m, 32), n = narrow;
            if (n % 64 && padded && quarter_rows && quarter_rows <= n / 2 && grid(quarter_rows, n, 2) == 2 * num_sms &&
                consider(bk128(quarter_rows, n, 2, 32, 16), 2)) return;
            if (n % 64 && m <= 64 && fits_wave(bk128(m, n, full_sqrt ? quarter_sms : 4, wm), 2)) return;
            if (n % 64 && full_sqrt && quarter_sms && hidden / quarter_sms >= 1024 && hidden % (128 * quarter_sms) == 0) {
                if (m <= group) {
                    if (fits_wave({3 * n / 2, n, 128, 16, 32, 1, 4, quarter_sms}, 1)) return;
                    if (m / wm > n / 16 && consider(bk64(align(tokens, 32), 64, 2 * quarter_sms), 3)) return;
                    const int wn = m > n / 2 && m != n ? n / 2 : 32;
                    if (m > n && consider(bk64(m, n, 2 * quarter_sms, wm, wn), 4)) return;
                    if (consider(bk64(m, e / 2, 2 * quarter_sms, wm, wn, 3), 2)) return;
                }
                if (align(tokens, n) < align(tokens, 64) && reserve_wave(bk64(n, n, 8), 5)) return;
                if (reserve_wave(bk64(64, e / 2, 8), 4)) return;
            }
            if (masked_softmax && n == group && quarter_rows > 32 &&
                fits_wave(bk64(64, n, num_sms / (e / n)), 4)) return;
            if (n == group && (fits_wave(bk64(32, n, 4, 16, 32, quarter_rows <= 32 ? 3 : 2)) ||
                               fits_wave(bk64(48, n, 4, 16), 4) || fits_wave(bk64(64, n, 4), masked_softmax ? 4 : 0))) return;
            if (hidden % 1024 == 0 && !use_sqrtsoftplus && e < 4 * group) {
                const int slices = hidden / 1024;
                if (n % 64 && slices > 4 && m <= n && fits_wave(bk64(m, n, slices, wm, m == n ? 32 : n / 2, 3), 3)) return;
                if (grid(48, group, slices) == 3 * num_sms && padded && fits_wave(bk64(48, e, 2*slices, 48))) return;
                const auto blocks = ctas_per_cu(64, group, 8);
                if (masked_no_bias && blocks > 4 &&
                    (balanced_wave(bk64(64, group, 5, 32, 32, 3), 3) || balanced_wave(bk64(96, group, 6, 48, 32, 3), 3))) return;
                if (fits_wave(bk64(64, group, 8, 32, 32, blocks <= 3 ? 3 : 2), 5)) return;
                if (align(tokens, n) < align(tokens, 64) && reserve_wave(bk64(n, n, 8), 5)) return;
            }
        }
        if (narrow % 64 && fits_wave(bk128(64, narrow, 2), 2)) return;
        if (e == 4 * group) {
            if (masked_softmax && compact_split()) return;
            if (quarter_rows <= 96 && fits_wave(quarter_rows == 80 ? bk64(80, group, 4, 16, 64) : bk64(96, group, 4), 4)) return;
            if (masked_softmax) return;  // Already tried compact_split(), and unbiased routing has no split_m.
            if (split_m && fits_wave(bk64(64, e / 2, 2, 32, 64), 3)) return;
        }
        if (split_m && consider(bk64(split_m, e, 2, 32, e / 8, 3))) return;
        compact_split();
    }

    bool resident_groups() {
        const int n = e / 2, m = quarter_rows;
        if (hidden < 2048 || hidden % 256 || m <= 64 || n < group || n > 3 * group / 2) return false;
        const bool bias_only = allow_split_full_scores && !use_sqrtsoftplus;
        if (bias_only && n == group) {
            if (fits_wave(bk64(64, group, 8), 5) || fits_wave(bk64(96, group, 6, 48), 4) ||
                fits_wave(bk64(96, group, 3, 48), 4)) return true;
            if (m > 96) return fits_wave(bk64(64, group, 4), 4) ||
                               fits_wave(bk64(96, group, 4, 48), 3) || compact_split();
        }
        if (bias_only && m > 96) {
            // Extra K producers help until full rows occupy most of the CUs.
            const bool sparse_rows = !padded && 5 * grid(64, e, 1) <= 4 * num_sms;
            if (fits_wave(bk64(96, group, 4, 48), 4) || balanced_wave(bk64(64, n, 3, 32, 48), 3) ||
                (padded && experts % narrow == 0 && balanced_wave(bk64(narrow, narrow, 3), 5)) ||
                balanced_wave(padded ? bk64(group, group, 3, 64) : bk64(group, group, 3, 32, 64), 3) ||
                fits_wave(bk64(96, group, 2, 48), sparse_rows ? 4 : 3)) return true;
            if (fits_wave(padded ? bk128(64, e, 1, 32, 48, 2) : bk64(64, e, 1, 32, 48, 4), 1)) return true;
            // Size a full row for the fewest waves. Keep the padded Top-k stride.
            constexpr int max_full_rows = 160;
            const int waves = ceil_div(rows, max_full_rows), height = align(ceil_div(rows, waves), 16);
            // Spread unpadded rows across short grids instead of leaving a sparse last wave.
            if (!padded && waves > 1 && waves <= 3) {
                // Two CTAs per CU can cover more rows without a warp-K reduction.
                const int bm = rows_for_slots(waves * token_slots(group, 1, 2), 32);
                if (bm && bm <= max_full_rows && (bm == group || height % 32) &&
                    consider(bk64(bm, group, 1, bm / 2), 2)) return true;
                if (packed_wave(height, e)) return true;
            }
            if (padded && experts % 48 == 0 && waves <= 2) {
                const int bm = height <= 96 ? height : align(height, 32);
                // At 96 rows one padded wave already fits. Trim it for repeated waves.
                if (bm == 96 && waves == 1) return packed_wave(bm, e);
                const int wm = bm == 80 ? 16 : 32, wn = bm == 96 ? 32 : 48;
                if (consider({bm, e, 128, wm, wn, 1, 2, 1}, 0, Partition::Trimmed)) return true;
            }
            if (padded && experts % 32 == 0 && fits_wave(bk64(80, e, 1, 80, 16), 1)) {
                trim_padding = true;
                return true;
            }
            return fits_wave(bk64(align(rows, 32), e, 1), 1);
        }
        if (m <= 96) {
            const bool overflow = ctas_per_cu(96, group, quarter_sms) > 3;
            if (padded && overflow && fits_wave(bk64(96, group, 4, 48, 32, 3), 3)) return true;
            if (n == group && ctas_per_cu(64, group, 8) <= 5) return false;
            if (n == group || m == 96 || (!full_sqrt && overflow)) return consider(bk128(96, n, 2, 32, n / 4, n == group ? 4 : 3), 1);
            if (full_sqrt) {
                const int h = wave_m(narrow, quarter_sms, 3);
                if (h > narrow && h < group && consider(bk64(h, narrow, quarter_sms, 16, narrow / 2, 3), 3)) return true;
                const int bm = rows_for_slots(2);
                if (bm < n && consider(bk64(bm, narrow / 2, quarter_sms, 16, narrow / 2), 4)) return true;
                return consider(bk64(m, narrow, 4, 16, narrow / 2), 4);
            }
            return balanced_wave(bk64(96, group, quarter_sms, 48, 32, padded ? 3 : 2), 3);
        }
        const int tail = (tokens - 1) % 96 + 1;
        if (m <= group && tail <= (use_sqrtsoftplus ? 32 : 64) &&
            fits_wave(bk64(96, group, 12 / (e / group), 48), 4)) return true;
        if (n == group && m <= group && balanced_wave(bk64(96, group, quarter_sms, 48, 32, 3), 3)) return true;
        if (n > group) {
            if (m > group && balanced_wave(bk64(64, group, 3), 5)) return true;
            if (use_sqrtsoftplus && fits_wave(bk64(112, n / 2, 4, 16, 48), 4)) return true;
            if (fits_wave(bk64(64, group, 4), 5)) return true;
            if (masked_no_bias && padded && balanced_wave(bk64(group, group, 3, 64), 3)) return true;
            if (m > group && padded && reserve_wave(bk64(n / 2, n / 2, 3), 5, Partition::Balanced)) return true;
            if (m > group) return fits_wave(bk64(144, n, 4, 48, 48, 3), 2) ||
                                  reserve_wave(bk64(group, group, 3, 64), 3, Partition::Balanced);
        }
        if (m <= 144) return consider(bk128(std::max(group, m), n, 2, m > group ? 48 : 32, n / 4), 1);
        if (tail <= 64 && (tokens - 1) / 96 * 4 * grid.expert_tiles(n) <= 3 * num_sms && fits_wave(bk64(96, n, 4, 48), 4)) return true;
        return fits_wave(bk128(160, n, 2, 32, 64), 1) || fits_wave(bk64(96, n, 3, 48), 4);
    }

    bool compact_split() {
        const int n = e <= 2 * group ? 64 : group, limit = (plain_softmax ? 5 : 4) * group / n;
        const bool widen = e == 4 * group;
        // Prefer a deeper pipeline while all producer groups fit in one wave.
        if (widen && masked_softmax) {
            for (int m : {64, 96})
                if (fits_wave(bk64(m, n, 2, 32, 32, 3), 3) || fits_wave(bk64(m, n, 2, m / 2), limit)) return true;
            return fits_wave(bk64(64, e, 1), 1);
        }
        if (widen && ctas_per_cu(64, n, 2) > 5 && fits_wave(bk64(64, e / 2, 2, 32, 64), 3)) return true;
        if (fits_wave(bk64(64, n, 2), widen ? 5 : limit)) return true;
        // The taller tile needs a spare slot for its tail.
        return grid(96, n, 2) < int64_t(limit) * num_sms && fits_wave(bk64(96, n, 2, 48));
    }

    // Odd multiples of 16 use one warp along M and fan out over N and K.
    bool packed_wave(int m, int n) {
        if (m < 64 || m > group) return false;
        if (experts < n && m > 96) m = align(m, 32);
        if (m % 32) return consider(bk128(m, n, 1, m, 32, 2), 1) || (m > 96 && consider(bk64(m, n, 1, m, 16), 1));
        if (n != e || (use_sqrtsoftplus && m == 96)) return false;
        return consider({m, n, 128, 32, 48, m == 64 ? 2 : 1, 2, 1}, 1);
    }

    void full_rows() {
        const bool aligned_k = hidden % 128 == 0;
        const int height = align(rows, 16);
        const bool try_split = hidden >= 2048 && e >= 2 * group;
        if (try_split && compact_split()) return;
        if (try_split && e > 2 * group) return wide_rows(aligned_k, height);
        if (aligned_k && e == group) {
            if (narrow_rows()) return;
            if ((rows >= group && rows <= 192) || rows > 512) {
                if (align(rows, 288) < align(rows, 192) && consider(bk64(288, e, 1, 48))) return;
                if (consider({rows <= 160 ? 160 : 192, e, 128, 32, 32, 1, 3, 1})) return;
            }
        } else if (aligned_k && e == 2 * group && rows > 64 && rows <= 144) {
            const int bm = rows > 96 && rows <= group ? group : height;
            if (consider(bm > group ? bk64(bm, e, 1, 48) :
                Tile{bm, e, 128, std::gcd(bm, 32), bm == 80 ? 64 : 32, 1, bm % 32 ? 3 : 2, 1})) return;
        }
        base(1);
        if (best.n != e || best.wm * best.wn <= 4096 || best.m < 3 * best.wm || rows <= best.m) return;
        // Compare load and compute per wave for two M warps and 32-wide N warps.
        double cost = 1e30;
        const int min_m = 2 * best.wm;
        for (int m = std::min(256, best.m / 32 * 32); m >= min_m; m -= 32) {
            const double work = ceil_div(rows, m) * (std::max(m * e / 96., double(m + e)) + e * (2 + m / 32.) / 8);
            if (work < cost && consider({m, e, best.k, m / 2, 32, 1, best.stages, 1})) cost = work;
        }
    }

    void wide_rows(bool aligned_k, int height) {
        if (aligned_k && rows > 64 && !padded) {
            if (!use_sqrtsoftplus && reserve_wave(bk64(224, group, 2, 112), 2)) return;
            if (full_sqrt && (reserve_wave(bk64(144, group, 2, 48), 3) ||
                              reserve_wave(bk64(group, group, 2, 64), 4))) return;
        }
        if (aligned_k && packed_wave(height, e)) return;
        const int m = next_power_of_two(std::clamp(rows, 16, group)), wn = e / 8;
        const auto& [sms, bm, bn, bk, wm, warp_n, st, smem] = dense;
        const int fit = std::min(bm, hw.tsm_per_cu / (e * 4)) / wm * wm, packed = group - 16;
        // Pack two short waves with the same warp-K layout as a single wave.
        if (aligned_k && full_sqrt && align(ceil_div(rows, 2), 16) == packed && packed_wave(packed, e)) return;
        if (bn == e && fit > m) {
            if (aligned_k && full_sqrt && fit == 144 && m == group) {
                // Avoid an extra wave when only a single tail CTA remains.
                const int waves = ceil_div(rows, fit), small_waves = ceil_div(rows, m);
                const auto tail = tokens - int64_t(waves - 1) * num_sms * fit;
                if (waves > 2 && (small_waves == waves || tail > fit) &&
                    109LL * small_waves < 119LL * waves && consider(bk64(m, e, 1, 32, wn))) return;
            }
            const int h = use_sqrtsoftplus && rows <= 2 * fit ? align(ceil_div(rows, ceil_div(rows, fit)), 32) : fit;
            const int width = fit < bm && warp_n % 32 == 0 ? warp_n / 2 : warp_n;
            if (consider({std::min(h, fit), e, bk, h < fit ? h / 2 : wm, width, 1, std::min(4, st), 1})) return;
        }
        const int waves = ceil_div(rows, m);
        if (e >= 4 * group) {
            if (rows <= 64 && consider(bk64(height, e, 1, rows <= 48 ? 48 : 32))) return;
            // A full row avoids the global score merge once there is enough M parallelism.
            if (allow_split_full_scores && !use_sqrtsoftplus && rows > m && consider(bk64(m, e, 1, m / 2, 32, 2))) return;
            if (!use_sqrtsoftplus && ceil_div(tokens, m) >= num_sms && consider(bk64(m, group, 1))) return;
            if (rows <= 3 * m / 4) {
                if (reserve_wave(bk64(144, group, 1, 48), 2)) return;
                if (aligned_k && consider(rows <= 80 ? bk64(80, e, 1, 80, 16) : bk64(96, e, 1, 48), 1)) return;
            }
        } else if (padded && m >= group) {
            for (int h : {align(m, wn), 160})
                if (ceil_div(rows, h) < waves && align(rows, h) <= waves * m &&
                    consider(bk64(h, e, 1, h == 160 ? 80 : wn, wn))) break;
            if (!best.m && waves <= 2) for (int h : {128, 64}) {
                const int needed = ceil_div(ctas_per_cu(h, group, 1), int64_t(waves));
                if (consider(bk64(h, group, 1, 32, 32, h == 128 ? 3 : 2), needed)) return;
            }
            // Only the full-width BK128 candidate can drop padding warps without underfilling the CTA.
            const bool trim = waves > 1 && aligned_k && experts % wn == 0;
            // About 60% of the measured wave cost scales with the GEMM width.
            const int cost = trim ? 80 - 48 * (e - experts) / e : 80;
            if (best.m && ceil_div(rows, best.m) * (best.m > 3 * wn ? 107 : 90) <= waves * cost) return;
            if (consider({128, e, 128, 32, wn, 1, 2, 1})) {
                trim_padding = trim;
                return;
            }
        }
        const int h = waves <= 2 ? std::min(align(ceil_div(rows, waves), 32), m) : m;
        const int width = padded && grid(64, group, 2) <= 5LL * num_sms ? 32 : wn;
        const bool warp32 = e >= 4 * group || (use_sqrtsoftplus && h % 32 == 0);
        consider(bk64(h, e, 1, warp32 ? 32 : std::max(16, h / 2), width));
    }

    void wide_tiles() {
        // Small grids trade narrower expert groups for more K producers.
        const int width = align(ceil_div(e, num_sms), 16);
        if (!padded && e % width == 0 && hidden % 512 == 0) {
            const int m = wave_m(width, 2, 2), producers = 2 * (e / width);
            // A fourth stage can evict the second narrow CTA and force more split-K producers.
            const int stages = masked_softmax ? 3 : 4;
            if (m <= producers && hidden >= 4096 && consider({m, width, 256, m, 16, 4, stages, 2}, 2)) return;

            const int n = group / 2, groups = e / n, sk = token_slots(n, 1, 3);
            if (sk > 4 && 3 * num_sms % groups == 0 && hidden >= sk * 1024 && m < group) {
                const int row = std::gcd(m, width);
                for (auto [bn, wm, wn, st] : {std::tuple{width, 16, 16, 3}, {n, 16, 32, 3}, {2 * width, 16, 32, 3},
                                              {n, row, row == width ? 16 : 32, 2}, {2 * width, 16, width, 2}})
                    if (balanced_wave({m, bn, 128, wm, wn, 1, st, sk})) return;
            }
            if (m <= 4 * producers && consider(bk64(align(m, 32), 2 * width, 4, 32, 32, 4), 2)) return;
        }

        // With E aligned to 128, the 96, 192 and 384 tiles divide E together.
        const bool paired = e % 384 == 0;
        if (paired && hidden % 256 == 0 && ctas_per_cu(64, 96, 2) > 2) {
            for (Tile t : {bk64(48, 192, 6, 48), bk64(32, 192, 4, 16, 48), bk64(48, group, 4, 48, 16),
                           masked_softmax ? bk64(64, group, 2, 32, 32, 3) : bk64(64, 256, 5),
                           bk64(96, 96, 4), bk64(144, 192, 5, 48, 48, 3), bk64(64, 256, 4, 32, 64)})
                if (balanced_wave(t)) return;
            const Tile tail = bk64(64, 192, 3, 32, 48);
            if ((tokens - 1) % tail.m < tail.m / 2 && balanced_wave(tail)) return;
        }

        // Keep producers resident before switching to single-split tiles.
        if (paired && ctas_per_cu(64, 192, 1) > 2 && reserve_wave(bk64(144, 192, 2, 48, 48), 2)) return;
        if (compact_split() || (paired && fits_wave(bk64(64, 192, 2, 32, 48)))) return;
        if ((e % 256 == 0 && fits_wave(bk64(80, 256, 2, 80))) || !paired) return;

        const int h = wave_m(384, 1);
        if (h) {
            if (hidden >= 2048 && h > 80) {
                const Tile t = h <= 96 ? bk64(64, 256, 1, 32, 64) : bk64(80, 256, 1, 80);
                if (fits_wave(t, 2) || (h > 96 && packed_wave(h, 384))) return;
            }
            for (int m : {96, 128, 144, 160, 192, 224})
                if (m >= h && consider(bk64(m, 384, 1, m % 48 ? m / 2 : 48, m > 192 ? 32 : 48), 1)) return;
            if (ctas_per_cu(group, 384, 1) <= 2 && consider(bk64(group, 384, 1, 64, 48))) return;
            if (consider(bk64(64, 192, 1, 32, 48, 2))) return;
        }
        consider(bk64(96, 192, 1, 32, 48, 2));
    }

    MegaGateConfig select() {
        const bool can_split = !deterministic && hidden >= 2048 && hidden % 128 == 0;
        const bool small = can_split && ceil_div(tokens, 16) < 2 * num_sms;
        const int split_m = can_split && !small ? full_split_rows() : 0;
        const int sk = small || split_m ? 2 : 1, depth = hidden / sk;
        DG_HOST_ASSERT(hidden % (64 * sk) == 0);
        bool hit = false;
        dense = bf16::get_best_configs(tokens, experts, depth, sk, num_sms, GemmType::Normal, 256, &hit);
        const auto& [sms, m, n, k, wm, wn, stages, smem] = dense;
        const bool from_lut = hit && (k == 64 || k == 128 || k == 256 || k == 512);
        const int stage_hint = hit ? 0 : stages;
        if (!from_lut && (hit || !deterministic)) dense = bf16::get_adaptive_configs_bf16(tokens, experts, depth, num_sms);
        if (deterministic) return {{sms, 16, group, 64, 16, 16, 2, smem}, 1, 1, e, 0};

        const bool wide = !from_lut && e > kMaxFullRowTileN;
        if (wide) wide_tiles();
        else if (!from_lut && !resident_groups()) {
            if (sk > 1) grouped(split_m);
            else full_rows();
        }
        if (!best.m) base(sk);
        auto& t = best;
        const bool split = t.splits > 1;
        if (!wide && (split ? grid(t.m, t.n, t.splits) <= num_sms : grid.expert_tiles(t.n) == 1)) {
            const int hint = split && t.wk <= 2 ? std::max(stage_hint, stages) : 4;
            const int steps = hidden / t.splits / t.k / (t.wk > 2 ? 2 : 1);
            const int budget = split ? hw.tsm_per_cu : t.m * t.n * int(sizeof(float));
            while (t.stages < std::min({4, hint, steps}) && shared_bytes(t.m, t.n, t.k, t.stages + 1, t.splits) <= budget)
                ++t.stages;
        }
        // Keep the aligned Top-k stride and its shared-memory budget.
        const int bn = trim_padding ? experts : t.n;
        return {{sms, t.m, bn, t.k, t.wm, t.wn, t.stages, smem}, t.splits, t.wk, padded_experts_for_tile(experts, t.n), 0};
    }
};

inline MegaGateConfig get_ppu0010_mega_gate_config(int tokens, int hidden, int experts, int num_sms,
        int topk, const mega_gate_layout::KernelArgs& a, mega_gate_layout::ScoreFunc score) {
    DG_HOST_ASSERT(tokens > 0 and hidden > 0 and experts > 0 and experts <= mega_gate_layout::kMaxRoutedExperts and num_sms > 0);
    DG_HOST_ASSERT(topk >= 0 and topk <= 32);
    PPU0010_GateLayout layout{tokens, hidden, experts, num_sms, topk, a, score};
    return finish_config<80>(layout.select(), tokens, hidden, experts, num_sms, topk,
                             layout.allow_split_full_scores, layout.deterministic);
}

struct MegaGateTwoPassConfig {
    static constexpr int block_m = 192, block_k = 64, warp_m = 48, p1_threads = 512;
    bool enabled = false;
    int block_n = 192, warp_n = 48;
    int stages = 4, num_split_k = 1, smem_size = 0, p1_grid = 0, p2_warps = 8;
};

inline MegaGateTwoPassConfig try_get_ppu0015_twopass_config(
        int tokens, int hidden, int experts, int num_sms, int physical_num_sms, int topk,
        bool single_producer, const mega_gate_layout::KernelArgs& a,
        mega_gate_layout::ScoreFunc score, bool round_logits_to_bf16) {
    MegaGateTwoPassConfig cfg{};
    const bool deterministic = heuristics_runtime->get_deterministic_algorithms() || single_producer;
    // Pass-2 launches a full-grid warp-per-token kernel; stay on 1-pass under restricted CU budgets.
    if (deterministic || a.image_token_mask || a.fix_routing_mask || a.force_random ||
        a.routing.num_shared_experts != 0 || num_sms != physical_num_sms || num_sms < 36 ||
        hidden % 128 != 0 || topk < 1 || topk > 16 || tokens < 448 || tokens > 1024 ||
        (round_logits_to_bf16 && score != mega_gate_layout::kSoftmaxScore))
        return cfg;

    // Select Pass-1 N-tile for deep-H, wide-E medium/large-batch decode shapes where decoupling
    // 30..36-CTA Pass-1 GEMM from full-chip 39-CU warp-level Pass-2 beats cooperative 1-pass.
    int bn = 0;
    if (score == mega_gate_layout::kSqrtSoftplusScore) {
        if (experts == 384 && a.bias && hidden >= 4096)
            bn = 192;
    } else if (score == mega_gate_layout::kSigmoidScore) {
        if (experts == 256 && hidden >= 7168 && tokens >= 480 && tokens <= 512)
            bn = 128;
        else if (experts == 384 && ((hidden >= 7168 && tokens >= 768) ||
                                    (hidden >= 5120 && tokens > 768)))
            bn = 192;
    } else if (score == mega_gate_layout::kSoftmaxScore) {
        if (experts == 768 && hidden >= 7168)
            bn = 256;
    }
    if (bn == 0)
        return cfg;

    const auto& hw = PpuHwParams::instance();
    const int m_tiles = ceil_div(tokens, cfg.block_m);
    const int groups = experts / bn;
    const int sk = std::min(6, num_sms / (m_tiles * groups));
    if (sk < 2 || cfg.p1_threads > hw.max_threads_per_cta)
        return cfg;

    const int split_k_len = ceil_div(hidden / cfg.block_k, sk) * cfg.block_k;
    int st = 4;
    int smem = std::get<0>(deep_gemm_bf16_common::get_smem_config(st, split_k_len, cfg.block_m, bn, cfg.block_k));
    while (st > 2 && smem > hw.tsm_per_cu)
        smem = std::get<0>(deep_gemm_bf16_common::get_smem_config(--st, split_k_len, cfg.block_m, bn, cfg.block_k));
    if (smem > hw.tsm_per_cu)
        return cfg;

    cfg.enabled = true;
    cfg.block_n = bn; cfg.warp_n = bn / 4;
    cfg.stages = st; cfg.num_split_k = sk; cfg.smem_size = smem; cfg.p1_grid = m_tiles * groups * sk;
    cfg.p2_warps = tokens <= 576 ? 4 : 8;
    if (get_env<int>("DG_PRINT_CONFIGS", 0)) {
        const char* sc_name = score == mega_gate_layout::kSigmoidScore ? "sigmoid" :
                              score == mega_gate_layout::kSoftmaxScore ? "softmax" : "sqrtsp";
        print_mega_gate_config_once(fmt::format(
            "MegaGateConfig(tokens={}, hidden={}, experts={}, topk={}, deterministic=0): "
            "MegaGateTwoPass(tile={}x{}x{}, warp={}x{}, stages={}, split_k={}, threads={}, smem={}, sms={}, p2=1W{}, score={})",
            tokens, hidden, experts, topk, cfg.block_m, cfg.block_n, cfg.block_k, cfg.warp_m, cfg.warp_n,
            cfg.stages, cfg.num_split_k, cfg.p1_threads, cfg.smem_size, cfg.p1_grid, cfg.p2_warps, sc_name));
    }
    return cfg;
}

} // namespace mega_gate
} // namespace deep_gemm
