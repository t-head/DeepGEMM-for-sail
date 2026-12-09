#pragma once
#include <algorithm>
#include <iostream>
#include <deep_gemm/common/gemm_occ_model.cuh>
#include <deep_gemm/layout/mega_gate.cuh>
#include <numeric>
#include <sstream>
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

// Wider routers normally distribute the expert dimension across CTAs.
constexpr int kMaxFullRowTileN = 512;

inline int padded_experts_for_tile(int experts, int n) {
    constexpr int group = mega_gate_layout::kExpertAlignment;
    return align(experts, std::lcm(n, group));
}

// Commit a candidate only after its thread, accumulator and shared-memory checks pass.
template <int Sm, typename Layout>
inline auto make_tile_selector(int experts, int max_padded, int hidden, int max_threads, Layout layout) {
    return [=](int bm, int bn, int bk, int wm, int wn, int wk, int stages, int splits,
               int budget = PpuHwParams::instance().tsm_per_cu) mutable {
        if (stages < 2 || stages > 4) return false;
        if (Sm == 89 && (bm > 512 || wm < 16 || wn < 16 || wm > 256 || wn > 128 ||
                         wm % 16 || wn % 16 || bm % wm || bn % wn || wk < 1 || bk % (wk * std::min(bk, 64)))) return false;
        if constexpr (Sm == 80) {
            if (padded_experts_for_tile(experts, bn) > max_padded ||
                (wk - 1) * bm * bn * 4 > stages * (bm + bn) * bk * 2) return false;
        }
        const int threads = bm / wm * (bn / wn) * wk * 32, values = bm * bn / threads;
        if (hidden % (splits * bk) || threads > max_threads || values <= 0 || values % std::min(values, 8) ||
            std::get<0>(deep_gemm_bf16_common::get_smem_config(stages, hidden / splits, bm, bn, bk)) > budget) return false;
        layout = std::tuple{bm, bn, bk, wm, wn, wk, stages, splits};
        return true;
    };
}

inline int fit_bf16_block_k(int bk, int bm, int bn, int hidden, int splits, int stages, int budget) {
    namespace bf16 = deep_gemm_bf16_common;
    while (bk > 64 && (hidden % (splits * bk) ||
           std::get<0>(bf16::get_smem_config(stages, hidden / splits, bm, bn, bk)) > budget))
        bk /= 2;
    return bk;
}

// Retain the BF16 warp layout when it can cover the full expert row.
template <typename Take>
inline bool try_full_row_bf16(const deep_gemm_bf16_common::ConfigResult& tile,
        int expert_extent, int min_rows, int splits, int stages, Take& take) {
    const int budget = PpuHwParams::instance().tsm_per_cu;
    const auto& [sms, m, n, k, wm, wn, dense_stages, smem] = tile;
    const int bm = std::min(m, budget / (expert_extent * int(sizeof(float)))) / wm * wm;
    if (bm <= min_rows) return false;
    const int warps = m / wm * (n / wn);
    int bwn = wn;
    while (bm / wm * (n / bwn) < warps && bwn % 32 == 0) bwn /= 2;
    return take(bm, n, k, wm, bwn, 1, stages, splits, budget);
}

// Repack the BF16 tile into a single wave before falling back to a full expert row.
template <typename Take, typename Layout>
inline void select_split_row(const deep_gemm_bf16_common::ConfigResult& tile, int tokens, int num_sms,
        int extent, int experts, int split_m, Take& take, Layout layout) {
    const int stages = std::get<6>(layout), splits = std::get<7>(layout);
    const auto& [sms, m, n, k, wm, wn, dense_stages, smem] = tile;
    const int slots = extent % n ? 0 : num_sms / (splits * (extent / n));
    const int bm = slots ? align(ceil_div(tokens, slots), 16) : 0;
    if (bm && bm <= 2 * split_m && bm * n <= split_m * extent &&
        take(bm, n, 64, std::gcd(bm, wm), wn, 1, std::min(stages, 2 * k / 64), splits)) return;
    layout = std::tuple{split_m, experts, 64, std::gcd(split_m, split_m >= 128 ? 64 : 32),
                        split_m == 32 ? 32 : experts / 8, 1, 3, splits};
}

// Normalize the fallback BF16 tile, then fit its grid and pipeline to the CU budget.
template <int Sm>
inline auto normalize_dense_tile(int tokens, int hidden, int experts, int num_sms, int splits,
        deep_gemm_bf16_common::ConfigResult base) {
    auto& [sms, m, n, k, wm, wn, stages, smem] = base;
    stages = std::clamp(stages, 2, 4);
    namespace bf16 = deep_gemm_bf16_common;
    const auto& hw = PpuHwParams::instance();
    constexpr int group = mega_gate_layout::kExpertAlignment;
    const int e = align(experts, group), base_warps = m / wm * (n / wn), base_warp_area = wm * wn;
    const int limit = Sm == 89 ? e : std::max(e, kMaxFullRowTileN);
    n = std::clamp(n / 16 * 16, 16, 512);
    if (padded_experts_for_tile(experts, n) > limit || (e == group && splits == 1)) n = group;
    const int padded_e = padded_experts_for_tile(experts, n);
    const int producers = splits * (padded_e / n);
    const auto grid = [&](int bm) { return int64_t(ceil_div(tokens, bm)) * producers; };
    const int max_m = n == padded_e && splits == 1 ? std::min(512, hw.tsm_per_cu / (padded_e * 4)) / 16 * 16 : 256;
    const int clipped_m = std::clamp(m / 16 * 16, 16, max_m);
    const int step = std::lcm(16, wm);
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
inline void finalize_mega_gate_resources(MegaGateConfig& config, int tokens, int hidden,
        int experts, int num_sms, bool deterministic);

template <int Sm>
inline void print_mega_gate_config(const MegaGateConfig& config, int tokens, int hidden, int experts,
        int num_sms, int topk, bool allow_split_full_scores, bool deterministic);

inline MegaGateConfig get_ppu0010_mega_gate_config(int tokens, int hidden, int experts, int num_sms,
        int topk, bool single_producer, const mega_gate_layout::KernelArgs& a,
        mega_gate_layout::ScoreFunc score, bool round_logits_to_bf16) {
    namespace bf16 = deep_gemm_bf16_common;
    const auto& hw = PpuHwParams::instance();
    DG_HOST_ASSERT(tokens > 0 && hidden > 0 && experts > 0 && experts <= mega_gate_layout::kMaxRoutedExperts);
    DG_HOST_ASSERT(num_sms > 0 && topk >= 0 && topk <= 32 && hidden % 64 == 0);
    constexpr int group = mega_gate_layout::kExpertAlignment;
    const int e = align(experts, group), budget = hw.tsm_per_cu;
    const bool bias = a.bias || a.image_token_mask, full_scores = a.bias && !a.image_token_mask;
    const bool wide = e > kMaxFullRowTileN, has_physical_map = a.routing.to_physical_map != nullptr;
    const bool standard = !a.fix_routing_mask && !a.force_random && !a.routing.num_shared_experts;
    // Prefer more warps for FP32 ranking, even when four candidates fit per lane.
    const bool plain_softmax = standard && !bias && score == mega_gate_layout::kSoftmaxScore;
    const int items = plain_softmax ? (round_logits_to_bf16 ? 8 : 3) : 0;
    const bool deterministic = heuristics_runtime->get_deterministic_algorithms() || single_producer;
    const bool can_split = !deterministic && hidden >= 2048 && hidden % 128 == 0;
    const auto grid = [&](int bm, int bn, int sk) { return int64_t(ceil_div(tokens, bm)) * sk * (e / bn); };
    const auto rows = [&](int producers, int step = 32, int resident = 1) {
        return align(ceil_div(tokens, std::max(1, resident * num_sms / producers)), step);
    };
    const int groups = e / group, blocks = ceil_div(tokens, 16), per_cu = rows(1, 1), square = e / 8;
    const int square_rows = full_scores && experts == e ? budget / (4 * e) / square * square : 0;
    const bool full = !wide && groups > 2 && hidden >= 2048 && blocks * 4 >= num_sms * 3;
    const int split_m = blocks <= num_sms ? 32 : std::min(rows(2), std::max(square_rows, group));
    const bool split_full = full_scores && full && (blocks <= num_sms || grid(split_m, e, 2) <= num_sms);
    const bool small = blocks * groups <= 2 * num_sms || (e == group && rows(4) <= hw.max_threads_per_cta / 4);
    int splits = can_split && (small || split_full) ? 2 : 1;
    const auto base = bf16::get_best_configs(tokens, experts, hidden / splits, splits, num_sms, GemmType::Normal);
    int sms, m, n, k, wm, wn, stages, warp_k = 1;
    std::tuple<int, int, int> smem;
    std::tie(sms, m, n, k, wm, wn, stages, smem) = base;
    const int max_warps = hw.max_threads_per_cta / 32;
    const auto routing_warps = [&](int bm, int bn, int sk) {
        const int extent = padded_experts_for_tile(experts, bn);
        return ceil_div(bm, sk * (extent / bn)) * ceil_div(extent, 32 * items);
    };
    const auto current_warps = [&] { return m / wm * (n / wn) * warp_k; };
    const int base_warps = current_warps();
    auto layout = std::tie(m, n, k, wm, wn, warp_k, stages, splits);
    auto take = make_tile_selector<89>(experts, e, hidden, hw.max_threads_per_cta, layout);
    constexpr int wave_bk = 128;
    const int split_depth = hidden / 4, pipeline_depth = 4 * 3 * wave_bk;
    const int wave_rows = rows(4 * groups, 16), bm_wave = align(wave_rows, 32);
    const auto finish = [&] {
        // Trim unused rows without adding another CTA wave.
        if (splits > 1 && n == group && n < e && m > group && warp_k == 1 && (wide || e % (2 * group))) {
            const bool trim = !wide && (k == 64 || experts < e || hidden / splits > 4 * stages * k);
            const int height = rows(splits * (e / n), trim ? 16 : 32);
            if ((k == 128 || k == 64) && height < m && height > m - group / 2)
                take(height, n, k, trim ? 48 : 32, wn, 1, stages, splits);
        }
        // Trade warp-K for more output warps only when this enables parallel masked Top-k.
        if (items && a.mask && splits > 1 && warp_k > 1) {
            const int needed = routing_warps(m, n, splits);
            if (current_warps() < needed && (m / 16) * (n / 16) >= needed)
                take(m, n, k, 16, 16, 1, stages, splits);
        }
        MegaGateConfig config{{sms, m, n, k, wm, wn, stages, smem}, splits, warp_k, 0, 0};
        finalize_mega_gate_resources<89>(config, tokens, hidden, experts, num_sms, deterministic);
        print_mega_gate_config<89>(config, tokens, hidden, experts, num_sms, topk, full_scores, deterministic);
        return config;
    };
    // Compare against grouped-wave padding directly. A winning biased tile
    // needs no further grid or pipeline search.
    if (standard && full_scores && score == mega_gate_layout::kSqrtSoftplusScore && !round_logits_to_bf16 &&
        (groups > 2 || experts == group) && !wide && can_split && blocks > 1 && blocks <= num_sms) {
        const int padded = align(tokens, (experts < e || split_depth > pipeline_depth) ? wave_rows : bm_wave);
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
                // Narrow rows benefit from extra K producers once the half-row tile
                // has enough work. Leave warp capacity for the longer reduction.
                if (groups == 1 && (sk != 8 || bn == e || bm <= bn / 2 || st != 4)) continue;
                const int warp_budget = groups == 1 ? 3 * max_warps / 4 : max_warps;
                const int area = ceil_div(bm * bn, warp_budget);
                const int height = align(ceil_div(area, 16), 16);
                const int bwm = st == 4 ? 16 : (bm % height == 0 ? height : 32);
                const int bwn = align(ceil_div(area, bwm), 16);
                const int warps = bm / bwm * (bn / bwn);
                const auto rank = std::pair{warps / ceil_div(bm, producers), -bm * bn};
                if (rank > best && take(bm, bn, wave_bk, bwm, bwn, 1, st, sk)) best = rank;
            }
        }
        if (best.first) return finish();
    }
    // Fit a single wave first. Widen N only when the smaller expert tile runs out of rows.
    const auto balanced = [&] {
        for (int bn : {group, 2 * group, e}) {
            if (e % bn || 2 * (e / bn) > num_sms) continue;
            const int bm = rows(2 * (e / bn));
            if (bm > group || (!wide && bm >= bn && 4 * bn <= e)) continue;
            const int bwn = bm * (bn / 32) > hw.max_threads_per_cta ? 64 : 32;
            if (take(bm, bn, fit_bf16_block_k(128, bm, bn, hidden, 2, 3, budget), 32, bwn, 1, 3, 2)) return true;
        }
        const int bn = std::gcd(e, 2 * group), tiles = e / bn;
        if (!wide || tiles > num_sms) return false;
        const int target = bn * 5 / 4;
        const int sk = tiles * 2 <= num_sms && rows(tiles * 2, 1) <= target ? 2 : 1;
        const int count = rows(tiles * sk, 1), waves = count <= bn * 3 / 2 ? 1 : ceil_div(count, target);
        int bm = align(ceil_div(count, waves), 16);
        if (bm % 48) bm = align(bm, 32);
        const int larger = align(bm, 64);
        if (sk == 2 && bm % 32 == 0 && larger <= bn && align(tokens, larger) <= align(tokens, bm)) bm = larger;
        const int warps_m = bm % 64 == 0 ? 4 : bm % 32 == 0 ? 2 : 3;
        const int half_rows = rows(2);
        if (sk == 1 && waves == 1 && warps_m != 4 && e % (2 * group) == 0 && half_rows * (e / 2) <= bm * bn &&
            take(half_rows, e / 2, 64, half_rows / 2, e / 16, 1, 3, 1)) return true;
        const int st = std::min(4, budget / (128 * (bm + bn)));
        return st >= 2 && take(bm, bn, 64, bm / warps_m, bn / (warps_m == 4 ? 4 : 8), 1, st, sk);
    };
    [&] {
        if (deterministic || (splits == 1 && e == group && blocks < num_sms * 8)) {
            const int bn = single_producer ? e : group;
            const bool paired = can_split && 2 * ceil_div(tokens, 32) >= num_sms && per_cu <= 64;
            const int bk = std::get<0>(bf16::get_smem_config(2, hidden, 16, bn, 64)) > budget ? 32 : 64;
            layout = std::tuple{paired ? 32 : 16, bn, paired ? 128 : bk, 16, 16, 1, paired ? 3 : 2, 1};
            return;
        }
        if (splits == 1 && !bias && groups > 2 && can_split && hidden % 256 == 0 && balanced()) return;
        if (splits == 1 && full) {
            const int extent = next_power_of_two(std::clamp(per_cu, 16, 128));
            if (n == e && try_full_row_bf16(base, e, extent, 1, stages, take)) {
                if (square_rows > group && wm == wn && m < per_cu) m = std::min(m, align(ceil_div(per_cu, 2), wm));
                return;
            }
            const int waves = ceil_div(per_cu, extent);
            const int bm = !bias && extent >= 64 ? align(ceil_div(per_cu, waves), 32) : extent;
            layout = std::tuple{bm, e, 64, bm <= 32 ? bm : bm / 2, bm == 16 ? 32 : square, 1, 3, 1};
            int& width = wm >= wn && wm % 32 == 0 ? wm : wn;
            if (!bias && width % 32 == 0 && 2 * current_warps() <= max_warps) width /= 2;
            const int half_m = rows(2), cols = e / (4 * wn);
            if (m < extent && waves > 1 && half_m < 2 * waves * m && e % (4 * wn) == 0)
                take(half_m, e / 2, k, half_m % wm ? half_m / cols : wm, 2 * wn, 1, stages, 1);
            return;
        }
        if (splits == 2) {
            // Small grids spread the input over expert and K partitions.
            const int producers = 4 * (e / 32), height4 = rows(producers, 16);
            const int sk = producers < num_sms && hidden % 1024 == 0 && hidden >= 3072 && height4 <= std::min(m, 32) ? 4 : 2;
            const int height = sk == 4 ? height4 : grid(16, 32, 2) > num_sms ? 32 : 16;
            for (int bn = 32; bn <= e / 4; bn += 16) {
                if (e % bn || grid(height, bn, sk) > num_sms) continue;
                const int st = std::clamp(stages + (height < m), 2, 3);
                const bool deepen = !bias && !wide && bn >= group;
                const int limit = height > 16 && !deepen ? std::min(budget, std::get<0>(smem)) : budget;
                const int bk = fit_bf16_block_k(deepen ? std::max(k, 256) : k, height, bn, hidden, sk, st, limit);
                const int bm = wide && !bias ? std::min(height, align(tokens, 16)) : height;
                if (take(bm, bn, bk, bm, 16, std::clamp(bk / 64, 1, 4), st, sk, limit)) return;
            }
            if (split_full && square_rows > group && split_m >= group &&
                take(split_m, e, 64, split_m % 32 ? square : 32, split_m % 32 ? square : 64, 1, 3, 2)) return;
            if (split_full && n < e && e % n == 0 && k > 64 && grid(m, n, 2) <= num_sms &&
                take(m, n, k, wm, wn, 2, 2, 2)) return;
            const int bn = std::min(e / 2, group), needed = rows(2 * (e / bn), 16);
            int bm = bn == group ? next_power_of_two(needed) : needed > 2 * bn ? align(needed, 32) : needed;
            const bool compact = !bias && bn == group && ceil_div(tokens, align(needed, 32)) > ceil_div(tokens, bm);
            if (compact) bm = align(needed, 32);
            const int st = std::clamp(stages, 2, 3), bk = fit_bf16_block_k(k, bm, bn, hidden, 2, st, budget);
            const int bwm = bn < group && bm <= 2 * bn ? 16 : std::gcd(bm, 32);
            if ((!split_full || bm <= 2 * split_m) && grid(bm, bn, 2) <= num_sms &&
                take(bm, bn, bk, bwm, bn / 4, bn < group || compact || bk < 128 ? 1 : 2, st, 2)) return;
            if (split_full) return select_split_row(base, tokens, num_sms, e, e, split_m, take, layout);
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
        for (int next = *width + 16; next <= std::min(tile, limit) &&
             current_warps() > max_warps; next += 16)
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
    const bool pack_groups = full_scores && !wide && groups >= 2;
    const bool one_wave = 4 * groups <= num_sms;
    const bool deep_split = split_depth >= pipeline_depth;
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
    if (wide && items && splits == 2 && grid(m, n, 2) <= num_sms && (warp_k > 1 || (m > 2 * wm && m < n))) {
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
        if (halve && count <= num_sms)
            take(bm, group, m == group ? k : 128, bwm, 32, 1, m == group ? 4 : 3, splits);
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
        const auto resident = ceil_div(int64_t(ceil_div(tokens, m)) * sk * (padded_experts_for_tile(experts, n) / n), int64_t(num_sms));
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
            const int height = rows(splits * (e / n)), bn = 2 * wn;
            if (height < m && height > m / 2) take(height, n, k, height / 2, wn, warp_k, 4, splits);
            else if (e % bn == 0) {
                const bool single = m == wm;
                const int bm = single ? 2 * m : m + 16, sk = single ? splits : 2 * splits;
                const auto count = grid(bm, bn, sk);
                const bool fits = count <= 2 * num_sms;
                if (items && (has_physical_map || !fits) &&
                    take_parallel(rows(sk * (e / bn), 16, 2), bn, k, 16, 16, 1, stages - 1, sk)) return finish();
                if (fits && count > num_sms)
                    take(bm, bn, k, single ? wm : bm, wn, warp_k, stages - 1, sk, budget / 2);
                else if (!fits && items && has_physical_map && wm % (16 * warp_k) == 0)
                    take(m, n, k, wm / warp_k, wn, 1, stages, splits);
            }
        }
        // Move K parallelism from warps to CTAs without changing the loop count.
        const int bn = std::max(n, 2 * wm);
        const int depth = std::min(4, budget / (2 * (m + bn) * k));
        if (splits == 2 && n < group && wm > wn && warp_k % 2 == 0 && k % 2 == 0 && depth >= 3 &&
            experts % bn == 0 && grid(m, bn, 2 * splits) <= 2 * num_sms)
            take(m, bn, k / 2, wm, wn, warp_k / 2, depth, 2 * splits, budget / 2);
    }
    // Four-way reductions can use a 4x4 warp grid without changing CTA coverage.
    if (splits == 4 && warp_k == 1 && k == 64 && m <= e) {
        if (m >= group && n >= group && current_warps() > 16)
            take(m, n, k, m / 4, n / 4, 1, stages, splits);
        else if (n == e && n >= 2 * m && stages == 3)
            take(m, n, k, wm, wn, 1, 4, splits);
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
    if (items && warp_k > 1 && tokens > m && e % n == 0) {
        const int bm = align(tokens, wm), width = align(ceil_div(m * n, bm), wn);
        const int bn = e % width ? n : width, count = splits * (e / bn);
        const auto current = grid(m, n, splits);
        const int side = align(ceil_div(tokens, 2), wm);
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

inline std::ostream& operator << (std::ostream& os, const MegaGateConfig& config) {
    const auto& [sms, m, n, k, wm, wn, stages, smem] = config.gemm;
    const auto& [smem_size, swizzle_mode, padding] = smem;
    return os << "MegaGateConfig(block_m=" << m << ", block_n=" << n << ", block_k=" << k
              << ", warp_m=" << wm << ", warp_n=" << wn << ", warp_k=" << config.warp_k
              << ", num_split_k=" << config.num_split_k << ", aligned_experts=" << config.aligned_experts
              << ", producers=" << config.producers << ", num_launch_sms=" << sms
              << ", threads=" << config.threads() << ", num_stages=" << stages
              << ", smem_size=" << smem_size << ", swizzle_mode=" << swizzle_mode
              << ", padding=" << padding << ")";
}

struct MegaGateGemmChoice {
    deep_gemm_bf16_common::ConfigResult tile;
    int dense_stages;
    bool from_lut;
};

struct MegaGateTaskConfig {
    int num_split_k, full_row_tile, split_row_tile;
    bool split_full_scores;
};

struct MegaGateProblem {
    int tokens, hidden, experts, num_sms, topk;
    bool allow_split_full_scores;
    bool deterministic;

    int aligned_experts(int block_n = 128) const { return padded_experts_for_tile(experts, block_n); }
};

inline MegaGateGemmChoice get_mega_gate_bf16_choice(const MegaGateProblem& p, int splits) {
    bool from_lut = false;
    auto tile = deep_gemm_bf16_common::get_best_configs(p.tokens, p.experts, p.hidden / splits,
        splits, p.num_sms, GemmType::Normal, 256, &from_lut);
    return {tile, std::get<6>(tile), from_lut};
}

inline MegaGateTaskConfig select_task(const MegaGateProblem& p) {
    const int aligned_experts = p.aligned_experts();
    const int default_splits = p.deterministic ? 1 :
        (ceil_div(p.tokens, 16) < 2 * p.num_sms and p.hidden >= 2048 ? 2 : 1);
    constexpr int warp_size = 32, compact_candidates = 2 * warp_size;
    const int gate_warps = aligned_experts / warp_size;
    const int rows_per_warp = (32 + gate_warps - 1) / gate_warps;
    const int values_per_lane = aligned_experts / warp_size;
    const int routing_work = rows_per_warp * 2 * values_per_lane +
        (rows_per_warp + 1) * 2 * p.topk + values_per_lane;
    int full_row_tile = 16;
    while (full_row_tile < 128 and (p.tokens + full_row_tile - 1) / full_row_tile > p.num_sms)
        full_row_tile *= 2;
    const bool short_split_grid = (p.tokens + 15) / 16 <= p.num_sms;
    // Round split tiles to the MMA row granularity.
    const int split_workers = std::max(1, p.num_sms / 2);
    const int split_rows = (p.tokens + split_workers - 1) / split_workers;
    const int split_row_tile = short_split_grid ? 32 : std::min((split_rows + 31) / 32 * 32, 128);
    const bool split_full_scores = p.allow_split_full_scores and aligned_experts <= kMaxFullRowTileN and
        routing_work <= warp_size + 2 * compact_candidates and !p.deterministic and
        default_splits == 1 and aligned_experts > 2 * 128 and p.hidden >= 2048 and
        p.hidden % 128 == 0 and int64_t((p.tokens + 15) / 16) * 4 >= int64_t(p.num_sms) * 3 and
        (short_split_grid or int64_t((p.tokens + split_row_tile - 1) / split_row_tile) * 2 <= p.num_sms) and
        // Wide tiles need enough K work to amortize their larger footprint.
        (split_row_tile < 128 or p.hidden >= 16 * aligned_experts);
    const int splits = split_full_scores ? 2 : default_splits;
    return {splits, full_row_tile, split_row_tile, split_full_scores};
}
inline MegaGateGemmChoice select_gemm(const MegaGateProblem& p, int splits) {
    auto choice = get_mega_gate_bf16_choice(p, splits);
    const int bk = std::get<3>(choice.tile);
    if (choice.from_lut &&
        bk != 64 && bk != 128 && bk != 256 && bk != 512) {
        auto tile = deep_gemm_bf16_common::get_adaptive_configs_bf16(
            p.tokens, p.experts, p.hidden / splits, p.num_sms);
        return {tile, std::get<6>(tile), false};
    }
    if (!p.deterministic and !choice.from_lut)
        choice.tile = deep_gemm_bf16_common::get_adaptive_configs_bf16(
            p.tokens, p.experts, p.hidden / splits, p.num_sms);
    return choice;
}
inline MegaGateConfig select_layout(const MegaGateProblem& p, const MegaGateTaskConfig& task,
                                    const MegaGateGemmChoice& base) {
    namespace bf16 = deep_gemm_bf16_common;
    const auto& hw = PpuHwParams::instance();
    const int tokens = p.tokens, hidden = p.hidden, experts = p.experts, num_sms = p.num_sms;
    const bool deterministic = p.deterministic, allow_split_full_scores = p.allow_split_full_scores;
    constexpr int expert_group = 128, token_tile = 16;
    const int e = p.aligned_experts(), full_m = task.full_row_tile, split_m = task.split_row_tile;
    const bool full_split = task.split_full_scores;
    int splits = task.num_split_k;
    int sms, m, n, k, wm, wn, stages;
    std::tuple<int, int, int> smem;
    std::tie(sms, m, n, k, wm, wn, stages, smem) = base.tile;
    stages = std::min(stages, 4);
    const int base_warps = m / wm * (n / wn);
    int warp_k = 1;
    // Preserve the original padding budget for smaller routers.
    const int max_padded_experts = std::max(e, kMaxFullRowTileN);
    const auto expert_tiles = [&](int bn) { return p.aligned_experts(bn) / bn; };
    const auto grid = [&](int bm, int bn, int sk) { return int64_t(ceil_div(tokens, bm)) * sk * expert_tiles(bn); };
    auto layout = std::tie(m, n, k, wm, wn, warp_k, stages, splits);
    auto take = make_tile_selector<80>(experts, max_padded_experts, hidden, hw.max_threads_per_cta, layout);
    [&] {
        if (deterministic) { m = wm = wn = 16; n = 128; k = 64; stages = 2; return; }
        if (splits == 1 && e <= kMaxFullRowTileN && e > 2 * expert_group && hidden >= 2048 &&
            int64_t(ceil_div(tokens, token_tile)) * 4 >= int64_t(num_sms) * 3) {
            if (expert_tiles(n) == 1 && try_full_row_bf16(base.tile, p.aligned_experts(n), full_m,
                                                       splits, stages, take)) return;
            m = full_m; n = e; k = 64; wm = m <= 32 ? m : m / 2; wn = m == 16 ? 32 : e / 8; stages = 3; return;
        }
        if (splits == 2 && hidden >= 2048) {
            int sk = splits, bm = grid(16, 32, splits) > num_sms && tokens > 16 ? 32 : 16;
            const int slots = num_sms / (4 * expert_tiles(32));
            if (4 * expert_tiles(32) < num_sms && slots > 0 && hidden % 1024 == 0 && hidden / 4 >= 768 &&
                align(ceil_div(tokens, slots), 16) <= std::min(m, 32)) sk = 4, bm = align(ceil_div(tokens, slots), 16);
            int bn = std::max(32, align(ceil_div(ceil_div(tokens, bm) * sk * e, num_sms), 16)); const int max_bn = std::max(expert_group / 2, e / 4);
            while (bn <= max_bn && e % bn) bn += 16;
            if (bn <= max_bn && bn > 32 && bn % 32 == 0 && grid(bm, bn, sk) < ceil_div(num_sms, 2) + sk * expert_tiles(bn) && e % (bn / 2) == 0) bn /= 2;
            int bk = k, st = std::clamp(stages + (bm < m), 2, 3);
            const int budget = hw.tsm_per_cu / (grid(bm, bn, sk) > num_sms ? 2 : 1);
            while (grid(bm, bn, sk) <= num_sms && bk < 512 && hidden % (sk * bk * 2) == 0 && hidden / sk / (bk * 2) >= 2 * st &&
                   bk / 64 < std::min(8, bm / 4) && std::get<0>(bf16::get_smem_config(st, hidden / sk, bm, bn, bk * 2)) <= budget) bk *= 2;
            bk = fit_bf16_block_k(bk, bm, bn, hidden, sk, st, budget);
            if (bn <= max_bn && grid(bm, bn, sk) <= num_sms + sk * expert_tiles(bn) && take(bm, bn, bk, bm, 16, std::clamp(bk / 64, 1, std::min(8, bm / 4)), st, sk, budget)) return;
        }
        if (full_split && n < e && k > 64 && grid(m, n, splits) <= num_sms &&
            take(m, n, k, wm, wn, std::min(2, k / 64), 2, splits, hw.tsm_per_cu)) return;
        if (full_split) return select_split_row(base.tile, tokens, num_sms, p.aligned_experts(n), e, split_m, take, layout);
        if (splits == 1 && e == expert_group && grid(token_tile, expert_group, 1) < int64_t(num_sms) * 8) {
            m = std::max(token_tile, align(ceil_div(tokens, num_sms), token_tile)); n = e; k = hidden % 128 == 0 ? 128 : 64;
            wm = 16; wn = 32; stages = hidden / k >= 3 ? 3 : 2; return;
        }
        std::tie(m, n, k, wm, wn, stages) = normalize_dense_tile<80>(tokens, hidden, experts, num_sms, splits, base.tile);
    }();
    // Compare resident producer layouts using work, occupancy, and split reduction.
    if (!deterministic && splits == 2 && warp_k <= 2) {
        const auto cost = [&](const MegaGateConfig& c) {
            const auto& [cs, cm, cn, ck, cwm, cwn, st, unused] = c.gemm;
            const int we = deep_gemm_adaptive::WE_PER_CU, warps = c.threads() / 32;
            const int ce = p.aligned_experts(cn);
            const int producers = c.num_split_k * expert_tiles(cn);
            const int waves = ceil_div(ceil_div(tokens, cm) * producers, num_sms);
            const double depth = double(hidden) / c.num_split_k;
            const double compute = double(cm) * cn * depth * ceil_div(warps, we) * we / warps / 96;
            const double reads = (cm + cn) * depth * std::max(1.0, 2.0 * we / (warps * (st - 1)));
            const double warp_reads = double(cm) * cn * depth * (1.0 / cwm + 1.0 / cwn) / we;
            const double routing = double(cm) * waves / producers *
                (4.0 * ce * c.num_split_k + 2.0 * p.topk * c.num_split_k +
                 (ce + p.topk) * (c.num_split_k - 1));
            return waves * (std::max(compute, reads) + warp_reads +
                   2.0 * (c.warp_k - 1) * cm * cn / we) + routing;
        };
        const MegaGateConfig original{{sms,m,n,k,wm,wn,stages,smem},splits,warp_k,p.aligned_experts(n),0};
        const int wide_n = std::gcd(e, 128), narrow_n = std::max(64, e / 4), wide_slots = num_sms / (splits * expert_tiles(wide_n)), narrow_slots = num_sms / (splits * expert_tiles(narrow_n));
        const auto padded = [&](int slots) { const int rows = align(ceil_div(tokens, slots), 16); return ceil_div(tokens, rows) * rows; };
        const int bn = wide_slots && ceil_div(tokens, wide_slots) * 2 >= wide_n && (!narrow_slots || padded(wide_slots) <= padded(narrow_slots)) ? wide_n : narrow_n, groups = expert_tiles(bn);
        bool selected = false;
        if (p.aligned_experts(bn) <= max_padded_experts) for (int resident : {2, 1}) {
            const int sk = 2 * resident, producers = sk * groups;
            const int slots = num_sms / producers * resident;
            int bk = std::min(std::max(128, std::get<3>(base.tile)), 256 / resident);
            const int st = std::clamp(std::get<6>(base.tile) + 1, 2, 3);
            if (!slots) continue;
            const int bm = align(ceil_div(tokens, slots), 16);
            const int bwm = resident == 2 && bm % 32 == 0 ? bm / 2 : std::gcd(bm, 32);
            bk = fit_bf16_block_k(bk, bm, bn, hidden, sk, st, hw.tsm_per_cu / resident);
            if (bk < 128 || hidden % (sk * bk) || hidden / sk / bk < 2 * st) continue;
            const int wk = resident == 1 && groups < 4 && bn < bk && bm / bwm * (bn / 16) > 2 * deep_gemm_adaptive::WE_PER_CU ? 1 : bk / 64;
            if (bm > 512 || bwm > 256) continue;
            const auto bs = bf16::get_smem_config(st, hidden / sk, bm, bn, bk);
            if (int64_t(std::get<0>(bs)) * resident > hw.tsm_per_cu) continue;
            if (resident == 1 && wk <= warp_k && (groups < 4 ? grid(bm, bn, sk) >= grid(m, n, splits) :
                std::min<int64_t>(grid(bm, bn, sk), num_sms) <= std::min<int64_t>(grid(m, n, splits), num_sms))) continue;
            for (int bwn = 16; bwn <= std::min(bn, 128); bwn += 16) {
                if (bn % bwn) continue;
                const int warps = bm / bwm * (bn / bwn) * wk, threads = warps * 32;
                const int allocated = ceil_div(warps, deep_gemm_adaptive::WE_PER_CU) * deep_gemm_adaptive::WE_PER_CU * resident;
                const int regs = bwm * bwn / 32 + (bwm + bwn) * (bk / wk) / 64 + 24;
                if (warps < deep_gemm_adaptive::WE_PER_CU || warps > std::max((bm >= bn ? 4 : 3) * deep_gemm_adaptive::WE_PER_CU, ceil_div(bm, producers)) || threads > hw.max_threads_per_cta ||
                    warps * resident > hw.max_warps_per_cu || regs > std::min(256, hw.total_vreg_per_cu / allocated)) continue;
                const MegaGateConfig c{{num_sms,bm,bn,bk,bwm,bwn,st,bs},sk,wk,p.aligned_experts(bn),0};
                if (resident == 2 && cost(c) >= cost(original)) break;
                if (take(bm,bn,bk,bwm,bwn,wk,st,sk,hw.tsm_per_cu)) { selected = true; break; }
            }
            if (selected) break;
        }
    }
    if (!deterministic && splits > 1 && warp_k == 1 && grid(m, n, splits) > num_sms) {
        const int slots = num_sms / (splits * expert_tiles(n)), bk = std::max(64, k / 2);
        if (slots) { const int bm = align(ceil_div(tokens, slots), 16), bwm = std::gcd(bm, wm);
            if (bm > m && bm <= 512) take(bm, n, bk, bwm, wn, 1, std::min(4, stages * k / bk), splits, hw.tsm_per_cu); }
    }
    if (m / wm * (n / wn) * warp_k * 32 > hw.max_threads_per_cta) m = wm;
    if (splits > 1 && grid(m, n, splits) <= num_sms)
        while (stages < (warp_k > 2 ? 4 : std::min(4, std::max(base.dense_stages, std::get<6>(base.tile)))) && hidden / splits / k >= (warp_k > 2 ? 2 : 1) * (stages + 1) &&
               std::get<0>(bf16::get_smem_config(stages + 1, hidden / splits, m, n, k)) <= hw.tsm_per_cu) ++stages;
    if (splits == 1 && expert_tiles(n) == 1)
        while (stages < 4 && hidden / k >= stages + 1 &&
               std::get<0>(bf16::get_smem_config(stages + 1, hidden, m, n, k)) <= m * n * 4) ++stages;
    return {{sms, m, n, k, wm, wn, stages, smem}, splits, warp_k, p.aligned_experts(n), 0};
}

template <int Sm>
inline void finalize_mega_gate_resources(MegaGateConfig& config, int tokens, int hidden,
        int experts, int num_sms, bool deterministic) {
    namespace bf16 = deep_gemm_bf16_common;
    const auto& hw = PpuHwParams::instance();
    const int splits = config.num_split_k, warp_k = config.warp_k;
    auto& [sms, m, n, k, wm, wn, stages, smem] = config.gemm;
    DG_HOST_ASSERT(m >= 16 and m <= 512 and m % 16 == 0);
    DG_HOST_ASSERT(n >= 16 and n <= (Sm == 89 ? mega_gate_layout::kMaxRoutedExperts : kMaxFullRowTileN) and n % 16 == 0);
    DG_HOST_ASSERT((Sm == 89 and k == 32) or k == 64 or k == 128 or k == 256 or k == 512);
    DG_HOST_ASSERT(warp_k == 1 or warp_k == 2 or warp_k == 4 or warp_k == 8);
    DG_HOST_ASSERT(wm >= 16 and wm <= 256 and wm % 16 == 0 and m % wm == 0);
    DG_HOST_ASSERT(wn >= 16 and wn <= 128 and wn % 16 == 0 and n % wn == 0);
    // Each BF16 warp-K slice starts on a complete 128-byte swizzle tile
    // (or the whole K tile when it is narrower).
    DG_HOST_ASSERT(k % (warp_k * std::min(k, 64)) == 0);
    if constexpr (Sm == 80) DG_HOST_ASSERT((warp_k - 1) * m * n * 4 <= stages * (m + n) * k * 2);
    DG_HOST_ASSERT(!deterministic or warp_k == 1);
    DG_HOST_ASSERT(stages >= 2 and stages <= 4);
    DG_HOST_ASSERT(hidden % (k * splits) == 0);
    const int padded_experts = padded_experts_for_tile(experts, n);
    DG_HOST_ASSERT(padded_experts <= mega_gate_layout::kMaxRoutedExperts);
    const int producers = splits * (padded_experts / n);
    sms = std::min<int64_t>(num_sms, int64_t((tokens + m - 1) / m) * producers);

    // Reuse BF16's resource calculation, then account for FP32 score storage.
    smem = bf16::get_smem_config(stages, hidden / splits, m, n, k);
    if constexpr (Sm == 89) {
        if (splits > 1 && padded_experts == mega_gate_layout::kExpertAlignment && stages > 2) {
            const auto shorter = bf16::get_smem_config(2, hidden / splits, m, n, k);
            const int needed = ceil_div(ceil_div(tokens, m) * producers, num_sms);
            if (int64_t(std::get<0>(smem)) * needed > hw.tsm_per_cu && int64_t(std::get<0>(shorter)) * needed <= hw.tsm_per_cu)
                stages = 2, smem = shorter;
        }
    }
    config.aligned_experts = padded_experts;
    config.producers = producers;
    if (producers == 1) std::get<0>(smem) = std::max(std::get<0>(smem), m * padded_experts * 4);
    const int values_per_thread = m * n / config.threads();
    DG_HOST_ASSERT(values_per_thread > 0 and values_per_thread % std::min(values_per_thread, 8) == 0);
    DG_HOST_ASSERT(config.threads() <= hw.max_threads_per_cta);
    DG_HOST_ASSERT(std::get<0>(smem) <= hw.tsm_per_cu);
}

template <int Sm>
inline void print_mega_gate_config(const MegaGateConfig& config, int tokens, int hidden, int experts,
        int num_sms, int topk, bool allow_split_full_scores, bool deterministic) {
    if (!get_env<int>("DG_PRINT_CONFIGS", 0)) return;
    if constexpr (Sm == 89) {
        const auto& [sms, m, n, k, wm, wn, stages, smem] = config.gemm;
        print_mega_gate_config_once(fmt::format("MegaGateConfig(tokens={}, hidden={}, experts={}, topk={}, deterministic={}): "
            "MegaGateConfig(tile={}x{}x{}, warp={}x{}, stages={}, split_k={}, warp_k={}, threads={}, smem={}, sms={})",
            tokens, hidden, experts, topk, int(deterministic), m, n, k, wm, wn, stages, config.num_split_k, config.warp_k,
            config.threads(), std::get<0>(smem), sms));
        return;
    }
    std::ostringstream message;
    message << "MegaGateConfig(num_tokens=" << tokens << ", hidden=" << hidden
            << ", num_routed_experts=" << experts << ", num_sms=" << num_sms
            << ", topk=" << topk << ", arch_path=" << "810E/CuTe-free"
            << ", allow_split_full_scores=" << allow_split_full_scores
            << ", deterministic=" << deterministic << "): " << config;
    print_mega_gate_config_once(message.str());
}

inline MegaGateConfig get_ppu0010_mega_gate_config(int tokens, int hidden, int experts, int num_sms,
                                           int topk, bool allow_split_full_scores = true) {
    DG_HOST_ASSERT(tokens > 0 and hidden > 0 and experts > 0 and experts <= mega_gate_layout::kMaxRoutedExperts and num_sms > 0);
    DG_HOST_ASSERT(topk >= 0 and topk <= 32);
    const bool deterministic = heuristics_runtime->get_deterministic_algorithms();
    const MegaGateProblem problem{tokens, hidden, experts, num_sms, topk,
                                  allow_split_full_scores, deterministic};
    const auto task = select_task(problem);
    DG_HOST_ASSERT(hidden % (64 * task.num_split_k) == 0);
    const auto base = select_gemm(problem, task.num_split_k);
    auto config = select_layout(problem, task, base);
    finalize_mega_gate_resources<80>(config, tokens, hidden, experts, num_sms, deterministic);
    print_mega_gate_config<80>(config, tokens, hidden, experts, num_sms, topk, allow_split_full_scores, deterministic);
    return config;
}

} // namespace mega_gate
} // namespace deep_gemm
