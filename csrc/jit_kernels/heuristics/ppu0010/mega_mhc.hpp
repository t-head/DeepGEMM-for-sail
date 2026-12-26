#pragma once

#include <algorithm>
#include <climits>
#include <initializer_list>
#include "../../../jit/kernel_runtime.hpp"
#include "../../../utils/math.hpp"

namespace deep_gemm {

enum class MegaMhcPhase { Main, Pre, Finish, FnBf16 };

struct MegaMhcConfig {
    int hidden, splits, iterations, tile_m, task_splits;
    bool full_rows, single, local, tail_rows, tail_tokens, vector_coefficients;
    bool store_bf16, store_fp8;
    int shared_sf_block_m;
    bool per_token_fp8, shifted;
    int stream_chunk;
    bool compact_k;
    bool per_group_barrier = false;
    bool fn_bf16 = false;
    int decode_k_warps = 0;
    bool tc01 = false;
    MegaMhcPhase phase = MegaMhcPhase::Main;
    bool tc01_round_b = false;
    int tc01_pre_chunk = 1024;
    int tc01_stages = 2;
    bool store_fp4 = false;
    bool store_int8 = false;
    bool block_residual_load = false;
};

struct MegaMhcPlan {
    MegaMhcConfig config;
    LaunchArgs launch_args;
    int num_sms;
    int64_t num_counters, num_partials;
    LaunchArgs pre_launch{}, finish_launch{};
};

static constexpr int kMegaMhcGeneralTileM = 64;

static int select_num_splits(int tokens, int iterations, bool shifted, int min_ring_tokens,
                             int general_slots, int ring_slots) {
    if (shifted && iterations == 20 && tokens >= min_ring_tokens && tokens <= 32768) {
        constexpr int kRingTileM = 32;
        const int groups = ceil_div(tokens, kRingTileM);
        const int max_local = std::min(80, ring_slots / groups);
        if (max_local >= 8) {
            const int k_per_cta = ceil_div(80, max_local);
            int splits = ceil_div(80, k_per_cta);
            if (max_local >= 16) splits = std::max(16, splits);
            if (splits % 2 != 0 && splits + 1 <= max_local) ++splits;
            return std::min(splits, max_local);
        }
        int selected = 16, best = INT_MAX;
        for (int splits : {6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 40}) {
            const int waves = ceil_div(groups * (splits / 2), ring_slots);
            // Model K-tiles per wave plus per-wave task and partial-reduction overhead.
            const int cost = waves * (10 * ceil_div(160, splits) + 5) + 3 * splits;
            if (cost <= best) { best = cost; selected = splits; }
        }
        return selected;
    }
    const int blocks = ceil_div(tokens, kMegaMhcGeneralTileM);
    // Prefer direct dispatch within one wave, capped at 80 tasks to limit partials.
    constexpr int kDirectTaskBudget = 80;
    const int direct_split_budget = std::min(general_slots, kDirectTaskBudget) / blocks;
    for (const int splits : {80, 40})
        if (splits <= direct_split_budget) return splits;
    return std::clamp(5 * general_slots / blocks, 1, 16);
}

static int select_normal_splits(int tokens, int hidden, bool ring, int fallback, int general_slots, int ring_slots) {
    if (tokens <= 128) return fallback;
    if (!ring) {
        const int blocks = ceil_div(tokens, kMegaMhcGeneralTileM);
        for (int splits : {40, 32, 24})
            if (blocks * splits <= general_slots) return splits;
        return fallback;
    }

    const int groups = ceil_div(tokens, 32);
    const int k_tiles = hidden / 64;
    const int max_local = std::min(hidden == 4096 ? k_tiles : 72, 2 * (ring_slots / groups));
    if (max_local >= 8) {
        const int paired_k_tiles = ceil_div(2 * k_tiles, max_local);
        return std::max(8, 2 * ceil_div(k_tiles, paired_k_tiles));
    }

    int selected = std::max(8, fallback / 2 * 2);
    if (groups >= 2 * ring_slots) return selected;
    int best = INT_MAX;
    for (int splits = 8; splits <= 32; splits += 2) {
        const int waves = ceil_div(groups * (splits / 2), ring_slots);
        const int cost = 8 * waves * ceil_div(2 * k_tiles, splits) + splits;
        if (cost < best) {
            best = cost;
            selected = splits;
        }
    }
    return selected;
}

static MegaMhcPlan select_mega_mhc_plan(int t, int h, int iterations, int num_sms, int tensor_cu_count,
                                       bool tc01, bool store_bf16, bool store_fp8,
                                       int shared_sf_block_m, bool per_token_fp8,
                                       int physical_sms, bool shifted, bool store_fp4 = false,
                                       bool store_int8 = false, bool has_shared_expert = false) {
    const int sms = tc01 && !shifted ? std::min(num_sms, tensor_cu_count) : num_sms;
    DG_HOST_ASSERT(t > 0 and sms > 0);
    if (tc01) {
        constexpr int kTileK = 64;
        constexpr int kDoubleBufferCtasPerSm = 8, kSingleBufferCtasPerSm = 16;
        constexpr int kMinKTilesPerSplit = 8;
        const int m_tiles = ceil_div(t, kMegaMhcGeneralTileM);
        const int k_tiles = h / kTileK;
        int splits = k_tiles;
        if (t >= 128) {
            int64_t best = INT64_MAX;
            const auto consider = [&](int candidate) {
                if (candidate > k_tiles) return;
                const int64_t waves = ceil_div<int64_t>(int64_t(m_tiles) * candidate, kDoubleBufferCtasPerSm * sms);
                const int64_t cost = waves * (kTileK * ceil_div(k_tiles, candidate) + 20) + candidate;
                if (cost < best) { best = cost; splits = candidate; }
            };
            for (int candidate : {4, 5, 6, 7, 8, 10, 12, 16, 20, 32, 40, 80}) consider(candidate);
            consider(k_tiles);
        }
        MegaMhcPlan plan{};
        auto& c = plan.config;
        c.hidden = h;
        c.splits = splits;
        c.iterations = iterations;
        c.tile_m = kMegaMhcGeneralTileM;
        c.store_bf16 = store_bf16;
        c.store_int8 = store_int8;
        c.shifted = shifted;
        c.tc01 = true;
        plan.launch_args = {dim3(m_tiles, splits), dim3(128), 0};
        plan.num_sms = sms;
        plan.num_partials = int64_t(m_tiles) * splits * kMegaMhcGeneralTileM * 26;
        c.tc01_round_b = m_tiles >= 3;
        if (!shifted && int64_t(m_tiles) * splits >= kSingleBufferCtasPerSm * sms &&
            k_tiles >= kMinKTilesPerSplit * splits)
            c.tc01_stages = 1;
        if (c.tc01_round_b) plan.num_partials += 24 * 4 * h;
        c.tc01_pre_chunk = t > 8 * physical_sms ? 512 : 1024;
        plan.pre_launch = {dim3(t), dim3(128), 0};
        plan.finish_launch = {dim3(shifted ? ceil_div(t, splits < 32 ? 8 : 4) : t), dim3(128), 0};
        return plan;
    }
    // Low-latency decode kernel (TileM=32 or 64, KWarps=5, S=32):
    // fits 1-2 groups in 32-64 CTAs with in-CTA K-reduction and fused Norm || Mix.
    // For t=33..64 per-token FP8, TileM=64 shares fn weights across both 32-row groups in 32 CTAs.
    if (shifted && iterations == 20 && h == 5120 && t >= 1 && t <= 64 && ceil_div(t, 32) * 32 <= sms * 3) {
        constexpr int kDecodeSplits = 32;
        constexpr int kDecodeKWarps = 5;
        const bool share_weights = t > 32 && store_fp8 && per_token_fp8 && sms >= kDecodeSplits;
        const int kDecodeTileM = share_weights ? 64 : 32;
        const int kDecodeThreads = (kDecodeTileM / 16) * kDecodeKWarps * 32;
        const int d_groups = ceil_div(t, kDecodeTileM);
        MegaMhcPlan plan{};
        auto& c = plan.config;
        c.hidden = h;
        c.splits = kDecodeSplits;
        c.iterations = iterations;
        c.tile_m = kDecodeTileM;
        c.task_splits = 1;
        c.full_rows = false;
        c.single = true;
        c.local = true;
        c.tail_rows = (t % kDecodeTileM != 0);
        c.tail_tokens = (t % (kDecodeTileM / 8) != 0);
        c.vector_coefficients = true;
        c.store_bf16 = store_bf16;
        c.store_fp8 = store_fp8;
        c.store_fp4 = store_fp4;
        c.shared_sf_block_m = shared_sf_block_m;
        c.per_token_fp8 = per_token_fp8;
        c.shifted = true;
        c.stream_chunk = 0;
        c.compact_k = true;
        c.decode_k_warps = kDecodeKWarps;
        plan.launch_args = {dim3(d_groups, kDecodeSplits), dim3(kDecodeThreads), 0};
        plan.num_sms = sms;
        plan.num_counters = d_groups + 4;
        plan.num_partials = ceil_div<int64_t>(t, 64) * kDecodeSplits * 64 * 33 +
                            (align<int64_t>(t, kDecodeTileM) - t) * 5 * h / 2;
        return plan;
    }
    // Cooperative TileM=64 shifted compact-K path (128 threads, 28 KB SMEM, 6 CTAs/SM):
    // halves fn weight traffic and pairs 2 tokens per Norm CTA for 2-group (M=97..128) and 3-4 group (M=161..256).
    if (shifted && iterations == 20 && h == 5120 && ((t > 96 && t <= 128) || (t > 160 && t <= 256))) {
        constexpr int kHighMTileM = 64;
        const int hm_groups = ceil_div(t, kHighMTileM);
        const int hm_max_splits = std::min(160, (sms * 6) / hm_groups);
        if (hm_max_splits >= 48) {
            int hm_splits = hm_max_splits;
            if (hm_groups == 4 && hm_max_splits >= 58) hm_splits = 58;
            else if (hm_groups == 3 && hm_max_splits >= 64) hm_splits = 64;
            else if (hm_groups == 2 && hm_max_splits >= 96) hm_splits = 96;
            else if (hm_groups == 2 && hm_max_splits >= 58) hm_splits = 58;
            else if (hm_splits % 2 != 0) --hm_splits;
            MegaMhcPlan plan{};
            auto& c = plan.config;
            c.hidden = h;
            c.splits = hm_splits;
            c.iterations = iterations;
            c.tile_m = kHighMTileM;
            c.task_splits = 1;
            c.full_rows = false;
            c.single = true;
            c.local = true;
            c.tail_rows = (t % kHighMTileM != 0);
            c.tail_tokens = (t % (kHighMTileM / 8) != 0);
            c.vector_coefficients = true;
            c.store_bf16 = store_bf16;
            c.store_fp8 = store_fp8;
            c.store_fp4 = store_fp4;
            c.shared_sf_block_m = shared_sf_block_m;
            c.per_token_fp8 = per_token_fp8;
            c.shifted = true;
            c.stream_chunk = 0;
            c.compact_k = true;
            // With fused shared add, the warp-local prefetch regresses the full
            // 256-row Verify tile. Keep the CTA-wide load for that shape.
            c.block_residual_load = t == 256 && has_shared_expert && store_fp8 && per_token_fp8;
            plan.launch_args = {dim3(hm_groups, hm_splits), dim3(128), 0};
            plan.num_sms = sms;
            plan.num_counters = hm_groups + 4;
            plan.num_partials = ceil_div<int64_t>(t, 64) * hm_splits * 64 * 26 +
                                (align<int64_t>(t, kHighMTileM) - t) * 5 * h / 2;
            return plan;
        }
    }
    constexpr int kGeneralCtasPerSm = 4, kRingCtasPerSm = 8, kCompactCtasPerSm = 12;
    constexpr int kRingTileM = 32;
    const int general_slots = sms * kGeneralCtasPerSm;
    const int ring_slots = sms * kRingCtasPerSm;
    const int compact_slots = sms * kCompactCtasPerSm;
    const int min_ring_tokens = shifted ? 1 : h == 7168 ? 129 : 320;
    const bool single_k_tile = !shifted && h == 4096 && t >= 256 && t < min_ring_tokens &&
                               ceil_div(t, 32) * (h / 128) <= ring_slots;
    const bool ring_size = (t >= min_ring_tokens || single_k_tile) && (!shifted || t <= 32768);
    int splits = std::min(h / 64, select_num_splits(t, iterations, shifted, min_ring_tokens, general_slots, ring_slots));
    if (!shifted) splits = select_normal_splits(t, h, ring_size, splits, general_slots, ring_slots);
    const int normal_groups = ceil_div(t, kRingTileM);
    const int compact_splits = compact_slots / normal_groups;
    const int k_tiles = h / 64;
    const bool normal_compact_k = ring_size && !shifted && h == 4096 && store_bf16 && !store_fp8 && !store_fp4 &&
                           compact_splits >= 20 && compact_splits <= 24 &&
                           2 * ceil_div(2 * k_tiles, splits) - ceil_div(2 * k_tiles, compact_splits) >= 3;
    const int shifted_compact_max = std::min(160, compact_slots / normal_groups);
    const bool shifted_compact_k = ring_size && shifted && iterations == 20 && h == 5120 &&
                                   t >= 1 && t <= 368 && shifted_compact_max >= 40;
    const bool compact_k = normal_compact_k || shifted_compact_k;
    const int single_slots = compact_k ? compact_slots : ring_slots;
    const bool shifted_single_split = ring_size && shifted && iterations == 20 &&
                                      (shifted_compact_k || (splits >= 8 && splits <= 80 && normal_groups * splits <= single_slots));
    const bool single_split = compact_k || shifted_single_split ||
                              (ring_size && !shifted && h == 4096 && store_bf16 && !store_fp8 && !store_fp4 &&
                               splits >= 10 && splits <= 22 && normal_groups * (splits / 2) <= single_slots);
    if (shifted_compact_k) {
        const int cap = std::min(t <= 96 ? 160 : 80, shifted_compact_max);
        const int k32_per_cta = ceil_div(160, cap);
        int cs = ceil_div(160, k32_per_cta);
        if (cs < 40) cs = std::min(40, cap);
        if (cs % 2 != 0 && cs + 1 <= cap) ++cs;
        // Align CTA counts to CU waves to avoid partial trailing waves and trim Mix reduction cost.
        if (sms == 39) {
            if (normal_groups == 4 && shifted_compact_max >= 64) cs = 64;
            else if (normal_groups == 5 && shifted_compact_max >= 54) cs = 54;
            else if (normal_groups == 6 && shifted_compact_max >= 52) cs = 52;
            else if (normal_groups == 8 && shifted_compact_max >= 48) cs = 48;
        }
        splits = std::min(cs, cap);
    } else if (normal_compact_k) splits = compact_splits;
    else if (single_split && !shifted_single_split) splits /= 2;
    int chunk = 0;
    if (single_split && !compact_k && !shifted_single_split) {
        const int target = ceil_div(normal_groups * k_tiles, single_slots);
        const int previous = ceil_div(k_tiles, splits);
        for (int candidate = target; candidate < previous; ++candidate) {
            const int full = k_tiles / candidate, tail = k_tiles % candidate;
            const int tail_ctas = single_slots - normal_groups * full;
            if (tail && tail_ctas > 0 && tail_ctas < normal_groups &&
                ceil_div(normal_groups, tail_ctas) * tail <= candidate) {
                chunk = candidate;
                break;
            }
        }
    }
    const bool stream_k = chunk != 0;
    if (stream_k) splits = k_tiles / chunk + 1;
    const bool ring = ring_size && (single_split || (splits >= 4 && splits <= 80 && splits % 2 == 0));
    const bool single = ring && (!shifted || iterations == 20);
    const int groups = ceil_div(t, kRingTileM);
    const bool local = single && (stream_k || groups * (splits / (single_split ? 1 : 2)) <= single_slots);
    int task_splits = single_split ? 1 : 2;
    if (single && !local && t % 32 != 0) {
        const int fine_waves = ceil_div(groups * splits, single_slots);
        const int pair_waves = ceil_div(groups * (splits / 2), single_slots);
        if (100 * fine_waves * ceil_div(80, splits) <
            98 * pair_waves * ceil_div(160, splits)) task_splits = 1;
    }
    const bool fn_bf16 = shifted && iterations == 20 && !compact_k && h == 5120 && t >= 2048;
    if (fn_bf16) {
        constexpr int kPrefillTileM = 32;
        const int pf_groups = ceil_div(t, kPrefillTileM);
        const int pf_slots = sms * 8;
        int pf_splits = 4;
        // Select K-split count minimizing wave-quantized critical-path K-tiles (+ per-wave overhead).
        int best_cost = INT_MAX;
        for (int s_cand : {1, 2, 3, 4, 5, 6, 7, 8}) {
            const int w = ceil_div(pf_groups * s_cand, pf_slots);
            const int cost = w * (ceil_div(80, s_cand) + 1);
            if (cost < best_cost) {
                best_cost = cost;
                pf_splits = s_cand;
            }
        }
        const bool use_256_triple_finish = store_fp8 && per_token_fp8 && store_fp4;
        const bool use_32w_finish = store_fp8 && per_token_fp8;
        MegaMhcPlan plan{};
        auto& c = plan.config;
        c.hidden = h;
        c.splits = pf_splits;
        c.iterations = iterations;
        c.tile_m = kPrefillTileM;
        c.task_splits = 1;
        c.full_rows = (t % 64 == 0);
        c.single = true;
        c.local = false;
        c.tail_rows = (t % kPrefillTileM != 0);
        c.tail_tokens = false;
        c.vector_coefficients = true;
        c.store_bf16 = store_bf16;
        c.store_fp8 = store_fp8;
        c.store_fp4 = store_fp4;
        c.shared_sf_block_m = shared_sf_block_m;
        c.per_token_fp8 = per_token_fp8;
        c.shifted = true;
        c.stream_chunk = 0;
        c.compact_k = false;
        c.per_group_barrier = false;
        c.fn_bf16 = true;
        plan.launch_args = {dim3(pf_groups, pf_splits), dim3(128), 0};
        const int triple_tasks = ceil_div(t, 8);
        const int triple_grid = (t >= 100000)
            ? std::min(std::max(sms * 32, ceil_div(triple_tasks, 3)), triple_tasks)
            : (t >= 65536)
            ? std::min(sms * 32, triple_tasks)
            : std::min(sms * (t >= 8192 ? 4 : 8), triple_tasks);
        const int fp4_only_grid = std::min(sms * (t >= 16384 ? 8 : 32), ceil_div(t, 4));
        const int finish_tasks = ceil_div(t, 4);
        const int finish_grid = (use_32w_finish && t > 32768)
            ? std::min(std::max(sms * 32, ceil_div(finish_tasks, 2)), finish_tasks)
            : std::min(sms * (use_32w_finish ? 32 : 16), finish_tasks);
        plan.finish_launch = use_256_triple_finish
            ? LaunchArgs{dim3(triple_grid), dim3(256), 0}
            : (store_fp4 && !store_fp8)
            ? LaunchArgs{dim3(fp4_only_grid), dim3(128), 0}
            : LaunchArgs{dim3(finish_grid), dim3(use_32w_finish ? 128 : 64), 0};
        plan.num_sms = sms;
        plan.num_counters = 0;
        plan.num_partials = ceil_div<int64_t>(t, 64) * pf_splits * 64 * 26;
        return plan;
    }
    const int effective_slots = local ? single_slots : ring_slots;
    const int total_tasks = groups * (splits / task_splits);
    const int waves = ceil_div(total_tasks, effective_slots);
    const int rem = total_tasks % effective_slots;
    const bool per_group_barrier = single && shifted && !local && !fn_bf16 &&
        waves <= 3 && rem > 0 && rem * 10 <= effective_slots * 9;
    const int general_blocks = ceil_div(t, kMegaMhcGeneralTileM);
    const int grid_x = stream_k ? single_slots : local ? groups :
                       single ? std::min(groups * (splits / task_splits), effective_slots) :
                                std::min(general_blocks * splits, general_slots);
    MegaMhcConfig cfg{
        h, splits, iterations, kRingTileM, task_splits, t % 64 == 0,
        single, local, t % kRingTileM != 0, t % (kRingTileM / 8) != 0, local || t != 1248,
        store_bf16, store_fp8, shared_sf_block_m, per_token_fp8, shifted, chunk, compact_k, per_group_barrier,
        fn_bf16};
    cfg.store_fp4 = store_fp4;
    return {
        cfg,
        {dim3(grid_x, local && !stream_k ? splits / task_splits : 1),
         dim3(single ? kRingTileM * 2 : 128), 0}, sms,
        ceil_div<int64_t>(t, ring ? kRingTileM : kMegaMhcGeneralTileM) + 4,
        ceil_div<int64_t>(t, kMegaMhcGeneralTileM) * splits * kMegaMhcGeneralTileM * 26 +
            (ring ? (align<int64_t>(t, kRingTileM) - t) * 5 * h / 2 : 0)};
}

} // namespace deep_gemm
