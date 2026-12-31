#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include "adaptive_tile_selector.hpp"
#include "../ppu0015/common_fp4.hpp"
#include <deep_gemm/common/gemm_occ_model.cuh>
#include <deep_gemm/layout/ppu0010_dispatch_layout.cuh>
#include <deep_gemm/epilogue/gated_activation.cuh>

#include <deep_gemm/layout/ppu0015_routed_moe.cuh>
#include "../ppu0015/common_fp8.hpp"
#include "common_int8.hpp"
#include "common_w4a16.hpp"
#include "../ppu0015/common_w4a8.hpp"
#include "../ppu0015/mega_moe_tuning.hpp"

namespace deep_gemm::mega {

// Rank-local token counts describe a uniform-routing estimate, not measured
// expert loads. Cap it by the owning workspace's per-expert row capacity.
inline int expected_expert_rows(int tokens, int topk, int groups, int ranks, int capacity) {
    DG_HOST_ASSERT(tokens >= 0 && topk > 0 && groups > 0 && ranks > 0 && capacity >= 0);
    const int64_t owner_capacity = int64_t(ranks) * capacity;
    return std::max<int64_t>(1, std::min(owner_capacity, int64_t(tokens) * topk / groups + 1));
}

// Count waves of a BM64 x BN256 CTA (three per CU) at one M tile
// per expert. Pair the projections when a short queue has little room
// for an overflow tile, or when one projection needs an extra wave.
static bool prefer_paired_bm128(int rows, int hidden, int intermediate, int groups, int sms) {
    constexpr int bm = 64;
    if (rows < bm / 3 || hidden >= 4 * intermediate || hidden % 256 || (2 * intermediate) % 256)
        return false;
    const int64_t gate = int64_t(groups) * (2 * intermediate / 256);
    const int64_t down = int64_t(groups) * (hidden / 256);
    const int64_t grid = 3LL * sms;
    const int64_t shorter = std::min(gate, down);
    if (shorter < sms || shorter > 4 * grid)
        return false;
    // Keep a one-wave queue promoted through the grouped BM64 range.
    return std::max(gate, down) <= grid ||
           (3 * rows < 2 * bm && (gate - 1) / grid != (down - 1) / grid);
}

enum class MmaKind { BF16, MXFP8FP4, MXFP4 };

static bool is_fp4_mma_type(const std::string& mma_type_str) {
    return mma_type_str == "fp4xfp4" || mma_type_str == "mxfp4xmxfp4";
}

static MmaKind parse_mma_kind(const std::string& mma_type_str) {
    if (mma_type_str == "bf16xbf16")
        return MmaKind::BF16;
    if (mma_type_str == "fp8xfp4" or mma_type_str == "fp8xfp8")
        return MmaKind::MXFP8FP4;
    DG_HOST_ASSERT(is_fp4_mma_type(mma_type_str));
    return MmaKind::MXFP4;
}

struct MegaMoEPhaseConfig {
    int num_sms, block_m, block_n, block_k, warp_m, warp_n, num_stages;
    int smem_size;

    int num_warps() const { return (block_m / warp_m) * (block_n / warp_n); }
};

struct MegaMoEL1Config : MegaMoEPhaseConfig {
    int copy_blocks, k_tiles_per_flag;
    int copy_workers = 1;
    bool fast_up = false;
};

static constexpr int fp4_pre_dispatch_threads(int hidden) {
    // Aim for one quantization thread per 16 input values, plus one warp for top-k IDs and weights.
    return std::clamp(hidden / 16 + 32, 256, 512);
}

static Stage1RoutePolicy select_stage1_routes(
    int tokens, int ranks, int topk, int scale_vectors, const MegaMoEL1Config& config,
    bool metadata_in_this_grid) {
    const auto prop = device_runtime->get_prop();
    const uint32_t sms = config.num_sms;
    DG_HOST_ASSERT(config.warp_m > 0 && config.warp_n > 0 && config.smem_size > 0);
    DG_HOST_ASSERT(config.block_m >= config.warp_m && config.block_n >= config.warp_n);
    const uint32_t threads = (config.block_m / config.warp_m) * (config.block_n / config.warp_n) * 32;
    // One CTA per peer, even at minimum occupancy.
    if (metadata_in_this_grid && sms > uint32_t(ranks) && ranks <= 2 * topk &&
        uint64_t(tokens) * topk <= 2 * threads &&
        uint64_t(tokens) * scale_vectors <= 4 * threads)
        return Stage1RoutePolicy::BroadcastScales;
    // Register usage is known only after JIT; the launch uses the measured occupancy.
    const uint32_t max_grid = sms * std::min<uint32_t>(
        prop->maxThreadsPerMultiProcessor / threads, prop->sharedMemPerMultiprocessor / config.smem_size);
    const uint32_t metadata_ctas = metadata_in_this_grid ? 1 : 0;
    const uint32_t route_ctas = max_grid > metadata_ctas ? max_grid - metadata_ctas : 0u;
    const uint32_t token_ctas = stage1_token_cta_budget(route_ctas, ranks);
    const uint64_t token_wave = uint64_t(token_ctas) * (threads / 32);
    const bool exceeds_token_wave = route_ctas > 0 && uint64_t(tokens) > token_wave;
    const uint32_t row_lanes = next_power_of_two(uint32_t(std::max(topk, std::min(32, scale_vectors))));
    const bool long_scan = tokens >= 32u * (threads / row_lanes);
    const bool spread_peer_work = (sms > 3u * ranks && exceeds_token_wave) ||
                                  (sms > 2u * ranks && long_scan);
    // A second token wave can still cost less than one full scan per peer.
    const bool token_waves_fit = !exceeds_token_wave ||
        (route_ctas > ranks && token_ctas < ranks && uint64_t(tokens) <= 2 * token_wave);
    return token_waves_fit && !spread_peer_work ? Stage1RoutePolicy::PerToken : Stage1RoutePolicy::PerPeer;
}

struct MegaMoEL2Config : MegaMoEPhaseConfig {
    bool warp_pipeline = false;
};

struct MegaMoEConfig {
    MegaMoEL1Config l1;
    MegaMoEL2Config l2;
};

struct ReduceConfig {
    int column_splits = 1;
    int group_threads = 0;
};

static constexpr ReduceConfig select_reduce_config(int tokens, int hidden, int cta_threads, int num_sms) {
    ReduceConfig config;
    const int parts = (hidden - 1) / (8 * cta_threads) + 1;
    if (tokens <= 128 && hidden % parts == 0 && (hidden / parts) % 256 == 0)
        config.column_splits = parts;
    constexpr int kGroupThreads = 128;
    // Keep at least one CTA's worth of token groups per configured CU.
    if (cta_threads > kGroupThreads && cta_threads % kGroupThreads == 0 &&
        int64_t(tokens) * config.column_splits >= int64_t(num_sms) * (cta_threads / kGroupThreads))
        config.group_threads = kGroupThreads;
    return config;
}

static constexpr ReduceConfig select_w4a8_reduce_config(int tokens, int hidden, int cta_threads, int num_sms) {
    auto config = select_reduce_config(tokens, hidden, cta_threads, num_sms);
    if (tokens <= 128 && config.column_splits == 1) {
        // The W4A8 reader can use any 256-column aligned partition. Keep the
        // short-token split even when the first candidate does not divide N.
        const int first = ceil_div(hidden, 8 * cta_threads);
        for (int parts = first; parts <= hidden / 256; ++parts) {
            if (hidden % parts == 0 && (hidden / parts) % 256 == 0) {
                config.column_splits = parts;
                break;
            }
        }
        if (cta_threads > 128 && cta_threads % 128 == 0 &&
            int64_t(tokens) * config.column_splits >= int64_t(num_sms) * (cta_threads / 128))
            config.group_threads = 128;
    }
    return config;
}

template <class Config>
static MegaMoEPhaseConfig make_phase_config(const Config& config) {
    const auto [num_sms, bm, bn, bk, wm, wn, stages, smem] = config;
    return {num_sms, bm, bn, bk, wm, wn, stages, std::get<0>(smem)};
}

struct CopyTile {
    int bm, bn, bk, wm, wn, stages;
};

static bool fused_tile_fits(const MegaMoEPhaseConfig& config, int num_ranks, int num_experts_per_rank) {
    return config.num_warps() >= 2 && config.block_n >= 64 &&
        expert_metadata_smem_bytes(num_experts_per_rank, num_ranks) <= config.smem_size;
}

static std::optional<CopyTile> select_copy_tile(
    int n, int k, int num_experts_per_rank, int num_ranks, int expected_m, const MegaMoEPhaseConfig& base) {
    // DPSK V4 Pro geometry (H7168 / I3072); expert-count scopes are matched below.
    if (n == 6144 && k == 3584) {
        const bool shared_tile = num_ranks == 16 && num_experts_per_rank == 24 && expected_m >= 115 && expected_m <= 117;
        const bool family = base.block_m == 128 && base.block_n == 256 && base.block_k == 64;
        if (expected_m >= 16 && family && !shared_tile) {
            constexpr CopyTile wide{128, 512, 128, 64, 64, 3};
            constexpr CopyTile large{256, 256, 128, 64, 64, 3};
            return expected_m <= 117 ? wide : large;
        }
    }
    return std::nullopt;
}

static int select_l1_copy_blocks(
    int expected_m, int n, int k, int num_experts_per_rank, const MegaMoEPhaseConfig& config,
    int k_tiles_per_flag, std::optional<int> split_copy_warps = std::nullopt) {
    const int compute_warps = config.num_warps();
    const int warps = split_copy_warps.value_or(compute_warps);
    DG_HOST_ASSERT(warps > 0 && compute_warps > 0);
    const int cta_slots = config.num_sms * std::min(4, 16 / compute_warps);
    const int m_tiles = ceil_div(expected_m, config.block_m), warp_rows = m_tiles * config.warp_m;
    const int64_t copy_tasks = int64_t(num_experts_per_rank) * m_tiles;
    const int64_t stripe_cost = int64_t(8) * (config.block_m / warps)
        * (warp_rows + std::min(warp_rows, expected_m - 1)) / warp_rows + 12;
    const int64_t copy_cost = ceil_div<int64_t>(int64_t(expected_m - 1) * ceil_div(k, 512), m_tiles * warps)
        + stripe_cost * ceil_div(k, config.block_k * k_tiles_per_flag);
    const int64_t gemm_cost = int64_t(config.warp_m) * config.warp_n * k / (16 * 1024);

    if (split_copy_warps) {
        // A separate copy grid does not consume the GEMM grid's CTA slots.
        const auto score = [&](int ncb) -> int64_t {
            if (cta_slots <= 0) return std::numeric_limits<int64_t>::max();
            return std::max(ceil_div<int64_t>(copy_tasks, ncb) * copy_cost,
                ceil_div<int64_t>(copy_tasks * ceil_div(n, config.block_n), cta_slots) * gemm_cost);
        };
        return std::min({2, 3, 4, 6}, [&](int a, int b) { return score(a) < score(b); });
    }

    int best_ncb = 3;
    int64_t best_cost = INT64_MAX;
    // Visit the existing candidates first; NCB2 must strictly reduce cost.
    for (const int ncb : {3, 4, 6, 2}) {
        if (ncb >= config.num_sms) continue;
        const int64_t copy = ceil_div<int64_t>(copy_tasks, ncb) * copy_cost;
        const int64_t compute = ceil_div<int64_t>(
            copy_tasks * ceil_div(n, config.block_n), cta_slots - ncb) * gemm_cost;
        const bool low_headroom = copy * 3 > compute * 2;
        // Two copy CTAs need headroom for unmodeled peer-load and publication latency.
        if (ncb == 2 && low_headroom) continue;

        const int64_t cost = std::max(copy, compute);
        if (cost >= best_cost) continue;
        best_ncb = ncb;
        best_cost = cost;
    }
    return best_ncb;
}

// KTPF stands for K tiles per flag. A copy CTA sets a flag after copying
// each stripe so GEMM can start reading it. The last stripe can be shorter.
// K and BK are in packed bytes. Round up to whole K tiles and 512-byte copy batches.
static int stripe_ktpf(int stripe_bytes, int bk, int min_k_tiles) {
    const int min_bytes = min_k_tiles * bk;
    const int alignment = std::lcm(bk, 512);
    return align(std::max(stripe_bytes, min_bytes), alignment) / bk;
}

// One flag covers the whole row up to 2 KiB. For longer rows, start with
// half the row and round up to a power of two. To keep the stripes close
// in size, skip the power-of-two rounding and just align the result.
static int aligned_copy_ktpf(int k, int bk, int min_k_tiles, bool balance = false) {
    DG_HOST_ASSERT(k > 0 && bk > 0 && k % bk == 0 && k % 256 == 0);
    int stripe_bytes = k;
    if (k > 2048) stripe_bytes = balance ? k / 2 : next_power_of_two(k / 2);
    return stripe_ktpf(stripe_bytes, bk, min_k_tiles);
}

struct MegaMoEL1GemmConfig {
    MegaMoEPhaseConfig tile;
    bool has_record;
    int slots = 0;
    int64_t m_blocks = 0, tasks = 0;

    int64_t waves() const { return slots ? ceil_div<int64_t>(tasks, slots) : 0; }
};

struct MegaMoEL1CopyConfig {
    int num_blocks, k_tiles_per_flag;
    int workers = 1;
    bool can_retile = true;
};

static constexpr int kMaxLoadsPerWarp = 32;

static MegaMoEL1CopyConfig select_l1_copy_config(
    const MegaMoEL1GemmConfig& gemm, int n, int k, int groups, int expected_m, int pool_rows) {
    // Use the selected GEMM tile for both the copy budget and the stripe load estimate.
    const auto& tile = gemm.tile;
    constexpr int min_k_tiles = 16;  // Leave enough work in the first stripe to overlap the next copy.
    const int ktpf = aligned_copy_ktpf(k, tile.block_k, min_k_tiles);
    int blocks = select_l1_copy_blocks(expected_m, n, k, groups, tile, ktpf);
    if (gemm.has_record) return {blocks, ktpf};

    // Add producers only when the copy queue outlasts the estimated compute waves.
    // If GEMM needs the producers back, aim for one round so they rejoin sooner.
    const auto waves = gemm.waves();
    if (waves && gemm.m_blocks > waves * blocks) {
        const bool need_producers = gemm.tasks > waves * (gemm.slots - blocks);
        const auto target = need_producers ? gemm.m_blocks : ceil_div(gemm.m_blocks, waves);
        if (target < tile.num_sms) blocks = static_cast<int>(target);
    }

    // One flag saves a fence, but GEMM has to wait for the whole row.
    // A busy expert can fill several tiles, so count a full tile for each
    // queued copy when estimating the extra work before the first flag.
    const int warps = tile.num_warps();
    const int64_t loads_per_warp = int64_t(ceil_div(expected_m, warps)) * ceil_div(k, 512);
    const int tail_bytes = std::max(0, k - ktpf * tile.block_k);
    const int64_t tail_loads = ceil_div<int64_t>(gemm.m_blocks, blocks) * ceil_div(tile.block_m, warps)
        * ceil_div(tail_bytes, 512);
    const int stripe = std::max(loads_per_warp, tail_loads) > kMaxLoadsPerWarp
        ? aligned_copy_ktpf(k, tile.block_k, min_k_tiles, /*balance=*/true)
        : stripe_ktpf(k, tile.block_k, min_k_tiles);

    // When independent panels can already feed multiple compute waves,
    // splitting each copy across CTAs competes with MMA. Keep one
    // producer per panel and the register quantization path.
    if (gemm.slots && gemm.tasks >= 4LL * gemm.slots && tile.block_m >= 128)
        return {blocks, stripe};

    // With a single resident CTA per CU, each producer displaces an entire compute CU.
    // Use pairs and stop once the first M blocks can feed every remaining compute CTA.
    const bool single_resident = gemm.slots == tile.num_sms;
    const int workers = single_resident ? 2 : 4;
    int teams = std::min(groups, (tile.num_sms - 1) / workers);
    if (single_resident)
        teams = std::min(teams, ceil_div(gemm.slots, ceil_div(n, tile.block_n) + workers));
    // The pool reserves one flag per 16 rows. Even a partial block needs one per worker.
    const int flags_needed = workers * ceil_div(pool_rows, tile.block_m);
    // The team cap already bounds producers below the CU count. Keep the standalone estimate for comparing tiles.
    if (teams > 0 && gemm.slots > 0 && flags_needed <= pool_rows / 16)
        return {teams * workers, stripe, workers, workers * blocks < gemm.slots};
    return {blocks, stripe};
}

// Estimate how many CTAs can run at once. After JIT we can query the actual occupancy.
static int l1_cta_slots(const hggcDeviceProp& prop, const MegaMoEPhaseConfig& tile) {
    const int warps = tile.num_warps();
    int resident = std::min({8, prop.maxThreadsPerMultiProcessor / (32 * warps),
                             int(prop.sharedMemPerMultiprocessor / tile.smem_size)});
    while (resident > 1 && !deep_gemm_adaptive::tile_spill_ok(tile.warp_m, tile.warp_n, warps * resident))
        --resident;
    return tile.num_sms * resident;
}

static MegaMoEL1GemmConfig tune_l1_pipeline(
    const MegaMoEPhaseConfig& base, int n, int groups, int expected_m) {
    const auto prop = device_runtime->get_prop();
    MegaMoEL1GemmConfig gemm{base, false};
    gemm.slots = l1_cta_slots(*prop, base);
    gemm.m_blocks = int64_t(groups) * ceil_div(expected_m, base.block_m);
    gemm.tasks = gemm.m_blocks * ceil_div(n, base.block_n);

    // Spread the same CTA tile over one warp per engine without widening WarpN.
    if (!gemm.slots || base.num_warps() > deep_gemm_adaptive::WE_PER_CU) return gemm;
    const int bm = base.block_m, bn = base.block_n;
    const int wn = bn * (bm / base.warp_m) / deep_gemm_adaptive::WE_PER_CU;
    if (wn < 16) return gemm;

    auto candidate = base;
    candidate.warp_n = wn;
    ++candidate.num_stages;
    const int smem = std::get<0>(deep_gemm_fp4_common::get_smem_config_fp4(
        candidate.num_stages, bm, bn, base.warp_m, wn, base.block_k, n, false, false));
    candidate.smem_size = std::max(base.smem_size, smem);

    // Keep the extra prefetch stage only if the work still fits in the same number of waves.
    const int candidate_slots = l1_cta_slots(*prop, candidate);
    if (candidate_slots * gemm.waves() >= gemm.tasks) {
        gemm.tile = candidate;
        gemm.slots = candidate_slots;
    }
    return gemm;
}

static MegaMoEL1GemmConfig select_l1_gemm_config(
    int n, int k, int num_experts_per_rank, int num_sms, int num_ranks, int expected_m) {
    const int shape_m = expected_m * num_experts_per_rank;
    auto base = make_phase_config(deep_gemm_fp4_common::get_best_configs(
        shape_m, expected_m, n, k, num_experts_per_rank, num_sms, false, false,
        GemmType::MegaMoE, 256, 32));
    // Metadata preprocessing reuses the GEMM shared allocation before compute.
    base.smem_size = std::max(base.smem_size,
        expert_metadata_smem_bytes(num_experts_per_rank, num_ranks));
    DG_HOST_ASSERT(fused_tile_fits(base, num_ranks, num_experts_per_rank));

    const auto record = select_copy_tile(n, k, num_experts_per_rank, num_ranks, expected_m, base);
    if (record) {
        const auto& t = *record;
        const MegaMoEPhaseConfig candidate{base.num_sms, t.bm, t.bn, t.bk,
            t.wm, t.wn, t.stages, std::get<0>(deep_gemm_fp4_common::get_smem_config_fp4(
                t.stages, t.bm, t.bn, t.wm, t.wn, t.bk, n, false, false))};
        if (fused_tile_fits(candidate, num_ranks, num_experts_per_rank)) {
            base = candidate;
        }
        return {base, true};
    }
    return tune_l1_pipeline(base, n, num_experts_per_rank, expected_m);
}

static MegaMoEL1Config get_l1_config(
    int pool_rows, int n, int k, int num_experts_per_rank, int num_sms, int num_ranks, int expected_m) {
    const auto gemm = select_l1_gemm_config(n, k, num_experts_per_rank, num_sms, num_ranks, expected_m);
    const auto copy = select_l1_copy_config(gemm, n, k, num_experts_per_rank, expected_m, pool_rows);
    const auto& t = gemm.tile;
    const MegaMoEL1Config base{t, copy.num_blocks, copy.k_tiles_per_flag, copy.workers};
    if (t.block_n != 256 || n % t.block_n || !copy.can_retile)
        return base;

    // Fit two CTAs per CU if we still save a wave with one extra M block.
    if (t.block_m == 256 && copy.workers == 2) {
        constexpr int bm = 144;
        const int blocks = ceil_div(expected_m, t.block_m);
        const int spare = blocks * bm - expected_m;
        // An extra block doubles the GEMM tasks for a single-block expert. Leave one
        // standard deviation of headroom under uniform routing.
        if (spare < 0 || (blocks == 1 && spare * spare < expected_m) ||
            ceil_div<int64_t>(gemm.tasks + n / t.block_n, 2 * num_sms) >= gemm.waves())
            return base;

        auto narrower = gemm;
        const int smem = std::get<0>(deep_gemm_fp4_common::get_smem_config_fp4(
            4, bm, 256, 48, 64, 64, n, false, false));
        narrower.tile = {num_sms, bm, 256, 64, 48, 64, 4, smem};
        // This four-stage tile uses 168 registers per thread on PPU0015.
        const auto prop = device_runtime->get_prop();
        if (2 * smem > prop->sharedMemPerMultiprocessor ||
            2 * narrower.tile.num_warps() * 32 > prop->maxThreadsPerMultiProcessor)
            return base;

        narrower.slots = 2 * num_sms;
        const auto plan = select_l1_copy_config(narrower, n, k, num_experts_per_rank, expected_m, pool_rows);
        if (plan.workers != 4 || !plan.can_retile)
            return base;
        return {narrower.tile, plan.num_blocks, plan.k_tiles_per_flag, plan.workers};
    }

    // Match BM96 residency. Require four workers where the original tile can hold their flags.
    if (gemm.slots != 3 * num_sms || gemm.m_blocks != num_experts_per_rank ||
        (t.block_m >= 4 * 16 && copy.workers != 4) || copy.k_tiles_per_flag * t.block_k < k)
        return base;

    // The wider tile fits three CTAs per CU at 168 registers per thread on PPU0015.
    auto wider = gemm;
    // The four-stage 32-row tail needs more storage than the three-stage 96-row tile.
    const int tail_smem = std::get<0>(deep_gemm_fp4_common::get_smem_config_fp4(
        4, 32, 256, 16, 64, 64, n, false, false));
    wider.tile = {num_sms, 96, 256, 64, 48, 64, 3, tail_smem};
    const auto plan = select_l1_copy_config(wider, n, k, num_experts_per_rank, expected_m, pool_rows);
    if (plan.workers != 4 || !plan.can_retile)
        return base;

    // Keep a single notification only if the full copy queue fits the load budget.
    const int teams = plan.num_blocks / plan.workers;
    const auto rounds = ceil_div<int64_t>(gemm.m_blocks, teams);
    const int rows = ceil_div(wider.tile.block_m, wider.tile.num_warps() * plan.workers);
    if (rounds * rows * ceil_div(k, 512) > kMaxLoadsPerWarp)
        return base;

    if (n % 192 == 0 && teams < num_experts_per_rank && num_experts_per_rank <= 32) {
        // Four 64x256 stages with two unpadded uint16 scales per K tile.
        constexpr int compact = 4 * (64 + 256) * (64 + 2 * sizeof(uint16_t));
        wider.tile.smem_size = std::max(wider.tile.smem_size, compact);
    }
    return {wider.tile, plan.num_blocks, copy.k_tiles_per_flag, plan.workers};
}

// Reserve one standard deviation for uniform-routing overflow.
static bool fp4_decode_rows_fit(int rows, int bm) {
    return rows <= bm && (bm - rows) * (bm - rows) >= rows;
}

// Keep adjacent panels of the same expert together while their weights are hot.
static int fp4_decode_group_m(int expected_m, int hidden, int intermediate, int groups,
                              int topk, int ranks, int sms) {
    constexpr int bm = 128, bn = 256;
    const int rows = expected_m - 1;
    const int up = 2 * intermediate / bn, down = hidden / bn;
    if (intermediate < 512 || down <= 0 || 2 * up > sms)
        return 1;
    if (groups < sms) {
        if (topk < ranks && 2 * groups <= sms) {
            // Keep both halves adjacent once an average expert spans two
            // panels. Bound the live pairs and their column tiles by occupancy.
            const int pairs = ceil_div(rows, 2 * bm);
            return rows > bm && down <= sms && int64_t(pairs) * std::max({groups, up, down}) <= 2LL * sms
                ? 2 : 1;
        }
        // Limit the reuse window to a wave of down-projection CTAs.
        if (2 * down > sms || 2 * topk < ranks || fp4_decode_rows_fit(rows, bm / 2))
            return 1;
        if (int64_t(groups) * ceil_div(rows, bm) > 2LL * sms)
            return int64_t(ceil_div(rows, 2 * bm)) * std::max(up, down) <= 2LL * sms ? 2 : 1;
        int span = 1;
        while (span <= sms / down) span *= 2;
        return span;
    }
    // Sparse dispatch can overflow into a second panel even with a low mean.
    if (topk < ranks) {
        if (down > sms || !fp4_decode_rows_fit(rows, bm))
            return 1;
    } else if (2 * down > sms || rows <= 2 * bm || rows > (1 + topk / ranks) * bm) {
        return 1;
    }
    int span = 1;
    while (2 * span < sms) span *= 2;
    return span;
}

// Choose the shared M geometry from the two work queues. This is a
// profitability decision only. Shape and workspace checks live at launch.
static int fp4_decode_block_m(int expected_m, int hidden, int intermediate, int groups, int sms,
                              bool dense_fanout) {
    constexpr int narrow = 64, wide = 128;
    const int rows = expected_m - 1;
    const int up = 2 * intermediate / 256, down = hidden / 256;
    const bool wide_projections = 2 * std::min(up, down) >= sms;
    if (!fp4_decode_rows_fit(rows, narrow)) {
        // Dense fan-out with narrow projections stays ungrouped through two panels,
        // pairing two-panel experts into 256x128 up tiles instead of group_m > 1.
        if (dense_fanout && groups >= sms && 2 * up <= sms && 2 * down <= sms && rows <= 2 * wide)
            return wide;
        if (rows > wide || (wide_projections && !fp4_decode_rows_fit(rows, wide)))
            return 0;
        // With dense fan-out the fused grid joins after GEMM1. A wide N
        // projection can cover the CUs with two panels, so allow up to
        // two resident CTAs per CU. Leave narrower projections to grouping.
        const bool dense_grid = dense_fanout && 2 * std::max(up, down) > sms && groups <= 2 * sms;
        return groups < sms || dense_grid ? wide : 0;
    }

    // Short queues with sparse fan-out can keep 16-row MMA tails until
    // the expected row count fills two slots per CU. Beyond that point
    // use the wider prefetched tile to avoid reloading a hot expert.
    // Very short queues (<= 2 waves total) cannot amortize fused 4-warp overhead.
    if (!dense_fanout && 2 * groups <= sms && 2 * up <= sms) {
        if (int64_t(rows) * groups <= 2LL * sms)
            return int64_t(groups) * std::max(up, down) <= 2LL * sms ? 0 : narrow / 2;
        return wide;
    }

    // Sparse dispatch benefits from a 16-row MMA tail. If a single
    // gate/up panel covers the CUs, favor its cross-tile prefetch instead.
    if (rows < 2)
        return !rows && up >= sms ? wide : narrow / 2;

    // Prefer register quantization once both projections cover the CUs
    // in two panels and rows times up tiles reaches six per CU.
    if (wide_projections && int64_t(rows) * up >= 6LL * sms)
        return wide;
    if (up >= down && rows >= narrow / 4)
        return wide;

    // Bring the crossover forward for one-wave queues or wide gate/up.
    const bool promote = int64_t(groups) * std::max(up, down) <= 2LL * sms || up >= sms / 2;
    return rows >= narrow / 2 || (promote && 3 * rows >= narrow) ? wide : narrow;
}

// The projections reuse the same CTA and shared memory. SFB streams
// without padding, but SFA keeps its usual bank-conflict padding.
static MegaMoEConfig get_fp4_decode_config(int sms, int packed_k, int intermediate, int bm, int groups,
                                          bool balanced, int group_m) {
    constexpr int bn = 256, bk = 64, wn = 64;
    // The wide accumulator already limits occupancy to two CTAs per CU.
    // Use that SMEM headroom for a fourth stage without shrinking the grid.
    const int stages = bm == 128 && !balanced && intermediate / 2 >= 4 * bk ? 4 : 3;
    const int wm = std::max(32, bm / 2);
    const auto [sfa, tail] = deep_gemm_fp4_common::get_sf_per_stage_size(bm, bk);
    constexpr int sfb = bn * (bk / kFp4PackedBytesPerScale) * sizeof(uint16_t);
    const int mainloop = stages * ((bm + bn) * bk + sfa + sfb) - tail;
    const int scatter = 2 * (bm / wm) * 16 * bn * int(sizeof(cutlass::bfloat16_t));
    const MegaMoEPhaseConfig tile{sms, bm, bn, bk, wm, wn, stages, std::max(mainloop, scatter)};
    const int workers = balanced ? 4 : std::max(1, bm / 64);
    // Budget one grouped-decode copy CTA per four CUs, rounded to whole teams.
    // These CTAs rejoin the up queue after publishing their input stripes.
    const int teams = balanced ? (sms - 1) / workers :
                      group_m > 1 && groups >= sms ? ceil_div(sms, 4 * workers) :
                      std::min(groups, workers == 1 ? 4 : (sms - 1) / (2 * workers));
    // Avoid a short final copy stripe on cooperative panels.
    const int stripe = balanced ? 16 : aligned_copy_ktpf(packed_k, bk, 16, workers > 1);
    return {{tile, teams * workers, stripe, workers}, {tile, false}};
}

// A skewed decode can have many tiles for a single expert. Let L1 and L2
// use independent queues, and keep the scatter pipeline off the L1 critical path.
static MegaMoEConfig get_skewed_fp4_decode_config(
    int sms, int expected_m, int hidden, int intermediate, int groups) {
    const int n = 2 * intermediate, k = hidden / 2;
    const bool wide = 3LL * (expected_m - 1) * std::max(n, hidden) >= 2LL * 64 * n;
    const auto tile = [sms](int bm, int bk, int stages, int cols) {
        const int smem = std::get<0>(deep_gemm_fp4_common::get_smem_config_fp4(
            stages, bm, 256, 64, 64, bk, cols, false, false));
        return MegaMoEPhaseConfig{sms, bm, 256, bk, 64, 64, stages, smem};
    };
    const auto up = wide ? tile(256, 128, 3, n) : tile(128, 64, 4, n);
    auto down = tile(128, 128, 3, hidden);
    down.smem_size += 3 * 32 * down.block_n * 2;  // Three BF16 scatter buffers.
    int stripe = aligned_copy_ktpf(k, up.block_k, 16, !wide);
    const int blocks = wide ? select_l1_copy_blocks(expected_m, n, k, groups, up, stripe)
                            : (sms - 1) / 4 * 4;
    // Merge a short final stripe when the row is a whole number of bulk waves.
    // Whole-row publication enables prefetch during register quantization.
    const int stripe_bytes = stripe * up.block_k;
    const bool merge = stripe_bytes >= 3 * 512 && k % 512 == 0 && k > stripe_bytes && k < 2 * stripe_bytes;
    if (wide && (expected_m - 1 >= up.block_m / 4 || merge))
        stripe = stripe_ktpf(k, up.block_k, 0);
    return {{up, blocks, stripe, wide ? 1 : 2, true}, {down, true}};
}

static int bf16_scatter_smem_size(const MegaMoEPhaseConfig& config) {
    // Two BF16 slabs alternate within the mainloop allocation.
    return 2 * (config.block_m / config.warp_m) * 16 * config.block_n * static_cast<int>(sizeof(cutlass::bfloat16_t));
}

static MegaMoEPhaseConfig finalize_fp4_l2_tile(MegaMoEPhaseConfig config, int n) {
    // Scatter uses b32x2 bulk stores for BN128 and b32x4 for BN256.
    // The owner protocol lets each reader match its writer's layout.
    const int old_wn = config.warp_n;
    config.warp_n = std::max(config.warp_n, 32);
    if (config.warp_n != old_wn)
        config.smem_size = std::get<0>(deep_gemm_fp4_common::get_smem_config_fp4(
            config.num_stages, config.block_m, config.block_n, config.warp_m, config.warp_n,
            config.block_k, n, false, false));
    DG_HOST_ASSERT(config.block_n == 128 || config.block_n == 256);
    config.smem_size = std::max(config.smem_size, bf16_scatter_smem_size(config));
    return config;
}

static int fp4_l2_reduce_regs(int topk) {
    // Separate live range after scatter. Fit to an M890P SDK 2.2.1 TopK sweep
    // with BM64 and WM64x32: TopK 10/12/14/16 used 144/168/192/216 VREGs.
    // WM32x32 needs only 96/120 at TopK 6/8; let the MMA term set its own floor.
    // Allocation is in groups of eight and spills above 256 registers.
    return std::min((24 + 12 * topk) / 8 * 8, 256);
}

// Eight compute warps need three resident CTAs to hide the short K loop.
// If the reduce live range alone prevents that, prefer a compact CTA.
static bool fp4_l2_register_limited(int topk, const PpuHwParams& hw) {
    return 3 * 8 * fp4_l2_reduce_regs(topk) > hw.total_vreg_per_cu;
}

// Ordinary MXFP4 L2 only. Each 16x16x64 MMA consumes packed scales directly,
// so one FP32 accumulator is live (no FP8 blockwise dequant accumulator).
static auto estimate_fp4_l2_occupancy(const MegaMoEPhaseConfig& tile, int topk,
                                    const PpuHwParams& hw) {
    // Two K fragments, each with one packed SFA and SFB per lane for WM/WN <= 64.
    constexpr int scale_regs = 2 * (1 + 1);
    constexpr int address_regs = 4;
    // The common estimate models BK64. On M890P, BK128 keeps additional
    // fragments live (WM64 x WN64 uses 232 VREGs vs 200 at BK64).
    // Apply the measured delta to the MMA lifetime only, before max(reduce).
    const int extra_fragment_regs = 32 * std::max(0, tile.block_k / 64 - 1);
    return estimate_gemm_occupancy(
        tile.block_m, tile.block_n, tile.block_k, tile.warp_m, tile.warp_n, tile.block_k,
        tile.smem_size, 4, 4, 32, hw.tsm_per_cu, hw.max_threads_per_cta,
        hw.max_warps_per_cu, hw.total_vreg_per_cu, false, scale_regs + address_regs + extra_fragment_regs, fp4_l2_reduce_regs(topk));
}

struct FP4L2Load {
    double em, p, sigma;
    bool long_queue, register_limited, paired = false;
};

// Under random distinct TopK routing an expert receives a binomial row count.
// Sum P(rows > j * BM) to estimate its number of nonempty tiles. Only evaluate
// thresholds near the mean. The slowest rank adds a smooth approximation to the
// expected maximum of rank loads, with covariance between experts neglected.
static std::pair<int64_t, int64_t> random_l2_m_blocks(const FP4L2Load& load, int bm, int groups, int ranks) {
    const double mean = load.em, p = load.p, sigma = load.sigma;
    if (p >= 1.0) {
        const int64_t fixed = int64_t(groups) * int64_t(std::ceil(mean / bm));
        return {fixed, fixed};
    }
    double blocks = 1.0 - std::exp(-mean);
    const double first_variance = blocks * (1.0 - blocks);
    double overflow_variance = 0.0;
    const int full = std::max(0, int((mean - 6 * sigma) / bm));
    blocks += full;
    for (int j = full + 1; j * double(bm) < mean + 6 * sigma; ++j) {
        // First-order binomial skew correction for sparse upper tails.
        const double z = (j * double(bm) + 0.5 - mean) / sigma;
        const double skew = (1 - 2 * p) / sigma;
        const double density = std::exp(-0.5 * z * z) / std::sqrt(2.0 * std::acos(-1.0));
        const double prob = std::clamp(0.5 * std::erfc(z / std::sqrt(2.0)) +
            skew * (z * z - 1) * density / 6.0, 0.0, 1.0);
        blocks += prob;
        overflow_variance += prob * (1.0 - prob);
    }
    const double tail = std::sqrt(std::log(double(ranks)));
    const double deviation = std::sqrt(groups * (first_variance + overflow_variance));
    const double overflow_deviation = std::sqrt(groups * overflow_variance);
    // At most one first block per expert. Empty-expert fluctuations must
    // not create a second block; only the overflow distribution can do so.
    const double missing = groups * std::exp(-mean);
    const auto estimate = [&](double z) {
        const double extra = std::min(z * deviation, missing + z * overflow_deviation);
        return std::max<int64_t>(1, std::llround(groups * blocks + extra));
    };
    return {estimate(tail), estimate(tail + 1.0)};
}

// BM recipes are shared with grouped FP4. The enabled L2 search does not use
// a reference tile, occupancy floor, or an unscored fallback.
static MegaMoEL2Config select_fp4_l2_tile(const deep_gemm_fp4_common::GroupedFP4Shape& shape,
                                          int n, int k, int groups, int num_sms,
                                          int ranks, const FP4L2Load& load, int topk) {
    const auto& hw = PpuHwParams::instance();
    const bool large_tile = shape.block_m == 256 && shape.block_n == 256;
    const bool tune_scatter = get_env<int>("DG_MEGAMOE_L2_TUNE_SCATTER", 0) != 0;
    // Large tiles can scatter BF16 directly on the same CTA as GEMM2.
    if (large_tile && !tune_scatter) {
        const auto tile = deep_gemm_fp4_common::finish_grouped_fp4_config(shape, n, k, num_sms, false, false);
        return {finalize_fp4_l2_tile(make_phase_config(tile), n), false};
    }
    const int bm = large_tile ? 128 : shape.block_m;
    const double em = load.em;
    const auto counts = random_l2_m_blocks(load, bm, groups, ranks);
    const int64_t blocks = counts.first, upper = counts.second;
    const bool long_queue = load.long_queue;
    // A dedicated scatter group costs one resident CTA. Prefer it only
    // with enough independent N tasks and a sufficiently long K loop.
    // Compare against four waves of the two-resident direct scatter tile.
    const int64_t n_tasks = blocks * (n / 256);
    const bool prefer_pipeline = bm == 128 && ranks > 1 &&
        n % 256 == 0 && k % 128 == 0 && k >= 3 * 128 && n_tasks >= num_sms &&
        n_tasks <= 4LL * 2 * num_sms && !long_queue && (!load.register_limited || load.paired);
    const double missing = groups * std::exp(-em);
    const bool dense = missing < 1.0;
    // Once most experts are active, the extra N tasks of BN128 no
    // longer help a long queue. Use four N warps and a shorter K step.
    const bool wide_queue = long_queue && bm == 32 && shape.block_n == 128 &&
                            missing <= 2.0 && n % 256 == 0 && k % 64 == 0;
    const double rows = std::min(double(bm), em * groups / blocks);
    const double steady = std::max(0.0, em - load.sigma);
    const double queued = steady / (steady + bm);
    const bool prefer_compact = load.register_limited || (3 * em < bm && long_queue);
    const bool short_window = bm >= 32 && (long_queue || em + 2 * std::sqrt(em) >= bm);
    using Rank = std::tuple<int, int, double, double, int, int, double, int, int64_t, double, int64_t, double, int, int, int, int, int>;
    std::optional<Rank> best;
    MegaMoEL2Config tile{};
    const auto consider = [&](int bn, int bk, int wm, int wn, int stages, bool pipeline) {
        // The public API permits 64 unpacked values in the final K tile.
        // Retain the grouped packing width for that partial tile.
        const bool valid_k = k % 64 ? bk == shape.block_k : k % bk == 0;
        if (n % bn || bm % wm || bn % wn || !valid_k || stages > std::max(2, ceil_div(k, bk)))
            return;
        const int m_warps = bm / wm, n_warps = bn / wn;
        const int warps = m_warps * n_warps;
        const int cta_warps = pipeline ? 2 * warps : warps;
        if (warps < 2 || cta_warps * 32 > hw.max_threads_per_cta || (m_warps * 16) % (2 * warps))
            return;
        const auto smem = deep_gemm_fp4_common::get_smem_config_fp4(
            stages, bm, bn, wm, wn, bk, n, false, false);
        MegaMoEPhaseConfig c{num_sms, bm, bn, bk, wm, wn, stages, std::get<0>(smem)};
        if (pipeline)
            c.smem_size += 3 * 32 * bn * 2;
        else
            c = finalize_fp4_l2_tile(c, n);
        const auto resources = estimate_fp4_l2_occupancy(c, topk, hw);
        // Both supported pipeline shapes reserve more than half a CU's SMEM.
        const int occ = resources.occ;
        if (!occ || resources.warps_per_we * resources.we_per_cu < cta_warps)
            return;
        const int64_t grid = int64_t(num_sms) * occ;
        const int64_t tasks = blocks * (n / bn);
        const int64_t waves = (tasks + grid - 1) / grid;
        const int64_t upper_waves = (upper * (n / bn) + grid - 1) / grid;
        const double idle = double(upper_waves * grid - upper * (n / bn)) / grid;
        // BF16-style slot padding, without a preferred CTA warp count.
        const int engines = resources.we_per_cu;
        const double we_penalty = double(ceil_div(warps, engines) * engines) / warps;
        // Packed MXFP4 K. Include scale traffic and BF16 scatter for live rows.
        const double memory = ((bm + bn) * double(k) * (1.0 + 1.0 / 16) + rows * bn * 2) / 2.66e6;
        const double compute = 4.0 * bm * bn * k / 1650e6;
        const double lookahead = double(stages - 1) * bk;
        const double fill = lookahead / k;
        // Repeated A/B fragments grow with the number of M/N warp partitions.
        const int fragment_reads = bm * n_warps + bn * m_warps;
        const double reuse = double(fragment_reads) / (bm + bn);
        // Dedicated scatter warps allow the compute group to keep issuing loads.
        const double depth = pipeline ? 1.0 : queued * std::min(1.0, double(occ * warps * bk) / k);
        const double exposed = (fill + depth * resources.mma_k_a / lookahead +
                                reuse / resources.we_per_cu + 1.0 / warps) / occ;
        const double cost = tasks * (1.0 + exposed) * std::max(memory, compute);
        // Compare A/B reads per output so narrower BN tiles get no size advantage.
        const double reads_per_output = double(fragment_reads) / (bm * bn);
        // Keep warp aspect ratios within 2:1 and prefer reuse over
        // packing more small warps. Cover two BK64 transfers in flight.
        const int aspect = std::max(0, wn - 2 * wm);
        const bool compact = prefer_compact && occ >= 4;
        const int parallelism = compact ? 0 : std::max(0, std::min(2, bm / 32) - m_warps);
        const bool short_pipeline = compact && wm == 64;
        const int target = short_pipeline ? 64 : std::max(128, 4096 / bm);
        // Near a tile boundary even light skew queues another M block.
        // Keep the short prefetch window as the queue builds up.
        const int max_distance = short_window && !pipeline ? 128 : 256;
        const int distance = std::max({0, target - (stages - 1) * bk, (stages - 1) * bk - max_distance});
        // Reward a compact launch only when all experts fit in one
        // wave, or a wider M tile fills two waves of narrower N tasks.
        const int64_t dense_tasks = int64_t(groups) * (n / bn);
        const bool single_wave = dense && bm >= 32 && dense_tasks <= grid && upper_waves == 1;
        const bool two_waves = 3 * (std::floor(em) + 1) <= bm && bm >= 64 && dense_tasks <= 2 * grid &&
                               dense_tasks > grid && upper_waves == 2;
        // Leave room for one additional expert block under light skew.
        // A near-full second wave can otherwise spill into a third.
        const bool has_reserve = dense_tasks + n / bn <= 2 * grid;
        const int preferred_bk = prefer_pipeline && pipeline ? 128 : (wide_queue ? 64 : shape.block_k);
        const Rank rank{int(prefer_pipeline && !pipeline), single_wave ? 0 : two_waves ? (has_reserve ? 1 : 2) : 3,
                        single_wave || two_waves ? idle : 0.0, single_wave ? we_penalty : 0.0,
                        int(bn != (wide_queue ? 256 : shape.block_n)), aspect + parallelism, reads_per_output,
                        distance + std::abs(bk - preferred_bk), upper_waves, idle, waves,
                        cost * we_penalty, -occ * warps, -bn, -bk, -wn, -stages};
        if (!best || rank < *best) {
            best = rank;
            tile = {c, pipeline};
        }
    };

    for (int bn : {128, 256}) {
        for (int wm : {std::min(32, bm), 64}) for (int wn : {32, 64})
            for (int bk : {64, 128}) for (int stages : {2, 3, 4})
                consider(bn, bk, wm, wn, stages, false);
    }
    if (large_tile || prefer_pipeline || (tune_scatter && bm == 128 && ranks > 1)) {
        consider(256, 128, 64, 64, 3, true);
        consider(256, 64, 64, 64, 4, true);
    }
    DG_HOST_ASSERT(best.has_value());
    return tile;
}

// Grouped FP4 supplies the initial M range. The ratios below are static
// tuning parameters for the M890P. No routing histogram is available here.
static auto select_skew_aware_block_m(int expected_m, int n, int k, int groups, int num_sms,
                                      const FP4L2Load& load, int topk, int ranks, int tokens) {
    const auto select = [&](int m) {
        return deep_gemm_fp4_common::select_fp4_block_m(m, n, k, groups, num_sms, false, false, 256, 128);
    };
    const auto shape = select(expected_m);
    const int bm = shape.block_m;
    const double em = load.em;
    if (tokens <= 0 || (bm != 32 && bm != 64) || expected_m >= bm)
        return shape;
    // Discount one standard deviation of distinct-TopK random routing
    // before estimating overflow, to protect nearly uniform workloads.
    const double steady = em - load.sigma;
    if (steady <= 0 || load.p == 1.0)
        return shape;
    bool exchange = false;
    if (bm == 64 && load.paired) {
        const auto wider = select(bm);
        return wider.block_m == 2 * bm ? wider : shape;
    }
    if (load.register_limited) {
        // Wider M can reuse a B panel when reduction already limits residency.
        const double min_rows = bm == 32 ? 3.0 * bm / 8 : 5.0 * bm / 16;
        if (steady < min_rows)
            return shape;
    } else if (shape.block_n != 256) {
        return shape;
    } else if (bm == 64) {
        // Under a geometric load with mean em, q is the probability
        // of crossing one BM. The first overflow block of each expert
        // disappears when BM doubles. Require at least one such N task
        // per CU before trading residency for dedicated scatter warps.
        const double q = std::exp(-bm * std::log1p(1.0 / em));
        const double saved_tasks = double(groups) * (n / shape.block_n) * q;
        // A wide down projection can reach the same task savings earlier.
        const bool enough_rows = em >= bm / 2 || (n >= 8 * k && steady >= bm / 3.0);
        if (!enough_rows || saved_tasks < num_sms || ranks == 1 || load.long_queue || k % 128 || k < 3 * 128)
            return shape;
    } else if (load.long_queue) {
        if (steady < bm / 5.0)
            return shape;
    } else {
        // Exchange N for M at constant tile area once half the M rows
        // are live, or if the wide CTA leaves over half of wave two idle.
        const int smem = std::get<0>(deep_gemm_fp4_common::get_smem_config_fp4(
            3, bm, shape.block_n, 32, 64, 64, n, false, false));
        const auto wide = finalize_fp4_l2_tile({num_sms, bm, shape.block_n, 64, 32, 64, 3, smem}, n);
        const int occ = estimate_fp4_l2_occupancy(wide, topk, PpuHwParams::instance()).occ;
        const double tasks_per_cu = double(groups) * n / (shape.block_n * double(num_sms));
        const bool short_tail = tasks_per_cu > occ && tasks_per_cu < 1.5 * occ;
        if (k % 128 || !occ || tasks_per_cu <= occ || (!short_tail && em < bm / 2))
            return shape;
        exchange = true;
    }
    auto next = select(bm);
    if (next.block_m != 2 * bm)
        return shape;
    if (exchange) {
        next.block_n = shape.block_n / 2;
        next.block_k = 128;
    }
    return next;
}

static MegaMoEL2Config get_l2_config(
    int expected_m, int n, int k, int groups, int topk, int num_sms, int ranks, int tokens) {
    // Preserve the fractional load separately from the grouped selector's
    // capacity-clamped floor(em) + 1. Routing counts are not available here.
    DG_HOST_ASSERT(groups > 0 && ranks > 0 && topk > 0 && k > 0 && k % 32 == 0);
    const double em = double(std::max(tokens, 1)) * topk / groups;
    const double p = std::min(1.0, double(topk) / (groups * double(ranks)));
    // Compare independent N tasks per CU with the two-buffer K loop.
    const bool long_queue = int64_t(groups) * (n / 256) > int64_t(num_sms) * 2 * ceil_div(k, 64);
    const bool paired = ranks > 1 && !long_queue && k % 128 == 0 && k >= 3 * 128 &&
                        prefer_paired_bm128(expected_m - 1, n, 2 * k, groups, num_sms);
    const FP4L2Load load{em, p, std::sqrt(em * (1.0 - p)), long_queue,
                         fp4_l2_register_limited(topk, PpuHwParams::instance()), paired};
    const auto shape = select_skew_aware_block_m(expected_m, n, k, groups, num_sms, load, topk, ranks, tokens);
    return select_fp4_l2_tile(shape, n, k, groups, num_sms, ranks, load, topk);
}

inline TuningConfig tuning_config(const TuningWorkload& workload) {
    return select_tuning(workload);
}

static const char* gated_activation_name(GatedActivation activation) {
    switch (activation) {
        case GatedActivation::SwiGLU: return "swiglu";
        case GatedActivation::SiTU: return "situ";
        case GatedActivation::SwiGLUStep: return "swiglu_step";
        case GatedActivation::SwiGLUOAI: return "swiglu_oai";
    }
    DG_HOST_UNREACHABLE("Unsupported MegaMoE activation");
}

static const MegaMoEConfig& get_mega_moe_config(
    int num_ranks, int num_experts_per_rank, int num_max_tokens_per_rank,
    int hidden, int intermediate_hidden, int expected_m, int num_sms,
    int num_tokens, int num_topk, GatedActivation activation) {
    auto key = std::make_tuple(num_ranks, num_experts_per_rank, num_max_tokens_per_rank,
                               hidden, intermediate_hidden, expected_m, num_sms,
                               num_tokens, num_topk, activation,
                               get_env<int>("DG_MEGAMOE_L2_TUNE_SCATTER", 0));
    static thread_local std::map<decltype(key), MegaMoEConfig> cache;
    if (const auto found = cache.find(key); found != cache.end())
        return found->second;

    const auto tuning = tuning_config(
        {Precision::W4A4, num_ranks, num_ranks * num_experts_per_rank, num_topk,
         hidden, intermediate_hidden, num_tokens, gated_activation_name(activation)});
    const int pool_rows = num_ranks * num_max_tokens_per_rank;
    MegaMoEConfig config{
        get_l1_config(pool_rows, intermediate_hidden * 2, hidden / 2, num_experts_per_rank,
            num_sms, num_ranks, expected_m),
        get_l2_config(expected_m, hidden, intermediate_hidden / 2, num_experts_per_rank,
                      num_topk, num_sms, num_ranks, num_tokens)
    };
    if (tuning.gemm2.tile) {
        const auto [bm, bn, bk, wm, wn, stages] = *tuning.gemm2.tile;
        DG_HOST_ASSERT(bm > 0 && bn > 0 && bk > 0 && wm > 0 && wn > 0 && stages > 0);
        const int smem = std::get<0>(deep_gemm_fp4_common::get_smem_config_fp4(
            stages, bm, bn, wm, wn, bk, hidden, false, false));
        config.l2 = {finalize_fp4_l2_tile({num_sms, bm, bn, bk, wm, wn, stages, smem}, hidden)};
    }
    if (const int pull = tuning.gemm1.pull_ctas.value_or(0); pull > 0 && pull < num_sms) {
        config.l1.copy_blocks = pull;
        if (pull % config.l1.copy_workers) config.l1.copy_workers = 1;
    }
    return cache.emplace(std::move(key), config).first->second;
}

// Split-copy uses eight vector-CU warps independently of the MMA tile width.
static int get_int8_mega_moe_copy_threads(int requested = 0) {
    return requested != 0 ? requested : 256;
}

static MegaMoEConfig select_int8_mega_moe(
    int expected_m, int hidden, int intermediate_hidden, int groups, int num_sms, int copy_threads = 0) {
    const auto select = [&](int n, int k, int min_bn = 0) {
        return make_phase_config(deep_gemm_int8::get_best_configs(
            expected_m, n, k, groups, num_sms, GemmType::MegaMoE, 256,
            std::nullopt, nullptr, std::nullopt, nullptr, min_bn));
    };
    const auto up = select(intermediate_hidden * 2, hidden);
    auto down = select(hidden, intermediate_hidden, 128);
    const int threads = (up.block_m / up.warp_m) * (up.block_n / up.warp_n) * 32;
    DG_HOST_ASSERT(up.num_stages >= 2 && threads >= 64 && hidden % up.block_k == 0);
    copy_threads = get_int8_mega_moe_copy_threads(copy_threads);
    DG_HOST_ASSERT(copy_threads >= 64 && copy_threads % 32 == 0);
    DG_HOST_ASSERT(down.num_stages >= 2 && (down.block_n == 128 || down.block_n == 256));
    const int scatter_rows = (down.block_m / down.warp_m) * 16;
    const int scatter_warps = (down.block_m / down.warp_m) * (down.block_n / down.warp_n);
    DG_HOST_ASSERT(scatter_rows % scatter_warps == 0 && (scatter_rows / scatter_warps) % 2 == 0);
    down.smem_size = std::max(down.num_stages * (down.block_m + down.block_n) * down.block_k,
        bf16_scatter_smem_size(down));
    DG_HOST_ASSERT(down.smem_size <= 256 * 1024);
    const int ktpf = aligned_copy_ktpf(hidden, up.block_k, 0);
    DG_HOST_ASSERT(ktpf > 0 && int64_t(ktpf) * up.block_k % 512 == 0 &&
                   ceil_div(hidden / up.block_k, ktpf) <= 7);
    return {{up, select_l1_copy_blocks(expected_m, intermediate_hidden * 2,
                hidden, groups, up, ktpf, copy_threads / 32), ktpf}, {down}};
}

inline int combine_num_threads(int tokens, int hidden) {
    if (tokens >= 512) return 256;
    if (tokens <= 64 && hidden > 4096) return 1024;
    return 512;
}

using PPUW4ConfigTuple = std::tuple<int, int, int, int, int, int, int, int>;
inline deep_gemm_w4a16_common::W4A16Config ppu_w4_config(int em, int n, int k,
                                                         std::optional<PPUW4ConfigTuple> requested) {
    using namespace deep_gemm_w4a16_common;
    if (requested) {
        const auto& [ns, bm, bn, bk, wm, wn, wk, s] = *requested;
        return {ns, bm, bn, bk, wm, wn, wk, s, 1};
    }
    return get_best_configs(em, n, k, 1, get_num_sms(), GemmType::MGroupedNoPad,
                           W4A16Type::mxfp4_e8m0_mma, /*single_k_warp=*/true, /*full_n_tiles=*/true);
}

// Transport geometry is independent of the GEMM1 compute tile.
struct DispatchConfig {
    int block_m = 0;
    int num_ranks = 0, num_experts = 0, num_experts_per_rank = 0;
    int num_topk = 0, nmtpr = 0, token_bytes = 0, sf_bytes = 0;
    int pull_ctas = 0, pull_group_size = 1, pull_slots = 0;
};

struct Gemm2MetadataConfig {
    int block_m = 0;
    bool valid_rows = true;
};

struct Gemm1Config {
    DispatchConfig dispatch;
    MegaMoEPhaseConfig tile{};
    int n = 0, k = 0, warp_k = 0;
    int num_ctas = 0, num_threads = 0, master_experts = 0;
    Gemm2MetadataConfig metadata;
    bool fast_math = true;
    GatedActivation activation = GatedActivation::SwiGLU;
    w4fa8::FragmentPolicy fragment = w4fa8::FragmentPolicy::FullK;
    int work_batch = 1;
    bool batch_decode = false;
};

struct PreDispatchConfig {
    int block_threads = 0;
    int hidden = 0;
    int num_ctas = 0;
    int num_topk = 0;
    bool int32_indices = false;
};

struct ScatterConfig {
    int num_ranks = 1;
    int block_k = 0;
    int block_m = 0;
    int block_n = 0;
    int scratch_rows = 0;
    int smem_size = 0;
    bool check_packed_routes = false;
    int k = 0;
    int n = 0;
    int num_groups = 0;
    int num_master_groups = 0;
    int num_stages = 0;
    int num_threads = 0;
    bool use_padded_valid_rows = false;
    int warp_m = 0;
    int warp_n = 0;
    int num_sms = 0, warp_k = 0;
    w4fa8::FragmentPolicy fragment = w4fa8::FragmentPolicy::FullK;
    w4fa8::ALoadPolicy a_load = w4fa8::ALoadPolicy::Bulk;
};

inline int fp8_gemm1_smem_size(const Gemm1Config& c, bool blockwise) {
    if (blockwise) {
        // This fixed BK128/four-stage collective includes aligned block scales.
        const int compute = std::get<0>(deep_gemm_fp8_common::get_smem_config(
            c.tile.num_stages, c.dispatch.token_bytes, c.tile.block_m, c.tile.block_n, c.tile.block_k));
        return std::max({compute, c.num_threads / 32 * c.dispatch.token_bytes, c.dispatch.num_experts * 4});
    }
    // GEMM1 uses the mainloop storage, without ordinary GEMM's BF16 output tile.
    const int compute = c.tile.num_stages * (c.tile.block_m + c.tile.block_n) * c.tile.block_k;
    const int dispatch = ceil_div(c.dispatch.num_experts * 4, 16) * 16 + c.num_threads / 32 * c.dispatch.token_bytes;
    return std::max(compute, dispatch);
}

inline int64_t w4a16_scatter_smem_size(const deep_gemm_w4a16_common::W4A16Config& c) {
    const int64_t scratch = int64_t(c.block_m) * (c.block_n / 2 + 4) * sizeof(uint32_t);
    return std::max<int64_t>(deep_gemm_w4a16_common::get_smem_config(c, true, 1, 32), scratch);
}

inline int64_t w4a8_scatter_smem_size(const w4fa8::W4A8Config& c, int k) {
    const int64_t scratch = int64_t(c.block_m) * (c.block_n / 2 + 4) * sizeof(uint32_t);
    return std::max<int64_t>(w4fa8::get_smem_size(c, k), scratch);
}

inline int channel_pull_group_size(const Gemm1Config& c, int expected_rows) {
    constexpr int default_teams = 3;
    const bool one_batch = std::min(expected_rows, c.tile.block_m) <= c.num_threads / 32;
    const bool needs_more_blocks = default_teams * ceil_div(c.n, c.tile.block_n) <
                                   c.num_ctas - c.dispatch.pull_ctas;
    // Avoid splitting a single warp batch when three ready M blocks cannot
    // feed the compute grid. Larger blocks retain cooperative row partitioning.
    return one_batch && needs_more_blocks ? 1 : c.dispatch.pull_ctas / default_teams;
}

using Config = std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>;
inline int threads(int bm, int bn, int wm, int wn) {
    TORCH_CHECK(wm > 0 && wn > 0 && bm % wm == 0 && bn % wn == 0, "Invalid MegaMoE warp tile");
    return bm / wm * (bn / wn) * 32;
}
inline PreDispatchConfig w4a16_pre_dispatch_config(int hidden, int topk) {
    return {256, hidden, get_num_sms(), topk};
}
inline int dispatch_pull_slots(int num_launch_threads, int token_bytes, int scale_bytes) {
    // Match the device pull-staging limit; pull and GEMM reuse this storage.
    constexpr int max_staging_bytes = 256 * 1024;
    TORCH_CHECK(num_launch_threads > 0 && num_launch_threads % 32 == 0);
    TORCH_CHECK(token_bytes > 0 && scale_bytes >= 0 && token_bytes <= max_staging_bytes - scale_bytes,
                "MegaMoE pull staging must fit at least one token and its scales in 256 KiB");
    return std::min({16, num_launch_threads / 32, max_staging_bytes / (token_bytes + scale_bytes)});
}
// Shared transport dimensions; payload sizes are selected by the precision backend.
inline Gemm1Config make_gemm1_config(int ranks, int experts, int topk, int capacity, int token_bytes,
                                     int scale_bytes) {
    TORCH_CHECK(ranks > 0 && experts > 0 && experts % ranks == 0 && topk > 0 && capacity >= 0);
    TORCH_CHECK(token_bytes > 0 && scale_bytes >= 0);
    Gemm1Config c;
    c.dispatch.num_ranks = ranks;
    c.tile.num_sms = get_num_sms();
    c.num_ctas = c.tile.num_sms;
    c.dispatch.num_experts = experts;
    c.dispatch.num_experts_per_rank = experts / ranks;
    c.dispatch.num_topk = topk;
    c.dispatch.nmtpr = capacity;
    c.dispatch.token_bytes = token_bytes;
    c.dispatch.sf_bytes = scale_bytes;
    return c;
}

inline int fp8_dispatch_block_m(std::optional<int> requested, bool blockwise) {
    const int bm = requested.value_or(blockwise ? 128 : 256);
    if (blockwise) {
        TORCH_CHECK(bm == 128, "FP8 blockwise dispatch requires block_m=128; "
                               "the GEMM1 compute tile is selected separately");
    } else {
        TORCH_CHECK(bm == 128 || bm == 256, "FP8 channelwise dispatch/GEMM1 requires block_m=128 or 256");
    }
    return bm;
}

inline Gemm1Config make_fp8_gemm1_config(int ranks, int experts, int topk, int hidden, int capacity,
                                          std::optional<int> requested_block_m, bool blockwise) {
    TORCH_CHECK(hidden > 0 && hidden % (blockwise ? 128 : 16) == 0);
    const int bm = fp8_dispatch_block_m(requested_block_m, blockwise);
    auto c = make_gemm1_config(ranks, experts, topk, capacity, hidden, blockwise ? 4 * hidden / 128 : 4);
    c.num_threads = blockwise ? 256 : 512;
    c.dispatch.block_m = bm;
    return c;
}
inline void fp8_gemm1_config(Gemm1Config& c, int tokens, const Gemm1Tuning& tuning,
                             std::optional<int> block_m = std::nullopt) {
    // Pull reads unpadded source rows; only this rank's landing pool and GEMM
    // metadata use BM. Workspace offsets and peer handshakes are independent
    // of BM, so the same allocation supports per-call and per-rank selection.
    const auto requested = block_m ? block_m : tuning.block_m;
    const std::vector<int> allowed = requested ? std::vector<int>{fp8_dispatch_block_m(requested, false)}
                                              : std::vector<int>{256, 128, 64, 32, 16};
    const int expected = mega::expected_expert_rows(tokens, c.dispatch.num_topk, c.dispatch.num_experts_per_rank,
                                                      c.dispatch.num_ranks, c.dispatch.nmtpr);
    const auto supported = [&](const Tile& tile) {
        const auto [bm, bn, bk, wm, wn, stages] = tile;
        return (bm == 16 || bm == 32 || bm == 64 || bm == 128 || bm == 256) && (bn == 128 || bn == 256) &&
               c.n % bn == 0 && (bk == 64 || bk == 128 || bk == 256) &&
               c.dispatch.token_bytes % bk == 0 && wm >= 16 && wm <= 64 && wm % 16 == 0 && bm % wm == 0 &&
               (wn == 32 || wn == 64) && stages >= 2 && stages <= 8 && threads(bm, bn, wm, wn) <= 1024 &&
               std::get<0>(deep_gemm_int8::get_smem_config(stages, c.dispatch.token_bytes, bm, bn, bk)) <= 256 * 1024;
    };
    const auto tile_of = [](const Config& config) {
        const auto [sms, bm, bn, bk, wm, wn, stages, smem] = config;
        return Tile{bm, bn, bk, wm, wn, stages};
    };
    std::optional<Tile> selected = tuning.tile;
    if (!selected) {
        // Validate external LUTs before resource arithmetic or JIT: ordinary
        // GEMM entries need not satisfy this fused epilogue's constraints.
        if (const auto lut = deep_gemm_lut::get_runtime_config(expected, c.n, c.dispatch.token_bytes,
                c.dispatch.num_experts_per_rank, GemmType::MGroupedNoPad,
                deep_gemm_lut::RuntimeLutKind::FP8Channelwise)) {
            const auto [bm, bn, bk, wm, wn, stages] = *lut;
            const Tile tile{bm, bn, bk, wm, wn, stages};
            if (std::find(allowed.begin(), allowed.end(), bm) != allowed.end() && supported(tile))
                selected = tile;
        }
    }
    if (!selected) {
        auto generic = deep_gemm_int8::get_best_configs(expected, c.n, c.dispatch.token_bytes,
            c.dispatch.num_experts_per_rank, c.tile.num_sms, GemmType::MGroupedNoPad, 256,
            std::nullopt, nullptr, 256, &allowed);
        if (!supported(tile_of(generic)))
            generic = deep_gemm_int8::get_best_configs_ppu1v5(expected, c.n, c.dispatch.token_bytes,
                c.dispatch.num_experts_per_rank, c.tile.num_sms, GemmType::MGroupedNoPad, 256, 256, &allowed);
        selected = tile_of(generic);
    }
    const auto& tile = *selected;
    TORCH_CHECK(supported(tile), "Unsupported FP8 channelwise GEMM1 tile");
    const auto [tm, tn, tk, twm, twn, ts] = tile;
    c.dispatch.block_m = tm;
    c.tile.block_m = c.dispatch.block_m;
    c.tile.block_n = tn;
    c.tile.block_k = tk;
    c.tile.warp_m = twm;
    c.tile.warp_n = twn;
    c.tile.num_stages = ts;
    c.num_threads = threads(c.tile.block_m, c.tile.block_n, c.tile.warp_m, c.tile.warp_n);
    c.dispatch.pull_ctas = tuning.pull_ctas.value_or(6);
    TORCH_CHECK(c.dispatch.pull_ctas > 0 && c.dispatch.pull_ctas < c.tile.num_sms && c.dispatch.pull_ctas % 3 == 0,
                "FP8 channelwise pull CTAs must be a positive multiple of 3 below num_sms");
}

inline int blockwise_compute_m(std::optional<int> expected_m, int groups, int n, int sms) {
    TORCH_CHECK(groups > 0 && n > 0 && sms > 0 && (!expected_m || *expected_m >= 0));
    if (!expected_m || *expected_m <= 128)
        return 128;
    const int m128 = ceil_div(*expected_m, 128), m192 = ceil_div(*expected_m, 192);
    if (groups * m192 * ceil_div(n, 256) < sms && m128 > m192)
        return 128;
    // Empirical fallback: BM192 may trade up to 12.5% more padded rows for
    // lower per-row overhead. This is a tuning budget, not a kernel constraint.
    constexpr int padding_budget_numerator = 9, padding_budget_denominator = 8;
    return int64_t(m192) * 192 * padding_budget_denominator <= int64_t(m128) * 128 * padding_budget_numerator ? 192
                                                                                                              : 128;
}

inline void fp8_blockwise_gemm1_config(Gemm1Config& c, int tokens, int n, const Gemm1Tuning& tuning) {
    c.dispatch.block_m = fp8_dispatch_block_m(c.dispatch.block_m, true);
    const int groups = c.dispatch.num_experts_per_rank;
    const int em = mega::expected_expert_rows(tokens, c.dispatch.num_topk, groups, c.dispatch.num_ranks, c.dispatch.nmtpr);
    c.tile.block_m = tuning.block_m.value_or(blockwise_compute_m(em, groups, n, c.tile.num_sms));
    TORCH_CHECK(c.tile.block_m == 128 || c.tile.block_m == 32 || c.tile.block_m == 192,
                "FP8 blockwise GEMM1 requires compute block_m=32, 128 or 192");
    TORCH_CHECK(!tuning.tile, "blockwise GEMM1 accepts block_m, not a full tile override");
    c.tile.block_n = 256;
    c.tile.block_k = 128;
    c.tile.warp_m = std::max(16, c.tile.block_m / 4);
    c.tile.warp_n = c.tile.block_n / 4;
    c.tile.num_stages = 4;
    c.num_threads = threads(c.tile.block_m, c.tile.block_n, c.tile.warp_m, c.tile.warp_n);
    // Bound dedicated pull CTAs to a quarter of the grid. Wider GEMMs leave
    // more computation per pulled row, so they need a smaller pull fraction.
    constexpr int pull_grid_divisor = 4, pull_balance_columns = 512;
    const int limit = std::max(1, c.tile.num_sms / pull_grid_divisor);
    int pulls = std::min(limit, std::max(1, ceil_div(c.tile.num_sms * pull_balance_columns, n + pull_balance_columns)));
    pulls = std::min(limit, pulls * std::max(ceil_div(c.dispatch.num_ranks, 32), 2));
    c.dispatch.pull_ctas = tuning.pull_ctas.value_or(pulls);
    TORCH_CHECK(c.dispatch.pull_ctas > 0 && c.dispatch.pull_ctas < c.tile.num_sms);
}

inline ScatterConfig fp8_blockwise_scatter_config(int n, int k, int groups, int masters, std::optional<int> expected,
                                                  const Gemm2Tuning& tuning) {
    ScatterConfig c;
    c.n = n;
    c.k = k;
    c.num_groups = groups;
    c.num_master_groups = masters;
    c.block_m = blockwise_compute_m(expected, groups, n, get_num_sms());
    c.num_stages = std::min(4, std::max(2, k / 128));
    if (tuning.tile) {
        const auto& t = *tuning.tile;
        TORCH_CHECK(t[1] == 256 && t[2] == 128 && t[3] == std::max(16, t[0] / 4) && t[4] == 64,
                    "unsupported blockwise GEMM2 tile");
        c.block_m = t[0];
        c.num_stages = t[5];
    }
    TORCH_CHECK((c.block_m == 32 || c.block_m == 128 || c.block_m == 192) && c.num_stages >= 2 && c.num_stages <= 4);
    c.block_n = 256;
    c.block_k = 128;
    c.warp_m = std::max(16, c.block_m / 4);
    c.warp_n = 64;
    c.num_threads = threads(c.block_m, c.block_n, c.warp_m, c.warp_n);
    // Mainloop and native epilogue share a prefix; scatter adds a disjoint,
    // 128-byte-aligned BF16 tile. Prefer a full tile when the arena fits.
    const int prefix = std::get<0>(deep_gemm_fp8_common::get_smem_config(
        c.num_stages, k, c.block_m, c.block_n, c.block_k));
    const auto smem_size = [&](int rows) {
        return ceil_div(prefix, 128) * 128 + ceil_div(rows * c.block_n * 2, 128) * 128;
    };
    constexpr int smem_capacity = 256 * 1024;
    c.scratch_rows = smem_size(c.block_m) <= smem_capacity ? 0 : 32;
    c.smem_size = smem_size(c.scratch_rows ? c.scratch_rows : c.block_m);
    TORCH_CHECK(c.smem_size <= smem_capacity, "FP8 blockwise scatter exceeds shared-memory capacity");
    return c;
}

inline Gemm1Config w4a16_gemm1_config(Gemm1Config c, int n, int expected,
                                        const Gemm1Tuning& tuning) {
    c.n = n;
    // Transport padding and the MMA tile have independent purposes. Preserve
    // the selected compute tile when configuring transport.
    const auto generic = ppu_w4_config(expected, n, c.dispatch.token_bytes / 2, std::nullopt);
    const auto t = tuning.tile.value_or(Tile{generic.block_m, generic.block_n, generic.block_k,
                                             generic.warp_m, generic.warp_n, generic.num_stages});
    c.tile.block_m = t[0];
    c.tile.block_n = t[1];
    c.tile.block_k = t[2];
    c.tile.warp_m = t[3];
    c.tile.warp_n = t[4];
    c.warp_k = t[2];
    c.tile.num_stages = t[5];
    c.num_threads = threads(c.tile.block_m, c.tile.block_n, c.tile.warp_m, c.tile.warp_n);
    c.dispatch.pull_slots = dispatch_pull_slots(c.num_threads, c.dispatch.token_bytes, c.dispatch.sf_bytes);
    const deep_gemm_w4a16_common::W4A16Config mma{
        c.tile.num_sms, t[0], t[1], t[2], t[3], t[4], t[2], t[5], 1};
    const int smem = std::max(deep_gemm_w4a16_common::get_smem_config(mma, true, 1, 32),
                              c.dispatch.pull_slots * (c.dispatch.token_bytes + c.dispatch.sf_bytes));
    c.tile.smem_size = std::max(smem, c.dispatch.num_experts * 4);
    const auto prop = device_runtime->get_prop();
    // Match ordinary GEMM's eight-CTA occupancy cap. These resource bounds
    // avoid under-launching small tiles; compiled register use is checked later.
    const int resident = std::min({8, prop->maxThreadsPerMultiProcessor / c.num_threads,
                                   int(prop->sharedMemPerMultiprocessor / smem)});
    TORCH_CHECK(resident > 0, "W4A16 GEMM1 cannot keep a CTA resident");
    c.num_ctas = c.tile.num_sms * resident;
    TORCH_CHECK(c.num_ctas > 1, "W4A16 GEMM1 requires pull and compute CTAs");
    const int pull_groups = std::max(1, c.tile.num_sms / 4);
    c.dispatch.pull_ctas = std::clamp(tuning.pull_ctas.value_or(pull_groups), 1, c.num_ctas - 1);
    // A larger measured pull budget cooperates on each block rather than
    // increasing the number of independent transport streams.
    c.dispatch.pull_group_size = int(ceil_div(c.dispatch.pull_ctas, pull_groups));
    return c;
}

inline std::pair<Config, ScatterConfig>
channel_scatter_policy(int expected_m, int n, int k, int groups, int masters, int capacity, bool padded,
                       std::optional<Config> requested, std::optional<std::string> kernel_override,
                       std::optional<int> sms_override,
                       const Gemm2Tuning& tuning = {}) {
    TORCH_CHECK(expected_m >= 0 && groups > 0);
    const int em = std::max(1, expected_m), physical_sms = get_num_sms();
    const int sms = sms_override.value_or(physical_sms);
    TORCH_CHECK(sms > 0 && sms <= physical_sms);
    std::string kernel = kernel_override.value_or("Default");
    TORCH_CHECK(kernel == "Default",
                "FP8 channelwise MegaMoE supports Default scatter only; "
                "OverlapPrologue does not implement replica-aware kernel parameters");
    if (!requested && tuning.tile && (!tuning.capacity || *tuning.capacity == capacity) &&
        (!tuning.requires_no_replicas || masters == groups)) {
        const auto& t = *tuning.tile;
        requested = Config{sms,  t[0], t[1], t[2],
                           t[3], t[4], t[5], deep_gemm_int8::get_smem_config(t[5], k, t[0], t[1], t[2], 1)};
    }
    if (!requested)
        requested = deep_gemm_int8::get_best_configs(em, n, k, groups, sms, GemmType::MGroupedNoPad, 256,
                                                     std::nullopt, nullptr, /*fixed_block_n=*/256);
    const auto [ns, bm, bn, bk, wm, wn, stages, smem] = *requested;
    TORCH_CHECK(bn == 256 && n % bn == 0, "channelwise scatter requires complete 256-column tiles");
    ScatterConfig c;
    c.n = n;
    c.k = k;
    c.block_m = bm;
    c.block_n = bn;
    c.block_k = bk;
    c.warp_m = wm;
    c.warp_n = wn;
    c.num_groups = groups;
    c.num_master_groups = masters;
    c.num_stages = stages;
    // Default scatter reuses a union of the mainloop and BF16 output tile.
    c.smem_size = std::get<0>(smem);
    c.use_padded_valid_rows = padded;
    return {*requested, c};
}

inline auto w4a16_scatter_config(int em, int n, int k, std::optional<PPUW4ConfigTuple> configs,
                                 const Gemm2Tuning& tuning = {}) {
    TORCH_CHECK(n > 0 && n % 256 == 0, "W4A16 scatter requires N divisible by 256");
    if (!configs && tuning.tile) {
        const auto& t = *tuning.tile;
        configs = PPUW4ConfigTuple{get_num_sms(), t[0], t[1], t[2], t[3], t[4], t[2], t[5]};
    }
    auto c = ppu_w4_config(em, n, k, configs);
    TORCH_CHECK(c.block_n > 0 && c.block_n % 256 == 0 && n % c.block_n == 0,
                "W4A16 scatter requires complete 256-column tiles");
    TORCH_CHECK(w4a16_scatter_smem_size(c) <= 256 * 1024,
                "W4A16 scatter tile exceeds shared memory capacity");
    return c;
}

inline int fp8_gemm1_ctas(const Gemm1Config& c, int tokens, int pulls) {
    const int expected = mega::expected_expert_rows(tokens, c.dispatch.num_topk, c.dispatch.num_experts_per_rank,
                                                      c.dispatch.num_ranks, c.dispatch.nmtpr);
    const int64_t jobs = int64_t(c.dispatch.num_experts_per_rank) * ceil_div(expected, c.tile.block_m) *
                         ceil_div(c.n, c.tile.block_n);
    const int work = std::min<int64_t>(4, ceil_div(jobs + pulls, int64_t(c.tile.num_sms)));
    // Match the G1 thread/work budget used by W4A4. Compiled occupancy is the
    // final cap because every CTA participates in the dispatch grid barriers.
    return c.tile.num_sms * std::clamp(std::min(512 / c.num_threads, work), 1, 4);
}

inline w4fa8::NativeKernelConfig w4a8_gemm_config(int expected, int n, int k, int groups,
                                                 const std::optional<Tile>& tile, bool scatter) {
    // Activation consumes N128 groups; remote scatter requires N256 groups.
    // Keep these constraints inside selection, including shared-memory fitting.
    auto c = w4fa8::get_default_tile(expected, n, k, groups, GemmType::MGroupedNoPad, 256, false);
    if (!tile && expected <= std::numeric_limits<int>::max() / groups && w4fa8::supports_native_strategy() &&
        w4fa8::wide_tile_eligible(groups, expected * groups, n, k, GemmType::MGroupedNoPad))
        c = w4fa8::default_wide_config(expected, k, GemmType::MGroupedNoPad);
    if (!tile && scatter && c.block_m == 32 && c.warp_n == 32) {
        // Use the deeper K pipeline when shared memory and threads leave room
        // for four CTAs per CU.
        auto candidate = c;
        candidate.warp_n = 64;
        candidate.num_stages = 3;
        const auto prop = device_runtime->get_prop();
        constexpr int resident_ctas = 4;
        if (w4fa8::fits_strategy(candidate, k) &&
            w4fa8::get_num_threads(candidate) <= prop->maxThreadsPerMultiProcessor / resident_ctas &&
            w4a8_scatter_smem_size(candidate, k) <= prop->sharedMemPerMultiprocessor / resident_ctas)
            c = candidate;
    }
    // Two dense M tiles amortize the deeper K pipeline. Preserve room for two CTAs.
    if (!tile && c.num_stages == 2 && c.block_m >= 128 && w4fa8::uses_ring_a(c.warp_m) &&
        int64_t(expected) * 4 >= int64_t(c.block_m) * 7 && expected <= 2 * c.block_m) {
        auto candidate = c;
        candidate.num_stages = 3;
        const auto prop = device_runtime->get_prop();
        const int smem = scatter ? w4a8_scatter_smem_size(candidate, k) : w4fa8::get_smem_size(candidate, k);
        if (w4fa8::fits_strategy(candidate, k) && smem <= prop->sharedMemPerMultiprocessor / 2 &&
            w4fa8::get_num_threads(candidate) <= prop->maxThreadsPerMultiProcessor / 2)
            c = candidate;
    }
    if (tile) {
        const auto& [bm, bn, bk, wm, wn, stages] = *tile;
        c.block_m = bm; c.block_n = bn; c.block_k = bk;
        c.warp_m = wm; c.warp_n = wn; c.warp_k = bk; c.num_stages = stages;
    }
    // Persistent M192 GEMM1 uses substantial local memory across activations
    // and expert counts. Fall back to the next smaller tile for automatic selection.
    if (!tile && !scatter && c.block_m == 192)
        c.block_m = c.warp_m = 176;

    c.n_expand = 1;
    const auto spec = w4fa8::resolve_native_config(c, n, k);
    w4fa8::check_native_kernel(spec, n, k, groups, GemmType::MGroupedNoPad);
    const int alignment = scatter ? 256 : 128;
    TORCH_CHECK(c.block_n % alignment == 0 && n % c.block_n == 0 && c.warp_k == c.block_k,
                "W4A8 MegaMoE requires complete ", alignment, "-column tiles and one K warp");
    TORCH_CHECK((scatter ? w4a8_scatter_smem_size(c, k) : w4fa8::get_smem_size(c, k)) <= 256 * 1024,
                "W4A8 MegaMoE tile exceeds shared memory capacity");
    return spec;
}

inline void configure_w4a8_prefill_pull(Gemm1Config& c, int expected, const Gemm1Tuning& tuning) {
    constexpr int max_teams = 3;
    auto& dispatch = c.dispatch;
    const auto& tile = c.tile;
    dispatch.pull_ctas = tuning.pull_ctas.value_or(std::min(6, c.num_ctas - 1));
    dispatch.pull_group_size = dispatch.pull_ctas >= max_teams && dispatch.pull_ctas % max_teams == 0
        ? channel_pull_group_size(c, expected) : 1;
    if (tuning.pull_ctas)
        return;

    const bool full_k_m64 = tile.block_m == 64 && tile.warp_m == 64 && tile.warp_n == 64 &&
                            tile.num_stages == 2 && c.fragment == w4fa8::FragmentPolicy::FullK &&
                            dispatch.token_bytes >= 512;
    const bool rolling_k = w4fa8::uses_ring_a(tile.warp_m) &&
                           c.fragment == w4fa8::FragmentPolicy::RollingK32 &&
                           int64_t(expected) * 4 >= tile.block_m * 3;
    if (!full_k_m64 && !rolling_k)
        return;

    const int64_t m_blocks = int64_t(dispatch.num_experts_per_rank) * ceil_div(expected, tile.block_m);
    const int64_t jobs = m_blocks * (c.n / tile.block_n);
    const int teams = std::min<int64_t>({max_teams, c.num_ctas - 1, m_blocks});
    // Reserve more of the resident grid for compute in long queues, where
    // each ready M block fans out over many N tiles.
    const bool long_queue = rolling_k && jobs > int64_t(c.num_ctas) * 6;
    const int budget = std::min(tile.num_sms - 1, c.num_ctas / (full_k_m64 ? 4 : long_queue ? 6 : 3));
    if (rolling_k && (teams < max_teams || budget < 2 * teams || (tuning.tile && !long_queue)))
        return;

    const int warps = c.num_threads / 32;
    // Four batches per pull CTA reduce transport setup in long queues.
    int batches = 1;
    if (long_queue)
        batches = 4;
    else if (rolling_k && (tile.block_m >= 128 || expected > tile.block_m || jobs > int64_t(c.num_ctas) * 4))
        batches = 2;
    dispatch.pull_group_size = std::min(ceil_div(std::min(expected, tile.block_m), warps * batches),
                                        std::max(1, budget / teams));
    dispatch.pull_ctas = teams * dispatch.pull_group_size;
}

inline Gemm1Config w4a8_gemm1_config(Gemm1Config c, int n, int expected, const Gemm1Tuning& tuning) {
    const int hidden = c.dispatch.token_bytes;
    auto spec = w4a8_gemm_config(expected, n, hidden, c.dispatch.num_experts_per_rank,
                                tuning.tile, /*scatter=*/false);
    const auto prop = device_runtime->get_prop();
    const auto storage = [&](const w4fa8::W4A8Config& tile) {
        const int64_t pull = int64_t(w4fa8::get_num_threads(tile) / 32) * hidden +
                             ceil_div(int64_t(c.dispatch.num_experts) * 4, int64_t(16)) * 16;
        return std::max<int64_t>(w4fa8::get_smem_size(tile, hidden), pull);
    };
    const auto residency = [&](const w4fa8::W4A8Config& tile) {
        return std::min({8, prop->maxThreadsPerMultiProcessor / w4fa8::get_num_threads(tile),
                         int(prop->sharedMemPerMultiprocessor / storage(tile))});
    };
    constexpr int narrow_pull_teams = 3;
    int narrow_pull_group = 0;
    if (!tuning.tile && !tuning.pull_ctas && spec.tile.block_m == 32 && spec.tile.warp_n == 32 &&
        c.dispatch.num_experts_per_rank >= narrow_pull_teams) {
        auto candidate = spec.tile;
        candidate.block_n = 128;
        // The narrower tile has fewer producer warps. Give each team enough
        // warps to stage three quarters of the rows in one batch.
        const int warps = w4fa8::get_num_threads(candidate) / 32;
        const int group = ceil_div(3 * candidate.block_m / 4, warps);
        const int pulls = narrow_pull_teams * group;
        if (c.tile.num_sms > pulls && int64_t(c.tile.num_sms) * residency(candidate) >= 4 * pulls &&
            storage(candidate) <= prop->sharedMemPerBlockOptin) {
            w4fa8::check_native_kernel({candidate, spec.fragment}, n, hidden,
                                       c.dispatch.num_experts_per_rank, GemmType::MGroupedNoPad);
            spec.tile = candidate;
            narrow_pull_group = group;
        }
    }
    // A wider N tile amortizes setup. Require complete tiles, enough work for
    // four CTAs per configured CU, and no loss of the shared-memory warp budget.
    if (!tuning.tile && spec.tile.block_m == 16 && spec.tile.warp_n == 64 && hidden >= 512 &&
        n % 384 == 0 && int64_t(c.dispatch.num_experts_per_rank) * (n / 384) >= int64_t(c.tile.num_sms) * 4) {
        auto candidate = spec.tile;
        candidate.block_n = 384;
        if (storage(candidate) <= prop->sharedMemPerBlockOptin &&
            residency(candidate) * w4fa8::get_num_threads(candidate) >=
                residency(spec.tile) * w4fa8::get_num_threads(spec.tile)) {
            w4fa8::check_native_kernel({candidate, spec.fragment}, n, hidden,
                                       c.dispatch.num_experts_per_rank, GemmType::MGroupedNoPad);
            spec.tile = candidate;
        }
    }
    const auto& tile = spec.tile;
    c.n = n;
    c.k = hidden;
    c.dispatch.block_m = tile.block_m;
    c.tile.block_m = tile.block_m; c.tile.block_n = tile.block_n; c.tile.block_k = tile.block_k;
    c.tile.warp_m = tile.warp_m; c.tile.warp_n = tile.warp_n; c.warp_k = tile.warp_k;
    c.tile.num_stages = tile.num_stages;
    c.fragment = spec.fragment;
    c.num_threads = w4fa8::get_num_threads(tile);
    const int64_t smem = storage(tile);
    TORCH_CHECK(smem <= prop->sharedMemPerBlockOptin, "W4A8 GEMM1 exceeds shared memory capacity");
    c.tile.smem_size = int(smem);
    const int resident = residency(tile);
    TORCH_CHECK(resident > 0, "W4A8 GEMM1 cannot keep a CTA resident");
    c.num_ctas = c.tile.num_sms * resident;
    TORCH_CHECK(c.num_ctas > 1, "W4A8 GEMM1 requires pull and compute CTAs");
    const bool small_full = tile.block_m == 16 && tile.warp_n == 64 && tile.num_stages == 2 &&
                            spec.fragment == w4fa8::FragmentPolicy::FullK && hidden >= 512;
    if (small_full) {
        // Each warp stages one row. Use the host estimate only for budgeting;
        // the device still handles every expert's actual rows and M blocks.
        const int warps = c.num_threads / 32;
        const int max_pulls = std::min(c.num_ctas, prop->multiProcessorCount) - 1;
        const int group = std::min(max_pulls, ceil_div(std::min(expected, tile.block_m), warps));
        const int m_blocks = c.dispatch.num_experts_per_rank * ceil_div(expected, tile.block_m);
        const int budget = std::max(group, std::min({max_pulls, c.tile.num_sms, c.num_ctas / 4}));
        const int teams = std::max(1, std::min(m_blocks, budget / group));
        c.dispatch.pull_group_size = group;
        c.dispatch.pull_ctas = tuning.pull_ctas.value_or(teams * group);
        TORCH_CHECK(c.dispatch.pull_ctas % group == 0, "W4A8 pull CTAs must form complete row groups");
        c.batch_decode = true;
        const int n_tiles = n / tile.block_n;
        const int64_t jobs = int64_t(m_blocks) * n_tiles;
        // Pairing tasks must not add a whole tile wave at the end of a call.
        const int64_t waves = ceil_div(jobs, int64_t(c.num_ctas));
        c.work_batch = n_tiles % 2 == 0 && waves % 2 == 0 &&
                       jobs >= int64_t(c.num_ctas - c.dispatch.pull_ctas) * 2 ? 2 : 1;
    } else if (narrow_pull_group > 0) {
        c.dispatch.pull_group_size = narrow_pull_group;
        c.dispatch.pull_ctas = narrow_pull_teams * narrow_pull_group;
    } else {
        configure_w4a8_prefill_pull(c, expected, tuning);
    }
    TORCH_CHECK(c.dispatch.pull_ctas > 0 && c.dispatch.pull_ctas < c.num_ctas &&
                c.dispatch.pull_ctas % c.dispatch.pull_group_size == 0,
                "W4A8 GEMM1 requires complete pull groups and compute CTAs");
    return c;
}

struct MegaMoEPrecisionConfigs {
    Gemm1Config l1;
    ScatterConfig l2;
    int expected_m = 0;
};

inline const MegaMoEPrecisionConfigs& get_mega_moe_precision_configs(
    Precision precision, int ranks, int experts, int topk, int hidden, int intermediate,
    int capacity, int tokens, int masters, const std::string& activation, int device) {
    using Key = std::tuple<Precision, int, int, int, int, int, int, int, int, std::string, int, int>;
    static thread_local std::map<Key, MegaMoEPrecisionConfigs> cache;
    const Key key{precision, ranks, experts, topk, hidden, intermediate,
                  capacity, tokens, masters, activation, device, get_num_sms()};
    if (const auto found = cache.find(key); found != cache.end())
        return found->second;
    const auto tuning = tuning_config({precision, ranks, experts, topk, hidden, intermediate, tokens, activation});
    const int groups = experts / ranks;
    const int expected = mega::expected_expert_rows(tokens, topk, groups, ranks, capacity);
    MegaMoEPrecisionConfigs result;
    result.expected_m = expected;
    if (precision == Precision::W4A16) {
        auto c = make_gemm1_config(ranks, experts, topk, capacity, hidden * 2, 0);
        c.dispatch.block_m = tuning.buffer.block_m.value_or(64);
        result.l1 = w4a16_gemm1_config(c, 2 * intermediate, expected, tuning.gemm1);
        const auto tile = w4a16_scatter_config(expected, hidden, intermediate, std::nullopt, tuning.gemm2);
        auto& g2 = result.l2;
        g2.num_sms = tile.num_sms;
        g2.block_m = tile.block_m; g2.block_n = tile.block_n; g2.block_k = tile.block_k;
        g2.warp_m = tile.warp_m; g2.warp_n = tile.warp_n; g2.warp_k = tile.warp_k;
        g2.num_stages = tile.num_stages;
        g2.num_threads = deep_gemm_w4a16_common::get_num_threads(tile, true);
        g2.smem_size = w4a16_scatter_smem_size(tile);
    } else if (precision == Precision::W4A8) {
        auto c = make_gemm1_config(ranks, experts, topk, capacity, hidden, sizeof(float));
        result.l1 = w4a8_gemm1_config(c, 2 * intermediate, expected, tuning.gemm1);
        const auto g2 = w4a8_gemm_config(expected, hidden, intermediate, groups, tuning.gemm2.tile, /*scatter=*/true);
        auto& scatter = result.l2;
        scatter.num_sms = g2.tile.num_sms;
        scatter.block_m = g2.tile.block_m; scatter.block_n = g2.tile.block_n; scatter.block_k = g2.tile.block_k;
        scatter.warp_m = g2.tile.warp_m; scatter.warp_n = g2.tile.warp_n; scatter.warp_k = g2.tile.warp_k;
        scatter.num_stages = g2.tile.num_stages;
        scatter.num_threads = w4fa8::get_num_threads(g2.tile);
        scatter.smem_size = w4a8_scatter_smem_size(g2.tile, intermediate);
        scatter.fragment = g2.fragment;
        scatter.a_load = g2.a_load();
        // Ring3 avoids spilling the M128 scatter epilogue even when most
        // experts fit in one tile. M112 benefits on the multi-tile path.
        if (!tuning.gemm2.tile &&
            (g2.tile.block_m == 128 || (g2.tile.block_m == 112 && g2.tile.num_stages == 2 &&
                                      expected > g2.tile.block_m)))
            scatter.a_load = w4fa8::ALoadPolicy::Ring3;
    } else {
        const bool blockwise = precision == Precision::FP8Blockwise;
        auto c = make_fp8_gemm1_config(ranks, experts, topk, hidden, capacity, std::nullopt, blockwise);
        c.n = 2 * intermediate;
        c.master_experts = masters;
        if (blockwise) {
            fp8_blockwise_gemm1_config(c, tokens, 2 * intermediate, tuning.gemm1);
            result.l2 = fp8_blockwise_scatter_config(hidden, intermediate, groups, masters, expected, tuning.gemm2);
        } else {
            fp8_gemm1_config(c, tokens, tuning.gemm1);
            result.l2 = channel_scatter_policy(expected, hidden, intermediate, groups, masters, capacity, true,
                std::nullopt, std::nullopt, std::nullopt, tuning.gemm2).second;
        }
        c.tile.smem_size = fp8_gemm1_smem_size(c, blockwise);
        c.num_ctas = fp8_gemm1_ctas(c, tokens, c.dispatch.pull_ctas);
        result.l1 = c;
        result.l2.num_sms = c.tile.num_sms;
    }
    auto& g1 = result.l1;
    g1.n = 2 * intermediate;
    g1.k = hidden;
    auto& g2 = result.l2;
    g2.n = hidden; g2.k = intermediate;
    g2.num_ranks = ranks; g2.num_groups = groups; g2.num_master_groups = masters;
    if (precision == Precision::FP8Channelwise)
        g1.dispatch.pull_group_size = channel_pull_group_size(g1, expected);
    if (groups >= 128) {
        g1.metadata.block_m = g2.block_m;
        g1.metadata.valid_rows = precision == Precision::FP8Blockwise ||
            (precision == Precision::FP8Channelwise && g2.use_padded_valid_rows);
    }
    return cache.emplace(key, std::move(result)).first->second;
}

} // namespace deep_gemm::mega
