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
};

struct MegaMoEL1Config : MegaMoEPhaseConfig {
    int copy_blocks, k_tiles_per_flag;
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

// K and BK count physical payload bytes. FP4 keeps its 16-tile minimum;
// INT8 selects stripes by byte size. Both allow at most seven publications.
static int aligned_copy_ktpf(int k, int bk, int min_k_tiles = 16) {
    DG_HOST_ASSERT(k > 0 && bk > 0 && k % bk == 0 && k % 256 == 0);
    const int initial_stripe = 512 * next_power_of_two(ceil_div(k, 1024));
    const int stripe_bytes = std::max({min_k_tiles * bk, initial_stripe, std::min(k, 2048)});
    const int alignment = 512 / std::gcd(bk, 512);
    const int minimum = std::max(ceil_div(stripe_bytes, bk), ceil_div(k / bk, 7));
    return ceil_div(minimum, alignment) * alignment;
}

static bool fused_tile_fits(const MegaMoEPhaseConfig& config, int num_ranks, int num_experts_per_rank) {
    const int bm = config.block_m, bn = config.block_n;
    const int threads = (bm / config.warp_m) * (bn / config.warp_n) * 32;
    return threads >= 64 && bn >= 64 &&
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
    const int compute_warps = (config.block_m / config.warp_m) * (config.block_n / config.warp_n);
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
        // For Qwen3.8 (H8192/I2048), keep NCB6 when NCB3 has insufficient supply headroom.
        if (n == 4096 && k == 4096 && config.num_sms > 6 && ncb == 3 && low_headroom) return 6;
        // Two copy CTAs need headroom for unmodeled peer-load and publication latency.
        if (ncb == 2 && low_headroom) continue;

        const int64_t cost = std::max(copy, compute);
        if (cost >= best_cost) continue;
        best_ncb = ncb;
        best_cost = cost;
    }
    return best_ncb;
}

static MegaMoEL1Config get_l1_config(
    int shape_m, int n, int k, int num_experts_per_rank, int num_sms, int num_ranks, int expected_m) {
    auto config = make_phase_config(deep_gemm_fp4_common::get_best_configs(
        shape_m, expected_m, n, k, num_experts_per_rank, num_sms, false, false,
        GemmType::MegaMoE, 256, 32));
    // Metadata preprocessing reuses the GEMM shared allocation before compute.
    config.smem_size = std::max(config.smem_size,
        expert_metadata_smem_bytes(num_experts_per_rank, num_ranks));
    DG_HOST_ASSERT(fused_tile_fits(config, num_ranks, num_experts_per_rank));

    const auto record = select_copy_tile(n, k, num_experts_per_rank, num_ranks, expected_m, config);
    if (record) {
        const auto& t = *record;
        const MegaMoEPhaseConfig candidate{config.num_sms, t.bm, t.bn, t.bk,
            t.wm, t.wn, t.stages, std::get<0>(deep_gemm_fp4_common::get_smem_config_fp4(
                t.stages, t.bm, t.bn, t.wm, t.wn, t.bk, n, false, false))};
        if (fused_tile_fits(candidate, num_ranks, num_experts_per_rank)) {
            config = candidate;
        }
    }
    const int k_tiles_per_flag = aligned_copy_ktpf(k, config.block_k);
    return {config, select_l1_copy_blocks(expected_m, n, k, num_experts_per_rank, config, k_tiles_per_flag), k_tiles_per_flag};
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
    // Scatter needs two accumulator tiles in addition to the mainloop resource contract.
    config.smem_size = std::max(config.smem_size, 2 * (config.block_m / config.warp_m) *
                                16 * config.block_n * static_cast<int>(sizeof(float)));
    return config;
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
    // Separate live range after scatter. Fit to an M890P SDK 2.2.1 TopK sweep
    // with BM64 and WM64x32: TopK 10/12/14/16 used 144/168/192/216 VREGs.
    // WM32x32 needs only 96/120 at TopK 6/8; let the MMA term set its own floor.
    // Allocation is in groups of eight and spills above 256 registers.
    const int reduce_regs = std::min((24 + 12 * topk) / 8 * 8, 256);
    return estimate_gemm_occupancy(
        tile.block_m, tile.block_n, tile.block_k, tile.warp_m, tile.warp_n, tile.block_k,
        tile.smem_size, 4, 4, 32, hw.tsm_per_cu, hw.max_threads_per_cta,
        hw.max_warps_per_cu, hw.total_vreg_per_cu, false, scale_regs + address_regs + extra_fragment_regs, reduce_regs);
}

// Under random distinct TopK routing an expert receives a binomial row count.
// Sum P(rows > j * BM) to estimate its number of nonempty tiles. Only evaluate
// thresholds near the mean. The slowest rank adds a smooth approximation to the
// expected maximum of rank loads, with covariance between experts neglected.
static int64_t random_l2_m_blocks(double mean, int bm, int groups, int ranks, int topk) {
    const double p = double(topk) / (double(groups) * ranks);
    if (p >= 1.0)
        return int64_t(groups) * int64_t(std::ceil(mean / bm));
    const double sigma = std::sqrt(mean * (1.0 - p));
    double blocks = 1.0 - std::exp(-mean);
    double variance = blocks * (1.0 - blocks);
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
        variance += prob * (1.0 - prob);
    }
    const double tail = std::sqrt(std::log(double(ranks)));
    return std::max<int64_t>(1, std::llround(groups * blocks + tail * std::sqrt(groups * variance)));
}

// Keep grouped BM and all specialized recipes. Score only the remaining
// dimensions of ordinary scatter. BM256 is remapped to BM128 by the warp
// pipeline at launch, so changing its BN would also change the physical BM.
static MegaMoEL2Config select_fp4_l2_tile(const deep_gemm_fp4_common::GroupedFP4Shape& shape,
                                            int n, int k, int groups, int num_sms,
                                            int ranks, int tokens, int topk) {
    const int bm = shape.block_m;
    auto tile = finalize_fp4_l2_tile(make_phase_config(deep_gemm_fp4_common::finish_grouped_fp4_config(
        shape, n, k, num_sms, false, false)), n);
    if (!get_env<int>("DG_MEGAMOE_L2_WAVES", 0) || get_env<int>("DG_MEGAMOE_SPLIT_SYNC", 0) ||
        tokens <= 0 || groups <= 0 || ranks <= 0 || topk <= 0)
        return {tile};
    const double em = double(tokens) * topk / groups;
    const auto& hw = PpuHwParams::instance();
    const double sigma = std::sqrt(em * std::max(0.0, 1.0 - double(topk) / (double(groups) * ranks)));
    // Tile-only tuning preserves the original scatter implementation.
    const bool tune_scatter = get_env<int>("DG_MEGAMOE_L2_TUNE_SCATTER", 0) != 0;
    // The legacy pipeline already launches half of the grouped BM. Compare
    // ordinary scatter at that same physical BM and the same N partition.
    if (bm == 256 && tile.block_n == 256) {
        const int physical_m = bm / 2;
        constexpr int group_span = 2;  // SM89MegaMoEScheduler
        const int n_tiles = n / tile.block_n;
        if (!tune_scatter) {
            // A full scheduler group and most of the unpaired M block fit
            // in one wave. Only try shorter K lookahead for a small spill.
            // This empirical cutoff concerns one expert, not the grid tail.
            const int spill = (group_span + 1) * n_tiles - num_sms;
            const bool short_spill = spill > 0 && 2 * spill < n_tiles;
            // Avoid M-block transitions under random routing.
            const bool stable = em - 2 * sigma > group_span * physical_m &&
                em + 2 * sigma <= (group_span + 1) * physical_m;
            if (short_spill && stable && n % tile.block_n == 0 &&
                tile.block_k == 128 && tile.num_stages == 3 && k % tile.block_k == 0 &&
                k / tile.block_k >= tile.num_stages) {
                tile.block_k /= 2;
                ++tile.num_stages;
                // make_linear2_args recomputes storage after the legacy BM remap.
                tile.smem_size = std::get<0>(deep_gemm_fp4_common::get_smem_config_fp4(
                    tile.num_stages, bm, tile.block_n, tile.warp_m, tile.warp_n,
                    tile.block_k, n, false, false));
            }
            return {tile};
        }
        const int m_tiles = int(std::ceil((em + sigma) / physical_m));
        // A pair fits inside a wave, but an expert spans several waves
        // with an unpaired M tile. Require a stable predicted tile count.
        if (n % tile.block_n == 0 && group_span * n_tiles < num_sms &&
            int64_t(m_tiles) * n_tiles > num_sms && m_tiles % group_span &&
            em - sigma > (m_tiles - 1) * physical_m) {
            auto ordinary = tile;
            ordinary.block_m = physical_m;
            ordinary.block_k /= 2;
            ordinary.smem_size = std::get<0>(deep_gemm_fp4_common::get_smem_config_fp4(
                ordinary.num_stages, physical_m, ordinary.block_n, ordinary.warp_m,
                ordinary.warp_n, ordinary.block_k, n, false, false));
            ordinary = finalize_fp4_l2_tile(ordinary, n);
            const int occ = estimate_fp4_l2_occupancy(ordinary, topk, hw).occ;
            if (occ > 1 && k % ordinary.block_k == 0)
                return {ordinary};
        }
        return {tile};
    }

    const double blocks = random_l2_m_blocks(em, bm, groups, ranks, topk);
    const double rows = std::min(double(bm), em * groups / blocks);
    // Use the same bounds for every candidate. A shorter schedule must
    // account for both padded work and the byte cost of narrower tiles.
    const auto native = tile;
    const auto resources = estimate_fp4_l2_occupancy(native, topk, hw);
    const int native_occ = resources.occ;
    const auto waves_for = [&](int bn, int occ) {
        return std::ceil(blocks * std::ceil(double(n) / bn) / (num_sms * occ));
    };
    const double native_waves = native_occ ? waves_for(native.block_n, native_occ) : 0;
    // Under distinct TopK routing, discount one standard deviation when
    // estimating how much load per expert can hide a longer prologue.
    const double steady = std::max(0.0, em - sigma);
    const auto cost = [&](const MegaMoEPhaseConfig& c, int occ) {
        const double tasks = blocks * std::ceil(double(n) / c.block_n);
        const double idle = waves_for(c.block_n, occ) * num_sms * occ - tasks;
        const int warps = (bm / c.warp_m) * (c.block_n / c.warp_n);
        // Packed K, full mainloop tiles and BF16 scatter for live rows.
        // MXFP4 uses one scale byte per 32 elements.
        // M890P throughput in bytes and FLOPs per microsecond.
        constexpr double hbm = 2.66e6, tc = 1650e6;
        const double memory = (double(bm + c.block_n) * k * (1.0 + 1.0 / 16) +
                               rows * c.block_n * sizeof(uint16_t)) / hbm;
        const double compute = 4.0 * bm * c.block_n * k / tc;
        // Approximate exposed work by the pipeline fill fraction plus
        // inverse counts of concurrent prefetch slots and issuing warps.
        const double fill = double(c.num_stages - 1) * c.block_k / k;
        const double exposed = (fill + 1.0 / (c.num_stages - 1) + 1.0 / warps) / occ;
        // In the tail, other resident blocks can cover MMA bubbles. Live
        // scatter rows still occupy the store path, even at high occupancy.
        const double idle_weight = std::max(1.0 / occ, rows / bm);
        return (tasks * (1.0 + exposed) + idle * idle_weight) * std::max(memory, compute);
    };

    const auto improves_schedule = [&](const MegaMoEPhaseConfig& c, int occ, int warps) {
        const double waves = waves_for(c.block_n, occ);
        if (waves > native_waves)
            return false;
        if (occ == native_occ && waves == native_waves) {
            // Isolate depth changes. Extra lookahead must save more of
            // the K loop than the additional prologue costs.
            if (c.block_n != native.block_n || c.block_k != native.block_k ||
                c.warp_m != native.warp_m || c.warp_n != native.warp_n ||
                c.num_stages <= native.num_stages)
                return false;
            const double queued = steady / (steady + bm);
            const double depth = std::min(1.0, double(occ * warps * c.block_k) / k);
            const double saved = queued * depth *
                (1.0 / (native.num_stages - 1) - 1.0 / (c.num_stages - 1));
            // When the K loop outlasts the resident warp count, try one
            // more stage for loads spanning an MMA fragment but still
            // likely to fit a single warp along M.
            const bool longer_k = k / c.block_k > occ * warps &&
                c.num_stages == native.num_stages + 1 && steady >= 16 &&
                em + 3 * sigma <= c.warp_m;
            return longer_k || saved > double(c.num_stages - native.num_stages) * c.block_k / k;
        }

        // Include idle slots when comparing scheduled columns. For equal
        // padding prefer fewer K iterations on the longest CTA path.
        const double scheduled = waves * occ * c.block_n;
        const double baseline = native_waves * native_occ * native.block_n;
        if (scheduled == baseline)
            return waves * native.block_k <= native_waves * c.block_k;
        if (scheduled < baseline)
            return true;

        // Extra idle slots are acceptable only if the CTA reduces operand
        // replication without decreasing the number of resident warps.
        // Each M warp repeats B and each N warp repeats the live rows of A.
        const auto replication = [&](const MegaMoEPhaseConfig& t) {
            return bm / t.warp_m + rows / t.warp_n;
        };
        const int native_warps = (bm / native.warp_m) * (native.block_n / native.warp_n);
        return replication(c) < replication(native) && occ * warps >= native_occ * native_warps;
    };

    // Uniform FP4 search domain for ordinary L2. Narrow the grouped tuner
    // domain to vector scatter widths and supported MMA fragments.
    double best = native_occ ? cost(native, native_occ) : std::numeric_limits<double>::infinity();
    const double native_cost = best;
    auto fallback = native;
    double shortest = native_waves / native.block_k;
    for (int bn : {128, 256}) {
        if (n % bn || (bm == 256 && bn == 256))
            continue;
        for (int wm : {32, 64}) for (int wn : {32, 64}) {
            if (bm % wm || bn % wn)
                continue;
            const int warps = bm / wm * (bn / wn);
            const int scatter_rows = bm / wm * 16;
            if (warps < 2 || warps * 32 > hw.max_threads_per_cta || scatter_rows % (2 * warps))
                continue;
            for (int bk : {64, 128}) for (int stages : {2, 3, 4}) {
                if (k % bk || k / bk < stages)
                    continue;
                const auto smem = deep_gemm_fp4_common::get_smem_config_fp4(
                    stages, bm, bn, wm, wn, bk, n, false, false);
                const auto c = finalize_fp4_l2_tile(
                    {num_sms, bm, bn, bk, wm, wn, stages, std::get<0>(smem)}, n);
                const int occ = estimate_fp4_l2_occupancy(c, topk, hw).occ;
                if (!occ || occ < native_occ)
                    continue;
                // A shallower pipeline can release SMEM for another CTA.
                // Require a smaller padded grid and estimate that 95% of
                // experts fit within one warp's M extent under random routing.
                if (resources.smem_occ == native_occ && occ > native_occ &&
                    bn == native.block_n && bk == native.block_k &&
                    wm == native.warp_m && wn == native.warp_n &&
                    stages + 1 == native.num_stages && em + 1.645 * sigma <= wm &&
                    waves_for(bn, occ) * occ < native_waves * native_occ)
                    fallback = c;
                // If nearly every expert fits one 16-row MMA fragment,
                // split N across more CTAs at equal width per CU and
                // unchanged wave count. Keep the K pipeline intact.
                if (bn < native.block_n && bk == native.block_k &&
                    wm == native.warp_m && wn == native.warp_n &&
                    stages == native.num_stages && em + 3 * sigma <= 16 &&
                    occ * bn == native_occ * native.block_n &&
                    waves_for(bn, occ) == native_waves)
                    fallback = c;
                // Preserve K lookahead and require fewer waves. Keep one
                // expert's N tiles within a CU sweep. Under Poisson routing,
                // expect fewer than one empty expert per CU-sized group.
                if (bn == native.block_n && wm == native.warp_m && wn < native.warp_n &&
                    bk < native.block_k && (stages - 1) * bk == (native.num_stages - 1) * native.block_k &&
                    n / bn <= num_sms && occ > native_occ && waves_for(bn, occ) < native_waves &&
                    std::exp(-em) * num_sms < 1.0)
                    fallback = c;
                // Narrow N repeats A loads. Only consider B-dominated tiles
                // with additional residency and no extra padded columns.
                if (bm < bn && bn < native.block_n && wm == native.warp_m && occ > native_occ) {
                    const double waves = waves_for(bn, occ);
                    const double columns = waves * bn * occ;
                    const double baseline = native_waves * native.block_n * native_occ;
                    // Register pressure: keep the fragment, shorten the K path.
                    if (resources.vreg_occ == native_occ && wn == native.warp_n &&
                        columns < baseline && waves / bk < shortest) {
                        fallback = c;
                        shortest = waves / bk;
                    }
                    // SMEM pressure: retain total lookahead per CU. A shallower
                    // CTA pipeline must preserve resident N width and waves.
                    const bool same_depth = stages == native.num_stages && waves <= native_waves + 1;
                    const bool same_lookahead = stages < native.num_stages && waves == native_waves &&
                        bn * occ == native.block_n * native_occ &&
                        occ * (stages - 1) >= native_occ * (native.num_stages - 1);
                    if (resources.smem_occ == native_occ && warps == resources.warps_per_cta &&
                        bk == native.block_k && columns <= baseline && (same_depth || same_lookahead))
                        fallback = c;
                }
                if (native_occ && !improves_schedule(c, occ, warps))
                    continue;
                const double score = cost(c, occ);
                if (score < best) {
                    best = score;
                    tile = c;
                }
            }
        }
    }
    if (best == native_cost)
        tile = fallback;
    // The warp-specialized kernel supports one physical geometry. Compare
    // it only with the same M and N partition and keep the grouped BM intact.
    // Unlike ordinary scatter, its consumers run concurrently with MMA.
    constexpr int wp_bm = 128, wp_bn = 256, wp_bk = 128, wp_stages = 3;
    if (tune_scatter && bm == wp_bm && tile.block_n == wp_bn && n % wp_bn == 0 &&
        k % wp_bk == 0 && k / wp_bk >= wp_stages && ranks > 1) {
        const int wp_smem = std::get<0>(deep_gemm_fp4_common::get_smem_config_fp4(
            wp_stages, bm, wp_bn, 64, 64, wp_bk, n, false, false)) + 3 * 32 * wp_bn * 2;
        // Byte-equivalent overlap estimate: discount one load deviation
        // and the last tile on each CU, whose stores cannot overlap a successor.
        const double tasks = blocks * (n / wp_bn);
        // A CU amortizes store traffic over successive tiles. N tiles of
        // the same expert share a row count, so cap independent samples
        // by the number of local experts.
        const double samples = std::clamp(tasks / num_sms, 1.0, double(groups));
        const double remote = std::max(0.0, rows - sigma / std::sqrt(samples)) * wp_bn * sizeof(uint16_t) *
                              (1.0 - 1.0 / ranks);
        const double hidden = remote * std::max(0.0, tasks - num_sms);
        const double startup = (wp_bk - tile.block_k) * (bm + wp_bn) * (1.0 + 1.0 / 16);
        if (wp_smem <= hw.tsm_per_cu && hidden > startup * tasks)
            return {{num_sms, bm, wp_bn, wp_bk, 64, 64, wp_stages, wp_smem}, true};
    }
    return {tile};
}

static MegaMoEL2Config get_l2_config(
    int expected_m, int n, int k, int groups, int topk, int num_sms, int ranks, int tokens) {
    const auto shape = deep_gemm_fp4_common::select_fp4_block_m(
        expected_m, n, k, groups, num_sms, false, false, 256, 128);
    return select_fp4_l2_tile(shape, n, k, groups, num_sms, ranks, tokens, topk);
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
                               num_tokens, num_topk, activation);
    static thread_local std::map<decltype(key), MegaMoEConfig> cache;
    if (const auto found = cache.find(key); found != cache.end())
        return found->second;

    const auto tuning = tuning_config(
        {Precision::W4A4, num_ranks, num_ranks * num_experts_per_rank, num_topk,
         hidden, intermediate_hidden, num_tokens, gated_activation_name(activation)});
    MegaMoEConfig config{
        get_l1_config(expected_m * num_experts_per_rank,
            intermediate_hidden * 2, hidden / 2, num_experts_per_rank,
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
    if (const int pull = tuning.gemm1.pull_ctas.value_or(0); pull > 0 && pull < num_sms)
        config.l1.copy_blocks = pull;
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
        2 * scatter_rows * down.block_n * int(sizeof(float)));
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
