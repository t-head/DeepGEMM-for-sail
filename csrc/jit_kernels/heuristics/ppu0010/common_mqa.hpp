#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "../../../utils/exception.hpp"
#include "../../../utils/math.hpp"
#include "../../../utils/utils.hpp"
#include <deep_gemm/impls/mqa_logits_types.cuh>

using namespace deep_gemm;
namespace deep_gemm_mqa_common {

enum class MqaLogitsSchedule {
    PersistentQ,
    OutputTiles,
    QKVTiles,
    QKVGrid,
};

// Tile / stage selection for the non-paged MQA logits kernel
struct MqaLogitsConfig {
    int block_q, block_qh, block_kv;
    int warp_qh, warp_kv;
    int num_q_stages, num_kv_stages;
    // FP4 groups M blocks with positive G; FP8 retains its output-specific default.
    int m_block_group = 0;
    bool q_owner_epilogue = false;
    bool balance_output_tiles = false;
    bool wide_dsa = false;
    // KV tasks per Q block for OutputTiles, or the target Y dimension for QKVTiles.
    int kv_partitions = 1;
    MqaLogitsSchedule schedule = MqaLogitsSchedule::PersistentQ;
};

// Logits row stride must be 1024-byte aligned
static int get_logits_stride_alignment(torch::ScalarType logits_dtype) {
    return 1024 / (logits_dtype == torch::kFloat32 ? 4 : 2);
}

// `stride_k` is `uint32_t` when `q_idx * stride_k` still fits in 32 bits, otherwise `uint64_t`.
// Chosen on the host and forwarded as a JIT template key.
static std::string select_stride_k_type(int aligned_seq_len, int aligned_seq_len_kv) {
    DG_HOST_ASSERT(aligned_seq_len_kv < (1LL << 31));
    const auto& product = static_cast<int64_t>(aligned_seq_len) * aligned_seq_len_kv;
    return product < (1LL << 32) ? "uint32_t" : "uint64_t";
}

// Dynamic shared memory of the non-paged kernel, mirroring `PPU0010_MqaLogits::SharedStorage` (and
// `PPU0015_MqaLogitsFP4::SharedStorage` when `is_fp4`):
//   smem_k / smem_q (values) + smem_k_scales + [smem_q_sf, FP4 only] + smem_weight
// Both flavours store 4 bytes per KV row scale (`float` vs packed `uint32_t` e8m0); FP4 adds a
// per-Q-row scale on top.
// The host supplies this size at launch time. The generated code carries a `static_assert`
// against `SharedStorageSize`, so a mismatch fails at compile time.
static int get_smem_config(const MqaLogitsConfig& config, int head_dim, int qk_element_size,
                           int weights_element_size, bool is_fp4) {
    const int smem_k = config.block_kv * head_dim * config.num_kv_stages * qk_element_size;
    const int smem_q = config.block_qh * head_dim * config.num_q_stages * qk_element_size;
    const int smem_k_scales = config.block_kv * config.num_kv_stages * 4;
    const int smem_q_sf = is_fp4 ? config.block_qh * config.num_q_stages * 4 : 0;
    const int smem_weight = config.block_qh * config.num_q_stages * weights_element_size;
    return smem_k + smem_q + smem_k_scales + smem_q_sf + smem_weight;
}

// Mirrors `MaxThreadsPerBlock = size(TiledMma{})`
static int get_num_threads(const MqaLogitsConfig& config) {
    return (config.block_qh / config.warp_qh) * (config.block_kv / config.warp_kv) * 32;
}

static dim3 get_mqa_logits_grid(
        const MqaLogitsConfig& config, uint64_t seq_len_q, uint64_t seq_len_k, uint64_t capacity) {
    DG_HOST_ASSERT(capacity > 0);
    if (config.schedule == MqaLogitsSchedule::PersistentQ)
        return {static_cast<unsigned>(capacity), 1};
    const uint64_t q_blocks = ceil_div(seq_len_q, static_cast<uint64_t>(config.block_q));
    if (config.schedule == MqaLogitsSchedule::OutputTiles) {
        const uint64_t tasks = q_blocks * config.kv_partitions;
        // Preserve a valid launch for the existing empty-Q AVG path.
        return {static_cast<unsigned>(std::min(capacity, std::max(uint64_t{1}, tasks))), 1};
    }
    if (config.schedule == MqaLogitsSchedule::QKVGrid) {
        const uint64_t q_grid = std::max(uint64_t{1}, q_blocks);
        const uint64_t key_tiles = std::max(uint64_t{1}, ceil_div(seq_len_k, static_cast<uint64_t>(config.block_kv)));
        const uint64_t max_splits = std::min<uint64_t>(
            32, std::max<uint64_t>(1, std::min(key_tiles, static_cast<uint64_t>(config.kv_partitions) / 8)));
        uint64_t best_splits = 1;
        // Two single-ring CTAs can share one KV split on irregular Q spans.
        const uint64_t rings = config.wide_dsa && config.block_kv == config.warp_kv ? 2 : 1;
        const uint64_t resident = capacity;
        capacity = ceil_div(capacity, rings);
        // A CU budget limits the grid, not physical CTA placement. Use
        // uniform KV splits when logical waves differ from resident waves.
        const bool balance_tail = config.wide_dsa && config.balance_output_tiles && q_grid >= capacity &&
                                  key_tiles <= static_cast<uint64_t>(config.kv_partitions) && get_num_sms() == get_sm_count();
        // Charge the KV pipeline startup once per split.
        const double cta_cost = 4.0 + (balance_tail ? config.num_kv_stages : 0);
        uint64_t best_waves = 0;
        double best_cost = 1e30;
        for (uint64_t s = 1; s <= max_splits; ++s) {
            const uint64_t waves = ceil_div(q_grid * s, capacity);
            const double cost = static_cast<double>(waves) * (static_cast<double>(config.kv_partitions) / s + cta_cost);
            if (cost < best_cost) {
                best_cost = cost;
                best_splits = s;
            }
        }
        // On M890P the 32-split cap leaves a 78-CTA wave underfilled for
        // one or two Q blocks. At ~64K keys, allow up to one wave while
        // keeping at least eight KV tiles per split.
        if (config.wide_dsa && q_grid <= 2 && config.kv_partitions >= 512 && capacity >= q_grid) {
            best_splits = std::min<uint64_t>(capacity / q_grid, config.kv_partitions / 8);
        }
        if (balance_tail) {
            const uint64_t full = q_grid / capacity;
            const uint64_t tail = q_grid % capacity;
            const uint64_t tiles = config.kv_partitions;
            if (!tail) return {static_cast<unsigned>(q_grid * rings), 1};
            // Keep uniform slices for a partial Q tile following one full
            // wave. Account for the longest slice over every candidate wave.
            const bool uniform_tail = full == 1 && seq_len_q % config.block_q != 0;
            for (uint64_t extra = 1; extra <= max_splits && full + extra <= 65535; ++extra) {
                const uint64_t pieces = extra * capacity / tail;
                // With complementary slices the second wave fills the gaps in
                // the first. Additional waves cannot reduce that work.
                const bool pair = !uniform_tail && extra == 2;
                const auto span = pair ? ceil_div(tiles * tail, capacity) : extra * ceil_div(tiles, pieces);
                const double cost = full * (tiles + cta_cost) + span + extra * cta_cost;
                if (cost < best_cost) {
                    best_cost = cost;
                    best_waves = full + extra;
                }
                if (pair || pieces >= max_splits) break;
            }
            if (best_waves)
                return {static_cast<unsigned>(capacity * rings), static_cast<unsigned>(best_waves)};
        }
        // Pack the residual Q wave only if its KV slices fill the grid exactly.
        // Z lets skewed requests keep the same uniform partition at replay.
        if (rings > 1 && q_blocks > resident && seq_len_q % config.block_q == 0 &&
            (q_blocks % resident) * rings * best_splits == resident && ceil_div(q_blocks, resident) <= 65535)
            return dim3(resident, ceil_div(q_blocks, resident), rings * best_splits);
        return dim3(q_grid * rings, best_splits);
    }
    const uint64_t q_workers = std::min(capacity, std::max(uint64_t{1}, q_blocks));
    const uint64_t key_tiles = ceil_div(seq_len_k, static_cast<uint64_t>(config.block_kv));
    // Round the target grid to the nearest resident wave to avoid a sparse last wave.
    // Use at least one wave when there are fewer Q blocks than resident CTAs.
    const uint64_t waves = (q_workers * config.kv_partitions + capacity / 2) / capacity;
    const uint64_t wanted = std::max(ceil_div(capacity, q_workers), waves * capacity / q_workers);
    const uint64_t kv_splits = std::min(std::max(uint64_t{1}, key_tiles), wanted);
    return {static_cast<unsigned>(q_workers), static_cast<unsigned>(kv_splits)};
}

// ============================ Paged =============================

// Pipeline stages, KV splitting, warp shape and occupancy selected for paged MQA.
struct PagedTile {
    int stage_q, stage_k, split_kv, warp_kv;
    bool split_mblock;
    int tb_per_cu;
    bool direct_k_scale = false;
    // Preserve latency hiding when packing independent KV tiles.
    int min_kv_stages = 1;
};

struct PagedMqaConfig {
    PagedTile tile;
    int next_n, query_tiles, mma_heads;
    bool grouped, packed_fp8_queries;
    int primary_workers;
    bool tune_windows = false;
    int prefetch_max_q_span = 0;
    int singleton_workers = 0;
    int compact_workers = 0;
    bool unroll_kv = false;
    bool cache_second_q = false;

    int block_n() const { return query_tiles * mma_heads; }
};

struct PagedMetadataConfig {
    PagedMqaConfig mqa;
    int num_workers, num_threads, smem_size;
    bool sample_windows = false;
};

// Fixed M890 FP4 DSA grouped plan, resolved on the host and passed to JIT kernels.
// Query capacity is independent of the number of valid rows in a request.
struct FP4PagedVarlenConfig {
    static constexpr int kSingleQWorkers = 6;

    static constexpr uint32_t kQueryHeadRows = 128;
    static constexpr uint32_t kBlockKV = 64;
    static constexpr uint32_t kWarpKV = 64;
    static constexpr uint32_t kMathWarps = 8;
    static constexpr uint32_t kQStages = 2;
    static constexpr uint32_t kKVSlots = 4;
    static constexpr bool kSplitMBlock = true;

    // Keep eight math warps per CTA for both supported head counts: H32
    // uses split128, H64 split256. The default tiles fit five/three
    // resident blocks respectively. Single-page H32 tiles use four warps.
    static constexpr uint32_t split_kv(uint32_t num_heads) {
        return kMathWarps * kWarpKV * num_heads / kQueryHeadRows;
    }
    static constexpr uint32_t blocks_per_cu(uint32_t num_heads) {
        return num_heads == 32 ? 5 : 3;
    }

    // Work scales with valid queries. Packed singletons need a bandwidth
    // floor because they hide less KV latency than multi-query blocks.
    static constexpr uint32_t kSingletonCostMultiplier = 2;
};

static PagedTile get_fp4_varlen_tile(bool tune_h32, int num_heads, int page_kv, int rows) {
    using Config = FP4PagedVarlenConfig;
    // The builder and scorer must agree on the primary grid and split size.
    if (tune_h32) {
        // A single Q tile needs finer KV splits. One math group per CTA
        // leaves space for six resident two-Q, four-KV pipelines.
        if (page_kv == Config::kBlockKV && rows <= static_cast<int>(Config::kQueryHeadRows) / num_heads)
            return {Config::kQStages, Config::kKVSlots, page_kv, Config::kWarpKV, Config::kSplitMBlock, Config::kSingleQWorkers};
        // The P128 single-stage plan is calibrated for power-of-two VERIFY
        // grids from 8 to 1024 four-row requests. Six workers leave room
        // for two in-flight pairs of KV pages.
        // A singleton needs both pages per step to fill the math warps.
        // Keep two Q stages elsewhere so adjacent Q blocks can share KV.
        if (page_kv == 128 && rows >= 32 && rows <= 4096 && (rows & (rows - 1)) == 0)
            return {1, 4, 128, Config::kWarpKV, Config::kSplitMBlock, 6};
    }
    return {Config::kQStages, Config::kKVSlots, static_cast<int>(Config::split_kv(num_heads)), Config::kWarpKV,
            Config::kSplitMBlock, static_cast<int>(Config::blocks_per_cu(num_heads))};
}

struct FP8PagedVarlenConfig {
    // Q/pipeline startup cost, measured in packed KV iterations.
    static constexpr int kSingletonSetupSteps = 2;
    // Measured crossover: shorter KV cannot amortize the pending FP32 fragment.
    static constexpr int kPipelinedEpilogueMinContext = 32768;

    static bool pipeline_epilogue(int context, int heads, int mma_heads) {
        return context >= kPipelinedEpilogueMinContext and heads == mma_heads;
    }

    static int query_capacity(torch::ScalarType dtype, int heads) {
        if (get_ppu_arch() != AC_PPU0015 or dtype != torch::kFloat8_e4m3fn)
            return 0;
        // Calibrated capacities share the same scheduler and compute kernel.
        // Wider groups for H64 regress singleton latency.
        switch (heads) {
            case 8: return 6;
            case 32: return 5;
            case 64: return 1;
            default: return 0;
        }
    }
};

// Dynamic shared memory of the paged kernel, mirroring `PPU0010_PagedMqaLogits::SharedStorage`.
// NOTES: the M extent is `split_kv` (all math warp groups), not `block_kv` -- verified against
// `SharedStorageSize`, and the generated code carries a `static_assert` to keep it honest.
static int get_paged_smem_config(const PagedTile& tile, int block_n, int num_heads, int head_dim,
                                 int qk_element_size, int weights_element_size, bool is_fp4, bool grouped = false) {
    const int block_m = tile.split_kv;
    const int smem_q = block_n * head_dim * tile.stage_q * qk_element_size;
    const int smem_k = block_m * head_dim * tile.stage_k * qk_element_size;
    const int smem_k_scale = block_m * tile.stage_k * 4;
    // Grouped FP4 caches only Q stage 0 scales.
    const int smem_q_scale = is_fp4 ? block_n * (grouped ? 1 : tile.stage_q) * 4 : 0;
    // Match kDirectGroupedWeights. H32 and H64 both use 128 query/head rows.
    const int smem_weight = is_fp4 && grouped && num_heads == 32 && tile.stage_q == 1
        ? 16 : block_n * tile.stage_q * weights_element_size;
    return smem_q + smem_k + smem_k_scale + smem_q_scale + smem_weight;
}

// Mirrors MaxThreadsPerBlock on device.
static int get_paged_num_threads(int query_tiles, int split_kv, int warp_kv) {
    return query_tiles * (split_kv / warp_kv) * 32;
}

static int get_paged_vreg_hint(int warp_kv, int mma_heads, int head_dim, int datasize,
                               bool is_fp4, bool grouped_fp8 = false) {
    const int k_blocks = head_dim * datasize / 32;
    const int mma_n = mma_heads / 16, mma_m = warp_kv / 16;
    // Grouped FP8's measured address/epilogue overhead is eight registers lower.
    const int vreg = 18 - (grouped_fp8 ? 8 : 0) + 4 * mma_n + 8 * mma_m * mma_n +
                     4 * mma_m * k_blocks + 4 * mma_n * k_blocks + (is_fp4 ? 2 : 0);
    return ceil_div(vreg, 8) * 8;
}

static int get_paged_tb_hint(int num_threads, int vreg, int smem) {
    const int warps_per_we = std::min(512 / vreg, 8);
    return std::min(8 * warps_per_we / (num_threads / 32), 262144 / smem);
}

static int get_grouped_fp8_tb_hint(const PagedTile& tile, int query_tiles, int mma_heads,
                                  int head_dim, int weights_size = sizeof(float)) {
    const int smem = get_paged_smem_config(tile, query_tiles * mma_heads, mma_heads, head_dim, 1, weights_size, false, true);
    const int threads = get_paged_num_threads(query_tiles, tile.split_kv, tile.warp_kv);
    const int vreg = get_paged_vreg_hint(tile.warp_kv, mma_heads, head_dim, 1, false, true);
    const int tb_per_cu = get_paged_tb_hint(threads, vreg, smem);
    DG_HOST_ASSERT(tb_per_cu > 0);
    return std::min(8, tb_per_cu);
}

// 810E INT8 AVG packs H4/H8 queries into 16-column warp tiles.
// Metadata and compute use this same plan; three KV stages hide page loads.
static PagedTile get_int8_avg_paged_tile() {
    return {2, 3, 256, 64, false, 2};
}

// Paged tile lookup with resource-based search for unlisted shapes.
static PagedTile get_paged_mqa_logits_tile(int query_tiles, int mma_heads, int head_dim, int datasize, bool is_fp4) {
    // Preserve the existing FP32 resource estimate for BF16 weights/logits.
    constexpr int weights_size = 4;

    const auto& search_tile = [&]() {
        std::vector<PagedTile> tile_list;
        for (int split_kv : {64, 128, 256}) {
            for (int warp_kv : {16, 32, 64}) {
                const int num_threads = get_paged_num_threads(query_tiles, split_kv, warp_kv);
                if (num_threads < 128)
                    continue;
                if (split_kv / warp_kv > 4 and num_threads != 512)
                    continue;
                constexpr int stage_k = 3;
                for (bool split_mblock : {false, true}) {
                    if (split_mblock and not(is_fp4 and warp_kv >= 32))
                        continue;
                    const int vreg = get_paged_vreg_hint(split_mblock ? 16 : warp_kv, mma_heads, head_dim, datasize, is_fp4);
                    // Compare stage_q=1 and stage_q=2, pick one based on tb_per_sm
                    std::vector<std::pair<int, int>> candidates;
                    for (int stage_q : {1, 2}) {
                        // warp-interleave does not support stage_q = 1
                        if (num_threads == 512 and stage_q == 1)
                            continue;
                        const PagedTile tile{stage_q, stage_k, split_kv, warp_kv, split_mblock, 0};
                        const int smem = get_paged_smem_config(tile, query_tiles * mma_heads, mma_heads, head_dim,
                                                               datasize, weights_size, is_fp4);
                        const int tb_per_sm = get_paged_tb_hint(num_threads, vreg, smem);
                        if (tb_per_sm == 0)
                            continue;
                        candidates.emplace_back(stage_q, tb_per_sm);
                    }
                    if (candidates.empty())
                        continue;
                    const auto& pick = candidates.size() == 1 or candidates[0].second > candidates[1].second
                                           ? candidates[0]
                                           : candidates[1];
                    tile_list.push_back({pick.first, stage_k, split_kv, warp_kv, split_mblock, pick.second});
                }
            }
        }
        DG_HOST_ASSERT(not tile_list.empty());
        // Prefer more blocks per CU, then more Q stages, then unsplit M blocks.
        // std::max_element retains the first candidate when the keys tie.
        const auto& key = [](const PagedTile& t) {
            return std::make_tuple(t.tb_per_cu, t.stage_q, 1 - static_cast<int>(t.split_mblock));
        };
        return *std::max_element(tile_list.begin(), tile_list.end(),
                                 [&](const PagedTile& a, const PagedTile& b) { return key(a) < key(b); });
    };

    static const std::map<std::tuple<int, int, int, int>, PagedTile> tile_map = {
        // next_n = 1 tiles
        {{1, 1, 32, 64}, {2, 3, 256, 64, false, 4}},
        {{1, 1, 64, 64}, {2, 3, 256, 64, false, 4}},
        {{1, 1, 32, 128}, {1, 3, 64, 16, false, 8}},
        {{1, 1, 64, 128}, {2, 3, 64, 16, false, 6}},
        // AVG tiles use 16 MMA columns and ceil(next_n / 4) query groups.
        // FP4 D128 is packed into 64 bytes; FP8 D128 uses 128 bytes.
        {{1, 1, 16, 64}, {2, 3, 256, 64, false, 4}},
        {{1, 2, 16, 64}, {2, 3, 256, 64, false, 4}},
        {{1, 1, 16, 128}, {1, 3, 128, 32, false, 4}},
        {{1, 2, 16, 128}, {1, 3, 128, 32, false, 4}},
    };
    const auto& it = tile_map.find({datasize, query_tiles, mma_heads, head_dim});
    if (it != tile_map.end())
        return it->second;
    return search_tile();
}

// Preserve thread count while distributing one query over finer KV warps.
static PagedTile get_paged_mqa_narrow_tile(PagedTile tile) {
    const int factor = std::max(1, std::min(tile.split_kv / 64, tile.warp_kv / 16));
    tile.split_kv /= factor;
    tile.warp_kv /= factor;
    return tile;
}

static PagedMqaConfig get_paged_mqa_config(int next_n, int page_kv, int num_heads, int head_dim, torch::ScalarType qk_dtype,
                                          bool is_fp4, bool has_indices, int query_rows, int num_sms,
                                          int64_t pool_pages = 0, int64_t table_entries = 0, int max_context_len = 0) {
    DG_HOST_ASSERT(page_kv == 16 or page_kv == 32 or (page_kv > 0 and page_kv % 64 == 0));
    TORCH_CHECK(page_kv != 16 or (num_heads == 4 and qk_dtype == torch::kFloat8_e4m3fn) or
                (is_fp4 and (num_heads == 4 or num_heads == 8)),
                "page_kv=16 requires M890 FP8 AVG (4 heads) or MXFP4 AVG (4 or 8 heads)");
    const int mma_heads = std::max(16, num_heads);
    const int queries_per_warp = mma_heads / num_heads;
    const bool packed_fp8_queries = qk_dtype == torch::kFloat8_e4m3fn and queries_per_warp == 2;
    const int fp8_capacity = FP8PagedVarlenConfig::query_capacity(qk_dtype, num_heads);
    const bool grouped = has_indices and ((is_fp4 and num_heads >= 32) or fp8_capacity != 0);
    if (grouped and not is_fp4) {
        next_n = fp8_capacity;
        const int query_tiles = ceil_div(next_n, queries_per_warp);
        const int warp_kv = std::min(32, 1024 / mma_heads);
        // Each grouped task loads Q once. Reserve one KV slot per singleton
        // lane, or three complete stages when two query tiles share a KV load.
        const int kv_slots = std::max(query_tiles, 3 * (query_tiles / 2));
        // A single independent query retains the existing bandwidth-oriented tile.
        PagedTile tile = query_tiles == 1 and queries_per_warp == 1
            ? get_paged_mqa_logits_tile(query_tiles, mma_heads, head_dim, 1, false)
            : PagedTile{1, kv_slots, 64, warp_kv, false, 0,
                        queries_per_warp > 1 and page_kv >= 64, queries_per_warp > 1 ? 3 : 1};
        tile.tb_per_cu = get_grouped_fp8_tb_hint(tile, query_tiles, mma_heads, head_dim);
        if (query_tiles == 1 and queries_per_warp == 1) {
            const auto narrow = get_paged_mqa_narrow_tile(tile);
            tile.tb_per_cu = std::max(tile.tb_per_cu, get_grouped_fp8_tb_hint(narrow, query_tiles, mma_heads, head_dim));
        }
        PagedMqaConfig config{tile, next_n, query_tiles, mma_heads, grouped, packed_fp8_queries, num_sms * tile.tb_per_cu};
        // Reserve a separate singleton plan only when Q can fill two grouped waves.
        // Both plans must count work in the same KV units.
        if (queries_per_warp == 1 && query_tiles > 1 && query_rows >= 2 * num_sms * tile.tb_per_cu) {
            const auto single = get_paged_mqa_logits_tile(1, mma_heads, head_dim, 1, false);
            if (single.split_kv == tile.split_kv)
                config.singleton_workers = num_sms * single.tb_per_cu;
        }
        return config;
    }
    if (grouped)
        next_n = FP4PagedVarlenConfig::kQueryHeadRows / num_heads;
    // H4/H8 pack multiple queries into a 16-column MMA tile.
    const int query_tiles = ceil_div(next_n, mma_heads / num_heads);
    PagedTile tile;
    // Grouped FP8 returned above. Keep two Q stages for grouped FP4
    // when the scheduling budget is smaller than the device.
    const bool tune_h32 = grouped && num_heads == 32 && num_sms == get_sm_count();
    if (grouped) {
        tile = get_fp4_varlen_tile(tune_h32, num_heads, page_kv, query_rows);
    } else if (not is_fp4 and qk_dtype == torch::kInt8 and num_heads <= 8) {
        tile = get_int8_avg_paged_tile();
    } else if (packed_fp8_queries or (is_fp4 and queries_per_warp == 2)) {
        DG_HOST_ASSERT(query_tiles >= 1 and query_tiles <= 3);
        // FP8 uses direct scale loads for three query pairs on pages of 64+ keys.
        tile = is_fp4 ? PagedTile{2, 3, 256, 64, false, query_tiles <= 2 ? 4 : 3}
                      : PagedTile{1, 3, 64, 32, false, 8, query_tiles == 3 and page_kv >= 64, 3};
    } else {
        tile = get_paged_mqa_logits_tile(query_tiles, mma_heads, head_dim, c10::elementSize(qk_dtype), is_fp4);
    }
    PagedMqaConfig config{tile, next_n, query_tiles, mma_heads, grouped, packed_fp8_queries, num_sms * tile.tb_per_cu};
    using Plan = FP4PagedVarlenConfig;
    if (tune_h32 && page_kv == Plan::kBlockKV && tile.split_kv == 2 * page_kv) {
        config.compact_workers = num_sms * Plan::kSingleQWorkers;
        // Bound the addressable work by the logical table and output width.
        // Allocated KV pages include unrelated requests and unused capacity.
        const int64_t pages = ceil_div(int64_t(max_context_len), int64_t(page_kv));
        const int64_t entries = std::min(table_entries, pages * query_rows);
        const int pages_per_rotation = tile.stage_k * (tile.split_kv / page_kv);
        // A padded table covering the output range has no information
        // about page sharing.
        const bool full_width = entries == pages * query_rows;
        const int rotation = config.primary_workers * query_tiles * pages_per_rotation;
        const bool full_grid = query_rows > config.compact_workers * query_tiles;
        const int64_t window = int64_t(query_rows) * pages_per_rotation * tile.stage_q;
        const bool long_stream = entries > window * tile.stage_k;
        // Once a full grid can stream both Q stages, favor the sixth CTA
        // up to one Q tile per physical page. Longer streams favor KV reuse.
        const int rows_per_page = full_grid && entries >= window && !long_stream ? query_tiles : tile.stage_q;
        // A single two-block window fits in shared memory. For short
        // streams, use the sixth CTA only after every worker has a row.
        const bool enough_rows = query_rows > (long_stream ? tile.stage_q * query_tiles
                                                          : config.compact_workers);
        const bool bandwidth_bound = entries >= rotation * (full_grid ? 1 : tile.stage_q);
        // Packed starts reserve all ones. Amortize staging the extra
        // register fragment over a full set of KV rotations.
        // On a short grid, both Q stages can reuse a long stream.
        // A pool too small for independent rows favors reuse earlier.
        const bool low_reuse = rows_per_page * pool_pages >= entries;
        const bool compact = full_width ? full_grid || pages * (low_reuse ? 1 : tile.stage_q) < rotation
                                        : low_reuse;
        // One extra row fits alongside a register-resident query tile.
        // A narrow table also permits independent tiles with little KV reuse.
        const bool register_window = query_rows <= tile.stage_q * query_tiles && entries >= query_rows * rotation &&
                                     (full_width ? query_rows == query_tiles + 1 : compact);
        if (max_context_len <= UINT16_MAX * tile.split_kv &&
            (register_window || (enough_rows && bandwidth_bound && compact))) {
            config.tile.stage_q = 1;
            config.tile.tb_per_cu = Plan::kSingleQWorkers;
            // Short tables can overestimate reuse. Count pages instead
            // of splits to amortize the extra Q registers over more work.
            const int cache_threshold = rotation * (full_width ? tile.stage_k : pages_per_rotation);
            config.cache_second_q = register_window || (long_stream && entries >= cache_threshold);
        } else {
            config.unroll_kv = entries >= pages_per_rotation * rotation || (full_width && long_stream);
        }
    }
    if (tune_h32 && page_kv == Plan::kBlockKV && query_rows <= query_tiles && query_rows > query_tiles / 2) {
        // A single Q tile can trade its spare Q stage for paired KV loads
        // once each warp can cover the prologue and one more iteration.
        const int64_t pages = std::min(table_entries / query_rows, ceil_div(int64_t(max_context_len), int64_t(page_kv)));
        if (pages >= config.primary_workers * query_tiles * (tile.stage_k + 1)) {
            config.tile.split_kv = 2 * page_kv;
            config.tile.stage_q = 1;
        }
    }
    if (tune_h32 && page_kv == 128) {
        const int workers = num_sms * tile.tb_per_cu;
        if (tile.stage_q == 1) {
            if (query_rows > workers)
                config.prefetch_max_q_span = next_n;
        } else if (query_rows > 16) {
            config.tune_windows = true;
            // Only the scorer knows allocation sizes. These hints never affect the schedule.
            // Small grids need page reuse. Full tiles amortize prefetch only on large pools.
            constexpr int64_t kMinPoolPages = 32 * 1024;
            constexpr int kFullSpanPagesPerWorker = 2048;
            const int64_t tile_pages = next_n * pool_pages;
            const bool reuse = tile_pages <= table_entries && table_entries <= 2 * tile_pages;
            if (pool_pages >= kMinPoolPages && (query_rows > 128 || reuse || pool_pages >= 8 * kMinPoolPages))
                config.prefetch_max_q_span = pool_pages >= workers * kFullSpanPagesPerWorker ? next_n : next_n / 2;
        }
    }
    return config;
}

// Use independent Q workers when short KV cannot amortize grouped startup.
// Keep the measured two-wave crossover independent of Q buffering depth.
static PagedMqaConfig get_paged_mqa_compute_config(const PagedMqaConfig& config,
        int page, int heads, int dim, torch::ScalarType dtype, bool is_fp4,
        int max_context, int queries, int sms) {
    if (!config.grouped || is_fp4 || config.next_n == 1 || config.mma_heads != heads)
        return config;
    const auto single = get_paged_mqa_config(1, page, heads, dim, dtype, false, false, queries, sms);
    if (queries >= sms * single.tile.tb_per_cu &&
        max_context <= 2 * config.tile.split_kv * config.query_tiles)
        return single;
    return config;
}

// Prefer page-sized math groups when the warp tile fits.
static int get_paged_mqa_block_kv(const PagedTile& tile, int page_kv, int block_kv) {
    return std::max(tile.warp_kv, std::min(page_kv, block_kv));
}

// Metadata reserves the finer tile's capacity; execution may coalesce workers.
static PagedTile get_paged_mqa_compute_tile(const PagedMqaConfig& config, int head_dim,
                                            int max_context_len, int weights_size, bool is_fp4, int batch_size, int num_sms) {
    auto tile = config.tile;
    if (not config.grouped or is_fp4 or config.next_n != 1)
        return tile;
    const auto narrow = get_paged_mqa_narrow_tile(tile);
    // Amortize the finer mainloop only when it removes substantial KV padding.
    if (max_context_len <= narrow.split_kv or
        (batch_size >= 2 * num_sms * tile.tb_per_cu and max_context_len <= tile.split_kv * tile.stage_k and
         align(max_context_len, tile.split_kv) - align(max_context_len, narrow.split_kv) >= tile.split_kv / 2))
        tile = narrow;
    tile.tb_per_cu = get_grouped_fp8_tb_hint(tile, config.query_tiles, config.mma_heads, head_dim, weights_size);
    return tile;
}

static PagedMetadataConfig get_paged_mqa_logits_metadata_config(
        int next_n, int page_kv, int num_heads, int head_dim, torch::ScalarType qk_dtype, int batch_size, int num_sms,
        bool is_fp4, bool has_indices) {
    const auto config = get_paged_mqa_config(
        next_n, page_kv, num_heads, head_dim, qk_dtype, is_fp4, has_indices, batch_size, num_sms);
    const int workers = config.primary_workers;
    if (config.grouped and is_fp4) {
        // The wider CTA pays off only when it saves a scan iteration.
        const bool wide = config.compact_workers || (config.next_n == 4 && page_kv == 128 && batch_size > 256);
        return {config, workers, wide ? 512 : 256, 0, config.tune_windows && batch_size > 128};
    }
    if (config.grouped) {
        // Cover one scan tile without reducing the CTA width for larger batches.
        const int scan_rows = std::min(batch_size, 1024);
        return {config, workers, align(std::min(1024, std::max({256, workers + 1, scan_rows})), 32), 0};
    }
    int threads = std::min(batch_size, 1024);
    if (config.packed_fp8_queries or (num_heads == 4 and qk_dtype == torch::kFloat8_e4m3fn))
        // Let small batches emit worker_count+1 boundaries in parallel.
        threads = align(std::min(1024, std::max(batch_size, workers + 1)), 32);
    return {config, workers, threads, batch_size * 4};
}

static uint32_t get_paged_mqa_metadata_scratch_rows(uint32_t queries, uint32_t threads,
                                                   uint64_t shared_limit) {
    const uint32_t rows = align(queries, threads);
    const uint64_t bytes = uint64_t(rows) * 6 * sizeof(uint32_t)
        + threads / 32 * sizeof(uint64_t);
    return bytes <= shared_limit ? rows : 0;
}

// Resident Q capacity before optional KV balancing. The resident-CTA count is
// a measured per-CU hint from the FP4 backend calibration, not a live occupancy
// query or tensor-utilization estimate. Recheck it when kernel resources change.
static int get_mqa_q_rows_per_wave(int block_q, int num_sms, int resident_ctas_per_cu) {
    return block_q * num_sms * resident_ctas_per_cu;
}

// Prefer more Q workers once Q32 exceeds its calibrated resident capacity.
// Medium KV uses the same Q16 tile through Q4096.
static bool prefer_fp4_avg_short_kv_tile(int seq_len_q, int seq_len_k,
                                        int num_sms, bool is_compressed) {
    if (is_compressed
        or seq_len_q <= std::max(2048, get_mqa_q_rows_per_wave(32, num_sms, 2)))
        return false;
    return seq_len_k < 2048 or (seq_len_q <= 4096 and seq_len_k <= 4096);
}

// Five geometry/stage candidates for BF16 FP4 AVG. Select G separately.
static MqaLogitsConfig select_fp4_avg_tile(int seq_len_q, int seq_len_k,
                                         int num_sms, bool is_compressed) {
    // H4, WARP_QH=16 and one Q stage are shared by all candidates.
    constexpr auto make_tile = [](int block_q, int block_kv, int warp_kv, int kv_stages) {
        return MqaLogitsConfig{block_q, block_q * 4, block_kv, 16, warp_kv, 1, kv_stages};
    };
    static constexpr auto tile_q16_kv128 = make_tile(16, 128, 64, 3);
    static constexpr auto tile_q16_kv256 = make_tile(16, 256, 64, 4);
    static constexpr auto tile_q16_kv512 = make_tile(16, 512, 128, 4);
    static constexpr auto tile_q32_kv128_s3 = make_tile(32, 128, 64, 3);
    static constexpr auto tile_q32_kv128_s4 = make_tile(32, 128, 64, 4);

    if (seq_len_k < 1024
        or prefer_fp4_avg_short_kv_tile(seq_len_q, seq_len_k, num_sms, is_compressed))
        return tile_q16_kv128;
    // KV is the total length, not compressed row capacity: a CTA processes
    // the union of Q windows. On 39 CUs these capacities are 624/1248/2496 Qs.
    if (seq_len_q <= get_mqa_q_rows_per_wave(tile_q16_kv512.block_q, num_sms, 1))
        return tile_q16_kv512;
    // Compressed output stays with BQ16: measured BQ32 variants use local storage.
    if (is_compressed or seq_len_q <= get_mqa_q_rows_per_wave(tile_q16_kv256.block_q, num_sms, 2))
        return tile_q16_kv256;
    // S4 avoids the QRow register increase measured with S3 at larger Q.
    return seq_len_q <= get_mqa_q_rows_per_wave(tile_q32_kv128_s3.block_q, num_sms, 2)
        ? tile_q32_kv128_s3 : tile_q32_kv128_s4;
}

// Group a full or half warp's M blocks; 16 mirrors PPU0015_MqaLogitsFP4::InstM.
static int get_fp4_avg_m_block_group(int seq_len_q, int num_sms,
                                     bool is_compressed, const MqaLogitsConfig& config) {
    const int m_blocks = config.warp_kv / 16;
    if (is_compressed and config.block_kv >= 256) {
        // Full grouping measured two CTAs/CU; G2 measured three. After two
        // full-group Q waves, prefer G2's lower register pressure.
        const int full_group_q_wave = get_mqa_q_rows_per_wave(config.block_q, num_sms, 2);
        return seq_len_q > 2 * full_group_q_wave ? m_blocks / 2 : m_blocks;
    }
    if ((config.block_q == 16 and config.num_kv_stages == 3)
        or (config.block_q == 32 and config.num_kv_stages == 4))
        return m_blocks / 2;
    return m_blocks;
}

// FP8 AVG uses a fixed tile.
static MqaLogitsConfig get_fp8_avg_configs(torch::ScalarType logits_dtype) {
    return {32, 128, 128, 16, 64, 1, 3,
            logits_dtype == torch::kBFloat16 ? 1 : 0};
}

// Apply lane ownership and KV balancing after tile/G selection.
// This only sets host permissions; the kernel checks the actual KV windows.
static void configure_fp4_avg_lane_and_kv_balance(MqaLogitsConfig& config, int seq_len_q, int seq_len_k,
                                                 int num_sms, bool is_compressed) {
    if (seq_len_k < 1024)
        return;
    if (is_compressed) {
        // Runtime probes retain Q-only scheduling for short windows.
        config.balance_output_tiles = true;
        config.q_owner_epilogue = true;
        return;
    }
    config.balance_output_tiles = seq_len_k >= 8192 or (seq_len_q < 128 and seq_len_k >= 2048);
    config.q_owner_epilogue = config.balance_output_tiles
        or (seq_len_q >= 128 and seq_len_q <= get_mqa_q_rows_per_wave(32, num_sms, 2));
}

// FP4 AVG H4 policy: tile, M-block group, then lane ownership and KV balancing.
static MqaLogitsConfig get_fp4_avg_configs(int seq_len_q, int seq_len_k,
                                         int num_sms, bool is_compressed) {
    auto config = select_fp4_avg_tile(seq_len_q, seq_len_k, num_sms, is_compressed);
    config.m_block_group = get_fp4_avg_m_block_group(seq_len_q, num_sms, is_compressed, config);
    configure_fp4_avg_lane_and_kv_balance(config, seq_len_q, seq_len_k, num_sms, is_compressed);
    config.kv_partitions = config.balance_output_tiles ? 2 : 1;
    config.schedule = MqaLogitsSchedule::OutputTiles;
    return config;
}

static MqaLogitsConfig get_h8_mqa_logits_config(int seq_len_q, int seq_len_k,
                                              int num_sms, int max_seqlen_k) {
    // Narrow Q tiles limit the union of unrelated windows in a shared KV pool.
    const bool narrow_q = max_seqlen_k > 0 and max_seqlen_k < seq_len_k and
        static_cast<int64_t>(seq_len_q) * max_seqlen_k < 6LL * seq_len_k;
    const bool wide_q = not narrow_q and seq_len_q >= 8 * num_sms;
    const int block_q = narrow_q ? 4 : (wide_q ? 16 : 8);
    MqaLogitsConfig config{block_q, block_q * 8, wide_q ? 128 : 64, 16, wide_q ? 64 : 32, 1, 3};
    config.schedule = MqaLogitsSchedule::QKVTiles;
    // Split long KV windows across CTAs and reuse K across query pairs in each tile.
    const int span = max_seqlen_k > 0 ? std::min(seq_len_k, max_seqlen_k) : seq_len_k;
    if (wide_q && span >= 16384) {
        config.num_kv_stages = 2;
        config.kv_partitions = std::min(16, std::max(4, span / 4096));
        config.warp_kv = 32;
        config.warp_qh = 32;
    }
    return config;
}

// The public API validates AVG head counts and FP4 packed head_dim == 64.
// Reuse the host's scale mode; no duplicate AVG/scale/dimension flags are needed.
static MqaLogitsConfig get_best_configs(torch::ScalarType qk_dtype, int seq_len_q, int seq_len_k,
                                       int num_heads, torch::ScalarType logits_dtype,
                                       bool is_fp4, int num_sms, bool is_compressed,
                                       QScaleMode scale_mode, int max_seqlen_k) {
    DG_HOST_ASSERT(num_sms > 0);
    // One geometry for H4/H8; CTA-synchronized 512-thread execution is faster than interleave on 810E.
    if (scale_mode == kScaleModeQHead)
        return {64 / num_heads, 64, 128, 16, 32, 1, 3};
    const bool is_avg = scale_mode != kScaleModeWeights;
    if (is_avg) {
        // Preserve FP4 H8's Q-strided or full output-tile task count.
        if (is_fp4 and num_heads == 8) {
            MqaLogitsConfig config{8, 64, 256, 16, 64, 1, 3, 2, false, seq_len_k >= 1024};
            config.kv_partitions = config.balance_output_tiles ? ceil_div(seq_len_k, config.block_kv) : 1;
            config.schedule = MqaLogitsSchedule::OutputTiles;
            return config;
        }
        if (is_fp4)
            return get_fp4_avg_configs(seq_len_q, seq_len_k, num_sms, is_compressed);
        return get_fp8_avg_configs(logits_dtype);
    }

    if (qk_dtype == torch::kFloat8_e4m3fn and not is_fp4 and num_heads == 8)
        return get_h8_mqa_logits_config(seq_len_q, seq_len_k, num_sms, max_seqlen_k);

    MqaLogitsConfig config{};
    config.m_block_group = logits_dtype == torch::kBFloat16 ? 1 : 0;
    config.block_q = 4;
    config.block_qh = config.block_q * num_heads;
    config.warp_qh = num_heads;

    if (is_fp4) {
        // FP4 DSA is BF16-only with H32/H64; AVG returned above.
        // Uncompressed logits retain the original 256x256 tile.
        config.warp_qh = 64;
        config.warp_kv = 64;
        config.num_q_stages = 1;
        const int kv_span = std::min(seq_len_k, max_seqlen_k);
        constexpr int wide_qh = 512;
        const bool long_kv = kv_span >= 8192;
        // Short KV lists need two resident waves to amortize the wide tile.
        // H64 balances output tiles without changing its head reduction.
        const int wave_rows = get_mqa_q_rows_per_wave(wide_qh / num_heads, num_sms, 2);
        // In short packed H64 extensions, a Q tile crossing a request
        // boundary can span both KV windows. Keep the narrower main tile.
        const bool packed_prefix = num_heads == 64 && kv_span < seq_len_k && seq_len_q < seq_len_k;
        const bool balance = (!packed_prefix || seq_len_k >= 8192) &&
            ((long_kv && num_heads == 32) || seq_len_q >= (long_kv ? 1 : 2) * wave_rows);
        config.wide_dsa = is_compressed && (balance || long_kv) &&
                          logits_dtype == torch::kBFloat16 && (num_heads == 32 || num_heads == 64);
        config.block_qh = config.wide_dsa ? wide_qh : 256;
        config.block_q = config.block_qh / num_heads;
        config.block_kv = config.wide_dsa ? 128 : 256;
        config.num_kv_stages = config.wide_dsa ? 8 : 3;
        if (config.wide_dsa) {
            // Uniform KV splits on a reduced grid also benefit from the
            // balanced K-copy layout when H64 has less than one Q wave.
            config.balance_output_tiles = balance || num_sms < get_sm_count();
            if (balance && num_heads == 32) {
                // At two full waves of four CTAs per CU, split the KV rings.
                const bool single_ring = long_kv && seq_len_q > 4 * wave_rows;
                if (single_ring) config.block_kv = config.warp_kv;
                config.num_kv_stages = single_ring ? config.block_qh / config.warp_qh - 2 : 10;
            }
            config.kv_partitions = std::max(1, ceil_div(kv_span, config.block_kv));
            config.schedule = MqaLogitsSchedule::QKVGrid;
        } else if (is_compressed && seq_len_k >= 2048 && seq_len_k < 8192 &&
                   seq_len_q <= 8 * config.block_q &&
                   (num_heads == 32 || num_heads == 64) && logits_dtype == torch::kBFloat16) {
            config.balance_output_tiles = true;
            config.kv_partitions = ceil_div(seq_len_k, config.block_kv);
            config.schedule = MqaLogitsSchedule::OutputTiles;
        }
    } else {
        config.num_q_stages = 1;
        config.num_kv_stages = 3;
        // FP8 / INT8 share the same tiling.
        config.warp_kv = num_heads == 32 ? 32 : 64;
        config.block_kv = config.warp_kv * 4;
    }

    return config;
}

} // namespace deep_gemm_mqa_common
