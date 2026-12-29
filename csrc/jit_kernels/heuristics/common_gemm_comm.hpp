#pragma once

#include <algorithm>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>
#include <torch/python.h>
#include "../../utils/utils.hpp"
#include "ppu0010/adaptive_tile_selector.hpp"
#include <deep_gemm/gemm_comm/reduce_scatter.cuh>

#include "ppu0015/common_fp8.hpp"
#include "ppu0010/common_int8.hpp"
#include <deep_gemm/gemm_comm/all_gather.cuh>

namespace deep_gemm::gemm_comm {

inline int get_gemm_rs_packet_rows(int64_t local_m) {
    return local_m < 8 ? 4 : (local_m < 16 ? 8 : 16);
}

inline int64_t get_gemm_rs_padded_rows(int64_t local_m) {
    const int packet = get_gemm_rs_packet_rows(local_m);
    return (local_m + 2 * packet - 2) / packet * packet;
}

struct GemmCommShape {
    int m, n, k;
};

using GemmCommSmemConfig = std::tuple<int, int, int>;
using GemmCommTileConfig = std::tuple<int, int, int, int, int, int, int, GemmCommSmemConfig>;
struct GemmCommTile {
    int bm, bn, bk, wm, wn, stages;
};
using Fp8GemmRSConfig = GemmCommTileConfig;

inline bool is_blockwise_gemm_rs_n_tile(int bn) {
    return bn > 0 && (bn == 192 || 128 % bn == 0 || bn % 128 == 0);
}

inline void validate_gemm_rs_shape(int m, int n, int k, int world, bool requires_block_scales = true) {
    TORCH_CHECK(world == 1 || world == 2 || world == 4 || world == 8, "GEMM/RS supports TP1/TP2/TP4/TP8");
    TORCH_CHECK(m > 0 && m % world == 0 && n > 0 && n % 16 == 0 && k > 0,
                "GEMM/RS requires positive shapes, M divisible by TP and N%16=0");
    TORCH_CHECK(requires_block_scales ? (k > 512 && k % 128 == 0) : k % 32 == 0,
                requires_block_scales ? "blockwise GEMM/RS requires K>512 and K%128=0" : "GEMM/RS requires K%32=0");
    if (world == 1)
        return;
    // Packet offsets use signed 32-bit element indices, including padded rows.
    const auto packet_rows = get_gemm_rs_padded_rows(m / world);
    TORCH_CHECK(packet_rows <= std::numeric_limits<int>::max() / world / n,
                "GEMM/RS packet indices exceed int32 capacity");
}

inline const char* gemm_rs_tile_error(const GemmCommTile& tile, bool channelwise) {
    const auto [bm, bn, bk, wm, wn, stages] = tile;
    if (std::min({bm, bn, bk, wm, wn}) <= 0 || bm % wm || bn % wn ||
            wm % 16 || wn % 16 || (bk != 64 && bk != 128 && bk != 256) || stages < 2)
        return "invalid GEMM/RS tile geometry; requires BK64/128/256 and at least two stages";
    const auto* properties = at::cuda::getCurrentDeviceProperties();
    const int64_t threads = int64_t(bm / wm) * (bn / wn) * 32;
    if (threads < (channelwise ? 64 : 128) || threads > properties->maxThreadsPerBlock)
        return "GEMM/RS requires at least two channelwise or four blockwise warps and a valid block size";
    const int64_t capacity = std::max(properties->sharedMemPerBlock, properties->sharedMemPerBlockOptin);
    if (int64_t(bm) * bn * 2 > capacity)
        return "GEMM/RS output tile exceeds shared-memory capacity";
    const int64_t per_stage = (int64_t(bm) + bn) * bk;
    if (per_stage > capacity || stages > capacity / per_stage)
        return "GEMM/RS pipeline exceeds shared-memory capacity";
    return nullptr;
}

inline void validate_gemm_rs_tile(const GemmCommTile& tile, bool channelwise = false) {
    if (const auto* error = gemm_rs_tile_error(tile, channelwise))
        TORCH_CHECK(false, error);
}

// Reuse the native runtime LUT and heuristics, with explicit configs first.
// Recompute SMEM for
// every selected tile; the caller-provided SMEM entry is not authoritative.
inline std::optional<GemmCommTile> get_gemm_comm_tile(const std::optional<GemmCommTileConfig>& configs) {
    if (!configs)
        return std::nullopt;
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = *configs;
    TORCH_CHECK(sms > 0 && sms <= get_num_sms(), "GEMM/RS configs exceed the current SM budget");
    return GemmCommTile{bm, bn, bk, wm, wn, stages};
}

inline int64_t gemm_comm_smem_capacity() {
    const auto* properties = at::cuda::getCurrentDeviceProperties();
    return std::max(properties->sharedMemPerBlock, properties->sharedMemPerBlockOptin);
}

// Some tile rules only budget shared memory and use their own warp limits.
struct GemmRSSmemBudget {
    const int64_t capacity = gemm_comm_smem_capacity();

    bool fits(const GemmCommSmemConfig& smem, int blocks = 1) const {
        return std::get<0>(smem) <= capacity / blocks;
    }

    bool fits_warps(const GemmCommSmemConfig& smem, int blocks, int warp_m, int warp_n, int warps) const {
        return fits(smem, blocks) && deep_gemm_adaptive::tile_spill_ok(warp_m, warp_n, warps);
    }

    int blocks(const GemmCommSmemConfig& smem) const {
        return int(capacity / std::get<0>(smem));
    }
};

inline int gemm_rs_column_rounds(int n, int tile_n, int slots) {
    return ceil_div(ceil_div(n, tile_n), slots);
}

// Warp engines share a vector register file. At three resident warps
// per engine the compiler limits each warp to 168 registers.
inline int gemm_comm_warp_register_limit(int warps) {
    const int groups = ceil_div(warps, deep_gemm_adaptive::WE_PER_CU);
    return groups == 3 ? 168 : std::min(256, 512 / std::max(1, groups));
}

// Reuse the dense estimator unless the fused epilogue or input budget changes its assumptions.
inline bool gemm_rs_tile_spill_ok(int wm, int wn, int total_warps, int epilogue_regs, int input_buffers = 2) {
    if (epilogue_regs == 0 && input_buffers == 2)
        return deep_gemm_adaptive::tile_spill_ok(wm, wn, total_warps);

    constexpr int max_regs = 256, misc_regs = 20;
    int min_regs = (wm * wn) / 32 + input_buffers * (wm + wn) / 4 + misc_regs;
    // When estimating residency, the epilogue cannot increase allocation past the per-thread limit.
    min_regs += std::min(epilogue_regs, std::max(0, max_regs - min_regs));
    return min_regs <= gemm_comm_warp_register_limit(total_warps);
}

inline int gemm_rs_resident_blocks(int warp_m, int warp_n, int warps, int bytes, int epilogue_regs = 0) {
    const auto* properties = at::cuda::getCurrentDeviceProperties();
    int blocks = std::min(int(gemm_comm_smem_capacity() / bytes),
                         properties->maxThreadsPerMultiProcessor / (32 * warps));
    while (blocks > 1 && !gemm_rs_tile_spill_ok(warp_m, warp_n, warps * blocks, epilogue_regs))
        --blocks;
    return blocks;
}

// The grid is bounded by tiles here and by the selected kernel's occupancy at launch.
struct GemmRSLaunchGeometry {
    int tiles, threads, smem_size;
};

struct GemmRSTileResources {
    GemmCommTile tile;
    GemmCommSmemConfig smem;

    GemmCommTileConfig config(int sms) const {
        const auto& [bm, bn, bk, wm, wn, stages] = tile;
        return {sms, bm, bn, bk, wm, wn, stages, smem};
    }

    int shared_bytes() const { return std::get<0>(smem); }
    int tiles(int m, int n) const { return ceil_div(m, tile.bm) * ceil_div(n, tile.bn); }

    int warps() const {
        return (tile.bm / tile.wm) * (tile.bn / tile.wn);
    }

    GemmRSLaunchGeometry launch_geometry(int m, int n) const {
        return {tiles(m, n), warps() * 32, shared_bytes()};
    }

    int resident_blocks(int extra_bytes = 0, int epilogue_regs = 0) const {
        return gemm_rs_resident_blocks(tile.wm, tile.wn, warps(), shared_bytes() + extra_bytes, epilogue_regs);
    }

    bool fits(const GemmRSSmemBudget& memory, int blocks = 1, int register_warps = 0) const {
        return memory.fits_warps(smem, blocks, tile.wm, tile.wn, register_warps > 0 ? register_warps : blocks * warps());
    }

    int waves(int tiles, int cus) const {
        const int slots = resident_blocks() * cus;
        return slots > 0 ? ceil_div(tiles, slots) : std::numeric_limits<int>::max();
    }
};

inline GemmRSTileResources gemm_rs_tile_resources(const GemmCommTileConfig& config) {
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    return {{bm, bn, bk, wm, wn, stages}, smem};
}

// Select the deepest input pipeline that preserves the required compute
// residency after reserving sender storage. Callers retain native stages if
// no valid candidate fits; runtime admission still checks compiled occupancy.
template <class SmemConfig>
inline void adapt_gemm_rs_stages(GemmCommTileConfig& config, int minimum_stages, int resident_blocks,
                                 int64_t sender_smem, const SmemConfig& shared_size) {
    auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    const int64_t capacity = gemm_comm_smem_capacity() / resident_blocks;
    for (int candidate = stages; candidate >= minimum_stages; --candidate) {
        const auto candidate_smem = shared_size(candidate);
        if (std::get<0>(candidate_smem) + sender_smem <= capacity) {
            stages = candidate;
            smem = candidate_smem;
            return;
        }
    }
}

// Fit more N producers for a short partial R4 owner while keeping a
// complete M tile. An MMA-height warp limits the padded accumulator area.
template <class SmemConfig>
inline void adapt_partial_r4_fp8_tile(GemmCommTileConfig& config, int m, int n, int world, int sm_budget,
                                     const SmemConfig& shared_size) {
    auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    const int rows = m / world;
    if (world < 8 || rows != 3 ||
            m > bm || wm == 16 || bn % 32 != 0 || !is_blockwise_gemm_rs_n_tile(bn / 2))
        return;
    const int next_bn = bn / 2, next_stages = std::min(stages, 3);
    const int blocks = ceil_div(ceil_div(n, next_bn), sm_budget);
    const int warps = (bm / 16) * (next_bn / 16);
    const auto next_smem = shared_size(bm, next_bn, next_stages);
    if (std::get<0>(next_smem) <= gemm_comm_smem_capacity() / blocks &&
            warps * blocks * 32 <= at::cuda::getCurrentDeviceProperties()->maxThreadsPerMultiProcessor) {
        bn = next_bn;
        wm = wn = 16;
        stages = next_stages;
        smem = next_smem;
        sms = sm_budget;
    }
}

// Keep the shared sender budget identical in stage planning and runtime admission.
inline int get_gemm_rs_preferred_shared_packets(const GemmCommTileConfig& config,
                                                  int available_packets = std::numeric_limits<int>::max()) {
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    const int packets = wm * wn / 256;
    return std::min({packets, std::max(2, packets / 2), available_packets}) & ~1;
}

// Share N-grid adaptation across quantizations. A small native grid can leave
// CUs idle; split N while respecting the native minimum warp count.
inline void adapt_gemm_rs_n_grid(GemmCommTileConfig& config, int m, int n, int target_grid, bool channelwise,
                                  bool (*supports_n_tile)(int) = nullptr,
                                  int max_grid = std::numeric_limits<int>::max(), bool keep_warp_n = false) {
    auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    const int native_bn = bn;
    while (bn >= 64) {
        const int64_t tiles = int64_t((m + bm - 1) / bm) * ((n + bn - 1) / bn);
        if (tiles >= target_grid || (channelwise && wn == 16 && tiles >= sms))
            break;
        const int next_bn = bn / 2, next_wn = keep_warp_n ? wn : std::max(16, wn / 2);
        const int64_t next_tiles = int64_t((m + bm - 1) / bm) * ((n + next_bn - 1) / next_bn);
        if (next_tiles > max_grid || next_wn % 16 != 0 || next_bn % next_wn != 0 || (bm / wm) * (next_bn / next_wn) < (channelwise ? 2 : 4) ||
            (supports_n_tile && !supports_n_tile(next_bn)))
            break;
        bn = next_bn;
        wn = next_wn;
    }
    if (channelwise && bn != native_bn) {
        bk = std::min(bk, std::max(128, 2 * bn));
        // Keep the deepest native pipeline with the residency of three stages.
        // Output storage shares the input box; sender admission is checked later.
        const int64_t capacity = gemm_comm_smem_capacity();
        const int64_t stage_bytes = int64_t(bm + bn) * bk;
        const int64_t minimum_smem = std::max(int64_t(bm) * bn * 2, std::min(stages, 3) * stage_bytes);
        const int resident_blocks = int(capacity / minimum_smem);
        stages = std::min(stages, int(capacity / resident_blocks / stage_bytes));
    }
}

// Share the boundary-owner tile adjustment across FP8 quantizations.
template <class SmemConfig>
inline void adapt_gemm_rs_m_tile(GemmCommTileConfig& config, int m, int n, int k, int world, int sm_budget, int minimum_warps,
                                const SmemConfig& shared_size) {
    auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    const int padded_m = ceil_div(m, bm) * bm;
    const int local_m = m / world, packet_rows = get_gemm_rs_packet_rows(local_m);
    const bool boundary = local_m >= 3 && local_m % packet_rows != 0;
    const int parallel_tiles = std::min(sms, ceil_div(m, bm) * ceil_div(n, bn));
    int rows = ceil_div(m, wm) * wm, columns = bn, warp_m = wm, warp_n = wn;
    int input_stages = stages;
    // Short owners amortize the duplicated boundary packets with compact
    // payloads. Longer owners and two-source reduction retain their native grid.
    const bool compact_equal_work = world > 2 && boundary && local_m < 2 * packet_rows &&
                                    m > bm && rows == padded_m;
    if (compact_equal_work) {
        warp_m = std::max(wm, wn);
        warp_n = std::min(wm, wn);
        rows = ceil_div(m, warp_m) * warp_m;
        if (m < warp_m || rows > padded_m)
            return;
        // Preserve the accumulator area while exposing enough N tiles.
        while (columns >= 128 && (columns & (columns - 1)) == 0 &&
                ceil_div(n, columns) < sm_budget && columns / 2 >= warp_n &&
                (columns / 2) % warp_n == 0)
            columns /= 2;
        // Avoid a new register/occupancy regime: retain the block's warp
        // budget, and its M-warp count when transposing the warp axes.
        if (int64_t(rows / warp_m) * (columns / warp_n) > int64_t(bm / wm) * (bn / wn) ||
                (warp_m != wm && rows / warp_m > bm / wm))
            return;
        input_stages = std::min(stages, 3);
    } else {
        if (rows >= padded_m)
            return;
        // When the K loop spans at most two pipeline fills, extra producers
        // can repay the shorter prefetch pipeline even for aligned owners.
        const bool short_k = ceil_div(k, bk) <= 2 * stages;
        if ((boundary || short_k) && int64_t(ceil_div(m, bm)) * ceil_div(n, bn) < 2 * int64_t(sms)) {
            while (columns >= 128 && (columns & (columns - 1)) == 0 &&
                    (ceil_div(n, columns) < parallel_tiles ||
                     int64_t(rows / warp_m) * (columns / warp_n) * 32 >
                         at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock)) {
                columns /= 2;
                warp_n = std::max(16, warp_n / 2);
            }
        }
        if (columns != bn || rows < bm)
            input_stages = std::min(stages, 3);
    }
    const int64_t threads = int64_t(rows / warp_m) * (columns / warp_n) * 32;
    if (columns % warp_n != 0 || threads < minimum_warps * 32 ||
            threads > at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock ||
            int64_t(rows) * columns * 2 > gemm_comm_smem_capacity())
        return;
    const auto candidate = shared_size(rows, columns, input_stages);
    if (std::get<0>(candidate) > gemm_comm_smem_capacity())
        return;
    if (compact_equal_work || columns != bn || warp_n != wn)
        sms = sm_budget;
    bm = rows;
    bn = columns;
    wm = warp_m;
    wn = warp_n;
    stages = input_stages;
    smem = candidate;
}



// Like GEMM/RS, derive scheduling from the selected tile and actual CU budget.
// Native/LUT selection and explicit configurations remain authoritative.
inline void validate_fp8_ag_tile(const GemmCommTile &tile, bool channelwise) {
    const auto [bm, bn, bk, wm, wn, stages] = tile;
    TORCH_CHECK(std::min({bm, bn, bk, wm, wn, stages}) > 0 && bm % wm == 0 && bn % wn == 0 &&
                    wm % 16 == 0 && wn % 16 == 0 &&
                    (bk == 128 || bk == 256 || bk == 512 || (channelwise && bk == 64)) && stages >= 2,
                "invalid FP8 AllGather native tile geometry");
    const auto* prop = at::cuda::getCurrentDeviceProperties();
    const int64_t threads = int64_t(bm / wm) * (bn / wn) * 32;
    TORCH_CHECK(threads >= 64 && threads <= prop->maxThreadsPerBlock, "invalid FP8 AllGather native warp count");
    if (channelwise) {
        const int scale_m = ceil_div(bm, int(threads)), scale_n = ceil_div(bn, int(threads));
        TORCH_CHECK(bm % scale_m == 0 && bn % scale_n == 0,
                    "channelwise FP8 scale copy must evenly tile the native thread layout");
    }
    const int64_t capacity = std::max(prop->sharedMemPerBlock, prop->sharedMemPerBlockOptin),
                  per_stage = (int64_t(bm) + bn) * bk;
    TORCH_CHECK(per_stage <= capacity && stages <= capacity / per_stage,
                "FP8 AllGather native pipeline exceeds shared memory");
    TORCH_CHECK(channelwise || (128 % bn == 0 || bn % 128 == 0), "blockwise FP8 requires native N128 scale geometry");
}
inline void validate_fp8_ag_shape(int m, int n, int k, int world) {
    TORCH_CHECK((world == 2 || world == 4 || world == 8) && m > 0 && m % world == 0 && n > 0 && n % 2 == 0 && k > 0 &&
                    k % 128 == 0,
                "FP8 AllGather requires TP2/4/8, M divisible by TP, even N and K%128=0");
}

// Bound the readiness fan-in of a contiguous M tile. A tile no taller
// than an owner can cross at most one boundary; taller tiles need at most
// world iterations because there are only world owners.
inline int gemm_ag_max_sources(int m, int tile_m, int world) {
    const int rows = m / world;
    if (tile_m <= rows) return rows % tile_m == 0 ? 1 : 2;
    int count = 1;
    for (int64_t row = 0; row < m; row += tile_m)
        count = std::max(count, int((std::min<int64_t>(m, row + tile_m) - 1) / rows - row / rows + 1));
    return count;
}

struct Fp8GemmAGGeometry {
    int m, n, k, world, block_m, block_n, block_k, warp_m, stages, sms;

    int rank_rows() const { return m / world; }
    int row_tiles() const { return (m + block_m - 1) / block_m; }
    int column_tiles() const { return (n + block_n - 1) / block_n; }
    int k_tiles() const { return (k + block_k - 1) / block_k; }
    int64_t tiles() const { return int64_t(row_tiles()) * column_tiles(); }

    // A full CU grid of local rows can hide one whole-shard transfer.
    // With multiple column waves, share weights across three row tiles.
    static bool wide_prefill(int rows, int n, int bm, int bn, int cus) {
        return rows / bm >= cus && n / bn >= 2 * cus;
    }

    bool static_native_shape() const {
        // AG already keys M/N/K. Constant strides remove repeated descriptor
        // arithmetic for partial owners without adding shape specializations.
        return rank_rows() >= warp_m && tiles() >= sms;
    }

    bool prefetch_all_weights() const {
        // High fanout can cover a pipeline's worth of owner tiles with remote
        // arrivals. Small groups retain the shorter two-tile window.
        const int max_owner_tiles = world - 1 >= stages ? stages : 2;
        return row_tiles() >= 4 && rank_rows() >= block_m &&
               rank_rows() <= max_owner_tiles * block_m && k_tiles() > stages && tiles() >= sms;
    }
};

enum class Fp8GemmAGFamily { Peer, Packet, Native };

// Rank ownership and padded CU work are shared by both FP8 input layouts.
// Keep native GEMM/LUT geometry as the starting point, as ReduceScatter does.
struct Fp8GemmAGResources {
    // Cost-model windows, not problem-shape dispatch thresholds.
    static constexpr int peer_quantization_bytes = 96 * 1024;
    static constexpr int ce_transfer_bytes = 2 * 1024 * 1024;
    // Equivalent quantization work per peer transport startup.
    static constexpr int peer_startup_work = 2048;
    int m, n, k, world, cus;

    int rows() const { return m / world; }
    bool fits_peer_window() const { return int64_t(rows()) * k <= peer_quantization_bytes; }
    static int warps(const GemmCommTileConfig& config) {
        const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
        return (bm / wm) * (bn / wn);
    }
    int transfer_rows(int block_rows) const {
        // Complete math panels amortize CE publication within a 2 MiB budget.
        return std::min(rows(), std::max(2, (ce_transfer_bytes / k) / block_rows) * block_rows);
    }
    int tiles(const GemmCommTileConfig& config) const {
        return ceil_div(m, std::get<1>(config)) * ceil_div(n, std::get<2>(config));
    }
    double cost(const GemmCommTileConfig& config, int weight_reloads = 1) const {
        const int bm = std::get<1>(config), bn = std::get<2>(config), count = tiles(config);
        return double(ceil_div(count, cus)) * bm * bn + 16.0 * count * (bm + weight_reloads * bn) / cus;
    }
    double warp_cost(const GemmCommTileConfig& config) const {
        const int count = warps(config);
        constexpr int group = deep_gemm_adaptive::WE_PER_CU;
        return cost(config) * double(ceil_div(count, group) * group) / count;
    }
    bool fits_registers(int wm, int wn, int accumulators = 1, int warps = 8) const {
        const int limit = gemm_comm_warp_register_limit(warps) / 8 * 8;
        return accumulators * wm * wn / 32 + (wm + wn) / 4 + 20 <= limit;
    }
    template <class Select>
    std::optional<GemmCommTileConfig> tile(const Select& select, int bm, int bn, int bk,
                                     int wm, int wn, int stages) const {
        if (wm <= 0 || wn <= 0 || wm % 16 || wn % 16 || bm % wm || bn % wn ||
                stages < 2 || int64_t(stages) * (bm + bn) * bk > gemm_comm_smem_capacity())
            return std::nullopt;
        try {
            return select(GemmCommTileConfig{cus, bm, bn, bk, wm, wn, stages, {}});
        } catch (const c10::Error&) {
            // Quantization scale storage may exceed the remaining input box.
            return std::nullopt;
        }
    }
};

inline int gemm_comm_floor_power_of_two(int value) {
    int result = 1;
    while (result <= value / 2) result *= 2;
    return result;
}

// Share the producer's supported local-row/byte budget with dispatch.
inline int fp8_ag_peer_m_limit(int world, int k, bool channelwise) {
    if (!channelwise) return 128;
    return std::max(128, world * (Fp8GemmAGResources::peer_quantization_bytes / std::max(1, k)));
}

inline int fp8_ag_native_mma_m_limit(int world, int k) {
    return int(std::max<int64_t>(2048, int64_t(world) * Fp8GemmAGResources::ce_transfer_bytes /
        std::max<int64_t>(1, int64_t(world - 1) * k)));
}

// Quantizing a long activation row needs two producer warps. This only
// affects producer geometry, independently of GEMM accumulator storage.
inline constexpr bool channelwise_ag_pair_rows(int k) { return k > 4096; }

// Stateless operation configuration shared by both FP8 precisions. Allocation and
// execution consume these fields without selecting another transport family.

// Counts and tiling parameters never encode a communication protocol.
struct Fp8GemmAGKernelConfig {
    Fp8GemmAGTransport transport = Fp8GemmAGTransport::Peer;
    Fp8GemmAGProducer producer = Fp8GemmAGProducer::Ready;
    bool prequantized = false;
    int producer_ctas = 0, chunk_rows = 0, split_k_parts = 1;
    int warp_k = 1;
    bool local_first = false, late_wait = false, local_wave = false, native_mma = false;
};

// Derive the kernel capabilities once from named protocols and real geometry.
struct Fp8GemmAGProtocol {
    // Row packets and scale stripes share padded row storage; tile packets
    // keep the code and scale planes separate within each GEMM tile.
    bool copy_engine, row_packet, tile_packet, scale_stripes, packet;
    // Inline producers either quantize BF16 or forward existing FP8 codes and scales.
    bool inline_producer, quantize, per_peer, split_k, packed_producer;
    bool blockwise_prefetch, packed, row_chunks;
    bool warp_rows, pair_rows;
    Fp8GemmAGProtocol(const Fp8GemmAGKernelConfig& config, bool channelwise, int k)
        : copy_engine(config.transport != Fp8GemmAGTransport::Peer),
          row_packet(config.transport == Fp8GemmAGTransport::RowPacket),
          tile_packet(config.transport == Fp8GemmAGTransport::TilePacket),
          scale_stripes(config.transport == Fp8GemmAGTransport::ScaleStripes),
          packet(row_packet || scale_stripes),
          inline_producer(config.producer != Fp8GemmAGProducer::Ready),
          quantize(inline_producer && !config.prequantized),
          per_peer(config.producer == Fp8GemmAGProducer::Peer),
          split_k(config.split_k_parts > 1),
          packed_producer(config.producer == Fp8GemmAGProducer::Packed && !split_k),
          blockwise_prefetch(per_peer && !channelwise), packed(packed_producer || split_k || blockwise_prefetch),
          row_chunks(blockwise_prefetch && config.chunk_rows > 0),
          warp_rows(per_peer && channelwise && !channelwise_ag_pair_rows(k)),
          pair_rows(per_peer && channelwise && channelwise_ag_pair_rows(k)) {}
};

struct Fp8GemmAGConfig {
    Fp8GemmAGFamily family;
    std::optional<GemmCommTileConfig> config;
    Fp8GemmAGProducer producer = Fp8GemmAGProducer::Ready;
    int chunk_rows = 0, actors = 0, warp_k = 1;
    int padding = 128, split_k_parts = 1;
    bool scale_stripes = false;
    bool late_wait = false, rank_packet = false, local_wave = false;
    bool native_mma = false, bulk_scales = false;

    static Fp8GemmAGConfig peer(std::optional<GemmCommTileConfig> config, Fp8GemmAGProducer producer,
                              int warp_k = 1, int actors = 0) {
        Fp8GemmAGConfig plan{Fp8GemmAGFamily::Peer, config};
        plan.producer = producer; plan.warp_k = warp_k; plan.actors = actors;
        return plan;
    }
    static Fp8GemmAGConfig packet(std::optional<GemmCommTileConfig> config, int rows) {
        Fp8GemmAGConfig plan{Fp8GemmAGFamily::Packet, config};
        plan.chunk_rows = rows;
        return plan;
    }
    static Fp8GemmAGConfig native(std::optional<GemmCommTileConfig> config, int rows, bool bulk_scales = false) {
        Fp8GemmAGConfig plan{Fp8GemmAGFamily::Native, config};
        plan.chunk_rows = rows; plan.bulk_scales = bulk_scales;
        return plan;
    }
};

// FP8 quantization shares one shape contract and one native-layout fallback.
inline std::optional<Fp8GemmAGConfig> fp8_ag_required_native_layout(const Fp8GemmAGResources& r) {
    validate_fp8_ag_shape(r.m, r.n, r.k, r.world);
    TORCH_CHECK(r.k <= 8192 && r.k % 512 == 0, "BF16-input FP8 AllGather requires K512 up to 8192");
    if (r.rows() > 32768 || r.cus <= r.world)
        return Fp8GemmAGConfig::native(std::nullopt, std::min(r.rows(), 1024));
    return std::nullopt;
}

inline GemmCommTileConfig get_fp8_gemm_ag_native_config(int m, int n, int k, int world, bool channelwise,
                                             std::optional<GemmCommTileConfig> configs) {
    TORCH_CHECK(is_ppu1v5_device(), "FP8 AllGather GEMM requires PPU0015");
    validate_fp8_ag_shape(m, n, k, world);
    const int sms = configs ? std::get<0>(*configs) : get_num_sms();
    GemmCommTileConfig config;
    auto tile = get_gemm_comm_tile(configs);
    bool from_runtime_lut = false;
    if (channelwise && !tile) {
        auto native_tile = deep_gemm_lut::get_runtime_config(m, n, k, 1, GemmType::Normal,
                                                             deep_gemm_lut::RuntimeLutKind::FP8Channelwise);
        from_runtime_lut = native_tile.has_value();
        if (!native_tile)
            native_tile = deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, GemmType::Normal);
        if (native_tile) {
            const auto [bm, bn, bk, wm, wn, stages] = *native_tile;
            tile = GemmCommTile{bm, bn, bk, wm, wn, stages};
        } else
            config = deep_gemm_int8::get_best_configs_dense_ppu1v5(m, n, k, 1, sms);
    } else if (!tile)
        config = deep_gemm_fp8_common::get_best_configs(m, n, k, 1, sms);
    if (tile) {
        const auto [bm, bn, bk, wm, wn, stages] = *tile;
        config = {sms, bm, bn, bk, wm, wn, stages, {}};
    }
    if (channelwise && !configs && !from_runtime_lut)
        config = constrain_fp8_promotion_config(config, k, m, n);
    auto& [budget, bm, bn, bk, wm, wn, stages, smem] = config;
    validate_fp8_ag_tile({bm, bn, bk, wm, wn, stages}, channelwise);

    smem = channelwise ? deep_gemm_int8::get_smem_config(stages, k, bm, bn, bk, 1)
                       : deep_gemm_fp8_common::get_smem_config(stages, k, bm, bn, bk);
    TORCH_CHECK(std::get<0>(smem) <= gemm_comm_smem_capacity(), "FP8 AllGather tile exceeds shared-memory capacity");
    return config;
}

// Packet layouts must satisfy the native consumer's scale pitch and ownership boundaries.
inline GemmCommTileConfig resolve_fp8_ag_tile(const Fp8GemmAGConfig& plan, GemmCommShape shape,
                                             int world, bool channelwise) {
    const auto [m, n, k] = shape;
    if (plan.config && plan.family == Fp8GemmAGFamily::Peer && plan.warp_k == 1)
        return *plan.config;
    auto tile = get_fp8_gemm_ag_native_config(m, n, k, world, channelwise, plan.config);
    if (channelwise || plan.config || !(plan.rank_packet || plan.scale_stripes))
        return tile;
    auto& [sms, bm, bn, bk, wm, wn, stages, smem] = tile;
    sms = get_num_sms();
    const int rows = m / world;
    if (plan.rank_packet && rows % bm) {
        const int aligned = gemm_comm_floor_power_of_two(std::min(bm, rows));
        const int warps = bm / wm;
        if (rows % aligned == 0 && plan.chunk_rows % aligned == 0 && aligned % warps == 0 && aligned / warps >= 16) {
            bm = aligned;
            wm = aligned / warps;
            return get_fp8_gemm_ag_native_config(m, n, k, world, false, tile);
        }
    }
    return tile;
}

inline Fp8GemmAGKernelConfig resolve_fp8_ag_protocol(const Fp8GemmAGConfig& plan, GemmCommShape shape,
                                                    int world, bool channelwise, bool quantize) {
    Fp8GemmAGKernelConfig op;
    op.chunk_rows = plan.chunk_rows;
    op.warp_k = plan.warp_k;
    if (plan.family == Fp8GemmAGFamily::Peer) {
        if (plan.producer == Fp8GemmAGProducer::Ready)
            return op;
        op.prequantized = !quantize;
        op.producer = plan.producer;
        op.native_mma = plan.native_mma;
        op.split_k_parts = plan.split_k_parts;
        const bool per_peer = op.producer == Fp8GemmAGProducer::Peer;
        op.producer_ctas = per_peer ? world : (plan.actors ? plan.actors : get_num_sms());
        const int rows = shape.m / world, chunk = 4 * ceil_div(shape.m, 64);
        if (!channelwise && per_peer && !op.chunk_rows && int64_t(rows) * shape.k >= 65536 && chunk < rows)
            op.chunk_rows = chunk;
    } else {
        op.transport = plan.family == Fp8GemmAGFamily::Native ? Fp8GemmAGTransport::CopyEngine :
                       plan.rank_packet ? Fp8GemmAGTransport::TilePacket :
                       plan.scale_stripes ? Fp8GemmAGTransport::ScaleStripes : Fp8GemmAGTransport::RowPacket;
        op.local_first = quantize || !channelwise || plan.family == Fp8GemmAGFamily::Packet;
        op.late_wait = plan.late_wait;
        op.local_wave = plan.local_wave;
    }
    return op;
}

} // namespace deep_gemm::gemm_comm
