#pragma once

#include "ppu0010/common_bf16.hpp"
#include "ppu0010/bf16_memory_policy.hpp"
#include "common_gemm_comm.hpp"

#include <deep_gemm/gemm_comm/bf16_gemm_comm.cuh>

namespace deep_gemm::gemm_comm {
using Bf16GemmRSConfig = std::pair<GemmCommTileConfig, int>;

inline int get_bf16_gemm_rs_packet_capacity(const GemmCommTileConfig& config, int64_t capacity) {
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    const int output_threads = (bm / wm) * (bn / wn) * 32;
    return std::min(wm * wn / 256, int((capacity - std::get<0>(smem)) / (output_threads * 16))) / 2 * 2;
}

// Each output packet outside shared memory holds four registers across the next K loop.
inline int bf16_gemm_rs_sender_regs(const GemmCommTileConfig& config, int64_t capacity) {
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    const int pending = wm * wn / 256 - get_bf16_gemm_rs_packet_capacity(config, capacity);
    return wm * wn / 32 + (wm + wn) / 2 + 4 * pending;
}

inline bool can_pipeline_bf16_gemm_rs(const GemmCommTileConfig& config, int m, int n, int k, int world, bool b_n_major) {
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    const int local_m = m / world;
    const bool native_owners = m % bm == 0 && local_m % wm == 0;
    const int64_t tiles = int64_t(ceil_div(m, bm)) * ceil_div(n, bn);
    // A short NN grid can send directly instead of shrinking the tile to hold pending packets.
    if (b_n_major && !native_owners && tiles <= 2 * sms &&
        bf16_gemm_rs_sender_regs(config, gemm_comm_smem_capacity()) > 256)
        return false;
    // Preserve staged sends when rebasing keeps whole owner tiles, or
    // when the owner has enough full tiles to amortize crossing boundaries.
    const int owner_rows = local_m / bm;
    // A few full owner waves can overlap a partial tail while streaming B.
    // Larger shards retain their original reduction and input pipeline.
    const bool partial_two_source_tail = world == 2 && owner_rows >= stages && 2 * owner_rows < sms &&
        local_m % 16 != 0 && local_m % bm < 16 &&
        int64_t(n) * k * sizeof(cutlass::bfloat16_t) > 4LL * at::cuda::getCurrentDeviceProperties()->l2CacheSize;
    const bool multiple_owner_tiles = partial_two_source_tail ||
        (world > 2 && (owner_rows >= 2 || can_align_owner_rows(m, world, bm)));
    return world > 1 && local_m >= 16 && (native_owners || multiple_owner_tiles) && tiles > sms;
}

// A native warp rectangle has one reduce-scatter owner. Use subsequent
// native work as the sender progress window.
inline int get_bf16_gemm_rs_shared_packets(const GemmCommTileConfig& config, int m, int n, int k, int world,
                                           bool b_n_major) {
    return can_pipeline_bf16_gemm_rs(config, m, n, k, world, b_n_major)
        ? get_bf16_gemm_rs_packet_capacity(config, gemm_comm_smem_capacity()) : 0;
}

// Both input depth and shard scheduling use complete owner waves.
inline bool has_bf16_gemm_rs_owner_waves(const GemmCommTileConfig& config, int local_m, int n, int input_stages) {
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    const int rows = local_m / bm;
    return local_m % bm == 0 && n % bn == 0 && 2 * rows >= sms && rows >= input_stages &&
           int64_t(rows) * (n / bn) >= int64_t(input_stages) * sms;
}

// Both layouts use K-major A. Only NN loads B in swizzled N planes.
inline auto bf16_comm_n_filter(bool b_n_major) {
    return b_n_major ? deep_gemm_adaptive::supports_bf16_swizzle : +[](int bn) { return bn % 16 == 0; };
}

inline void validate_bf16_gemm_rs_config(const GemmCommTileConfig &config, bool b_n_major, bool require_smem = true) {
    const auto &[sms, bm, bn, bk, wm, wn, stages, smem] = config;
    TORCH_CHECK(sms > 0 && sms <= get_num_sms() && bm > 0 && bn > 0 && wm > 0 && wn > 0 && bm % wm == 0 &&
                    bn % wn == 0 && wm % 16 == 0 && wn % 16 == 0 && (bk == 64 || bk == 128 || bk == 256 || bk == 512) &&
                    stages >= 2 && bf16_comm_n_filter(b_n_major)(bn),
                "invalid BF16 GEMM/RS tile geometry");
    const int64_t threads = int64_t(bm / wm) * (bn / wn) * 32;
    const int64_t capacity = gemm_comm_smem_capacity();
    const int64_t per_stage = (int64_t(bm) + bn) * bk * 2;
    TORCH_CHECK(int64_t(bm) * bn * 2 <= capacity && stages <= capacity / per_stage,
                "BF16 GEMM/RS tile exceeds shared-memory capacity");
    TORCH_CHECK(threads <= at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock &&
                    (!require_smem || (std::get<0>(smem) > 0 && std::get<0>(smem) <= capacity)),
                "invalid BF16 GEMM/RS resource budget");
}

inline GemmCommTileConfig get_bf16_gemm_comm_tile(int m, int n, int k, bool b_n_major, int& warp_k,
                                                 int owner_rows, bool fold_tail) {
    const int sms = get_num_sms();
    if (!b_n_major)
        return deep_gemm_bf16_common::get_best_configs(m, n, k, 1, sms, GemmType::Normal, 256, nullptr, &warp_k);

    deep_gemm_adaptive::AdaptiveResult initial;
    const bool limited = sms < device_runtime->get_prop()->multiProcessorCount;
    auto selected = deep_gemm_bf16_common::select_transposed_bf16_tile(
        m, n, k, sms, {false, true}, false, limited, /*allow_wave=*/false, &initial);
    // AG can fold one trailing row per rank.
    const auto aligned = [&](const auto& tile) {
        const int rows = std::get<1>(tile);
        return owner_rows >= rows && (owner_rows % rows == 0 || (fold_tail && owner_rows % rows == 1));
    };
    auto& [ns, bm, bn, bk, wm, wn, wk, stages] = selected;
    const bool crosses_owner = !aligned(selected) && aligned(initial);
    const bool scatter = !fold_tail && owner_rows > 0 && owner_rows < m;
    // Keep a full-M wave when the refined tile would need another wave for RS.
    const bool keep_wave = scatter && m == std::get<1>(initial) && bm < m &&
        ceil_div(n, std::get<2>(initial)) <= sms && int64_t(ceil_div(m, bm)) * ceil_div(n, bn) > sms;
    // Keep a two-wave dense grid if alignment adds a wave and the weight is at least
    // as large as the remote output sent and received by this rank.
    const bool keep_two_waves = scatter && k >= 2LL * (m - owner_rows) &&
        int64_t(ceil_div(m, bm)) * ceil_div(n, bn) <= 2 * sms &&
        int64_t(ceil_div(m, std::get<1>(initial))) * ceil_div(n, std::get<2>(initial)) > 2 * sms;
    // A rotated tile can preserve a single wave and keep each RS tile on one rank.
    if (scatter && crosses_owner && owner_rows % bn == 0 && n % bm == 0 &&
        deep_gemm_adaptive::supports_bf16_swizzle(bm) && int64_t(m / bn) * (n / bm) <= sms) {
        std::swap(bm, bn);
        std::swap(wm, wn);
    } else if ((crosses_owner && !keep_two_waves) || keep_wave) {
        selected = initial;
    }
    warp_k = wk;
    return {ns, bm, bn, bk, wm, wn, stages, {}};
}

// Compare against the final communication grid. A smaller dense tile can
// fill idle CUs, but it must not turn a single wave into two.
inline void adapt_bf16_comm_wave(GemmCommTileConfig& config, int& warp_k, int m, int n, int k,
                                 bool b_n_major, int shard_rows = 0) {
    const int budget = get_num_sms();
    if (!deep_gemm_bf16_common::is_full_m890p(budget) || !deep_gemm_adaptive::bf16_adaptive_enabled(m, n, k))
        return;
    const auto wave = deep_gemm_bf16_common::select_bf16_wave_tile(m, n, k, budget, !b_n_major);
    if (!wave) return;
    const auto& [sms, bm, bn, bk, wm, wn, wk, stages] = *wave;
    // Input collectives need whole row tiles within each shard for CE transfers.
    if (shard_rows % bm) return;
    const auto current = gemm_rs_tile_resources(config);
    const GemmRSTileResources candidate{{bm, bn, bk, wm, wn, stages},
        deep_gemm_bf16_common::get_smem_config(stages, k, bm, bn, bk)};
    const int tiles = current.tiles(m, n), next = candidate.tiles(m, n);
    // In a single wave, extra blocks must reduce the A+B input per K step.
    const bool fill = tiles < next && next <= sms && bm + bn < current.tile.bm + current.tile.bn;
    if (fill || candidate.waves(next, sms) < current.waves(tiles, std::get<0>(config))) {
        config = candidate.config(sms);
        warp_k = wk;
    }
}

inline Bf16GemmRSConfig get_bf16_gemm_rs_config(int m, int n, int k, int world, std::optional<GemmCommTileConfig> configs,
                                               bool b_n_major, int shard_rows = 0) {
    validate_gemm_rs_shape(m, n, k, world, false);
    const int budget = get_num_sms();
    int warp_k = 0;
    auto config = configs ? *configs : get_bf16_gemm_comm_tile(
        m, n, k, b_n_major, warp_k, world > 1 ? m / world : shard_rows, false);
    auto &[sms, bm, bn, bk, wm, wn, stages, smem] = config;
    validate_bf16_gemm_rs_config(config, b_n_major, false);
    if (warp_k == 0)
        warp_k = bk;
    TORCH_CHECK(warp_k >= 64 && warp_k % 64 == 0 && bk % warp_k == 0, "invalid BF16 GEMM/RS config");
    const GemmRSSmemBudget memory;
    const int64_t weight_bytes = int64_t(n) * k * sizeof(cutlass::bfloat16_t);
    const int64_t l2 = at::cuda::getCurrentDeviceProperties()->l2CacheSize;
    const bool cached_weights = weight_bytes <= l2;
    const auto shared_size = [k](int depth, int rows, int columns, int input_k) {
        return deep_gemm_bf16_common::get_smem_config(depth, k, rows, columns, input_k, 2);
    };
    const auto estimate = [&](const GemmCommTile& tile) {
        return GemmRSTileResources{tile, shared_size(tile.stages, tile.bm, tile.bn, tile.bk)};
    };
    const auto current_size = [&](int depth) { return shared_size(depth, bm, bn, bk); };
    smem = current_size(stages);
    const auto finish = [&] {
        TORCH_CHECK(memory.fits(smem), "BF16 GEMM/RS shared-memory capacity exceeded");
        validate_bf16_gemm_rs_config(config, b_n_major);
        return Bf16GemmRSConfig{config, warp_k};
    };
    if (configs || world == 1 || !is_ppu1v5_device())
        return finish();

    const auto supports_n = bf16_comm_n_filter(b_n_major);
    const int local_m = m / world, packet_rows = get_gemm_rs_packet_rows(local_m);
    const bool owner_tail = local_m >= 3 && local_m % packet_rows != 0;
    const bool compact_owner = !owner_tail && local_m <= packet_rows && m <= wm && bm == wm;
    if (compact_owner && (local_m < 16 || cached_weights)) {
        // A complete narrow output can go directly to the epilogue.
        warp_k = bk;
        const bool deepen_input =
            (stages == 2 && bk >= 2 * 128 && k >= bk && ceil_div(k, 128) <= 8 * stages) ||
            (stages == 3 && bk == 2 * 128 && ceil_div(k, bk) <= 8 * stages);
        if (deepen_input) {
            bk = warp_k = 128;
            stages = 4;
            smem = current_size(stages);
        }
    }
    if (owner_tail && m <= wm && bm == wm && warp_k == bk &&
            cached_weights) {
        const int narrow_bn = std::min(bn, 4 * wn);
        // When startup/drain spans most K work, use smaller K tiles to create
        // a useful prefetch window. Longer pipelines retain the native K tile.
        const bool short_pipeline = ceil_div(k, bk) < 2 * stages;
        const int input_stages = short_pipeline ? 3 : 2;
        int narrow_bk = bk;
        auto candidate = shared_size(input_stages, bm, narrow_bn, narrow_bk);
        while (short_pipeline && narrow_bk > 64 && !memory.fits(candidate, 2)) {
            narrow_bk /= 2;
            candidate = shared_size(input_stages, bm, narrow_bn, narrow_bk);
        }
        // Keep every output tile resident. Otherwise the narrow grid adds a
        // second compute round to the tail instead of hiding communication.
        const int resident_tiles = sms * memory.blocks(candidate);
        if ((short_pipeline || stages > 2) && memory.fits(candidate, 2) &&
                ceil_div(n, narrow_bn) <= resident_tiles &&
                (!short_pipeline || k >= input_stages * narrow_bk)) {
            config = {short_pipeline ? budget : sms, bm, narrow_bn, narrow_bk, wm, wn, input_stages, candidate};
            warp_k = narrow_bk;
        }
    }
    // Preserve the established column grid when doubling input depth
    // for boundary packets with two sources.
    if (world == 2 && owner_tail && packet_rows == 4 && m <= wm && bm == wm &&
            stages == 2 && bk == 2 * warp_k && warp_k >= 2 * 128 && k >= bk) {
        bk = warp_k;
        stages *= 2;
        smem = current_size(stages);
    }
    if (can_pipeline_bf16_gemm_rs(config, m, n, k, world, b_n_major)) {
        // Trim an NN warp to a square only if its grid still covers whole rows and columns.
        if (b_n_major && warp_k == bk && wm != wn) {
            const int regs = bf16_gemm_rs_sender_regs(config, memory.capacity);
            const int side = std::min(wm, wn), rows = (bm / wm) * side, cols = (bn / wn) * side;
            if (regs > 256 && m % rows == 0 && local_m % side == 0 && n % cols == 0 && supports_n(cols)) {
                const auto square = estimate({rows, cols, bk, side, side, stages}).config(sms);
                if (get_bf16_gemm_rs_packet_capacity(square, memory.capacity) > 0)
                    config = square;
            }
        }
        // Keep input depth for sustained streaming weights when owner
        // tiles cannot be isolated by rebasing.
        const bool full_owner_columns = local_m / bm > 2 * stages &&
            ceil_div(n, bn) * (stages + 1) >= sms * stages &&
            weight_bytes < int64_t(world) * stages * l2;
        const bool keep_input_depth = (world > 2 || full_owner_columns) &&
            owner_tail && local_m / bm >= stages && ceil_div(k, bk) > 4 * stages && !cached_weights &&
            !can_align_owner_rows(m, world, bm);
        if (!keep_input_depth && get_bf16_gemm_rs_packet_capacity(config, memory.capacity) == 0) {
            const int threads = (bm / wm) * (bn / wn) * 32;
            const int packets = get_gemm_rs_preferred_shared_packets(config);
            const int64_t per_stage = int64_t(bm + bn) * bk * 2;
            const int64_t reduction_smem = int64_t(bk / warp_k - 1) * bm * bn * 4;
            const int minimum_stages = std::max(2, int((reduction_smem + per_stage - 1) / per_stage));
            if (packets > 0)
                adapt_gemm_rs_stages(config, minimum_stages, 1, int64_t(packets) * threads * 16, current_size);
        }
        // Give the staged sender subsequent tile work without growing the
        // input box already balanced against its sender storage.
        const int64_t input_box = int64_t(bm + bn) * stages;
        // A grid below two rounds may add at most one sender-progress round.
        adapt_gemm_rs_n_grid(config, m, n, 2 * sms, false, supports_n, 3 * sms);
        stages = int(input_box / (bm + bn));
        smem = current_size(stages);
    }
    // A streaming partial owner needs both its weight column grid
    // and enough M warps to keep the input load and output work balanced.
    if (world >= 8 && owner_tail && packet_rows == 4 && m <= bm && bm == wm &&
            wm >= 3 * 16 && wn <= 2 * 16 && bk == warp_k && stages <= 3 &&
            int64_t(n) * k >= l2) {
        constexpr int row_warp = 32;
        const int rows = ceil_div(m, 2 * row_warp) * 2 * row_warp;
        for (const auto [column_warp, narrow_input] : {std::pair{64, false}, std::pair{96, false},
                                                      std::pair{80, true}, std::pair{64, true}}) {
            // Preserve a full native M tile when the alternate N warp
            // would introduce padded rows. A wide streaming grid can
            // retain two input stages when a wider input box cannot fit.
            if ((column_warp > 64 && m == bm && rows > bm) ||
                    (narrow_input && m == bm))
                continue;
            const int alignment = column_warp == 64 && !narrow_input ? 2 * column_warp : column_warp;
            const int columns = ceil_div(ceil_div(n, budget), alignment) * alignment;
            if (!supports_n(columns)) continue;
            const int warps = rows / row_warp * (columns / column_warp);
            if (warps > (narrow_input ? 3 : 2) * deep_gemm_adaptive::WE_PER_CU ||
                    !deep_gemm_adaptive::tile_spill_ok(row_warp, column_warp, warps))
                continue;
            int input_k = narrow_input ? 64 : 128, input_stages = 2;
            auto bytes = shared_size(input_stages, rows, columns, input_k);
            if (!narrow_input && !memory.fits(bytes)) {
                input_k /= 2;
                ++input_stages;
                bytes = shared_size(input_stages, rows, columns, input_k);
            }
            if (memory.fits(bytes) && k % input_k == 0) {
                config = {budget, rows, columns, input_k, row_warp, column_warp, input_stages, bytes};
                warp_k = input_k;
                break;
            }
        }
    }
    // A short K loop and a padded owner leave room for a resident
    // split-M grid with smaller input slices.
    if (owner_tail && world > 2 && local_m < 2 * packet_rows && wm < m && m < bm &&
            bm == 2 * wm && wm % 32 == 0 && warp_k == bk && bk >= 256 && stages == 2 &&
            ceil_div(k, bk) <= 2 * stages) {
        const int next_bn = bn / 64 * 64, next_wm = wm / 2, next_wn = std::max(16, wn / 2);
        const int next_bk = bk / 2, next_stages = stages + 1;
        if (next_bn >= next_wn && next_bn % next_wn == 0 && next_bn < bn) {
            const auto split = estimate({wm, next_bn, next_bk, next_wm, next_wn, next_stages});
            if (split.tiles(m, n) <= 2 * budget + budget / split.warps() && split.fits(memory, 2)) {
                config = split.config(budget);
                warp_k = next_bk;
            }
        }
    }
    // Replace inter-warp K accumulation with two M warps and a
    // deeper input pipeline when a partial owner fits a single tile.
    if (owner_tail && world > 2 && local_m >= 16 && m < wm && wm == bm &&
            bk == 256 && warp_k == 128 && stages == 2) {
        const int rows = ceil_div(m, 32) * 32;
        const int columns = ceil_div(ceil_div(n, budget), 64) * 64;
        const auto split = estimate({rows, columns, warp_k, rows / 2, wn, 2 * stages});
        if (columns % wn == 0 && split.warps() <= 2 * deep_gemm_adaptive::WE_PER_CU &&
                4 * ceil_div(n, columns) >= 3 * budget && split.fits(memory))
            config = split.config(budget);
    }
    if (owner_tail && m >= wm) {
        // Split a whole-M tile when its narrow column grid already needs a
        // second wave. Fill both waves with fewer padded output elements per CU.
        if (world == 2 && warp_k == bk && bm % (2 * wm) == 0 && m <= bm && m > bm / 2 &&
                stages >= 3 && ceil_div(k, bk) >= 2 * stages) {
            const int waves = gemm_rs_column_rounds(n, bn, sms);
            const int columns = ceil_div(n, budget * wn) * wn;
            const auto split = estimate({bm / 2, columns, bk, wm, wn, stages + 1});
            if (waves == 2 && columns > bn && columns < waves * bn && supports_n(columns) &&
                    split.warps() <= gemm_rs_tile_resources(config).warps() && split.fits(memory))
                config = split.config(budget);
        }
        int native_warps_n = bn / wn;
        if (m <= bm) {
            // Keep a whole-M tile in one wave with aligned transfer columns.
            const int narrow_bn = ceil_div(ceil_div(n, budget), 64) * 64;
            while (narrow_bn % (native_warps_n * 16) != 0)
                --native_warps_n;
            const int narrow_wn = narrow_bn / native_warps_n;
            const int warps = (bm / wm) * native_warps_n * (bk / warp_k);
            // Widen N only when it reduces the number of N warps.
            // Otherwise preserve the native geometry and input pipeline.
            if (narrow_bn != bn && (narrow_bn < bn || (stages > 3 && native_warps_n < bn / wn)) &&
                    ceil_div(n, narrow_bn) <= budget &&
                    deep_gemm_adaptive::tile_spill_ok(wm, narrow_wn, warps)) {
                const auto candidate = shared_size(std::min(stages, 3), bm, narrow_bn, bk);
                const int64_t reduction_smem = int64_t(bk / warp_k - 1) * bm * narrow_bn * 4;
                if (memory.fits(candidate) &&
                        int64_t(bm) * narrow_bn * 2 <= memory.capacity &&
                        reduction_smem <= std::get<0>(candidate)) {
                    config = {budget, bm, narrow_bn, bk, wm, narrow_wn, std::min(stages, 3), candidate};
                }
            }
        } else if (world > 2 && int64_t(ceil_div(m, bm)) * ceil_div(n, bn) <= sms &&
                   cached_weights) {
            // Resident weights can sustain a second tile wave for communication.
            const int native_bn = bn;
            adapt_gemm_rs_n_grid(config, m, n, 2 * sms, false, supports_n);
            if (bn != native_bn) {
                stages = std::min(stages, 3);
                sms = budget;
                smem = current_size(stages);
            }
        }
    }
    // Keep a warp's complete packets in one row owner on the direct path.
    // Trading M for N retains both the accumulator area and CTA warp count.
    if (m == bm && wm < bm && local_m % 16 == 0 && wm == 2 * local_m && warp_k == bk &&
            bn % (2 * wn) == 0 && ceil_div(n, bn) <= sms &&
            deep_gemm_adaptive::tile_spill_ok(wm / 2, 2 * wn, (bm / wm) * (bn / wn))) {
        const int tiles = ceil_div(n, bn);
        // Splitting the M tile retains its N width for the staged sender.
        const GemmCommTileConfig split{budget, bm / 2, bn, bk, wm / 2, wn, stages, shared_size(stages, bm / 2, bn, bk)};
        // Budget both input traversals when splitting a complete owner tile.
        const int64_t cache_elements = l2 / (2 * sizeof(cutlass::bfloat16_t));
        if (world > 2 && bm / wm >= 4 && wm / 2 > 2 * 16 && 2 * tiles > budget && tiles <= budget &&
                int64_t(n) * k < cache_elements &&
                get_bf16_gemm_rs_shared_packets(split, m, n, k, world, b_n_major) > 0) {
            config = split;
        } else {
            wm /= 2;
            wn *= 2;
        }
    }
    if (wm == wn && wn % 64 == 0 && bm % (2 * wm) == 0) {
        const bool staged_sender = (local_m % (2 * wm) == 0 || can_align_owner_rows(m, world, bm)) &&
            get_bf16_gemm_rs_shared_packets(config, m, n, k, world, b_n_major) > 0;
        const int64_t tiles = int64_t(ceil_div(m, bm)) * ceil_div(n, bn);
        const bool short_owner_tail = owner_tail && m > bm && warp_k == bk && stages == 4 &&
            tiles <= int64_t(sms) * stages && ceil_div(k, bk) <= 8 * stages &&
            deep_gemm_adaptive::tile_spill_ok(2 * wm, wn / 2, (bm / wm) * (bn / wn));
        // Keep the accumulator area while exposing more N warps. A short
        // tail grid uses the same orientation with a shallower pipeline.
        // Full producer waves per owner amortize one more input stage.
        // Retain balanced warps when the streaming weight footprint is
        // large enough to keep that deeper input window useful.
        const bool long_owner = staged_sender && world == 2 && warp_k == bk && stages == 3 &&
            has_bf16_gemm_rs_owner_waves(config, local_m, n, stages + 1) &&
            int64_t(n) * k > l2;
        const auto deeper_smem = long_owner ?
            current_size(stages + 1) : smem;
        if (long_owner && memory.fits(deeper_smem)) {
            ++stages;
            smem = deeper_smem;
        } else if (staged_sender || short_owner_tail) {
            wm *= 2;
            wn /= 2;
            if (short_owner_tail) {
                --stages;
                smem = current_size(stages);
            }
        }
    }
    // Single-M-tile adjustments keep one complete tile after changing warp or input dimensions.
    if (world > 2 && m <= bm) {
        if (owner_tail && packet_rows == 4 && m < wm && bm == wm && ceil_div(n, bn) <= sms) {
            // A full column wave with complete K accumulators already
            // occupies each CU. Keep the native K tile for that grid.
            const bool full_native_wave = world == 4 && warp_k == bk && ceil_div(n, bn) == sms;
            const int next_bk = ceil_div(k, 128) <= 8 * stages ? 128 : bk / 2;
            if (!full_native_wave && stages == 2 && bk >= 2 * 128 && k >= bk && k % next_bk == 0 &&
                    (next_bk == 128 || warp_k < bk) && ceil_div(k, bk) <= 4 * stages) {
                bk = next_bk;
                stages *= 2;
                smem = current_size(stages);
            }
            warp_k = bk;
        }
        // Trim a complete compact M tile when one more M warp reduces
        // padding and accumulator pressure while preserving the column grid.
        if (owner_tail && wm <= m && bm > wm && warp_k == bk &&
                ceil_div(n, bn) <= sms) {
            const int m_warps = bm / wm + 1;
            const int compact_bm = ceil_div(m, m_warps * 16) * m_warps * 16;
            const int compact_wm = compact_bm / m_warps;
            const int warps = m_warps * (bn / wn);
            if (compact_bm < bm && warps <= 2 * deep_gemm_adaptive::WE_PER_CU &&
                    deep_gemm_adaptive::tile_spill_ok(compact_wm, wn, warps)) {
                bm = compact_bm;
                wm = compact_wm;
                smem = current_size(stages);
            }
        }
        if (world >= 8 && local_m < 3 && bm == wm && warp_k == bk) {
            if (bk == 64 && (stages == 2 || std::get<0>(smem) * 8 >= 7 * memory.capacity) &&
                    weight_bytes <= 4 * l2) {
                // With several LLCs of weights, keep the wider streaming tile.
                const int columns = 4 * wn, depth = 2;
                const int blocks = gemm_rs_column_rounds(n, columns, budget);
                const auto bytes = shared_size(depth, bm, columns, bk);
                if (columns < bn && memory.fits(bytes, blocks) &&
                        4 * blocks * 32 <= at::cuda::getCurrentDeviceProperties()->maxThreadsPerMultiProcessor)
                    config = {budget, bm, columns, bk, wm, wn, depth, bytes};
            } else if (bk == 128 && wn == 16 && bn > 64 && stages == 4) {
                // Use spare CUs to retire a complete bulk-word group per warp.
                constexpr int columns = 64;
                const int tiles = ceil_div(n, bn);
                const auto bytes = shared_size(stages, bm, columns, bk);
                const bool underfilled = local_m == 1 && is_single_owner_packet(world, local_m, bn)
                    ? 8 * tiles <= 7 * budget : tiles < budget;
                if (underfilled && ceil_div(n, columns) <= memory.blocks(bytes) * budget)
                    config = {budget, bm, columns, bk, wm, wn, stages, bytes};
            }
        }
        // Pack each partial owner into three bulk words without adding a
        // producer wave. Narrow K only if enough of the input pipeline remains.
        if (world >= 8 && local_m == 3 && bm == 2 * 16 && k % 64 == 0) {
            constexpr int next_bn = 64, max_stages = 4;
            const int columns = ceil_div(n, next_bn);
            const int blocks = ceil_div(columns, budget);
            if (columns >= budget / 2) {
                for (int next_bk : {128, 64}) {
                    if (k % next_bk != 0 || k < max_stages * next_bk)
                        continue;
                    const int next_wn = next_bk == 64 && blocks < max_stages ? 32 : 16;
                    const int min_stages = next_bk == 128 && k / next_bk <= 3 * max_stages ? 3 : max_stages;
                    for (int next_stages = max_stages; next_stages >= min_stages; --next_stages) {
                        const auto candidate = estimate({bm, next_bn, next_bk, bm, next_wn, next_stages});
                        if (candidate.fits(memory, blocks)) {
                            config = candidate.config(budget);
                            warp_k = next_bk;
                            return finish();
                        }
                    }
                }
            }
        }
    }
    const int input_tiles = ceil_div(k, bk);
    // Multi-M-tile adjustments keep the K decomposition and more than one row tile.
    if (world > 2 && m > bm && warp_k == bk) {
        // Halve the M tile when two resident producers can preserve the
        // original waves while using a deeper input pipeline for ragged owners.
        if (owner_tail && wm <= local_m && 2 * local_m < bm &&
                bm >= 4 * wm && bm % (2 * wm) == 0 && stages == 3 &&
                ceil_div(k, bk) <= 4 * (stages + 1) && !memory.fits(smem, 2)) {
            const auto original = gemm_rs_tile_resources(config);
            const auto candidate = estimate({bm / 2, bn, bk, wm, wn, stages + 1});
            const int tiles = original.tiles(m, n), waves = ceil_div(tiles, sms);
            const int tail = tiles - (waves - 1) * sms;
            // Keep wider tiles when the last producer wave is already busy.
            const int next_bm = candidate.tile.bm;
            if (waves > 1 && 3 * tail <= 2 * sms && ceil_div(m, next_bm) * next_bm <= ceil_div(m, bm) * bm &&
                    ceil_div(candidate.tiles(m, n), 2 * budget) <= waves && candidate.resident_blocks() >= 2)
                config = candidate.config(budget);
        }
        // Use otherwise idle CUs to retire smaller square accumulators.
        // A second producer round is useful only if it lowers the work per CU.
        if (m % bm == 0 && local_m >= wm && local_m < bm && bm == bn &&
                wm == wn && wm % 64 == 0 && stages >= 4 &&
                ceil_div(k, bk) <= (cached_weights ? 8 : 4) * stages &&
                8 * std::get<0>(smem) >= 7 * memory.capacity) {
            const int next_warp = wm / 4 * 3, next_tile = bm / 4 * 3;
            const auto candidate = estimate({next_tile, next_tile, bk, next_warp, next_warp, stages});
            const int tiles = gemm_rs_tile_resources(config).tiles(m, n), next_tiles = candidate.tiles(m, n);
            const int64_t next_work = int64_t(next_tiles) * next_tile * next_tile * std::min(sms, tiles);
            const int64_t native_work = int64_t(tiles) * bm * bn * budget;
            if (supports_n(next_tile) && m % next_tile == 0 && tiles < budget && next_tiles <= 2 * budget &&
                    next_work < native_work && candidate.fits(memory))
                config = candidate.config(budget);
        }
        // A ragged owner with multiple row tiles can reduce column work on
        // the slowest CU without changing the number of warps per producer.
        if (owner_tail && local_m >= bm && !can_align_owner_rows(m, world, bm) &&
                ceil_div(m, bm) <= budget && stages >= 3 && wn % 64 == 0) {
            const int next_bn = bn / 4 * 3, next_wn = wn / 4 * 3;
            const int rows = ceil_div(m, bm);
            const int warps = (bm / wm) * (bn / wn);
            const auto next_smem = shared_size(3, bm, next_bn, bk);
            const int64_t capacity = memory.capacity;
            const auto work = [&](int columns, int sms, int64_t bytes) {
                const int resident = std::max(1, std::min(int(capacity / bytes),
                    3 * deep_gemm_adaptive::WE_PER_CU / warps));
                return ceil_div(rows * ceil_div(n, columns), sms * resident) * int64_t(columns);
            };
            if (supports_n(next_bn) && n % next_bn == 0 && std::get<0>(next_smem) <= capacity &&
                    work(next_bn, budget, std::get<0>(next_smem)) + (bn - next_bn) <= work(bn, sms, std::get<0>(smem)) &&
                    deep_gemm_adaptive::tile_spill_ok(wm, next_wn, warps)) {
                config = {budget, bm, next_bn, bk, wm, next_wn, 3, next_smem};
            }
        }
        // Use a second producer wave for smaller accumulators and a deeper
        // K pipeline when two row tiles cover the short owners.
        if (owner_tail && local_m < wm && m <= 2 * bm &&
                stages == 3 && input_tiles <= 4 * stages && wn >= wm &&
                2 * ceil_div(n, bn) <= sms) {
            const int columns = bn / 2, warp_n = wn / 32 * 16, depth = stages + 1;
            if (warp_n > 0 && supports_n(columns) && columns % warp_n == 0 && n % columns == 0 &&
                    2 * ceil_div(n, columns) <= 2 * budget) {
                const auto narrow = estimate({bm, columns, bk, wm, warp_n, depth});
                if (32 * narrow.warps() <= at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock && narrow.fits(memory))
                    config = narrow.config(budget);
            }
        }
    }
    const bool full_column_wave = world >= 8 && local_m == packet_rows && bn > bm &&
                                  ceil_div(n, bn) == sms && bk == 2 * 64 &&
                                  input_tiles >= 2 * stages && input_tiles <= 4 * stages;
    // A narrower input tile can also make two whole-M producers resident.
    if (world > 2 && m == bm && local_m >= 16 && local_m % 16 == 0 &&
            (full_column_wave || bk >= 4 * 64) &&
            2 * std::get<0>(smem) > memory.capacity) {
        constexpr int input_k = 64, depth = 4;
        const auto bytes = shared_size(depth, bm, bn, input_k);
        if (k % input_k == 0 && ceil_div(k, input_k) <= 12 * depth &&
                memory.fits(bytes, full_column_wave ? 1 : 2)) {
            bk = warp_k = input_k;
            stages = depth;
            smem = bytes;
        }
    }
    // A long row-owner grid reuses each weight tile across more rows.
    const int owner_rows = local_m / bm;
    const bool partial_streaming = world == 2 && owner_tail && can_pipeline_bf16_gemm_rs(config, m, n, k, world, b_n_major);
    const bool enough_streaming_rows = !cached_weights && m / bm >= sms;
    const bool enough_owner_work = partial_streaming ? owner_rows >= world * stages
                                                     : owner_rows >= sms || enough_streaming_rows;
    if (world == 2 && wm == wn && wm % 64 == 0 && n % bn == 0 && enough_owner_work &&
            (stages == 4 || (partial_streaming && stages == 3)) &&
            warp_k == bk && input_tiles >= 8 * stages) {
        const int rows = wm + 16;
        const auto taller = estimate({(bm / wm) * rows, bn, bk, rows, wn, 3});
        const auto candidate = taller.config(sms);
        // Keep staged sends on the smaller accumulator tile. The taller
        // tile can use its registers for GEMM when sends drain directly.
        if (taller.fits(memory) && (!partial_streaming ||
                get_bf16_gemm_rs_shared_packets(candidate, m, n, k, world, b_n_major) == 0))
            config = candidate;
    }
    // A full short shard already fits in one column wave. Narrow the K
    // slices so an independent consumer warp can retain the native packet.
    if (world == 2 && m == bm && bm == wm && local_m == packet_rows &&
            warp_k == bk && bk >= 4 * 64 && stages == 2 && ceil_div(n, bn) <= sms) {
        constexpr int input_k = 64, depth = 6;
        const auto bytes = shared_size(depth, bm, bn, input_k);
        if (k % input_k == 0 && memory.fits(bytes, 2)) {
            bk = warp_k = input_k;
            stages = depth;
            smem = bytes;
        }
    }

    // A partial eight-row packet benefits from independent column drains.
    // Use one warp per execution engine and narrow K to fit the column grid
    // while leaving enough input iterations for compact packet emission.
    const bool short_r8 = packet_rows == 8 && m < wm && bm == wm;
    const bool short_r16 = local_m >= 16 && local_m < 2 * packet_rows &&
                           m <= bm && bm == 2 * wm && bk > 64;
    if (world > 4 && owner_tail && (short_r8 || short_r16) && warp_k == bk &&
            k / bk < 3 * stages && cached_weights) {
        constexpr int input_k = 64, depth = 3;
        const int columns = short_r8 ? deep_gemm_adaptive::WE_PER_CU * wn : n / (budget * wn) * wn;
        if (columns > 0 && columns < bn && supports_n(columns) && n % columns == 0 && k % input_k == 0 &&
                k / input_k >= 3 * depth) {
            const auto candidate = estimate({bm, columns, input_k, wm, wn, depth});
            if (candidate.waves(ceil_div(n, columns), budget) == 1) {
                config = candidate.config(budget);
                warp_k = input_k;
            }
        }
    }

    // A narrow input slice sustains a short complete owner's column grid.
    if (world > 2 && m == bm && bm == wm && bm <= 2 * 16 && !owner_tail &&
            local_m <= packet_rows && warp_k == bk && bk >= 128 && k % 64 == 0) {
        constexpr int input_k = 64;
        const int depth = std::clamp(stages * (bk / input_k), 6, 8);
        int columns = bn;
        if (world >= 8 && local_m <= 2 && ceil_div(k, input_k) <= 4 * depth) {
            // Keep a complete owner in one bulk payload and each N tile
            // on a separate CU when the input is already short.
            const int packet_columns = ceil_div(ceil_div(n, sms), 32) * 32;
            if (supports_n(packet_columns) && n % packet_columns == 0 && packet_columns % wn == 0 &&
                    is_single_owner_packet(world, local_m, packet_columns))
                columns = packet_columns;
        }
        const auto candidate = estimate({bm, columns, input_k, wm, wn, depth});
        if (candidate.waves(ceil_div(n, columns), budget) == 1) {
            config = candidate.config(budget);
            warp_k = input_k;
        }
    }
    // Fold two producer rows into one if exchanging their N coverage keeps
    // both grids in one wave and reduces the padded work on each producer.
    if (world > 2 && owner_tail && local_m < wm && bm < m && m <= 2 * bm &&
            wm == wn && wm > 16 && warp_k == bk && stages >= 3 && cached_weights &&
            ceil_div(k, bk) <= 4 * stages && 2 * ceil_div(n, bn) <= sms) {
        const int row_warp = wm - 16, columns = bn / 2;
        const int rows = ceil_div(m, row_warp) * row_warp;
        if (columns % wn == 0 && columns > 0 && supports_n(columns) && ceil_div(n, columns) <= sms &&
                int64_t(rows) * columns < int64_t(bm) * bn) {
            const auto compact = estimate({rows, columns, bk, row_warp, wn, stages});
            if (32 * compact.warps() <= at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock && compact.fits(memory))
                config = compact.config(sms);
        }
    }
    // A tall warp on a resident tile can trade half of each input stage
    // for twice the prefetch depth. Split its M fragment without changing
    // the number of output tiles or the shared-memory footprint.
    if (owner_tail && local_m >= packet_rows && m <= bm && ceil_div(n, bn) <= sms &&
            cached_weights && wm > 2 * wn && stages == 2 && bk >= 256 && bk % 128 == 0 &&
            ceil_div(k, bk) <= 4 * stages && k % (bk / 2) == 0) {
        constexpr int mma_rows = 16;
        const int input_k = bk / 2, depth = 2 * stages;
        const auto bytes = shared_size(depth, bm, bn, input_k);
        int row_warp = wm / (2 * mma_rows) * mma_rows;
        while (bm % row_warp != 0)
            row_warp -= mma_rows;
        for (int column_warp = wn; column_warp <= bn; column_warp += mma_rows) {
            const int warps = (bm / row_warp) * (bn / column_warp);
            if (bn % column_warp == 0 && warps <= 2 * deep_gemm_adaptive::WE_PER_CU &&
                    memory.fits_warps(bytes, 1, row_warp, column_warp, warps)) {
                config = {sms, bm, bn, input_k, row_warp, column_warp, depth, bytes};
                warp_k = input_k;
                break;
            }
        }
    }
    if (b_n_major && !owner_tail)
        adapt_bf16_comm_wave(config, warp_k, m, n, k, b_n_major);
    return finish();
}

struct Bf16GemmRSKernelConfig {
    GemmRSLaunchGeometry launch{};
    int shared_packets = 0;
    bool input_overlap = false;
    int b_cache_policy = 1;
    int compact_min_m = 0;
    bool nonpersistent = false;
    bool split_owner_shards = false;
};

inline Bf16GemmRSKernelConfig get_bf16_gemm_rs_kernel_config(
        const Bf16GemmRSConfig& selected, int m, int n, int k, int world, bool b_n_major) {
    const auto& [config, wk] = selected;
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    const auto resources = gemm_rs_tile_resources(config);
    const int output_warps = resources.warps();
    auto launch = resources.launch_geometry(m, n);
    auto& [tiles, threads, total_smem] = launch;
    const int shared_packets = get_bf16_gemm_rs_shared_packets(config, m, n, k, world, b_n_major);
    total_smem += shared_packets * threads * 16;
    threads *= bk / wk;
    const auto& hw = PpuHwParams::instance();
    const bool input_overlap = tiles > sms && total_smem > hw.tsm_per_cu / 2;
    const auto* properties = at::cuda::getCurrentDeviceProperties();
    const auto memory_policy = deep_gemm_bf16_common::memory_policies_enabled()
        ? deep_gemm_bf16_common::get_memory_execution_policy(m, n, bm, bn, sms, 1, sms,
              properties->multiProcessorCount)
        : deep_gemm_bf16_common::MemoryExecutionPolicy{};
    // Higher source fan-in can amortize partial R8/R16 row compaction over
    // a steady K pipeline. Retain native R4 packets and K-split output.
    const bool compact_partial = world > 4 && m < wm && get_gemm_rs_packet_rows(m / world) > 4 &&
                                 wk == bk && k / bk >= 3 * stages;
    // Leave the full vector register budget to the inlined one-tile reduction.
    const int local_m = m / world, owner_rows = local_m / bm;
    const bool single_wave = memory_policy.nonpersistent && tiles <= sms &&
                             output_warps <= 2 * deep_gemm_adaptive::WE_PER_CU;
    // One-tile CTAs must all be resident. Budget the maximum PPU0015 VREG
    // footprint so the choice is independent of compiler register allocation.
    constexpr int max_vregs_per_thread = 256;
    const int resident_blocks = std::min({hw.tsm_per_cu / total_smem, hw.max_warps_per_cu / output_warps,
        hw.total_vreg_per_cu / (max_vregs_per_thread * output_warps)});
    const bool tiny_shard = world == 8 && m <= bm && local_m <= 2 && !input_overlap && shared_packets == 0 &&
                            tiles <= int64_t(sms) * resident_blocks;
    const bool single_tile = wk == bk && (single_wave || tiny_shard);
    // Splitting peer and local work needs at least a well-populated M wave
    // per shard. Column tiles fill the remaining slots for streaming weights.
    const bool split_owner_shards = shared_packets == 0 && world == 2 &&
        n % bn == 0 && wn % 32 == 0 && wk == bk &&
        (owner_rows >= sms || (stages >= 4 && wm == wn &&
            has_bf16_gemm_rs_owner_waves(config, local_m, n, stages) &&
            int64_t(n) * k > properties->l2CacheSize));
    if (split_owner_shards)
        tiles = resources.tiles(local_m, n);
    return {launch, shared_packets, input_overlap,
            memory_policy.b_cache_policy, compact_partial ? 16 : wm,
            single_tile, split_owner_shards};
}

struct Bf16GemmCommConfig {
    Bf16GemmRSConfig tile;
    int shared_packets = 0;
    int ce_rows = 0;
    bool sum_in_registers = false;
};

// One row tile has no successor to overlap. Trade K parallelism for
// more warps moving packets, subject to the operand layout.
inline bool adapt_bf16_single_wave(Bf16GemmRSConfig& tile, int m, int n, int k, bool nn) {
    auto& [config, wk] = tile;
    auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    const int warps = bm / wm * (bn / wn) * (bk / wk);
    if (m != bm || ceil_div(n, bn) > sms || wm % 32 || wm <= wn || warps >= deep_gemm_adaptive::WE_PER_CU)
        return false;
    if (wk == bk && bk >= 256 && stages <= 3 && k >= 2 * bk) {
        bk /= 2;
        wk = bk;
        stages = 4;
        wm /= 2;
        smem = deep_gemm_bf16_common::get_smem_config(stages, k, bm, bn, bk);
    } else if (!nn && bk == 2 * wk && wn % 32 == 0) {
        wk = bk;
        wm /= 2;
        wn /= 2;
    }
    return true;
}

inline void adapt_bf16_comm_n_grid(GemmCommTileConfig& config, int m, int n, int k, bool b_n_major, int max_grid) {
    auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    const int original = bn;
    adapt_gemm_rs_n_grid(config, m, n, max_grid, false, bf16_comm_n_filter(b_n_major), max_grid, !b_n_major);
    if (bn != original) {
        sms = get_num_sms();
        smem = deep_gemm_bf16_common::get_smem_config(stages, k, bm, bn, bk);
    }
}

inline Bf16GemmCommConfig get_bf16_reduce_scatter_gemm_nn_config(
        const Bf16GemmRSConfig& dense, int m, int n, int k, int world) {
    Bf16GemmCommConfig plan{dense};
    auto& [config, wk] = plan.tile;
    auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    adapt_bf16_comm_wave(config, wk, m, n, k, /*b_n_major=*/true, world > 2 ? m : 0);
    if (adapt_bf16_single_wave(plan.tile, m, n, k, true) || wk != bk) return plan;

    const int budget = get_num_sms();
    const int columns = ceil_div(n, bn);
    // A short K loop leaves little work to hide reduction. Let two blocks share a CU's memory.
    if (k <= 4 * bk && m >= 4 * bm && wm >= wn && int64_t(ceil_div(m, bm)) * columns > sms) {
        const int rows = bm / wm * wn;
        const auto bytes = deep_gemm_bf16_common::get_smem_config(2, k, rows, bn, bk);
        if (m % rows == 0 && GemmRSSmemBudget{}.fits(bytes, 2)) {
            bm = rows;
            wm = wn;
            stages = 2;
            smem = bytes;
        }
    }
    const int64_t tiles = int64_t(ceil_div(m, bm)) * columns;
    const int64_t row_bytes = int64_t(k) * sizeof(at::BFloat16);
    const int64_t tile_bytes = bm * row_bytes, shard_bytes = m * row_bytes;
    constexpr int min_chunk = 512 * 1024, min_shard = 8 * 1024 * 1024;
    // Group complete tiles so a narrow projection can still amortize a CE transfer.
    const int chunk_tiles = int(ceil_div<int64_t>(min_chunk, tile_bytes));
    const bool can_stream = m >= 4 * bm && sms >= 2 && columns <= std::min(32, sms) && chunk_tiles <= 4;
    const int stripes = world == 2 ? 4 : columns;
    const bool uniform = (int64_t(bm) * k / 256) % stripes == 0;
    // Direct exchange has only K/16 flag slots. With fewer producers, CE pays off sooner.
    const int producers = std::min<int64_t>(tiles, sms);
    const bool enough_traffic = (world - 1) * shard_bytes * producers >=
        2LL * min_shard * std::min(producers, k / 16);
    if (world > 2 && can_stream && m % bm == 0 && columns <= bm &&
        ((uniform && tile_bytes >= min_chunk) || enough_traffic)) {
        // Publish a large first tile sooner on short shards.
        plan.ce_rows = tile_bytes >= 2 * min_chunk && shard_bytes <= 2 * min_shard
            ? bm : std::max(2, chunk_tiles) * bm;
        // At most double the stripes without triggering the kernel's lookahead reduction.
        if (plan.ce_rows == bm) {
            const int max_columns = std::min({2 * columns, 32, bm, budget / 2});
            const int max_grid = std::min((m / bm) * max_columns, stages * budget);
            adapt_bf16_comm_n_grid(config, m, n, k, /*b_n_major=*/true, max_grid);
        }
        return plan;
    }
    if (n % bn) return plan;

    // Retain the dense N/K tiles and warp grid. Fit both A streams and B
    // in shared memory, keeping at least three stages to overlap their loads.
    if (world == 2 && m % 16 == 0 && sms >= 2 && shard_bytes >= min_shard &&
        columns >= 2 && columns <= 4 && stages >= 3) {
        const int capacity = gemm_comm_smem_capacity() / (bk * sizeof(at::BFloat16));
        const int levels = std::clamp(capacity / (2 * bm + bn), 3, stages);
        const int row_warps = bm / wm;
        const int warp_m = std::min(wm, (capacity / levels - bn) / (2 * row_warps * 16) * 16);
        const int rows = row_warps * warp_m;
        // A tall warp repeats more A loads and adds than its N reuse can hide.
        if (warp_m <= wn && 2 * rows * row_bytes >= min_chunk && ceil_div(m, rows) * columns > 2 * sms) {
            bm = rows;
            wm = warp_m;
            stages = levels;
            smem = deep_gemm_bf16_common::get_smem_config(stages, k, 2 * bm, bn, bk);
            plan.ce_rows = 2 * bm;
            plan.sum_in_registers = true;
            return plan;
        }
    }

    // Dedicated reducers need enough complete transfers to cover their startup.
    const int chunk_rows = chunk_tiles * bm;
    if (world == 2 && can_stream && uniform && m % 16 == 0 && tiles > 2 * sms &&
        m / chunk_rows >= min_shard / min_chunk) {
        plan.ce_rows = chunk_rows;
        return plan;
    }

    // Direct transfers share the GEMM grid. Give short reductions more warps.
    const int warps = bm / wm * (bn / wn);
    if (wm * 2 != wn || 2 * warps > deep_gemm_adaptive::MAX_WARPS_PER_BLOCK) return plan;
    if (tiles <= sms && m % bm == 0 && warps <= deep_gemm_adaptive::WE_PER_CU) {
        wn /= 2;
    } else if (2 * tiles > 3 * budget && tiles <= 2 * budget && m % (2 * bm) == 0) {
        // Merging a sparse second wave would leave too few blocks to move the shard.
        const auto merged = deep_gemm_bf16_common::get_smem_config(stages, k, 2 * bm, bn, bk);
        if (GemmRSSmemBudget{}.fits_warps(merged, 1, wn, wm, 2 * warps)) {
            bm *= 2;
            std::swap(wm, wn);
            smem = merged;
        }
    }
    return plan;
}

inline Bf16GemmCommConfig get_bf16_gemm_nt_all_gather_config(
        const Bf16GemmRSConfig& dense, int m, int n, int k, int world) {
    Bf16GemmCommConfig plan{dense};
    auto& [config, wk] = plan.tile;
    auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    if (adapt_bf16_single_wave(plan.tile, m, n, k, false) || wk != bk) return plan;
    const int budget = get_num_sms();
    const auto size = [&](int depth) { return deep_gemm_bf16_common::get_smem_config(depth, k, bm, bn, bk); };

    const int64_t capacity = gemm_comm_smem_capacity();
    const bool single_wave = int64_t(ceil_div(m, bm)) * ceil_div(n, bn) <= sms;
    // Balance the input panels of a single direct wave when K can cover a pipeline per rank.
    const int slots = budget / ceil_div(m, 128);
    const bool fit_tail = m % bm && n % bn == 0;
    if (single_wave && !fit_tail && bk == 128 && slots && m % 128 == 0 && k >= 4 * world * bk) {
        const int cols = std::max(128, align(ceil_div(n, slots), 16));
        const int warp_n = cols % 32 == 0 ? 32 : 48;
        const int levels = std::min(4, int(capacity / (2 * (128 + cols) * bk)));
        if (cols % warp_n == 0 && 128 + cols < bm + bn && 128 * cols <= bm * bn && levels >= 3) {
            const auto input = deep_gemm_bf16_common::get_smem_config(levels, k, 128, cols, bk);
            return {{{budget, 128, cols, bk, warp_n == 32 ? 64 : 32, warp_n, levels, input}, wk}};
        }
    }
    // A 2x4 warp grid can stage a wider tile if its successor can drain all peer sends.
    const int compact = 512 / world;
    if (world > 2 && m >= compact) {
        for (int cols = 256; cols >= compact; cols -= 64) {
            if (n % cols) continue;
            const int columns = n / cols;
            // Allow two sends per K step when there is a full wave per rank.
            const int64_t successors = int64_t(ceil_div(m, 128) - 1) * columns;
            const int burst = successors >= world * budget ? 2 : 1;
            const bool wide = cols > compact && successors >= budget &&
                burst * ceil_div(k, 64) >= (cols / 16) * (world - 1);
            const int64_t tiles = int64_t(ceil_div(m, compact)) * columns;
            if (!wide && (cols > 128 || tiles <= budget || (cols > compact && tiles < 2 * budget))) continue;
            const int rows = wide ? 128 : compact, depth = wide ? 64 : 128;
            // Extra padded work only pays off with at least two waves of successor tiles.
            const int64_t work = int64_t(ceil_div(m, rows)) * columns;
            if (single_wave && work - columns < 2 * budget &&
                ceil_div<int64_t>(work, budget) * rows * cols > bm * bn) break;
            const int packets = (rows / 2) * (cols / 4) / 256;
            const int levels = std::min(4, int((capacity - 2 * rows * cols) / (2 * (rows + cols) * depth)));
            if (levels < 2 || ceil_div(k, depth) < packets) continue;
            const auto input = deep_gemm_bf16_common::get_smem_config(levels, k, rows, cols, depth);
            return {{{budget, rows, cols, depth, rows / 2, cols / 4, levels, input}, depth}, packets};
        }
    }

    adapt_bf16_comm_n_grid(config, m, n, k, /*b_n_major=*/false, budget);
    adapt_bf16_comm_wave(config, wk, m, n, k, /*b_n_major=*/false);
    if (n % bn) return plan;
    const auto fit_rows = [&](int row_tiles) {
        const int row_warps = bm / wm;
        wm = align(ceil_div(m, row_tiles * row_warps), 16);
        bm = wm * row_warps;
        smem = size(stages);
    };
    const int row_tiles = ceil_div(m, bm), columns = n / bn, waves = ceil_div(row_tiles * columns, sms);
    if (m % bm && waves == 1) {
        fit_rows(row_tiles);
        return plan;
    }
    const int output_warps = (bm / wm) * (bn / wn);
    if (wm == wn && wn % 64 == 0 && bm % (2 * wm) == 0 &&
        deep_gemm_adaptive::tile_spill_ok(2 * wm, wn / 2, output_warps)) {
        wm *= 2;
        wn /= 2;
    }
    // Use idle slots in the last TP2 wave to give more senders a successor
    // K loop. Keep the warp count and never add another wave.
    if (world == 2 && m >= bm && waves > 1 && ceil_div(k, bk) >= wm * wn / 256) {
        fit_rows(waves * sms / columns);
        const int packets = get_gemm_rs_preferred_shared_packets(config);
        // Keep three input stages when available, even if fewer packets fit.
        adapt_gemm_rs_stages(config, 3, 1, int64_t(packets) * output_warps * 32 * 16, size);
        plan.shared_packets = std::min(packets, get_bf16_gemm_rs_packet_capacity(config, capacity));
    }
    return plan;
}

inline auto get_bf16_gemm_ag_native_config(int m, int n, int k, std::optional<GemmCommTileConfig> configs,
                                           bool b_n_major, int owner_rows = 0) {
    TORCH_CHECK(is_ppu1v5_device(), "AllGather + BF16 GEMM requires PPU0015");
    TORCH_CHECK(m > 0 && n > 0 && n % 2 == 0 && k > 0 && k % 64 == 0, "requires positive M,N,K, even N and K%64=0");
    int wk = 0;
    auto config = configs ? *configs : get_bf16_gemm_comm_tile(m, n, k, b_n_major, wk, owner_rows, true);
    auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    if (!wk)
        wk = bk;
    TORCH_CHECK(bf16_comm_n_filter(b_n_major)(bn) && deep_gemm_adaptive::supports_bf16_swizzle(bk),
                "invalid BF16 AllGather tile for operand layout");
    TORCH_CHECK(sms > 0 && sms <= get_num_sms() && bm > 0 && bn > 0 && wm > 0 && wn > 0 && bm % wm == 0 &&
                    bn % wn == 0 && wm % 16 == 0 && wn % 16 == 0 && bk > 0 && bk % 32 == 0 && wk > 0 && wk % 32 == 0 &&
                    bk % wk == 0 && stages >= 2,
                "invalid AllGather GEMM tile");
    smem = deep_gemm_bf16_common::get_smem_config(stages, k, bm, bn, bk, 2);
    TORCH_CHECK(std::get<0>(smem) <= gemm_comm_smem_capacity(), "AllGather GEMM shared memory exceeds capacity");
    return std::make_pair(config, wk);
}

inline constexpr int kBf16AgSingleWaveRows = 1024;
using Bf16GemmAGTile = std::pair<GemmCommTileConfig, int>;  // Native geometry and warp K.
using ResidentTile = std::tuple<int, int, int, int, int, int>;  // BM, BN, WM, WN, stages, copy CTAs.

enum class Bf16GemmAGRoute { CopyEngine, Resident, WeightExchange };

inline const char* bf16_ag_route_name(Bf16GemmAGRoute route) {
    return route == Bf16GemmAGRoute::Resident ? "resident" :
           route == Bf16GemmAGRoute::WeightExchange ? "weight_exchange" : "ce";
}

struct Bf16GemmAGConfig {
    Bf16GemmAGTile selected;
    bool b_n_major;
    std::optional<ResidentTile> resident;
    int block_k = 64, weight_stages = 0, chunk_rows = 128, warp_k = 0;
    Bf16GemmAGRoute route = Bf16GemmAGRoute::CopyEngine;
    bool vector_store = false, persistent = false, direct_local = false, local_first = false;
};

inline void adapt_bf16_ag_native_tile(Bf16GemmAGConfig& plan, int m, int n, int k, int world) {
    const int cus = get_num_sms(), rows = m / world;
    const int64_t capacity = gemm_comm_smem_capacity();
    auto& [cfg, wk] = plan.selected;
    auto& [sms, bm, bn, bk, wm, wn, stages, smem] = cfg;
    // A half-owner tile can issue one local column task per CU before
    // consuming remote pairs, even when its ordinary math grid is smaller.
    if (world >= 4 && 2 * rows == bm && wk == bk && (bm / wm) * (bn / wn) == 16 &&
            n >= cus * 32 && n <= cus * 128)
        sms = cus;

    // A populated compute grid can amortize vector-store scratch after
    // releasing an input stage; compact grids retain their native depth.
    if (wk == bk && stages == 4 && ceil_div(m, bm) * ceil_div(n, bn) >= 4 * cus && ceil_div(k, bk) <= 16 * stages &&
            std::get<0>(smem) == capacity) {
        stages = 3;
        smem = deep_gemm_bf16_common::get_smem_config(stages, k, bm, bn, bk, 2);
    }
    const int columns = ceil_div(n, bn);
    // Keep the native tile unless a smaller K pipeline can preserve its
    // residency and leave room for vector output scratch.
    const int scratch = 512 * (bm / wm) * (bn / wn);
    if (wk == bk && n % 8 == 0 && ceil_div(m, bm) * columns >= 4 * sms &&
            std::get<0>(smem) + scratch <= capacity)
        plan.vector_store = true;
}

inline int bf16_ag_copy_cost(int packets, int warps, int world, int sources, int count, bool individual) {
    // Producers fan out to every rank; each consumer polls only the owners
    // intersecting its row tile. These are different communication costs.
    const int cache_line_bytes = is_ppu1v5_device() ? 64 : 128;
    const int packet_lines = (256 * int(sizeof(cutlass::bfloat16_t))) / cache_line_bytes;
    return packet_lines * world * ceil_div(packets, count * warps) +
        16 * ceil_div(individual ? sources * count : sources, 32) + count;
}

inline int bf16_ag_copy_actors(int rows, int k, int warps, int world, int sources, int limit, bool individual) {
    const int packets = rows * k / 256;
    const int useful = ceil_div(packets, warps), group = gemm_comm_floor_power_of_two(useful);
    // Admit the next producer quantum: five useful CTAs must not be forced
    // into four producers and an additional complete packet traversal.
    limit = std::min(limit, group == useful ? group : 2 * group);
    std::pair<int, int> best{INT_MAX, 0};
    // Balance copy rounds against publishing and polling more producers.
    // Whole execution groups bound both the search and compiled variants.
    for (int count : {1, 2, 4, 8, 16, 24, 32}) {
        if (count > limit) continue;
        const int cost = bf16_ag_copy_cost(packets, warps, world, sources, count, individual);
        best = std::min(best, std::make_pair(cost, count));
    }
    return best.second;
}

// Compare native row reuse, balanced row pairs and a complete ragged owner. The cost
// follows the longest CU schedule, including local/remote column views and
// output stores; no model or exact problem shape participates in selection.
inline bool select_bf16_ag_ce_wave(GemmCommTileConfig& cfg, const GemmCommTileConfig& native, int wk,
                                     int m, int n, int k, int world, bool b_n_major) {
    const int cus = get_num_sms(), capacity = gemm_comm_smem_capacity(), rows = m / world;
    const int initial_m = std::get<1>(cfg), bk = std::get<3>(cfg);
    if (bk != wk) return false;
    const bool cached = int64_t(2) * n * k <= at::cuda::getCurrentDeviceProperties()->l2CacheSize;
    const int native_waves = ceil_div(ceil_div(m, std::get<1>(native)) *
                                     ceil_div(n, std::get<2>(native)), cus);
    // A narrow NN grid can still overlap remote input with its second wave.
    if (n < cus * 32 && !(b_n_major && native_waves == 2)) return false;
    std::tuple<double, int, int, int> best{std::numeric_limits<double>::infinity(), 0, 0, 0};
    bool vector = false;
    const auto consider = [&](const GemmCommTileConfig& candidate, bool native_tile) {
        const auto& [sms, tm, tn, tk, rm, rn, depth, smem] = candidate;
        if (!bf16_comm_n_filter(b_n_major)(tn)) return;
        const int warps = (tm / rm) * (tn / rn);
        // Preserve the folded one-row tail, which shares a compute tile across
        // ranks. Other partial owners can stage locally when reduced GEMM work
        // pays for the copy; account for that traffic below.
        if (!native_tile && rows >= initial_m && rows % initial_m == 1 && rows % tm > 1) return;
        // Additional row reuse must not extend the native tile's readiness
        // dependency. Always keep the native geometry in the comparison.
        if (!native_tile && tm > initial_m && gemm_ag_max_sources(m, tm, world) >
                gemm_ag_max_sources(m, initial_m, world)) return;
        if (tk != bk || (!native_tile && !deep_gemm_adaptive::tile_spill_ok(rm, rn, warps))) return;
        // A tile spanning at least two shards can only use staged input.
        // Otherwise reserve registers for the local input descriptor too.
        const int register_limit = std::min(256, 512 / ceil_div(warps, deep_gemm_adaptive::WE_PER_CU) / 8 * 8);
        const int registers = rm * rn / 32 + (rm + rn) / 2 + 20 + (tm < 2 * rows ? 16 : 0);
        if (!native_tile && registers > register_limit) return;
        const Bf16AgWaveLayout view(m, n, k, world, cus, tm, tn, bk, rm, rn, wk, depth, false);
        if (view.paired) return;
        // Avoid an extra narrow-column wave merely to lower register use.
        const int waves = ceil_div(ceil_div(m, tm) * ceil_div(n, tn), cus);
        // With less than a pipeline of full panels, a sub-MMA tail
        // cannot amortize the extra wave.
        const int tail = rows % initial_m;
        const bool short_tail = tail > 0 && tail < 16 && rows / initial_m < depth;
        if (waves > native_waves + (short_tail ? 0 : 1)) return;
        // Price repeated owner descriptors for complete native windows;
        // rank ragged owners by their compact math and traffic schedule.
        const bool owner_window = rows % initial_m == 0;
        const int sources = owner_window ? gemm_ag_max_sources(m, tm, world) : 1;
        int64_t math = 0, traffic = 0;
        if (view.split_owner) {
            const int local = ceil_div(n, view.owner_bn), remote = (world - 1) * ceil_div(n, tn);
            for (int cu = 0; cu < cus; ++cu) {
                const bool owner = cu < local;
                const int first = cu + (owner ? cus : 0) - local;
                const int jobs = std::max(0, ceil_div(remote - first, cus));
                math = std::max(math, int64_t(tm) * (owner * view.owner_bn + jobs * tn));
                traffic = std::max(traffic, int64_t(owner) * (sources * tm + 2 * view.owner_bn) + jobs * (sources * tm + 2 * tn));
            }
        } else {
            math = int64_t(waves) * tm * tn;
            traffic = int64_t(waves) * (sources * tm + 2 * tn);
        }
        // A full column wave already supplies CU parallelism. Allow modest
        // padding only when taller tiles reduce the repeated weight loads.
        const int64_t native_math = int64_t(native_waves) * std::get<1>(native) * std::get<2>(native);
        const bool tall = tm > initial_m && tn == std::get<2>(native) && tm == 2 * rm;
        if (!native_tile && !cached && ceil_div(n, std::get<2>(native)) >= cus &&
                math > (tall ? 1.03 : 1.0) * native_math) return;
        const bool packed = !view.enabled && (m % tm == 0 || tall) && n % 8 == 0 &&
            ceil_div(m, tm) * ceil_div(n, tn) >= 2 * cus &&
            2 * depth * (tm + tn) * bk + 512 * warps <= capacity;
        double score = std::max(math / 8.0, (cached ? 8.0 : 16.0) * traffic * (1.0 + 1.0 / depth)) * k +
            (packed ? 8 : 32) * math +
            (owner_window ? 65536.0 * waves * ceil_div(warps, deep_gemm_adaptive::WE_PER_CU) * (k / bk) : 0);
        if (rows % tm > 1 && rows % initial_m == 0)
            score += 4.0 * rows * k;  // Read and write the local BF16 shard.
        const auto key = std::make_tuple(score, tm, tn, depth);
        if (key >= best) return;
        best = key; vector = packed; cfg = candidate;
    };
    // Compare the actual native N/warp geometry, including widths outside
    // the bounded refinement ladder. A refinement must improve its cost.
    consider(cfg, false);
    consider(native, true);
    const double reference_cost = std::get<0>(best);
    const GemmCommTileConfig reference = cfg;
    const bool reference_vector = vector;
    for (int tm : {initial_m, rows, gemm_comm_floor_power_of_two(rows),
                   m > initial_m ? ceil_div(ceil_div(m, 2), 64) * 64 : initial_m,
                   m > initial_m ? ceil_div(ceil_div(m, 4), 64) * 64 : initial_m}) {
        if (tm > 512 || tm % 64) continue;
        for (int tn : {128, 192, 256, 320, 384}) {
            const int rm = tm / 4, rn = tn / 4;
            if (rm > 128) continue;
            const int maximum = std::min({4, k / bk, capacity / (2 * (tm + tn) * bk)});
            for (int depth = 2; depth <= maximum; ++depth)
                consider(GemmCommTileConfig{cus, tm, tn, bk, rm, rn, depth, {}}, false);
        }
    }
    // With at least one full column wave, trade one row tile for B reuse.
    const int tn = std::get<2>(cfg), row_tiles = ceil_div(m, initial_m);
    if (row_tiles > 1 && n / tn >= cus && tn % 128 == 0 && n % tn == 0) {
        const int tm = ceil_div(m, (row_tiles - 1) * 32) * 32, depth = std::get<6>(native);
        if (tm <= 256 && 2 * depth * (tm + tn) * bk <= capacity)
            consider(GemmCommTileConfig{cus, tm, tn, bk, tm / 2, tn / 8, depth, {}}, false);
    }
    // Do not replace established geometry for a marginal estimated gain.
    if (std::get<0>(best) >= 0.97 * reference_cost) {
        cfg = reference;
        vector = reference_vector;
    }
    return vector;
}

// A narrow grid needs earlier publication. More column work can amortize
// a larger transfer. Round both layouts to the same 128-row boundary.
inline int bf16_ag_ce_chunk_rows(int rows, int k, int columns, int cus) {
    const int target_bytes = (2 * columns <= cus ? 1 : 4) * 1024 * 1024;
    return std::min(rows, std::max(128, target_bytes / (2 * k) / 128 * 128));
}

inline void adapt_bf16_ag_ce_geometry(Bf16GemmAGConfig& plan, int m, int n, int k, int world) {
    const auto& [previous, previous_wk] = plan.selected;
    const auto& [pcu, pm, pn, pk, pwm, pwn, ps, psmem] = previous;
    if (Bf16AgWaveLayout(m, n, k, world, pcu, pm, pn, pk, pwm, pwn, previous_wk, ps, plan.vector_store).paired) {
        const int cus = get_num_sms(), rows = m / world, columns = ceil_div(n, pn);
        const int64_t shard_bytes = int64_t(rows) * k * 2;
        // Keep paired publications on complete panels when balancing the two dies.
        plan.chunk_rows = bf16_ag_ce_chunk_rows(rows, k, columns, cus);
        if (rows % 128 && shard_bytes <= 4 * 1024 * 1024)
            plan.chunk_rows = shard_bytes <= 1024 * 1024 ? rows : ceil_div(rows, 2);
        if (columns <= 2 && shard_bytes >= 512 * 1024)
            plan.chunk_rows = shard_bytes <= 2 * 1024 * 1024 ? rows :
                std::min(rows, ceil_div(ceil_div(rows, 2), pm) * pm);
        const int publication_rows = std::min(pm, 128);
        if (columns > 2 && rows <= plan.chunk_rows && rows >= 2 * publication_rows && shard_bytes >= 512 * 1024)
            plan.chunk_rows = std::min(rows, ceil_div(ceil_div(rows, 2), publication_rows) * publication_rows);
        if (rows % pm == 0 && rows <= 2 * pm && rows / pm * columns >= pcu && shard_bytes <= 4 * 1024 * 1024)
            plan.chunk_rows = rows;
        return;
    }
    auto [cfg, wk] = plan.selected;
    auto& [sms, bm, bn, bk, wm, wn, stages, smem] = cfg;
    const int cus = get_num_sms(), capacity = gemm_comm_smem_capacity(), rows = m / world;
    // Remove padded N work without adding a column tile. This also keeps
    // the native warp count when a three-atom tile becomes two atoms.
    const int width = gemm_comm_floor_power_of_two(bn), n_warps = bn / wn;
    if (width < bn && ceil_div(n, width) == ceil_div(n, bn) && width % (16 * n_warps) == 0) {
        bn = width; wn = width / n_warps;
    }
    const int owner_tile = ceil_div(rows, ceil_div(rows, bm));
    if (rows >= bm && rows % bm && rows % owner_tile == 0 && owner_tile % 64 == 0 && bk == wk && bn % 64 == 0) {
        bm = owner_tile; wm = bm / 4; wn = bn / 4;
    }
    // Fill the available CU wave. Use whole copy atoms rather
    // than halving a three-atom N tile into unsupported warp rectangles.
    if (ceil_div(m, bm) * ceil_div(n, bn) < cus && bk == wk) {
        const int columns = ceil_div(cus, ceil_div(m, bm));
        const int width = gemm_comm_floor_power_of_two(std::max(64, n / columns));
        const int warp_n = std::max(16, wn / 2 / 16 * 16);
        const int row_tiles = ceil_div(m, bm);
        const int64_t native_work = int64_t(bm) * bn;  // The native grid fits in one wave.
        const int64_t next_work = int64_t(ceil_div(row_tiles * ceil_div(n, width), cus)) * bm * width;
        // Equal padded math is useful only if the complete finer grid can
        // reside together. Preserve the native input box while deepening it.
        const int depth = std::min({4, std::max(2, k / bk), stages * (bm + bn) / (bm + width)});
        const auto bytes = deep_gemm_bf16_common::get_smem_config(depth, k, bm, width, bk, 2);
        const int warps = (bm / wm) * (width / warp_n);
        const int blocks = ceil_div(row_tiles * ceil_div(n, width), cus);
        if (width < bn && depth >= 2 && next_work <= native_work && width % warp_n == 0 && warps >= 4 &&
                gemm_rs_resident_blocks(wm, warp_n, warps, std::get<0>(bytes)) >= blocks) {
            bn = width; wn = warp_n; stages = depth; sms = cus;
            if (ceil_div(m, bm) * ceil_div(n, bn) < cus && bm % 64 == 0 && bn % 64 == 0) {
                wm = bm / 4; wn = bn / 4;
            }
        }
    }
    // A one-row owner tail can use the existing folded epilogue. Budget
    // weight staging for every full row tile, including its padded CU wave.
    if (world >= 4 && rows > 256 && rows % 16 == 1 && wk == bk && bn % 256 == 0) {
        const auto score = [&](int tile) {
            const bool folded = rows % tile == 1;
            const int columns = ceil_div(n, bn);
            const int count = folded ? (world * (rows / tile) + 1) * columns : ceil_div(m, tile) * columns;
            return (ceil_div(count, cus) + double(count) / cus) * (tile + 2 * bn);
        };
        std::pair<double, int> best{score(bm), -bm};
        for (int tile : {64, 128, 256, 512}) {
            if (rows % tile == 1 && world <= tile && 2 * stages * (tile + bn) * bk <= capacity)
                best = std::min(best, std::make_pair(score(tile), -tile));
        }
        if (-best.second != bm) {
            bm = -best.second; wm = bm / 4; wn = bn / 4;
        }
    }
    const bool vector = select_bf16_ag_ce_wave(cfg, previous, wk, m, n, k, world, plan.b_n_major);
    sms = std::min(cus, ceil_div(m, bm) * ceil_div(n, bn));
    plan.selected = get_bf16_gemm_ag_native_config(m, n, k, cfg, plan.b_n_major);
    plan.selected.second = wk;
    plan.vector_store = vector;
    plan.chunk_rows = bf16_ag_ce_chunk_rows(rows, k, ceil_div(n, bn), cus);
    const int64_t shard = int64_t(rows) * k * 2;
    if (rows % 128 && rows <= 3 * plan.chunk_rows)
        plan.chunk_rows = shard <= 1024 * 1024 ? rows : ceil_div(rows, 2);
    const int tiles = ceil_div(m, bm) * ceil_div(n, bn);
    // A math tile covering the whole owner cannot consume a partial chunk.
    if (rows <= bm || (ceil_div(n, bn) <= 2 && shard <= 2 * 1024 * 1024)) {
        plan.chunk_rows = rows;
    } else if (rows >= 128 && shard >= 512 * 1024 && tiles <= 2 * cus) {
        // Let both copy engines feed the first panel when narrow NN consumers have a successor.
        const bool stream = plan.b_n_major && n < cus * 32 && tiles > cus && plan.chunk_rows < bm;
        if (!stream) plan.chunk_rows = ceil_div(rows, 2);
    }
    // A balanced warp rectangle can avoid descriptor spills at an owner
    // boundary. Keep the communication window and the number of output warps.
    if (vector && rows == bm && wk == bk && wm % 32 == 0) {
        const int warps = (bm / wm) * (bn / wn);
        const int limit = std::min(256, 512 / ceil_div(warps, deep_gemm_adaptive::WE_PER_CU) / 8 * 8);
        const int registers = wm * wn / 32 + (wm + wn) / 2 + 20 + 24;
        const int tm = bm / 2, tn = 2 * gemm_comm_floor_power_of_two(bn - 1);
        const int rm = wm / 2, rn = tn * wn / bn;
        const int depth = std::min({4, k / bk,
            (capacity - 512 * warps) / (2 * (tm + tn) * bk)});
        const auto work = [&](int tile_m, int tile_n) {
            const int count = ceil_div(m, tile_m) * ceil_div(n, tile_n);
            return (ceil_div(count, cus) + double(count) / cus) * tile_m * tile_n;
        };
        if (registers > limit && tn * wn % bn == 0 && rn % 16 == 0 && rn <= 128 && depth >= 2 &&
                rm * rn / 32 + (rm + rn) / 2 + 20 + 24 <= limit &&
                deep_gemm_adaptive::tile_spill_ok(rm, rn, warps) &&
                work(tm, tn) < 0.97 * work(bm, bn)) {
            bm = tm; bn = tn; wm = rm; wn = rn; stages = depth;
            sms = std::min(cus, ceil_div(m, bm) * ceil_div(n, bn));
            plan.selected = get_bf16_gemm_ag_native_config(m, n, k, cfg, plan.b_n_major);
            plan.selected.second = wk;
        }
    }
}

// Prefer independent output warps before partitioning K. A full-K preload
// avoids a terminal shared-memory reduction, including for streaming weights.
inline int bf16_ag_warp_k(int output_warps, int bk, int wm, int wn, int k, int depth) {
    if (k <= depth * bk && output_warps >= 4) return bk;
    const int target = wm * wn <= 2 * 16 * 16 ? 32 : wm * wn <= 4 * 16 * 16 ? 16 : 8;
    constexpr int minimum_k = 64;
    int best_parts = 1, best = std::abs(output_warps - target);
    for (int parts = 2; bk / parts >= minimum_k && output_warps * parts <= 32; parts *= 2) {
        const int warps = output_warps * parts, score = std::abs(warps - target) + parts - 1;
        if (score < best || (score == best && output_warps * best_parts < 8 && warps >= 8)) {
            best = score; best_parts = parts;
        }
    }
    return bk / best_parts;
}

// Keep a bounded activation working set while allowing ragged shards to use
// the same persistent kernel as their neighboring aligned shapes.
inline int64_t bf16_ag_persistent_input_budget() {
    return at::cuda::getCurrentDeviceProperties()->l2CacheSize / 2;
}

// The widest complete shard divisor that still fills most of a CU wave.
// Share this choice between dispatch and the rank-major GEMM launcher.
inline int bf16_ag_weight_columns(int rank_tiles, int columns, int cus) {
    for (int width = columns; width >= 64; width -= 64)
        if (columns % width == 0 && 5 * rank_tiles * (columns / width) >= 4 * cus)
            return width;
    return columns;
}

// Reduce narrow-column input work only when the larger box removes a CU wave.
inline void balance_bf16_ag_ce_waves(Bf16GemmAGConfig& plan, int m, int n, int k) {
    if (plan.vector_store) return;
    const auto [cus, bm, bn, bk, wm, wn, stages, smem] = plan.selected.first;
    const int waves = ceil_div(ceil_div(m, bm) * ceil_div(n, bn), cus);
    if (ceil_div(n, 16) > cus / 2 || ceil_div(n, bn) != 2 ||
            wm < 4 * wn || waves <= 1 || k / bk < 4 * stages) return;
    const int tm = 2 * gemm_comm_floor_power_of_two(bm - 1);
    const int tn = ceil_div(n, 16) * 16;
    if (!bf16_comm_n_filter(plan.b_n_major)(tn)) return;
    const int rm = tm / 2, rn = tn / deep_gemm_adaptive::WE_PER_CU;
    const int depth = std::min(stages, int(gemm_comm_smem_capacity() / (2 * (tm + tn) * bk)));
    const int next_waves = ceil_div(ceil_div(m, tm) * ceil_div(n, tn), cus);
    if (rm > 128 || rm % 16 || rn % 16 || tn % rn || depth < 2 ||
            next_waves >= waves || next_waves * (tm + 2 * tn) >= waves * (bm + 2 * bn)) return;
    plan.selected = get_bf16_gemm_ag_native_config(m, n, k,
        GemmCommTileConfig{cus, tm, tn, bk, rm, rn, depth, {}}, plan.b_n_major);
}

inline void select_bf16_ag_ce(Bf16GemmAGConfig& plan, int m, int n, int k, int world) {
    adapt_bf16_ag_native_tile(plan, m, n, k, world);
    adapt_bf16_ag_ce_geometry(plan, m, n, k, world);
    balance_bf16_ag_ce_waves(plan, m, n, k);
    const int rows = m / world, panel = std::get<1>(plan.selected.first);
    // A balanced die transfer must not split a nearly complete input panel.
    // Publish one panel at a time for these short two-transfer owners.
    if (rows >= 2 * panel && ceil_div(rows, plan.chunk_rows) == 2 &&
            plan.chunk_rows > panel && plan.chunk_rows <= 2 * panel + 16 && plan.chunk_rows % panel &&
            ceil_div(rows, panel) * (world - 1) <= 2 * std::get<6>(plan.selected.first))
        plan.chunk_rows = panel;
}

inline bool prefer_bf16_ag_weight_exchange(int rows, int n, int k, int world, int cus) {
    // Exchange narrow projections only when both transfers together
    // save at least a third of the activation traffic and fill most of a CU wave.
    if (n > 256 || n % 64 || k % 128 || rows < 2 * n ||
            3 * int64_t(n) * (k + int64_t(rows)) > 2 * int64_t(rows) * k)
        return false;
    const int rank_tiles = ceil_div(rows, 256) * world;
    const int block_columns = bf16_ag_weight_columns(rank_tiles, n, cus);
    return 5 * rank_tiles * (n / block_columns) >= 4 * cus;
}

inline void select_bf16_ag_resident(Bf16GemmAGConfig& plan, int m, int n, int k, int world) {
    const int cus = get_num_sms(), rows = m / world, capacity = gemm_comm_smem_capacity();
    const auto* properties = at::cuda::getCurrentDeviceProperties();
    // The narrow consumer score accounts for both activation phases and B.
    const bool cached = int64_t(2) * n * k + int64_t(4) * m * k <= properties->l2CacheSize;
    const bool cached_weights = int64_t(2) * n * k <= properties->l2CacheSize;
    const auto& [cfg, wk] = plan.selected;
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = cfg;
    const Bf16AgWaveLayout layout(m, n, k, world, sms, bm, bn, bk, wm, wn, wk, stages, plan.vector_store);
    if (layout.paired && world - 1 > stages) return;
    // The tiny kernel stages contiguous K rows of B directly.
    if (!plan.b_n_major && m <= 16 && k % 128 == 0) {
        const int tile = tiny_bf16_rows(m), parts = tiny_bf16_parts(m);
        const int count = ceil_div(n, tile) * parts, spare = cus - count;
        if (n % tile == 0 && tiny_bf16_counters_fit(m, n) &&
            tiny_bf16_shared_bytes(m, k) <= capacity && spare > 0) {
            const int copies = gemm_comm_floor_power_of_two(std::min({32, spare, ceil_div(n, tile)}));
            plan.route = Bf16GemmAGRoute::Resident; plan.resident = std::make_tuple(16, tile, 16, 16, 2, copies);
            plan.block_k = 16; plan.weight_stages = 0;
            return;
        }
    }
    const bool narrow = ceil_div(n, 16) <= cus / 2;
    const bool whole_source_work = cached && narrow && rows >= 2 * wm;
    // With a complete MMA row and a tail, a tile spanning four or more
    // owners exposes the cost of sending each packet to the full group.
    const bool ragged_fanout = rows > 16 && rows % 16 != 0 && 3 * rows < bm;
    const bool can_iterate = m > 16 && k >= 512 && !layout.enabled;
    std::vector<int> row_tiles{32, 64, 128, 256, 512, bm};
    // Include one or two tiles per source as well as global row reuse.
    for (int quantum : {16, 32, 64, 128})
        for (int split : {1, 2, 4, world, 2 * world})
            row_tiles.push_back(ceil_div(ceil_div(m, split), quantum) * quantum);
    // Include the smallest NN row tile that fits the current column grid into one wave.
    const int row_slots = cus / ceil_div(n, bn);
    if (plan.b_n_major && row_slots)
        row_tiles.push_back(align(ceil_div(m, row_slots), 16));
    std::sort(row_tiles.begin(), row_tiles.end());
    row_tiles.erase(std::unique(row_tiles.begin(), row_tiles.end()), row_tiles.end());
    std::tuple<double, int, int, int> best{std::numeric_limits<double>::infinity(), 0, 0, 0};
    // Estimate publication costs from the input size. The final tile count
    // determines whether a smaller input also needs the persistent schedule.
    const bool large_grid = m > kBf16AgSingleWaveRows;
    const int max_tiles = cached_weights && (large_grid || can_iterate) ? 2 * cus : cus;
    constexpr int group = deep_gemm_adaptive::WE_PER_CU;
    // Rank legal pipelines for a given tile. Preserve candidate order for ties.
    const auto consider = [&](int tm, int tn, int wm, int wn, int count, int source_count) {
        const int output_warps = (tm / wm) * (tn / wn);
        for (int tk : {64, 128, 256, 512}) {
            if (k % tk) continue;
            const int maximum = std::min({tk >= 512 ? 3 : 4, k / tk, capacity / (2 * (tm + tn) * tk)});
            const int wk = bf16_ag_warp_k(output_warps, tk, wm, wn, k, maximum);
            const int warps = output_warps * tk / wk;
            if (warps < 4 || warps > 32 || !deep_gemm_adaptive::tile_spill_ok(wm, wn, warps)) continue;
            for (int depth = maximum; depth >= 2; --depth) {
                const int shared = 2 * depth * (tm + tn) * tk;
                if ((tk / wk - 1) * tm * tn * 4 > shared) continue;
                const int copy_limit = std::min({32, count, cus});
                // Price only critical owners when the remaining sends can overlap.
                const int destinations = whole_source_work || ragged_fanout ? world : source_count;
                const int copy_warps = whole_source_work ? std::min(warps, 2 * deep_gemm_adaptive::WE_PER_CU) : warps;
                const int copies = bf16_ag_copy_actors(rows, k, copy_warps, destinations, source_count,
                                                       copy_limit, large_grid);
                const int waves = ceil_div(count, cus);
                const double coverage = std::max(1.0,
                    double((whole_source_work ? 2 : 1) * deep_gemm_adaptive::WE_PER_CU) / warps);
                const double compute = double(waves) * tm * tn * k * coverage / 8;
                // Separate row CTAs still stage B independently,
                // even when the complete weight matrix fits LLC.
                const double pipeline = cached_weights && k / tk <= depth
                    ? 1.0 + 128.0 / (depth * tk) : 1.0 + 1.0 / depth;
                const double memory = 16.0 * (waves + double(count) / cus) * (tm + 2 * tn) * k *
                    coverage * pipeline;
                const double operands = 8.0 * waves * (tm * (tn / wn) + tn * (tm / wm)) * k;
                const double control = 65536.0 * waves * ceil_div(output_warps, group) * (k / tk);
                const double startup = cached ? 0 : 32.0 * waves * (tm + tn) * tk;
                const double accumulator_pressure = double(wm) * wn / 4096;
                const double reduction = 128.0 * waves * (tk / wk - 1) * tm * tn;
                // Producers transfer complete row packets, independently
                // of the consumer's M tile. Price the longest copy loop
                // and its publication fan-in, using the same cost as
                // producer selection.
                const double communication = 65536.0 * bf16_ag_copy_cost(
                    rows * k / 256, copy_warps, destinations, source_count, copies, large_grid);
                const double score = (std::max(compute, memory) + operands + control + startup + reduction + communication) *
                    (1.0 + double(ceil_div(warps, group) * group - warps) /
                        (properties->maxThreadsPerMultiProcessor / properties->warpSize) * accumulator_pressure) *
                    (cached_weights ? (1.0 + accumulator_pressure / 4) * (n % tn ? 1.04 : 1.0) : 1.0) *
                    (whole_source_work && rows > tm ? double(ceil_div(rows, tm) * tm) / rows : 1.0);
                // Require a useful gain before giving up input-pipeline depth.
                if (whole_source_work && plan.resident && depth < std::get<4>(*plan.resident) &&
                        score >= 0.97 * std::get<0>(best)) continue;
                const auto key = std::make_tuple(score, -std::min(warps, 16), wm * wn, -tm);
                if (key >= best) continue;
                best = key;
                int weights = k / tk <= 4 * depth ? std::min(depth, 2) : depth;
                if (narrow) weights = std::min(weights, 2);
                plan.resident = std::make_tuple(tm, tn, wm, wn, depth, copies);
                plan.block_k = tk;
                plan.weight_stages = weights;
                plan.warp_k = wk;
            }
        }
    };

    for (int tm : row_tiles) {
        if (tm > 512 || tm % 16) continue;
        const int row_count = ceil_div(m, tm), slots = cus / row_count;
        if (!slots) continue;
        const int source_count = gemm_ag_max_sources(m, tm, world);
        std::vector<int> widths{16, 32, 48, 64, 80, 96, 128, 160, 192, 256, 320, 384, bn};
        for (int quantum : {16, 32, 64}) widths.push_back(ceil_div(ceil_div(n, slots), quantum) * quantum);
        std::sort(widths.begin(), widths.end());
        widths.erase(std::unique(widths.begin(), widths.end()), widths.end());
        for (int tn : widths) {
            if (!bf16_comm_n_filter(plan.b_n_major)(tn)) continue;
            if (tn > 384 || (!can_iterate && n > cus * tn) || (narrow && n % tn)) continue;
            const int count = row_count * ceil_div(n, tn);
            if (count > max_tiles) continue;
            for (int wm = 16; wm <= std::min(tm, 128); wm += 16) {
                if (tm % wm) continue;
                for (int wn = 16; wn <= std::min(tn, 128); wn += 16) {
                    if (tn % wn) continue;
                    consider(tm, tn, wm, wn, count, source_count);
                }
            }
        }
    }
    if (!plan.resident) return;
    auto& [tm, tn, resident_wm, resident_wn, depth, copies] = *plan.resident;
    const int output_warps = (tm / resident_wm) * (tn / resident_wn);
    // Merge short BK64 stages without changing storage or introducing a K reduction.
    if (plan.block_k == 64 && plan.warp_k == 64 && k % 128 == 0 && depth >= 4 && depth % 2 == 0 &&
            k <= 2 * depth * plan.block_k && output_warps >= 4) {
        plan.block_k = plan.warp_k = 128;
        depth /= 2;
        plan.weight_stages = std::min(plan.weight_stages, depth);
    }
    const int count = ceil_div(m, tm) * ceil_div(n, tn);
    // Keep the selected output box while reducing K accumulation fan-in.
    if (plan.block_k >= 256 && output_warps * plan.block_k / 128 >= 4)
        plan.warp_k = std::max(128, plan.warp_k);
    const int warps = output_warps * plan.block_k / plan.warp_k;
    // Resolve the schedule before JIT. One CTA per CU can iterate over
    // the second math wave without compiling a speculative full grid.
    plan.persistent = large_grid || count > cus;
    const int copy_limit = std::min({32, count, cus});
    const int copy_warps = whole_source_work ? std::min(warps, 2 * deep_gemm_adaptive::WE_PER_CU) : warps;
    copies = bf16_ag_copy_actors(rows, k, copy_warps, world,
                                gemm_ag_max_sources(m, tm, world), copy_limit, large_grid);
    // Use all producers if even a full wave needs more than two copy rounds.
    if (ragged_fanout && rows * k / 256 > 2 * copy_limit * copy_warps)
        copies = copy_limit;
    // One extra packet traversal can repay a smaller readiness fan-in.
    else if (!whole_source_work && plan.block_k >= 256 && copies >= 4 &&
            ceil_div(rows * k / 256, (copies / 2) * warps) <= ceil_div(rows * k / 256, copies * warps) + 1)
        copies /= 2;
    plan.route = Bf16GemmAGRoute::Resident;
}

// Explicit tiles use CE directly. Automatic selection starts from one native
// query, then chooses a single transport and schedule before compilation.
inline Bf16GemmAGConfig select_bf16_gemm_ag_config(int m, int n, int k, int world,
                                                   const Bf16GemmAGTile& native, bool ce_available, bool b_n_major) {
    Bf16GemmAGConfig plan{native, b_n_major};
    const int rows = m / world, cus = get_num_sms();
    const int64_t cache = at::cuda::getCurrentDeviceProperties()->l2CacheSize;
    const int64_t activation_bytes = int64_t(m) * k * 2;
    const bool phase_fits = activation_bytes <= cache - int64_t(n) * k * 2;
    if (!b_n_major && ce_available && !phase_fits && prefer_bf16_ag_weight_exchange(rows, n, k, world, cus)) {
        plan.route = Bf16GemmAGRoute::WeightExchange;
        return plan;
    }
    select_bf16_ag_ce(plan, m, n, k, world);
    // Resident candidates use the CE geometry as their starting point.
    const bool bounded_shard = k <= 8192 && int64_t(rows) * k % 256 == 0 &&
        activation_bytes / world <= bf16_ag_persistent_input_budget();
    const bool bounded_grid = m <= kBf16AgSingleWaveRows ||
        (k >= 512 && activation_bytes <= cache && (n > cus * 16 || phase_fits));
    if (bounded_shard && (bounded_grid || !ce_available))
        select_bf16_ag_resident(plan, m, n, k, world);
    if (b_n_major && plan.route == Bf16GemmAGRoute::CopyEngine)
        adapt_bf16_comm_wave(plan.selected.first, plan.selected.second, m, n, k, b_n_major, rows);
    return plan;
}

} // namespace deep_gemm::gemm_comm
