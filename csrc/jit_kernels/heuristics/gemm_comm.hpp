#pragma once

#include <string>
#include <variant>

#include "common_bf16_gemm_comm.hpp"
#include "ppu0015/common_fp8_blockwise_gemm_comm.hpp"
#include "ppu0015/common_fp8_channelwise_gemm_comm.hpp"

namespace deep_gemm::gemm_comm {

enum class GemmCommKind { BF16, FP8Blockwise, FP8Channelwise };

using GemmRSConfig = std::pair<GemmCommTileConfig, int>;

inline GemmRSConfig select_gemm_rs_config(GemmCommKind kind, const GemmCommShape& shape, int world,
                                         const std::optional<GemmCommTileConfig>& configs = std::nullopt,
                                         bool b_n_major = false) {
    const auto [m, n, k] = shape;
    if (kind == GemmCommKind::BF16)
        return get_bf16_gemm_rs_config(m, n, k, world, configs, b_n_major);
    if (kind == GemmCommKind::FP8Channelwise)
        return {get_channelwise_gemm_rs_config(m, n, k, world, configs), 0};
    return {get_blockwise_gemm_rs_config(m, n, k, world, configs), 0};
}

// Selection is independent of storage, stream state and JIT compilation.
using GemmAGConfig = std::variant<Bf16GemmAGConfig, Fp8GemmAGConfig>;

inline bool bf16_ag_direct_local(const Bf16GemmAGConfig& plan, GemmCommShape shape, int world) {
    const auto& [config, wk] = plan.selected;
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    return Bf16AgWaveLayout(shape.m, shape.n, shape.k, world, sms, bm, bn, bk, wm, wn, wk,
                            stages, plan.vector_store).enabled;
}

inline Fp8GemmAGConfig select_prequantized_gemm_ag(GemmCommShape shape, int world, bool channelwise) {
    const auto [m, n, k] = shape;
    auto plan = channelwise ? select_channelwise_gemm_ag_config(m, n, k, world, true)
                            : select_blockwise_gemm_ag_config(m, n, k, world);
    const Fp8GemmAGResources r{m, n, k, world, get_num_sms()};
    if (r.fits_peer_window() || r.rows() > 32768 || r.cus <= world || plan.warp_k > 1 || plan.split_k_parts > 1)
        return plan;
    const auto tile = resolve_fp8_ag_tile(plan, shape, world, channelwise);
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = tile;
    const int64_t bytes = int64_t(r.rows()) * k;

    // A prequantized producer only forwards codes and scales. Retain packets
    // when their alignment or column work can hide the transfer. A local
    // panel below half a wave leaves room for two transfers per stage.
    const bool aligned = r.rows() % 32 == 0;
    const bool multi_panel = plan.chunk_rows > bm && r.rows() % plan.chunk_rows == 0;
    const bool reuse_packet = (plan.rank_packet && (multi_panel || (channelwise && r.rows() > 2 * bm))) ||
        (aligned && channelwise && (bm > bn || ceil_div(n, bn) > r.cus));
    const bool half_wave = channelwise && plan.rank_packet && r.rows() == bm && ceil_div(n, bn) <= r.cus / 2;
    const int64_t budget = int64_t(stages) * r.ce_transfer_bytes * (half_wave ? 2 : 1);
    if (!reuse_packet && k > bk * stages && m <= fp8_ag_native_mma_m_limit(world, k) && bytes * (world - 1) <= budget) {
        auto packed = Fp8GemmAGConfig::peer(tile, Fp8GemmAGProducer::Packed, 1, r.cus);
        packed.native_mma = true;
        // A wide multi-wave projection already provides independent loads.
        // Trim one stage when its input buffers occupy most of shared memory.
        if (channelwise && bm < bn && stages > 3 && r.tiles(tile) > r.cus &&
                std::get<0>(smem) > 3 * gemm_comm_smem_capacity() / 4) {
            auto shallow = tile;
            --std::get<6>(shallow);
            packed.config = get_fp8_gemm_ag_native_config(m, n, k, world, true, shallow);
        }
        return packed;
    }
    // Short dots benefit from reusing one acquisition across the entire shard.
    if (plan.rank_packet && bytes >= r.ce_transfer_bytes && k <= 3 * bk * stages && r.rows() % bm == 0) {
        plan.chunk_rows = r.rows();
        plan.late_wait = false;
        plan.local_wave = false;
    } else if (!channelwise && plan.family == Fp8GemmAGFamily::Native &&
               bytes > r.ce_transfer_bytes && k / bk > 2 * stages) {
        // If local rows can cover the entire copy, acquire once per owner.
        // Otherwise start weight loads while the first panel arrives.
        if (Fp8GemmAGGeometry::wide_prefill(r.rows(), n, bm, bn, r.cus)) {
            plan.chunk_rows = r.rows();
        } else {
            // Publish a ready tile immediately unless a narrow grid has
            // enough panels to keep a complete pipeline of transfers busy.
            const int batch = r.transfer_rows(bm);
            const bool batch_panels = n / bn < r.cus && r.rows() >= stages * batch;
            plan.chunk_rows = batch_panels ? batch : std::min(bm, r.rows());
            plan.late_wait = true;
        }
    } else if (channelwise && plan.family == Fp8GemmAGFamily::Packet && !plan.rank_packet &&
               bm < bn && stages > 3 && r.rows() > bm && r.rows() % bm && r.rows() % bm < 16 &&
               ChannelwiseAGResources{r}.fits_warp(3 * wm / 2, wn, r.warps(tile))) {
        // A partial MMA can force another weight load for every column.
        // Regroup packets only when a taller tile actually reduces work.
        auto select = [&](const GemmCommTileConfig& c) {
            return get_fp8_gemm_ag_native_config(m, n, k, world, true, c);
        };
        auto taller = r.tile(select, 3 * bm / 2, bn, bk, 3 * wm / 2, wn, stages - 1);
        if (taller && std::get<0>(std::get<7>(*taller)) <= std::get<0>(smem) &&
                r.cost(*taller, stages) < r.cost(tile, stages)) {
            plan.config = *taller;
            plan.chunk_rows = r.rows();
            plan.late_wait = true;
        }
    }
    return plan;
}

inline GemmAGConfig select_gemm_ag_config(GemmCommKind kind, const GemmCommShape& shape, int world,
                                         const std::optional<GemmCommTileConfig>& configs,
                                         bool quantize, bool ce_available, const std::string& backend = "auto",
                                         int compute_sms = 0, int chunk_rows = 0, bool b_n_major = false) {
    const auto [m, n, k] = shape;
    TORCH_CHECK((world == 2 || world == 4 || world == 8) && m > 0 && m % world == 0,
                "AllGather requires TP2/4/8 and M divisible by TP");
    if (kind == GemmCommKind::BF16) {
        const auto native = get_bf16_gemm_ag_native_config(m, n, k, configs, b_n_major, m / world);
        TORCH_CHECK(backend == "auto" || backend == "ce", "invalid BF16 AllGather backend");
        if (configs || backend == "ce" || compute_sms || chunk_rows) {
            Bf16GemmAGConfig plan{native, b_n_major};
            if (compute_sms) std::get<0>(plan.selected.first) = compute_sms;
            if (chunk_rows) plan.chunk_rows = chunk_rows;
            return plan;
        }
        auto plan = select_bf16_gemm_ag_config(m, n, k, world, native, ce_available, b_n_major);
        plan.local_first = true;
        plan.direct_local = bf16_ag_direct_local(plan, shape, world);
        return plan;
    }
    const bool channelwise = kind == GemmCommKind::FP8Channelwise;
    if (!quantize) {
        if (ce_available && backend == "auto" && !configs && k % 512 == 0 && k <= 8192) {
            auto plan = select_prequantized_gemm_ag(shape, world, channelwise);
            if (!channelwise || plan.family == Fp8GemmAGFamily::Packet || plan.producer == Fp8GemmAGProducer::Packed)
                return plan;
            if (plan.family == Fp8GemmAGFamily::Peer)
                return Fp8GemmAGConfig::packet(get_fp8_gemm_ag_native_config(m, n, k, world, true, configs),
                                              std::min(128, m / world));
        }
        auto plan = Fp8GemmAGConfig::native(get_fp8_gemm_ag_native_config(m, n, k, world, channelwise, configs), 128);
        if (!ce_available && backend == "auto" && !configs && int64_t(m) * k <= INT_MAX) {
            // The prequantized peer kernel reads one owner chunk at a time.
            plan.family = Fp8GemmAGFamily::Peer;
            plan.chunk_rows = std::min(128, m / world);
        } else if (backend == "peer") {
            TORCH_CHECK(chunk_rows > 0, "recorded peer transfer requires a positive chunk size");
            plan.family = Fp8GemmAGFamily::Peer;
            plan.chunk_rows = chunk_rows;
        } else {
            TORCH_CHECK(backend == "auto" || backend == "ce", "invalid FP8 AllGather backend");
            // Amortize ready flags on long shards. Keep at least four chunks
            // so the consumer can start before the shard completes.
            if (backend == "auto" && !configs) {
                const auto& tile = *plan.config;
                const Fp8GemmAGResources r{m, n, k, world, std::get<0>(tile)};
                const int chunk = r.transfer_rows(std::get<1>(tile));
                if (r.rows() >= 4 * chunk)
                    plan.chunk_rows = chunk;
            }
        }
        return plan;
    }
    if (backend != "auto") {
        TORCH_CHECK(backend == "native" || backend == "packet", "invalid recorded FP8 transport");
        TORCH_CHECK(chunk_rows > 0 && chunk_rows <= m / world, "invalid recorded FP8 chunk size");
        if (backend == "native")
            return Fp8GemmAGConfig::native(configs, chunk_rows, !channelwise);
        auto plan = Fp8GemmAGConfig::packet(configs, chunk_rows);
        plan.rank_packet = true;
        return plan;
    }
    TORCH_CHECK(!configs, "BF16-input FP8 requires automatic configs; omit configs");
    auto plan = channelwise ? select_channelwise_gemm_ag_config(m, n, k, world)
                            : select_blockwise_gemm_ag_config(m, n, k, world);
    if (ce_available || plan.family == Fp8GemmAGFamily::Peer)
        return plan;

    // Reuse the dedicated peer producer only within its supported row and
    // warp budgets. The caller reports an unavailable CE after rank agreement.
    const int limit = fp8_ag_peer_m_limit(world, k, channelwise);
    if (get_num_sms() > world && m <= limit) {
        const auto tile = resolve_fp8_ag_tile(plan, shape, world, channelwise);
        const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = tile;
        const int warps = (bm / wm) * (bn / wn);
        const bool paired = channelwise && channelwise_ag_pair_rows(k);
        if (!paired || (warps % 2 == 0 && warps <= 16))
            return Fp8GemmAGConfig::peer(tile, Fp8GemmAGProducer::Peer);
    }
    return plan;
}

} // namespace deep_gemm::gemm_comm
