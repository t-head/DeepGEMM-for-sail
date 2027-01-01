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
        // Blockwise producers can load existing K128 groups. The Channelwise
        // peer producer needs BF16, so use a row packet for that case.
        if (ce_available && backend == "auto" && !configs && k % 512 == 0 && k <= 8192) {
            if (!channelwise)
                return select_blockwise_gemm_ag_config(m, n, k, world);
            auto packet = select_channelwise_gemm_ag_config(m, n, k, world);
            if (packet.family == Fp8GemmAGFamily::Packet)
                return packet;
            if (packet.family == Fp8GemmAGFamily::Peer)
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
