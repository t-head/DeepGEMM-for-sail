#pragma once

#include <variant>

#include "common_bf16_gemm_comm.hpp"
#include "common_fp8_blockwise_gemm_comm.hpp"
#include "common_fp8_channelwise_gemm_comm.hpp"

namespace deep_gemm::gemm_comm {

enum class GemmCommKind { BF16, FP8Blockwise, FP8Channelwise };

using GemmRSConfig = std::pair<GemmCommTileConfig, int>;

inline GemmRSConfig select_gemm_rs_config(GemmCommKind kind, const GemmCommShape& shape, int world,
                                         const std::optional<GemmCommTileConfig>& configs = std::nullopt) {
    const auto [m, n, k] = shape;
    if (kind == GemmCommKind::BF16)
        return get_bf16_gemm_rs_config(m, n, k, world, configs);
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
                                         bool quantize, Fp8GemmAGPromotion promote, bool force_ce = false) {
    const auto [m, n, k] = shape;
    TORCH_CHECK((world == 2 || world == 4 || world == 8) && m > 0 && m % world == 0,
                "AllGather requires TP2/4/8 and M divisible by TP");
    if (kind == GemmCommKind::BF16) {
        const auto native = get_bf16_gemm_ag_native_config(m, n, k, configs);
        if (configs || force_ce)
            return Bf16GemmAGConfig{native};
        auto plan = select_bf16_gemm_ag_config(m, n, k, world, native);
        plan.direct_local = bf16_ag_direct_local(plan, shape, world);
        return plan;
    }
    const bool channelwise = kind == GemmCommKind::FP8Channelwise;
    if (!quantize)
        return Fp8GemmAGConfig::native(get_fp8_gemm_ag_native_config(m, n, k, world, channelwise, configs, promote), 128);
    TORCH_CHECK(!configs, "BF16-input FP8 requires automatic configs; omit configs");
    if (channelwise)
        return select_channelwise_gemm_ag_config(m, n, k, world, promote);
    return select_blockwise_gemm_ag_config(m, n, k, world);
}

} // namespace deep_gemm::gemm_comm
