#pragma once

#include "common_bf16_gemm_comm.hpp"
#include "ppu0015/common_fp8_blockwise_gemm_comm.hpp"
#include "ppu0015/common_fp8_channelwise_gemm_comm.hpp"

namespace deep_gemm::gemm_comm {

enum class GemmRSKind { BF16, FP8Blockwise, FP8Channelwise };

using GemmRSConfig = std::pair<GemmCommTileConfig, int>;

inline GemmRSConfig select_gemm_rs_config(GemmRSKind kind, const GemmRSShape& shape, int world,
                                            const std::optional<GemmCommTileConfig>& configs = std::nullopt) {
    const auto [m, n, k] = shape;
    if (kind == GemmRSKind::BF16)
        return get_bf16_gemm_rs_config(m, n, k, world, configs);
    if (kind == GemmRSKind::FP8Channelwise)
        return {get_channelwise_gemm_rs_config(m, n, k, world, configs), 0};
    return {get_blockwise_gemm_rs_config(m, n, k, world, configs), 0};
}

} // namespace deep_gemm::gemm_comm
