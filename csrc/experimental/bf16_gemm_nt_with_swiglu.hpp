/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
 * SPDX-License-Identifier: MIT
 **************************************************************************************************/

#pragma once

#include "../jit_kernels/impls/dense_fused.hpp"

#include "../jit_kernels/impls/ppu0015/bf16_gemm_swiglu.hpp"

namespace deep_gemm::dense_fused {

static void bf16_gemm_nt_with_swiglu(const Tensor& a, const Tensor& b, const Tensor& d) {
    using namespace swiglu_config;
    constexpr int kWeightRows = 2 * kOutputWidth;
    constexpr unsigned kGemmInputAlignmentBytes = 16;
    constexpr unsigned kPackedStoreAlignmentBytes = 2 * sizeof(uint16_t);
    check_current_ppu1v5_device(a);
    TORCH_CHECK(a.dim() == 2 && a.size(1) == kProjectionK && b.sizes() == at::IntArrayRef({kWeightRows, kProjectionK}),
                "Invalid projection shape");
    const auto m = a.size(0);
    TORCH_CHECK(d.sizes() == at::IntArrayRef({m, kOutputWidth}), "Invalid output shape");
    constexpr int kDualBGemmTileRows = 128;
    constexpr int kWideTileRows = 2 * kDualBGemmTileRows;
    TORCH_CHECK(m <= INT_MAX - kWideTileRows, "Projection row count exceeds the int32 index range");
    auto check_input = [&](const Tensor& t) {
        TORCH_CHECK(t.device() == a.device() && t.scalar_type() == torch::kBFloat16 && t.is_contiguous(),
                    "Projection tensors must be contiguous BF16 on the current device");
        TORCH_CHECK(!t.is_neg(), "Projection tensors must not be lazy negative views");
    };
    for (const auto& t : {a, b, d}) check_input(t);
    TORCH_CHECK(!overlaps(d, a) && !overlaps(d, b), "Output overlaps a projection operand");
    if (!m) return;
    const auto profile_guard = [&] {
        if (!profiling_enabled()) return HgtxRangeGuard();
        DgProfParam profile;
        profile.set_dense_fused_params("swiglu", m, kWeightRows, kProjectionK, current_stream());
        return show_gemm_ut(profile);
    }();
    const auto aligned = [](const Tensor& t, unsigned bytes) {
        return reinterpret_cast<uintptr_t>(t.data_ptr()) % bytes == 0;
    };
    if (!aligned(a, kGemmInputAlignmentBytes) || !aligned(b, kGemmInputAlignmentBytes) ||
        !aligned(d, kPackedStoreAlignmentBytes)) {
        constexpr int kColumnsPerBlock = kWarpsPerBlock * kMmaColumns;
        constexpr int kColumnTiles = kOutputWidth / kColumnsPerBlock;
        const auto row_tiles = ceil_div(m, int64_t(kMmaRows));
        TORCH_CHECK(row_tiles <= device_runtime->get_prop()->maxGridSize[0], "SwiGLU exceeds the device grid.x limit");
        DenseRuntime<SwiGLUArgs>::run({{dim3(row_tiles, kColumnTiles), dim3(kWarpsPerBlock * kWarpThreads), 0},
            "bf16_swiglu_unaligned", "gemm_swiglu_unaligned", {a.data_ptr(), b.data_ptr(), d.data_ptr(), static_cast<int>(m)}});
        record_bf16_output_write(d);
        return;
    }

    // The dual-B pipeline shares A between the two FP32 projections and
    // applies SwiGLU to the accumulator fragments before storing BF16.
    constexpr int kTileColumns = 128;
    constexpr int kTileK = 64;
    constexpr int kWarpRows = 64;
    constexpr int kWarpColumns = 32;
    constexpr int kStages = 2;
    constexpr int kMinResidentBlocks = 2;
    constexpr int kMinFullWaves = 2;
    constexpr int kTileSharedBytes = dual_b::shared_storage_bytes(kDualBGemmTileRows, kTileColumns,
        kTileK, kWarpRows, kWarpColumns, kTileK, kStages, false, 1, false);
    const int sms = get_num_sms();
    const int slots_per_cu = device_runtime->get_prop()->sharedMemPerMultiprocessor / kTileSharedBytes;
    const int64_t full_tiles = (m / kDualBGemmTileRows) * (kOutputWidth / kTileColumns);
    DualBPolicyTile tile{};
    if (heuristics_runtime->get_deterministic_algorithms() ||
        (slots_per_cu >= kMinResidentBlocks && full_tiles >= int64_t(kMinFullWaves) * slots_per_cu * sms))
        tile = {kDualBGemmTileRows, kTileColumns, kTileK, kWarpRows, kWarpColumns, kStages, kAnyN};
    // Double the row tile when both resident CTAs still fit in TSM and
    // there are enough full tiles to reuse the two weight panels.
    constexpr int kWideTileSharedBytes = dual_b::shared_storage_bytes(kWideTileRows, kTileColumns,
        kTileK, kWarpRows, kWarpColumns, kTileK, kStages, false, 1, false);
    const int wide_slots = device_runtime->get_prop()->sharedMemPerMultiprocessor / kWideTileSharedBytes;
    const int64_t wide_full_tiles = (m / kWideTileRows) * (kOutputWidth / kTileColumns);
    const bool wide_tile = !heuristics_runtime->get_deterministic_algorithms() && wide_slots >= kMinResidentBlocks &&
        wide_full_tiles >= int64_t(kMinFullWaves) * wide_slots * sms;
    if (wide_tile) {
        constexpr int kLongTileK = 2 * kTileK;
        constexpr int kLongTileSharedBytes = dual_b::shared_storage_bytes(kWideTileRows, kTileColumns,
            kLongTileK, kWarpRows, kWarpColumns, kLongTileK, kStages, false, 1, false);
        // A longer K tile reduces stage waits. Keep the short tile if a full
        // copy ring does not fit in TSM or K would leave a partial ring.
        const bool complete_long_ring = kProjectionK % (kLongTileK * kStages) == 0 &&
            kLongTileSharedBytes <= device_runtime->get_prop()->sharedMemPerMultiprocessor;
        const auto props = device_runtime->get_prop();
        constexpr int kResidentTileRows = kDualBGemmTileRows + kWarpColumns;
        constexpr int kResidentWarpRows = kResidentTileRows / 2;
        constexpr int kResidentTileBytes = dual_b::shared_storage_bytes(kResidentTileRows, kTileColumns,
            kTileK, kResidentWarpRows, kWarpColumns, kTileK, kStages, false, 1, false);
        const int resident_slots = props->sharedMemPerMultiprocessor / kResidentTileBytes;
        const int selected_k = complete_long_ring ? kLongTileK : kTileK;
        const int long_slots = props->sharedMemPerMultiprocessor /
            (complete_long_ring ? kLongTileSharedBytes : kWideTileSharedBytes);
        const int64_t col_tiles = kOutputWidth / kTileColumns;
        const int64_t wide_tiles = ceil_div(m, int64_t(kWideTileRows)) * col_tiles;
        const int64_t resident_tiles = ceil_div(m, int64_t(kResidentTileRows)) * col_tiles;
        // The shorter M tile launches more CTAs and reuses the weights less.
        // Use it while A and both weight projections fit in L2 and double residency removes at least
        // two CTA waves, including the final partial tile in M.
        const bool prefer_resident_tile = resident_slots >= kMinResidentBlocks &&
            a.nbytes() + b.nbytes() <= int64_t(props->l2CacheSize) &&
            ceil_div(wide_tiles, int64_t(long_slots) * sms) >=
                ceil_div(resident_tiles, int64_t(resident_slots) * sms) + kStages;
        tile = {prefer_resident_tile ? kResidentTileRows : kWideTileRows, kTileColumns,
            prefer_resident_tile ? kTileK : selected_k,
            prefer_resident_tile ? kResidentWarpRows : kWarpRows, kWarpColumns, kStages, kAnyN};
    }
    if (!tile.bm)
        tile = get_dual_b_policy_tile(m, kOutputWidth, kProjectionK, sms, false);
    launch_swiglu(a, b, d, static_cast<int>(m), sms, tile, wide_tile);
    record_bf16_output_write(d);
}

}  // namespace deep_gemm::dense_fused
