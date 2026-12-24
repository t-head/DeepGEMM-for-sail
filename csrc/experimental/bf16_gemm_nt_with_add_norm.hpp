/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
 * SPDX-License-Identifier: MIT
 **************************************************************************************************/

#pragma once

#include "../jit_kernels/impls/dense_fused.hpp"

namespace deep_gemm::dense_fused {

// Projects BF16 activations `a[M, K]` against weights `b[1024, K]`. Adds the
// projection and optional 1024-element `bias` to `residual[M, 1024]` in place,
// then RMS-normalizes that rounded residual with `gamma` into the disjoint
// output `d`. K is 1024 with bias and 2816 otherwise.
static void norm_project(const Tensor& a, const Tensor& b, const Tensor& d,
                         const Tensor& residual, const Tensor& gamma, const Addend& bias) {
    using namespace add_norm_config;
    constexpr int kProjectionKWithoutBias = 2816;
    constexpr int kProjectionKWithBias = 1024;
    constexpr unsigned kGemmInputAlignmentBytes = 16;
    static_assert(kProjectionKWithoutBias % kTileK == 0 && kProjectionKWithBias % kTileK == 0);
    const int k = bias ? kProjectionKWithBias : kProjectionKWithoutBias;
    check_current_ppu1v5_device(a);
    TORCH_CHECK(a.dim() == 2 && a.size(1) == k && b.sizes() == at::IntArrayRef({kOutputWidth, k}),
                "Invalid projection shape");
    const auto m = a.size(0);
    TORCH_CHECK(d.sizes() == at::IntArrayRef({m, kOutputWidth}), "Invalid output shape");
    TORCH_CHECK(m <= INT_MAX, "Projection row count exceeds the int32 index range");
    const auto row_tiles = ceil_div(m, int64_t(kTileRows));
    TORCH_CHECK(row_tiles <= device_runtime->get_prop()->maxGridSize[0], "AddNorm exceeds the device grid.x limit");
    auto check_input = [&](const Tensor& t) {
        TORCH_CHECK(t.device() == a.device() && t.scalar_type() == torch::kBFloat16 && t.is_contiguous(),
                    "Projection tensors must be contiguous BF16 on the current device");
        TORCH_CHECK(!t.is_neg(), "Projection tensors must not be lazy negative views");
    };
    for (const auto& t : {a, b, d}) check_input(t);
    TORCH_CHECK(!overlaps(d, a) && !overlaps(d, b), "Output overlaps a projection operand");
    {
        check_input(residual);
        check_input(gamma);
        TORCH_CHECK(residual.sizes() == d.sizes() && gamma.numel() == kOutputWidth, "Invalid residual or gamma shape");
        TORCH_CHECK(!overlaps(residual, d) && !overlaps(residual, a) && !overlaps(residual, b) &&
                    !overlaps(residual, gamma) && !overlaps(d, gamma), "Overlapping norm buffers");
        if (bias) {
            check_input(*bias);
            TORCH_CHECK(bias->numel() == kOutputWidth && !overlaps(*bias, d) && !overlaps(*bias, residual),
                        "Invalid or overlapping norm bias");
        }
    }
    if (!m) return;
    const auto norm_profile = [&] {
        if (!profiling_enabled()) return HgtxRangeGuard();
        DgProfParam profile;
        profile.set_dense_fused_params(bias ? "bias_add_norm" : "add_norm", m, kOutputWidth, k, current_stream());
        return show_gemm_ut(profile);
    }();
    const auto aligned = [](const Tensor& t, unsigned bytes) {
        return reinterpret_cast<uintptr_t>(t.data_ptr()) % bytes == 0;
    };
    const bool use_aiu = aligned(a, kGemmInputAlignmentBytes) && aligned(b, kGemmInputAlignmentBytes);
    const bool vector_io = aligned(residual, kBf16VectorAlignmentBytes) &&
                           aligned(gamma, kBf16VectorAlignmentBytes) && aligned(d, kBf16VectorAlignmentBytes);
    const AddNormArgs args{a.data_ptr(), b.data_ptr(), bias ? bias->data_ptr() : nullptr,
                           gamma.data_ptr(), residual.data_ptr(), d.data_ptr(), static_cast<int>(m), k};
    const auto launch = [&](const DenseRuntime<AddNormArgs>::Args& plan) {
        DenseRuntime<AddNormArgs>::run(plan);
        record_bf16_output_write(residual);
        record_bf16_output_write(d);
    };
    if (use_aiu) {
        constexpr int kWarpSize = 32;
        constexpr int kTsmBytesPerCu = deep_gemm_adaptive::SMEM_SIZE;
        // As in dense BF16 GEMM, a short K and multiple waves can amortize
        // prefetching the next tile during the current tile's epilogue.
        constexpr int kOverlapMaxK = 2048;
        constexpr int kOverlapMinWaves = 3;
        const int cus = get_num_sms();
        constexpr int kDenseSmallMMaxRows = 512;
        const auto groups = ceil_div(m, int64_t(kRowPartialTileM));
        const auto partial_ctas = groups * kRowPartialCtas;
        // Above the dense small-M region, both column tiles of each row group
        // can exchange partials safely when all CTAs fit in one resident wave.
        if (vector_io && m > kDenseSmallMMaxRows && partial_ctas <= cus) {
            auto arrivals = torch::empty({groups}, a.options().dtype(torch::kInt));
            auto partials = torch::empty({groups, kRowPartialCtas, kRowPartialTileM},
                                         a.options().dtype(torch::kFloat));
            auto partial_args = args;
            partial_args.group_arrivals = reinterpret_cast<uint32_t*>(arrivals.data_ptr<int>());
            partial_args.row_partials = partials.data_ptr<float>();
            const auto fn = fmt::format("gemm_add_norm_row_partials<{}>", bias.has_value());
            launch({{dim3(partial_ctas), dim3(kRowPartialThreads), kRowPartialSharedBytes},
                bias ? "bias_add_norm_row_partials" : "add_norm_row_partials", fn, partial_args, true});
            return;
        }
        int warp_k = 0;
        const auto [sms, tile_m, tile_n, tile_k, warp_m, warp_n, stages, storage] =
            deep_gemm_bf16_common::get_adaptive_configs_bf16(static_cast<int>(m), kOutputWidth, k, cus, &warp_k);
        const int threads = (tile_m / warp_m) * (tile_n / warp_n) * (tile_k / warp_k) * kWarpSize;
        const int shared_bytes = stages * (tile_m + tile_n) * tile_k * sizeof(uint16_t);
        const int64_t tasks = ceil_div(m, int64_t(tile_m)) * ceil_div(kOutputWidth, tile_n);
        if (k >= tile_k && tasks <= INT_MAX && m <= INT_MAX - (tile_m - 1) && shared_bytes <= kTsmBytesPerCu) {
            const int resident_blocks = kTsmBytesPerCu / shared_bytes;
            const int64_t blocks_per_wave = int64_t(cus) * resident_blocks;
            const bool overlap_prologue = k <= kOverlapMaxK && tasks > kOverlapMinWaves * blocks_per_wave;
            constexpr int kVectorAlignmentBytes = 8 * sizeof(uint16_t);
            constexpr int kPrefetchBuffers = 2;
            constexpr int kAiuPanelAlignmentBytes = 128;
            const int warps = threads / kWarpSize;
            const auto blocks = std::min(tasks, blocks_per_wave);
            // Load gamma once per lane when the warp handles multiple rows.
            const bool wide_io = m > blocks * warps && aligned(residual, kVectorAlignmentBytes) &&
                                 aligned(gamma, kVectorAlignmentBytes) && aligned(d, kVectorAlignmentBytes);
            const int norm_stage_bytes = kPrefetchBuffers * warps * kOutputWidth * sizeof(uint16_t);
            const int64_t residual_bytes = m * kOutputWidth * sizeof(uint16_t);
            constexpr int kAiuRowsPerCopy = 32;
            constexpr int kAiuColumnsPerPanel = kAiuPanelAlignmentBytes / sizeof(uint16_t);
            constexpr int kResidualSlotsPerStage = 2;
            // Each released A/B slot can hold one warp row of the residual.
            // Keep the last K stage for MMA and drain the copies before the epilogue.
            const bool stage_residual = wide_io && aligned(residual, kAiuPanelAlignmentBytes) &&
                (!bias || aligned(*bias, alignof(uint32_t))) &&
                tile_m == tile_n && warp_m == tile_k && warp_k == tile_k &&
                tile_k % kAiuRowsPerCopy == 0 && tile_n % kAiuColumnsPerPanel == 0 && kOutputWidth % tile_n == 0 &&
                tile_m % (kResidualSlotsPerStage * tile_k) == 0 &&
                tile_m / (kResidualSlotsPerStage * tile_k) < stages && k % tile_k == 0 && k / tile_k >= stages;
            // Overlap the RMSNorm reads once GEMM has released the pipeline.
            const bool prefetch_rows = wide_io && aligned(residual, kAiuPanelAlignmentBytes) &&
                norm_stage_bytes <= shared_bytes &&
                (stage_residual || (k <= kOverlapMaxK && residual_bytes > device_runtime->get_prop()->l2CacheSize));
            const auto fn = fmt::format("gemm_add_norm_cooperative<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>",
                bias.has_value(), vector_io, tile_m, tile_n, tile_k, warp_m, warp_n, warp_k, stages,
                overlap_prologue, wide_io, prefetch_rows, stage_residual);
            launch({{dim3(blocks), dim3(threads), shared_bytes},
                bias ? "bf16_deep_gemm_cute_free_bias_add_norm" : "bf16_deep_gemm_cute_free_add_norm", fn, args, true});
            return;
        }
    }
    const auto fn = fmt::format("gemm_add_norm<{}, {}, {}>", bias.has_value(), use_aiu, vector_io);
    launch({{dim3(row_tiles), dim3(kThreads), kSharedBytes},
            bias ? "bias_add_norm" : "add_norm", fn, args});
}

// Adds the product of `a[M, 2816]` and transposed `b[1024, 2816]` to
// `residual[M, 1024]` in place. Writes the RMS-normalized residual, scaled per
// column by `gamma`, to `d[M, 1024]`. All buffers are contiguous BF16; the two
// writable buffers must be disjoint from each other and the inputs.
static void bf16_gemm_nt_with_add_norm(const Tensor& a, const Tensor& b,
                                       const Tensor& gamma, const Tensor& residual, const Tensor& d) {
    norm_project(a, b, d, residual, gamma, std::nullopt);
}
}  // namespace deep_gemm::dense_fused
