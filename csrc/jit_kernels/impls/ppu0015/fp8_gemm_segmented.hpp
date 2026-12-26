/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
 * SPDX-License-Identifier: MIT
 **************************************************************************************************/

#pragma once

#include <deep_gemm/impls/dense_fused_args.hpp>
#include "fp8_gemm.hpp"

namespace deep_gemm::dense_fused {

struct Fp8ChannelwiseSegmented : PPU0015_DenseINT8GemmCutlass3Runtime::Components {
    static constexpr const char* extra_header =
        "#define DG_SEGMENTED_LAYOUT_ONLY\n"
        "#include <deep_gemm/experimental/fp8_gemm_nt_segmented_k.cuh>\n"
        "#undef DG_SEGMENTED_LAYOUT_ONLY\n";
    static constexpr const char* mainloop = "dense_fused::SegmentedFp8Mainloop<CollectiveMainloop>";
};

// A tile must not cross the padding between consecutive segments.
static bool supports_segmented_tile(int k, int block_k) {
    using segmented_fp8_config::kSegmentK;
    return k <= kSegmentK || (block_k > 0 && kSegmentK % block_k == 0);
}

// Apply the register-pressure fallback only to automatically selected K256 tiles.
static void refine_segmented_tile(const torch::Tensor& rhs, int m, int n, int k, int num_sms, WorkConfigTuple& config) {
    const auto& [ns, bm, bn, bk, wm, wn, warp_k, stages, dense_s2_opt, smem_config] = config;
    using namespace segmented_fp8_config;
    constexpr int kResultRegistersPerAtom = 8;
    constexpr int kFp8RegistersPerFragment = 4;
    constexpr int kFragmentBuffers = 2;
    constexpr int kMaxRegistersPerLane = 256;
    constexpr int kRequiredAddressRegisters = 16;
    const int warp_rows = ceil_div(wm, kMmaRows);
    const int warp_columns = ceil_div(wn, kMmaColumns);
    const int registers = warp_rows * warp_columns * kResultRegistersPerAtom +
        kFragmentBuffers * kFp8RegistersPerFragment * (warp_rows + warp_columns);
    constexpr int kRows = 128;
    constexpr int kWarpRows = 64, kWarpColumns = 32, kStages = 2;
    constexpr int kColumnWarpTiles = 11;
    constexpr int kColumns = kColumnWarpTiles * kWarpColumns;
    constexpr int kMinColumnPanelsPerCu = 1;
    const auto prop = device_runtime->get_prop();
    // Leave space for addresses and loop state. A smaller warp tile
    // still covers M in one CTA and copies all of a K256 segment.
    if (registers + kRequiredAddressRegisters > kMaxRegistersPerLane &&
        m <= kRows && bm >= m && n % kMmaColumns == 0 &&
        n / kColumns >= kMinColumnPanelsPerCu * num_sms &&
        k % kSegmentK == 0 && k / kSegmentK >= 2 * kStages &&
        num_sms == prop->multiProcessorCount && rhs.nbytes() > prop->l2CacheSize) {
        const auto smem = deep_gemm_int8::get_smem_config(kStages, k, kRows, kColumns, kSegmentK, 1);
        if (std::get<0>(smem) <= prop->sharedMemPerMultiprocessor)
            config = WorkConfigTuple{num_sms, kRows, kColumns, kSegmentK, kWarpRows, kWarpColumns,
                                     kSegmentK, kStages, dense_s2_opt, smem};
    }
}

static bool fp8_gemm_segmented_channelwise(const torch::Tensor& lhs, const torch::Tensor& lhs_scales,
                                            const torch::Tensor& rhs, const torch::Tensor& rhs_scales,
                                            const torch::Tensor& out, int m, int n, int k,
                                            const std::optional<ConfigTuple>& configs) {
    using segmented_fp8_config::kSegmentK;
    const int num_sms = get_num_sms();
    auto config = a8w8_config(lhs, m, n, k, num_sms, configs);
    if (!configs) refine_segmented_tile(rhs, m, n, k, num_sms, config);
    const int block_k = std::get<3>(config);
    if (!supports_segmented_tile(k, block_k)) return false;

    launch_a8w8_per_channel_nt(lhs, lhs_scales, rhs, rhs_scales, out, m, n, k, config, [&](auto& args) {
        // Even a single segment can have padding between physical rows.
        auto& stride = args.kernel_params.collective_mainloop_params.stride_A;
        const auto pitch = lhs.stride(0);
        cute::get<0>(stride) = pitch;
        cute::get<2>(stride) = m * pitch;
        if (k == kSegmentK)
            return launch_fp8<PPU0015_DenseINT8GemmCutlass3Runtime>(args);

        args.launch_info.kernel_name = "ppu0015_fp8_dense_gemm_segmented_a";
        launch_fp8<Fp8ChannelwiseRuntime<Fp8ChannelwiseSegmented>>(args);
    });
    return true;
}

struct SegmentedNStageTile {
    static constexpr int kSegmentWidth = segmented_fp8_config::kSegmentK;
    static constexpr int kSegments = 2;
    static constexpr int kRows = 64, kColumns = 128, kReduction = 128;
    static constexpr int kWarpRows = 32, kWarpColumns = 32, kStages = 2;
    static constexpr int kColumnPanels = 4;
    static constexpr int kMinimumRowPanels = 2, kTilesPerCu = 3;
    static constexpr int kColumnsPerCta = kColumnPanels * kColumns;

    static bool has_work(int m, int n, int k, int num_sms) {
        const int64_t row_panels = ceil_div(m, kRows);
        return k == kSegments * kSegmentWidth && n % kColumnsPerCta == 0 &&
            m >= kMinimumRowPanels * kRows &&
            row_panels * (n / kColumnsPerCta) >= kTilesPerCu * num_sms;
    }
};

namespace segmented_blockwise {

inline constexpr int kColumnTileGroup = 8;

enum class Schedule {
    kDefault,
    kPanel,
    kTail,
};

enum class InputLayout {
    kLinear,
    kSegmented,
    kColumnPipeline,
};

template <class Native>
struct SegmentedArgs : Native::Args {
    InputLayout layout;
    bool group_columns;
};

template <class Native, Schedule Path = Schedule::kDefault>
struct SegmentedRuntime final : LaunchRuntime<SegmentedRuntime<Native, Path>> {
    using Args = SegmentedArgs<Native>;

    static auto compile_key(const Args& args) {
        return std::tuple_cat(Native::compile_key(args), std::make_tuple(args.layout, args.group_columns));
    }

    static std::string generate_impl(const Args& args) {
        Fp8KernelComponents components;
        components.allow_n_stage = args.layout != InputLayout::kSegmented;
        if (args.layout != InputLayout::kLinear)
            components.mainloop = "dense_fused::SegmentedFp8Mainloop<CollectiveMainloop, SHAPE_K>";
        const auto columns = fmt::format("dense_fused::SegmentedColumnScheduler<DenseScheduler, {}>", kColumnTileGroup);
        if (args.group_columns) components.scheduler = columns.c_str();
        if constexpr (Path == Schedule::kPanel) {
            components.extra_header = "#include <deep_gemm/experimental/segmented_panel.cuh>\n";
            components.op = "dense_fused::SegmentPanelKernel<GemmKernel, SHAPE_K>";
        } else if constexpr (Path == Schedule::kTail) {
            components.extra_header = "#include <deep_gemm/experimental/segmented_tail.cuh>\n";
            components.op = "dense_fused::SegmentedTail<GemmKernel, SHAPE_N, SHAPE_K>";
        }
        return Native::generate_impl(args, "deep_gemm/experimental/fp8_segmented_blockwise.cuh",
                                     "DeepGemmUniversal", "cute::_128", components);
    }

    static void launch_impl(const KernelHandle& kernel, LaunchConfigHandle config, Args args) {
        if constexpr (Path != Schedule::kTail) {
            Native::launch_impl(kernel, config, args);
            return;
        }
        LaunchAttrHandle attr{};
#if HGGCRT_VERSION >= 12080 and defined(DG_JIT_USE_RUNTIME_API)
        attr.id = hggcLaunchAttributeCooperative;
        attr.val.cooperative = 1;
#else
        attr.id = HG_LAUNCH_ATTRIBUTE_COOPERATIVE;
        attr.value.cooperative = 1;
#endif
        config.attrs = &attr;
        config.numAttrs = 1;
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.kernel_params));
    }
};

}  // namespace segmented_blockwise

template <bool ScaleAKMajor>
static bool fp8_gemm_segmented(const torch::Tensor& lhs, const torch::Tensor& lhs_scales, const torch::Tensor& rhs,
                               const torch::Tensor& rhs_scales, const torch::Tensor& out, int m, int n, int k,
                               const std::optional<ConfigTuple>& configs, int64_t lhs_row_stride) {
    using namespace segmented_blockwise;
    using Native = PPU0015_FP8GemmRuntimeT<ScaleAKMajor>;
    const auto scale_a = fp8_scale_a<ScaleAKMajor>(lhs_scales);
    const int num_sms = get_num_sms();
    const auto selected_config = fp8_config(m, n, k, num_sms, configs);
    auto [num_sms_new, block_m, block_n, block_k, warp_m, warp_n, num_stages, smem_config] = selected_config;
    if (!supports_segmented_tile(k, block_k)) return false;
    const bool segmented_a = k > segmented_fp8_config::kSegmentK;
    auto SMSIZE = std::get<0>(smem_config);
    uint32_t kNumGroups = 1;

    dim3 const block = (block_m / warp_m) * (block_n / warp_n) * 32;
    // Reject unsupported segmented tiles before compiling any kernel.
    {
        const auto prop = device_runtime->get_prop();
        if (block.x > prop->maxThreadsPerBlock || SMSIZE > prop->sharedMemPerMultiprocessor) return false;
    }
    // The dense scheduler minimizes the number of CUs for a fixed
    // number of waves. Here spare CUs can instead split the final wave.
    // Decide before constructing the scheduler so grid and strides agree.
    bool split_tail = false;
    if constexpr (!ScaleAKMajor) {
        constexpr int kMinGroups = 32, kMaxFullWaves = 12;
        const int64_t blocks = int64_t(ceil_div(m, block_m)) * ceil_div(n, block_n);
        split_tail = !heuristics_runtime->get_deterministic_algorithms() &&
            segmented_a && block.x == 16 * 32 && block_k == 128 &&
            k / block_k >= kMinGroups && num_sms > 0 &&
            (block_m == 128 || block_m == 192) && (block_n == 256 || block_n == 384) &&
            blocks > num_sms && blocks < int64_t(kMaxFullWaves + 1) * num_sms &&
            blocks % num_sms && 2 * (blocks % num_sms) <= num_sms;
        if (split_tail) num_sms_new = num_sms;
    }
    dim3 grid = get_grid_shape(num_sms_new);
    auto gemm_args = make_fp8_dense_gemm_args<Native>(lhs, scale_a, rhs, rhs_scales, out, m, n, k, num_sms_new);
    cute::get<0>(gemm_args.mainloopargs.stride_A) = lhs_row_stride;
    cute::get<2>(gemm_args.mainloopargs.stride_A) = m * lhs_row_stride;
    const auto params = Native::to_underlying_arguments_rtc(gemm_args, nullptr);

    constexpr int kDefaultRowTileGroup = 2;
    bool group_columns = false;
    if (segmented_a && block_m < 192) {
        // The 16-warp 192x256 mainloop reuses a B panel across an adjacent
        // pair of row tiles while K is in flight. Preserve this order there.
        // For shorter rows switch to an N group only when it reduces the
        // wave's cached operand footprint below the L2 capacity.
        const int rows_per_wave = ceil_div(num_sms_new, kColumnTileGroup);
        const int64_t a_bytes = int64_t(block_m) * k;
        const int64_t b_bytes = int64_t(block_n) * k;
        const int64_t row_bytes = kDefaultRowTileGroup * a_bytes +
            ceil_div(num_sms_new, kDefaultRowTileGroup) * b_bytes;
        const int64_t col_bytes = rows_per_wave * a_bytes + kColumnTileGroup * b_bytes;
        const auto l2 = device_runtime->get_prop()->l2CacheSize;
        group_columns = ceil_div(m, block_m) >= 2 * rows_per_wave &&
                        ceil_div(n, block_n) >= kColumnTileGroup && col_bytes <= l2 && row_bytes > l2;
    }
    constexpr unsigned kWarpsPerInterleaveGroup = 8;
    constexpr unsigned kInterleaveGroups = 2;
    constexpr unsigned kThreadsPerWarp = 32;
    constexpr unsigned kWarpInterleavedCta = kInterleaveGroups * kWarpsPerInterleaveGroup * kThreadsPerWarp;
    // Use the native FP8 compiler schedule when two warp groups share
    // the same CTA and alternate tensor work and asynchronous copies.
    const bool warp_interleaved = segmented_a && block.x == kWarpInterleavedCta;
    using NStageTile = SegmentedNStageTile;
    const bool column_pipeline = segmented_a && NStageTile::has_work(m, n, k, num_sms) &&
        block_m == NStageTile::kRows && block_n == NStageTile::kColumns &&
        block_k == NStageTile::kReduction && num_stages == NStageTile::kStages &&
        warp_m == NStageTile::kWarpRows && warp_n == NStageTile::kWarpColumns;
    const char* kernel_name = !segmented_a ? "ppu0015_fp8_deep_gemm" :
        column_pipeline ? "ppu0015_fp8_gemm_segmented_a_short_k" :
        warp_interleaved ? "ppu0015_fp8_deep_gemm_segmented_a" : "ppu0015_fp8_gemm_segmented_a";
    using Runtime = SegmentedRuntime<Native>;
    typename Runtime::Args args{
        {{block_m, block_n, block_k, warp_m, warp_n, kNumGroups, num_stages, "Normal", "Default", kernel_name, false},
         {grid, block, SMSIZE}, params},
        segmented_a ? (column_pipeline ? InputLayout::kColumnPipeline : InputLayout::kSegmented)
                    : InputLayout::kLinear,
        group_columns};

    if constexpr (!ScaleAKMajor) {
        const int64_t blocks = int64_t(ceil_div(m, block_m)) * ceil_div(n, block_n);
        if (split_tail) {
            using Tail = SegmentedRuntime<Native, Schedule::kTail>;
            constexpr const char* tail_name = "ppu0015_fp8_deep_gemm_segmented_tail";
            auto split = args;
            split.launch_info.kernel_name = tail_name;
            split.launch_args.grid_dim.x = num_sms;
            const auto& kernel = compiler->build_cached<Tail>(tail_name, split);
            if (is_compile_only()) return true;
            // The cooperative grid has exactly one CTA per selected CU.
            // Occupancy validates residency. It must never trigger a second JIT plan.
            const int active = query_max_active_blocks(kernel->kernel, block.x, SMSIZE);
            TORCH_CHECK(active > 0, "Segmented tail requires a resident CTA per CU");
            auto partials = torch::empty({num_sms, block_m, block_n}, lhs.options().dtype(torch::kFloat));
            split.kernel_params.workspace = partials.data_ptr();
            Tail::launch(kernel, split);
            return true;
        }
        // Keep the four-stage ring live across adjacent output tiles. Limit
        // the accumulator footprint to 72 floats per thread so the next
        // tile's descriptors do not cause a register spill.
        constexpr int kPanelStages = 4;
        const bool compact = (block_m == 128 && block_n == 256 && warp_m == 32 && warp_n == 64) ||
                             (block_m == 96 && block_n == 384 && warp_m == 48 && warp_n == 48);
        if (warp_interleaved && compact && block_k == 128 && num_stages == kPanelStages &&
            k >= 2 * kPanelStages * block_k && k % (kPanelStages * block_k) == 0 &&
            num_sms_new > 0 && blocks > num_sms_new) {
            using Panel = SegmentedRuntime<Native, Schedule::kPanel>;
            // With at least three waves, most CTAs overlap the next tile's
            // loads with the current promotion and store.
            const bool stream = blocks > 2LL * num_sms_new;
            const char* panel_name = stream ?
                "ppu0015_fp8_deep_gemm_segmented_panel_stream" : "ppu0015_fp8_deep_gemm_segmented_panel";
            auto panel_args = args;
            panel_args.launch_info.kernel_name = panel_name;
            const auto& kernel = compiler->build_cached<Panel>(panel_name, panel_args);
            if (is_compile_only()) return true;
            const int active = query_max_active_blocks(kernel->kernel, block.x, SMSIZE);
            TORCH_CHECK(active > 0, "Cannot size the selected segmented panel grid");
            panel_args.launch_args.grid_dim.x *= active;
            Panel::launch(kernel, panel_args);
            return true;
        }
    }
    launch_fp8<Runtime>(args);
    return true;
}

}  // namespace deep_gemm::dense_fused
