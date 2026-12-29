/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
 * SPDX-License-Identifier: MIT
 **************************************************************************************************/

#pragma once

#include "fp8_gemm.hpp"
#include "../dense_fused.hpp"

namespace deep_gemm {

struct Fp8ChannelwiseBias : PPU0015_DenseINT8GemmCutlass3Runtime::Components {
    static constexpr const char* extra_header = "#include <deep_gemm/impls/fp8_bias_epilogue.cuh>\n";
    static constexpr const char* epilogue = "Fp8RowBiasEpilogue<CollectiveEpilogue, true>";
};

template <class Native, bool RowFirst>
struct Fp8BiasRuntime final : LaunchRuntime<Fp8BiasRuntime<Native, RowFirst>> {
    using Args = typename Native::Args;

    static auto compile_key(const Args& args) {
        return Native::compile_key(args);
    }

    static std::string generate_impl(const Args& args) {
        Fp8KernelComponents components;
        components.epilogue = RowFirst ? "Fp8RowBiasEpilogue<DefaultEpilogueNoTsm, true>"
                                       : "Fp8RowBiasEpilogue<DefaultEpilogueNoTsm>";
        components.mainloop = "cute::conditional_t<BLOCK_K == 128 && SHAPE_K >= STAGES * 128 && !kUseNStageKernel, "
            "cutlass::gemm::collective::BiasPipeline<CollectiveMainloop, (SHAPE_K + 127) / 128>, CollectiveMainloop>";
        return Native::generate_impl(args, "deep_gemm/impls/fp8_bias_pipeline.cuh",
                                     "DeepGemmUniversal", "cute::_128", components);
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        Native::launch_impl(kernel, config, args);
    }
};

static ConfigTuple fp8_bias_config(int m, int n, int k, int num_sms, const torch::Tensor& out) {
    constexpr int kScaleBlock = 128;
    constexpr int kCompactWarpRows = 48;
    constexpr int kCompactTileRows = 2 * kCompactWarpRows;
    constexpr int kWideTileRows = 4 * kCompactWarpRows;
    constexpr int kSingleTileBaseRows = kScaleBlock;
    constexpr int kColsPerTile = 2 * kScaleBlock;
    constexpr int kWideStages = 4;
    constexpr int kPipelineRings = 2;
    const int64_t column_tiles = n / kColsPerTile;
    std::optional<ConfigTuple> configs;
    // A wider row tile removes the second read of B and of the bias
    // once the column tiles can keep a full device wave occupied.
    if (n % kColsPerTile == 0 && column_tiles >= num_sms &&
        k / kScaleBlock >= kPipelineRings * kWideStages) {
        if (m > kSingleTileBaseRows && m <= kWideTileRows) {
            configs = deep_gemm_fp8_common::make_config_result(
                num_sms, k, kWideTileRows, kColsPerTile, kScaleBlock, kCompactWarpRows, 64, kWideStages);
        } else if (m > kSingleTileBaseRows / 2 && m <= kCompactTileRows) {
            configs = deep_gemm_fp8_common::make_config_result(
                num_sms, k, kCompactTileRows, kColsPerTile, kScaleBlock, kCompactWarpRows, 32, kWideStages);
        }
        if (configs && std::get<0>(std::get<7>(*configs)) >
                device_runtime->get_prop()->sharedMemPerMultiprocessor)
            configs.reset();
    }
    auto selected_config = fp8_config(m, n, k, num_sms, configs);
    constexpr int kDecodeRows = 16, kDecodeColumns = 64, kDecodeWarpColumns = 16;
    constexpr int kDecodeK = 128, kDecodeStages = 4, kMinRings = 2;
    const auto props = device_runtime->get_prop();
    const bool full_device = num_sms == props->multiProcessorCount;
    const bool adaptive = !configs && full_device && get_ppu_arch() == AC_PPU0015;
    // Decode fits in one row tile. A narrower column tile can fill idle
    // CUs without rereading the weights across multiple row tiles.
    if (adaptive && m <= kDecodeRows && n % kDecodeColumns == 0 && n / kDecodeColumns >= num_sms &&
        k % kDecodeK == 0 && k / kDecodeK >= kMinRings * kDecodeStages) {
        const int64_t cache = props->l2CacheSize;
        const int64_t scales = (int64_t(m) + ceil_div(n, kDecodeK)) * (k / kDecodeK) * sizeof(float);
        const int64_t inputs = (int64_t(m) + n) * k;
        const int64_t output = out.nbytes() + n * out.element_size();
        const bool resident = inputs + scales + output <= cache;
        const bool underfilled = std::get<0>(selected_config) < num_sms &&
            int64_t(n) * k >= 2 * cache && n / kDecodeColumns >= 2 * num_sms;
        if (resident || underfilled) {
            selected_config = deep_gemm_fp8_common::make_config_result(
                num_sms, k, kDecodeRows, kDecodeColumns, kDecodeK, kDecodeRows, kDecodeWarpColumns, kDecodeStages);
        }
    }

    // When a partial K panel follows a full ring, double the N span
    // to amortize the final panel and bias loads over a wider tile.
    if (adaptive && k % 128 && k >= 512 && n % 256 == 0 &&
        int64_t(m / 192) * (n / 256) >= num_sms) {
        selected_config = deep_gemm_fp8_common::make_config_result(
            num_sms, k, 192, 256, 128, 48, 64, 4);
    }
    constexpr int kBlockM = 96, kBlockN = 128, kBlockK = 128;
    constexpr int kWarpM = 48, kWarpN = 32;
    constexpr int kStages = 2, kTailStages = 3, kWaves = 2;
    const int panels = ceil_div(k, kBlockK);
    const bool partial_k = k % kBlockK != 0;
    const int stages = partial_k ? kTailStages : kStages;
    const int64_t tiles = int64_t(ceil_div(m, kBlockM)) * (n / kBlockN);
    // Issue the partial last K panel together with the full panels.
    // A complete reduction can instead reuse two stages for two rings.
    // Keep enough resident blocks to overlap the row stores with loads.
    if (adaptive && n % kBlockN == 0 && panels <= (partial_k ? kTailStages : 2 * kStages)) {
        const auto storage = deep_gemm_fp8_common::get_smem_config(stages, k, kBlockM, kBlockN, kBlockK);
        const int smem = std::get<0>(storage);
        const int capacity = props->sharedMemPerMultiprocessor;
        const int resident = smem > 0 ? capacity / smem : 0;
        if (resident && tiles >= int64_t(kWaves) * resident * num_sms)
            selected_config = ConfigTuple{num_sms, kBlockM, kBlockN, kBlockK, kWarpM, kWarpN, stages, storage};
    }
    return selected_config;
}

template <bool ScaleAKMajor>
static void fp8_gemm_bias(const torch::Tensor& lhs, const torch::Tensor& lhs_scales, const torch::Tensor& rhs,
                          const torch::Tensor& rhs_scales, const torch::Tensor& out, int m, int n, int k,
                          const torch::Tensor& bias) {
    using Native = PPU0015_FP8GemmRuntimeT<ScaleAKMajor>;
    const auto scale_a = fp8_scale_a<ScaleAKMajor>(lhs_scales);
    const auto selected_config = fp8_bias_config(m, n, k, get_num_sms(), out);
    auto [num_sms_new, block_m, block_n, block_k, warp_m, warp_n, num_stages, smem_config] = selected_config;
    auto SMSIZE = std::get<0>(smem_config);
    uint32_t kNumGroups = 1;

    dim3 const block = (block_m / warp_m) * (block_n / warp_n) * 32;
    dim3 grid = get_grid_shape(num_sms_new);
    auto gemm_args = make_fp8_dense_gemm_args<Native>(lhs, scale_a, rhs, rhs_scales, out, m, n, k, num_sms_new);
    gemm_args.epilogueargs.callback.beta = 1;
    gemm_args.epilogueargs.ptr_C = reinterpret_cast<cutlass::bfloat16_t*>(bias.data_ptr<at::BFloat16>());
    gemm_args.epilogueargs.stride_C = {0, cute::Int<1>{}, 0};
    const auto params = Native::to_underlying_arguments_rtc(gemm_args, nullptr);

    constexpr int kMaxRingsForRowStore = 2;
    // Favor consecutive column stores when K is short enough for the
    // epilogue to matter and most CTAs have an unmasked M tile.
    const bool row_first_store = m >= 2 * block_m &&
        n % block_n == 0 && k % block_k == 0 && k / block_k <= kMaxRingsForRowStore * num_stages;
    const char* kernel_name = row_first_store ? "ppu0015_fp8_deep_gemm_row_bias_row_first" : "ppu0015_fp8_deep_gemm_row_bias";
    auto args = typename Native::Args{.launch_info = {block_m, block_n, block_k, warp_m, warp_n, kNumGroups, num_stages,
                                                     "Normal", "Default", kernel_name, false},
                                     .launch_args = {grid, block, SMSIZE},
                                     .kernel_params = params};

    if (row_first_store)
        launch_fp8<Fp8BiasRuntime<Native, true>>(args);
    else
        launch_fp8<Fp8BiasRuntime<Native, false>>(args);
}

}  // namespace deep_gemm

namespace deep_gemm::dense_fused {

// Prepare E4M3 operands once. Recompute tiles whose scales cannot be
// represented exactly within the BF16 preparation range.
static void prepared_product(const Tensor& x, const Tensor& w, const Tensor& d,
                             const Tensor& bias, BlockArgs args) {
    auto row_flags = torch::empty({int64_t(args.m) + args.n},
                                  x.options().dtype(torch::kUInt8));
    auto* flags = row_flags.data_ptr<uint8_t>();
    args.unsafe_a = flags;
    args.unsafe_b = flags + args.m;
    const auto bf16_options = x.options().dtype(torch::kBFloat16);
    auto lhs = torch::empty({args.m, args.k}, bf16_options);
    auto rhs = torch::empty({args.n, args.k}, bf16_options);
    constexpr int kRowsPerBlock = 4;
    const int blocks_a = ceil_div(args.m, kRowsPerBlock);
    PrepareArgs prep{
        {args.a, args.sa, lhs.data_ptr(), flags, args.pitch_a, args.m, args.k},
        {args.b, args.sb, rhs.data_ptr(), flags + args.m,
         args.pitch_b, args.n, args.k}, blocks_a};
    constexpr int kThreads = 128;
    DenseRuntime<PrepareArgs>::run({{dim3(blocks_a + ceil_div(args.n, kRowsPerBlock)), dim3(kThreads), 0},
                                    "prepare_scaled_operands", "prepare_operands", prep});
    bf16_gemm(lhs, rhs, d, args.m, args.n, args.k, std::nullopt, bias);
    constexpr int kTileSize = 64;
    const int m_tiles = ceil_div(args.m, kTileSize), n_tiles = args.n / kTileSize;
    const auto prop = device_runtime->get_prop();
    const int64_t slots = int64_t(device_runtime->get_num_simt_sms()) *
                          (prop->maxThreadsPerMultiProcessor / kThreads);
    constexpr int kMaxTilesPerStrip = 8;
    const int tiles_per_strip = int(std::clamp<int64_t>(
        ceil_div(int64_t(m_tiles) * n_tiles, std::max<int64_t>(1, slots)), 1, kMaxTilesPerStrip));
    const char* repair = d.scalar_type() == torch::kFloat ? "repair_scaled_tiles<float>" : "repair_scaled_tiles<BF16>";
    DenseRuntime<BlockArgs>::run({{dim3(n_tiles, ceil_div(m_tiles, tiles_per_strip)), dim3(kThreads), 0},
                                   "repair_scaled_tiles", repair, args});
}

// Returns a K-contiguous view or copy of the 2D byte operand `t`. Accepts unit
// K stride or the dense transpose of a contiguous matrix.
static Tensor k_major_operand(const Tensor& t) {
    if (t.stride(-1) == 1) return t;
    TORCH_CHECK(t.dim() == 2 && t.t().is_contiguous(), "Expected a K-major or dense MN-major operand");
    TORCH_CHECK(t.size(0) <= INT_MAX - 64 && t.size(1) <= INT_MAX - 64, "MN-major dimensions too large");
    const int rows = int(t.size(0)), k = int(t.size(1));
    if (rows % 4 || k % 4 || reinterpret_cast<uintptr_t>(t.data_ptr()) % 4) return t.contiguous();
    auto packed = torch::empty({rows, k}, t.options());
    if (packed.numel()) {
        RepackArgs args{static_cast<const uint8_t*>(t.data_ptr()), static_cast<uint8_t*>(packed.data_ptr()), rows, k};
        DenseRuntime<RepackArgs>::run({{dim3(ceil_div(k, 64), std::min(65535, ceil_div(rows, 64))), dim3(256), 0},
                                      "transpose_mn_e4m3", "transpose_mn_words", args});
    }
    return packed;
}

// Apply a read-only bias row after scaling the FP8 product.
static void fp8_gemm_nt_with_bias(const Pair& a, const Pair& b, const Tensor& d, const Tensor& bias,
                                  const std::optional<Recipe>& recipe,
                                  const std::optional<OperandRecipe>& ra,
                                  const std::optional<OperandRecipe>& rb) {
    check_current_ppu1v5_device(a.first);
    TORCH_CHECK(a.first.dim() == 2 && b.first.dim() == 2 && d.dim() == 2, "Invalid GEMM tensor ranks");
    for (const auto& t : {b.first, a.second, b.second, bias, d})
        TORCH_CHECK(t.device() == a.first.device(), "GEMM operands must share a device");
    for (const auto& t : {a.first, a.second, b.first, b.second, bias, d})
        TORCH_CHECK(!t.is_neg(), "FP8 row-bias GEMM tensors must not be lazy negative views");
    for (const auto& t : {a.first, a.second, b.first, b.second, bias})
        TORCH_CHECK(!overlaps(d, t), "Output overlaps an input");
    const auto m = a.first.size(0), n = b.first.size(0), k = b.first.size(1);
    constexpr int kMmaK = 32, kMmaRows = 16, kMmaColumns = 16, kMaxGridY = 65535;
    constexpr int kWarps = 4, kThreads = kWarps * 32, kTileColumns = kWarps * kMmaColumns;
    TORCH_CHECK(a.first.size(1) == k && k % kMmaK == 0 && k <= INT_MAX - kMmaK &&
                m <= int64_t(kMaxGridY) * kMmaRows && n <= INT_MAX - kTileColumns, "Unsupported GEMM dimensions");
    TORCH_CHECK(d.sizes() == at::IntArrayRef({m, n}) && d.stride(1) == 1 &&
                (m <= 1 || d.stride(0) >= n) &&
                (d.scalar_type() == torch::kBFloat16 || d.scalar_type() == torch::kFloat), "Invalid GEMM output");
    TORCH_CHECK(bias.scalar_type() == d.scalar_type() && bias.size(1) == n && bias.is_contiguous(),
                "Expected a contiguous [1, N] bias matching the output dtype");

    constexpr int kScaleBlock = 128;
    const bool channelwise = !recipe && !ra && !rb && k > 0 &&
        a.second.sizes() == at::IntArrayRef({m, 1}) && b.second.sizes() == at::IntArrayRef({n, 1});
    const bool default_recipe = !ra && !rb && (!recipe || *recipe == Recipe{1, kScaleBlock, kScaleBlock});
    const bool block_recipe = !recipe && ra && rb && *ra == OperandRecipe{1, kScaleBlock} &&
                              *rb == OperandRecipe{kScaleBlock, kScaleBlock};
    const auto groups = ceil_div(k, int64_t(kScaleBlock));
    const bool blockwise = (default_recipe || block_recipe) &&
        a.second.sizes() == at::IntArrayRef({m, groups}) &&
        b.second.sizes() == at::IntArrayRef({ceil_div(n, int64_t(kScaleBlock)), groups});
    TORCH_CHECK(a.second.scalar_type() == torch::kFloat && b.second.scalar_type() == torch::kFloat &&
                (channelwise || blockwise), "FP8 row bias requires FP32 Blockwise or Channelwise scales");
    if (!m || !n) return;
    const auto x = k_major_operand(a.first);
    const auto w = k_major_operand(b.first);
    constexpr const char* kind = "dense_fp8_bias";
    const auto profile_guard = [&] {
        if (!profiling_enabled()) return HgtxRangeGuard();
        DgProfParam profile;
        profile.set_dense_fused_params(kind, m, n, k, current_stream());
        profile.add_params("data_type", "fp8").add_params("channelwise", int(channelwise))
            .add_params("fp32_out", int(d.scalar_type() == torch::kFloat));
        if (!a.first.is_contiguous() || !b.first.is_contiguous() || !d.is_contiguous())
            profile.add_params("replayable", 0);
        return show_gemm_ut(profile);
    }();

    constexpr int kAiuLineBytes = 128;
    constexpr int kOutputPairBytes = 2 * sizeof(at::BFloat16);
    const bool contiguous_bf16 = d.scalar_type() == torch::kBFloat16 && d.is_contiguous() &&
                                x.is_contiguous() && w.is_contiguous() && b.second.is_contiguous();
    const auto inputs = reinterpret_cast<uintptr_t>(x.data_ptr()) | reinterpret_cast<uintptr_t>(w.data_ptr());
    const auto outputs = reinterpret_cast<uintptr_t>(d.data_ptr()) | reinterpret_cast<uintptr_t>(bias.data_ptr());
    if (channelwise && contiguous_bf16 && a.second.is_contiguous() && n % 2 == 0 &&
        outputs % kOutputPairBytes == 0 && inputs % kAiuLineBytes == 0) {
        const auto config = a8w8_config(x, m, n, k, get_num_sms(), std::nullopt);
        launch_a8w8_per_channel_nt(x, a.second, w, b.second, d, m, n, k, config, [&](auto& args) {
            args.launch_info.kernel_name = "ppu0015_fp8_dense_row_bias";
            args.kernel_params.collective_epilogue_params.ptr_C =
                reinterpret_cast<cutlass::bfloat16_t*>(bias.data_ptr<at::BFloat16>());
            launch_fp8<Fp8ChannelwiseRuntime<Fp8ChannelwiseBias>>(args);
        });
        return;
    }
    constexpr int kOutputVector = 8;
    constexpr int kVectorBytes = kOutputVector * sizeof(at::BFloat16);
    if (!channelwise && contiguous_bf16 && k >= kScaleBlock &&
        n % kOutputVector == 0 && outputs % kVectorBytes == 0 && inputs % kAiuLineBytes == 0) {
        if (a.second.is_contiguous())
            fp8_gemm_bias<true>(x, a.second, w, b.second, d, m, n, k, bias);
        else
            fp8_gemm_bias<false>(x, a.second, w, b.second, d, m, n, k, bias);
        return;
    }

    // FP32 output and unaligned shapes use the same logical scale groups.
    const auto scales = [channelwise, k](const Tensor& sf, int block_rows) {
        return Scales{sf.data_ptr<float>(), sf.stride(0), channelwise ? 0 : sf.stride(1),
                      channelwise ? 1 : block_rows, channelwise ? int(k) : kScaleBlock};
    };
    BlockArgs args{static_cast<const uint8_t*>(x.data_ptr()), static_cast<const uint8_t*>(w.data_ptr()),
                   scales(a.second, 1), scales(b.second, kScaleBlock), bias.data_ptr(), d.data_ptr(),
                   x.stride(0), w.stride(0), d.stride(0), int(m), int(n), int(k)};
    const auto aligned = [](const Tensor& t, int alignment) {
        return reinterpret_cast<uintptr_t>(t.data_ptr()) % alignment == 0 && t.stride(0) % alignment == 0;
    };
    constexpr int kPreparationRows = 64;
    if (m >= kPreparationRows && k > 0 && n % kTileColumns == 0 && aligned(x, kVectorBytes) &&
        aligned(w, kVectorBytes) && d.is_contiguous() && outputs % kVectorBytes == 0) {
        prepared_product(x, w, d, bias, args);
        return;
    }
    const bool split = m == 1 && k >= kWarps * kScaleBlock && k % kScaleBlock == 0 &&
                       n % kMmaColumns == 0 && aligned(x, sizeof(uint32_t)) && aligned(w, sizeof(uint32_t));
    const char* output = d.scalar_type() == torch::kFloat ? "float" : "BF16";
    const auto function = fmt::format("{}<{}>", split ? "single_row_gemm" : "block_gemm", output);
    const int cols = split ? kMmaColumns : kTileColumns;
    DenseRuntime<BlockArgs>::run({{dim3(ceil_div(int(n), cols), ceil_div(int(m), kMmaRows)), dim3(kThreads), 0},
                                   kind, function, args});
}

}  // namespace deep_gemm::dense_fused
