#pragma once

#include <cstdlib>
#include <cstring>

#include "fp4_gemm.hpp"
#include "../ppu0010/compute_block_info.hpp"

using namespace deep_gemm_fp4_common;
namespace deep_gemm {

// =============================================================================
// Grouped FP4 GEMM API Implementations
// =============================================================================

static void m_grouped_gemm_fp4_fp4_bf16_nt_nopad_impl(
    const torch::Tensor& lhs, const torch::Tensor& lhs_scales,
    const torch::Tensor& rhs, const torch::Tensor& rhs_scales,
    const torch::Tensor& bias, const torch::Tensor& out,
    const torch::Tensor& m_indices, const torch::Tensor& m_rows,
    const int& m, const int& n, const int& k, const int& num_groups,
    std::optional<ConfigTuple> configs = std::nullopt,
    const torch::Tensor& out_scale = torch::Tensor(),
    float swiglu_limit = 0.0f,
    std::string activation_type = "silu_and_mul",
    bool swizzle_b = false) {
    check_fp4_scale_pitches(m, n);
    const bool enable_act_and_quant_fusing = out_scale.defined() && out_scale.numel() > 0;
    const bool hasBias = bias.numel() > 0;
    if (swizzle_b) {
        TORCH_CHECK(!hasBias && !enable_act_and_quant_fusing && n % 16 == 0,
                    "swizzle_b requires no bias, no fused epilogue, and N % 16 == 0");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr()) % 8 == 0,
                    "swizzle_b requires 8-byte aligned output pointer");
    }

    int num_sms = get_num_sms();
    int expected_m = static_cast<int>(fp4_ceil_div(m, num_groups));

    ConfigTuple selected_config;
    if (configs.has_value()) {
        auto [ns, bm, bn, bk, wm, wn, nst, _sc] = *configs;
        TORCH_CHECK(!enable_act_and_quant_fusing || valid_fused_fp4_width(bn),
                    "invalid fused NoPad FP4 block_n");
        TORCH_CHECK(ns > 0 && ns <= num_sms &&
                    deep_gemm_fp4_common::valid_fp4_tile(bm, bn, bk, wm, wn, nst, enable_act_and_quant_fusing,
                                                         hasBias || n % 2 != 0),
                    "invalid NoPad FP4 tile configuration");
        TORCH_CHECK(!enable_act_and_quant_fusing || valid_fused_fp4_addressing(m, n, bm, bn, wm, wn),
                    "invalid fused FP4 output strides");
        selected_config = std::make_tuple(ns, bm, bn, bk, wm, wn, nst,
            deep_gemm_fp4_common::get_smem_config_fp4(nst, bm, bn, wm, wn, bk, n, hasBias, enable_act_and_quant_fusing));
    } else {
        selected_config = deep_gemm_fp4_common::get_best_configs(
            m, expected_m, n, k, num_groups, num_sms, hasBias, enable_act_and_quant_fusing, GemmType::MGroupedNoPad);
    }

    auto [num_sms_new, block_m, block_n, block_k, warp_m, warp_n, num_stages, smem_config] = selected_config;
    auto SMSIZE = std::get<0>(smem_config);

    int kNumGroups = num_groups;
    static constexpr GemmType kGemmType = GemmType::MGroupedNoPad;
    const EpilogueType kEpilogueType = enable_act_and_quant_fusing ? get_epilogue_type(activation_type) : EpilogueType::Default;

    // Select N expansion for the no-pad kernel.
    // The fused epilogue requires n_expand == 1 (EpilogueTraits::is_valid_config).
    int n_expand = 1;
    if (k <= 512 && n % (int64_t(block_n) * 4) == 0 && !hasBias && !enable_act_and_quant_fusing) {
        n_expand = 4;
    }
    if (k <= 128 && n % (int64_t(block_n) * 8) == 0 && !hasBias && !enable_act_and_quant_fusing) {
        n_expand = 8;
    }

    // These mirror EpilogueTraits<SiluAndMulPostQuantFp4>::is_valid_config(n, block_n, n_expand,
    // hasBias) in epilogue_traits.cuh. The width was checked before N expansion.
    // `!hasBias` plus `n % 64 == 0` (which implies n is even) are also what keep the TSM fallback
    // from claiming this shape ahead of the fused epilogue in the branch chain below.
    if (enable_act_and_quant_fusing) {
        DG_HOST_ASSERT(!hasBias);
        DG_HOST_ASSERT(n_expand == 1);
        DG_HOST_ASSERT(n % 64 == 0);
    }

    using StrideA = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using StrideB = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using StrideSFA = cute::Stride<cute::Int<1>, int64_t, int64_t>;
    using StrideSFB = cute::Stride<cute::Int<1>, int64_t, int64_t>;
    using StrideC = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using StrideD = cute::Stride<int64_t, cute::Int<1>, int64_t>;

    // A/B data strides: float4_t packed as uint8, M/N-major
    auto stride_A = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
    auto stride_B = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1));

    // SFA is M-major (ColumnMajor), shape (m, ceil_div(k, 32))
    auto stride_SFA = cutlass::make_cute_packed_stride(StrideSFA{}, cute::make_shape(m, ceil_div(k, 32), 1));
    // SFB is N-major (transposed), shape (n, ceil_div(k, 32))
    auto stride_SFB = cutlass::make_cute_packed_stride(StrideSFB{}, cute::make_shape(n, ceil_div(k, 32), 1));

    auto stride_C = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(m, 0, 1));
    auto stride_D = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(m, n, 1));

    // Get data pointers
    uint8_t* ptr_A = lhs.data_ptr<uint8_t>();
    uint16_t* ptr_scale_A = lhs_scales.data_ptr<uint16_t>();
    uint8_t* ptr_B = rhs.data_ptr<uint8_t>();
    uint16_t* ptr_scale_B = rhs_scales.data_ptr<uint16_t>();
    // In the fused epilogue `out` is uint8 (packed mxfp4) rather than bfloat16.
    cutlass::bfloat16_t* ptr_D = enable_act_and_quant_fusing
                                     ? nullptr
                                     : reinterpret_cast<cutlass::bfloat16_t*>(out.data_ptr<at::BFloat16>());
    uint8_t* ptr_D_fused = enable_act_and_quant_fusing ? out.data_ptr<uint8_t>() : nullptr;
    uint16_t* ptr_SFD = enable_act_and_quant_fusing ? out_scale.data_ptr<uint16_t>() : nullptr;
    float* ptr_C = nullptr;

    // Compute m_rows from m_indices if not provided
    at::Tensor m_rows_tensor;
    if (!m_rows.defined() || m_rows.numel() == 0) {
        at::Tensor counts = at::bincount(m_indices);
        int64_t min_n = std::min<int64_t>(counts.size(0), num_groups);
        at::Tensor experts_for_rows =
            at::zeros({num_groups}, at::TensorOptions().dtype(at::kInt).device(m_indices.device()));
        if (min_n > 0) {
            experts_for_rows.narrow(0, 0, min_n).copy_(counts.narrow(0, 0, min_n).to(at::kInt));
        }
        m_rows_tensor = experts_for_rows;
    } else {
        m_rows_tensor = m_rows;
    }

    // Compute block_m_info
    const int64_t extra_rows = std::max<int64_t>(0, int64_t(m) + 1 - num_groups);
    const int64_t block_m_info_size = (num_groups + fp4_ceil_div(extra_rows, block_m)) * 4;
    at::Tensor block_m_info =
        at::empty({block_m_info_size}, at::TensorOptions().dtype(at::kInt).device(m_rows_tensor.device()));

    // Grouped layout: start with m_rows, may be replaced by block_m_info for preprocessing
    int32_t* layout_info = reinterpret_cast<int32_t*>(m_rows_tensor.data_ptr<int32_t>());

    // ComputeBlockInfoKernel preprocessing for NoPad with large num_groups
    // NOTE: mirrors DeepGemmScheduler::kIsNoPadPreprocessLayout in scheduler_cutlass3.cuh,
    // which is `(kGemmType == GroupedNoPad || kGemmType == GroupedFused) && kNumGroups >= 128`.
    // kGemmType is GroupedNoPad here, so only the group-count term is evaluated.
    // Keep both sides in sync when that definition changes.
    bool kIsNoPadPreprocessLayout = kNumGroups >= 128;
    if (kIsNoPadPreprocessLayout) {
        uint32_t block_size = std::max(32, next_power_of_two(kNumGroups));
        auto compute_block_info_args = PPU0010_ComputeBlockInfoKernelRuntime::Args{
            .launch_attr_args = {reinterpret_cast<const uint32_t*>(m_rows_tensor.data_ptr<int32_t>()), (uint32_t)kNumGroups,
                                 reinterpret_cast<uint32_t*>(block_m_info.data_ptr<int32_t>())},
            .launch_args = {1, block_size, 0},
        };
        const auto& code_blockinfo = PPU0010_ComputeBlockInfoKernelRuntime::generate(block_m);
        const auto& runtime_blockinfo = compiler->build("ppu0010_computeBlockInfoKernel", code_blockinfo);
        PPU0010_ComputeBlockInfoKernelRuntime::launch(runtime_blockinfo, compute_block_info_args);
        layout_info = reinterpret_cast<int32_t*>(block_m_info.data_ptr<int32_t>());
    }

    cutlass::KernelHardwareInfo hw_info;
    hw_info.device_id = lhs.get_device();
    hw_info.cu_count = num_sms_new;

    dim3 const block = (block_m / warp_m) * (block_n / warp_n) * 32;
    dim3 grid = get_grid_shape(hw_info.cu_count);

    int32_t* signal_ptr = nullptr;

    PPU0015_FP4GemmRuntime::MainLoopArguments mainloop_params{
        cute::make_shape(m, n, k), ptr_A, stride_A, ptr_B, stride_B,
        ptr_scale_A, stride_SFA, ptr_scale_B, stride_SFB};

    // OverlapPrologue: continue the successor tile's loads from the current mainloop's tail.
    auto kernel_strategy = "Default";
    if (use_overlap_prologue(selected_config, kGemmType, kNumGroups, expected_m, m, n, k, n_expand, hasBias,
                             /*enable_sbo_overlap=*/false, enable_act_and_quant_fusing)) {
        kernel_strategy = "OverlapPrologue";
    }
    PPU0015_FP4GemmRuntime::Args args{};
    args.launch_info = {block_m, block_n, block_k, warp_m, warp_n, kNumGroups, num_stages,
                        n, k, "MGroupedNoPad", kernel_strategy, "ppu0015_fp4_grouped_deep_gemm_nopad",
                        hasBias, n_expand, false,
                        EpilogueTypeS[static_cast<int>(kEpilogueType)],
                        enable_act_and_quant_fusing && swiglu_limit > 0.0f, swizzle_b};
    args.launch_args = {grid, block, SMSIZE};

    // Branch exactly like the device-side CollectiveEpilogue conditional in generate_impl:
    //   hasBias || SHAPE_N % 2 != 0 ? WithTsm : (fused ? SiluAndMulPostQuant : NoTsm)
    // The TSM fallback is checked first so host and device can never disagree on the layout.
    if (hasBias || n % 2 != 0) {
        auto& params = args.kernel_params.init_with_tsm();
        params.mode = cutlass::gemm::GemmUniversalMode::kGemm;
        params.problem_shape = {m, n, k, 1};
        params.collective_mainloop_params = mainloop_params;
        params.collective_epilogue_params = {
            .thread = {1.0f, 0.0f, nullptr, nullptr, {}},
            .ptr_C = ptr_C,
            .stride_C = stride_C,
            .ptr_D = ptr_D,
            .stride_D = stride_D,
            .ptr_Bias = hasBias ? reinterpret_cast<float const*>(bias.data_ptr<float>()) : nullptr,
            .stride_Bias = {},
        };
        params.hw_info = hw_info;
        params.scheduler = TileSchedulerArguments((uint32_t)m, layout_info);
        params.workspace = nullptr;
        params.signal = signal_ptr;
    } else if (enable_act_and_quant_fusing) {
        auto& params = args.kernel_params.init_silu_and_mul_post_quant();
        params.mode = cutlass::gemm::GemmUniversalMode::kGemm;
        params.problem_shape = {m, n, k, 1};
        params.collective_mainloop_params = mainloop_params;
        params.collective_epilogue_params = {
            .thread = {1.0f, 0.0f, nullptr, nullptr, nullptr, nullptr,
                       1.0f, 1.0f, 1.0f, 1.0f, nullptr, nullptr, nullptr, nullptr},
            .ptr_C = ptr_C,
            .stride_C = stride_C,
            .ptr_D = ptr_D_fused,
            .stride_D = stride_D,
            .ptr_SFD = ptr_SFD,
            .shape_m = (uint32_t)m,
            .swiglu_limit = swiglu_limit,
        };
        params.hw_info = hw_info;
        params.scheduler = TileSchedulerArguments((uint32_t)m, layout_info);
        params.workspace = nullptr;
        params.signal = signal_ptr;
    } else {
        auto& params = args.kernel_params.init_no_tsm();
        params.mode = cutlass::gemm::GemmUniversalMode::kGemm;
        params.problem_shape = {m, n, k, 1};
        params.collective_mainloop_params = mainloop_params;
        params.collective_epilogue_params = {
            .thread = {1.0f, 0.0f, nullptr, nullptr, nullptr, nullptr,
                       1.0f, 1.0f, 1.0f, 1.0f, nullptr, nullptr, nullptr, nullptr},
            .ptr_C = ptr_C,
            .stride_C = stride_C,
            .ptr_D = ptr_D,
            .stride_D = stride_D,
        };
        params.hw_info = hw_info;
        params.scheduler = TileSchedulerArguments((uint32_t)m, layout_info);
        params.workspace = nullptr;
        params.signal = signal_ptr;
    }

    const auto& code = PPU0015_FP4GemmRuntime::generate(args);
    const auto& runtime = compiler->build("ppu0015_fp4_grouped_deep_gemm_nopad", code);
    const auto& kernel = runtime->kernel;

    int blocks_per_cu = 0;
    HGresult result = hgOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu, kernel, block.x, SMSIZE);
    args.launch_args.grid_dim.x *= blocks_per_cu;

    DgProfParam dg_prof_params;
    if (deep_gemm::profiling_enabled()) {
        dg_prof_params.set_params(kGemmType, false, std::string("fp4"), kNumGroups, m, n, fp4_logical_k(k), expected_m, m_rows_tensor.data_ptr<int32_t>(),
                                  current_stream());
        dg_prof_params.add_params("epilogue_type", EpilogueTypeS[static_cast<int>(kEpilogueType)]);
        dg_prof_params.add_params("swiglu_limit", swiglu_limit);
        dg_prof_params.add_params("swizzle_b", swizzle_b);
    }
    {
        auto profiling_guard = deep_gemm::show_gemm_ut(dg_prof_params);
        PPU0015_FP4GemmRuntime::launch(runtime, args);
    }

    char* pEnv_params = std::getenv("show_log");
    if (pEnv_params && isdigit(*pEnv_params)) {
        int numRegs = 0, localSize = 0;
        hgFuncGetAttribute(&numRegs, HG_FUNC_ATTRIBUTE_NUM_REGS, kernel);
        hgFuncGetAttribute(&localSize, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel);

        printf("[GroupedNoPad-FP4:]\n");
        printf("group:%d, problem:[%d, %d, %d]\n", num_groups, m, n, k);
        printf("num_sms:%d, max_active_tb_num:%d, threadblock_count:%d\n", num_sms_new, blocks_per_cu,
               args.launch_args.grid_dim.x);
        printf("ThreadblockShape[%d, %d, %d], expected_m:%d, WarpShape[%d, %d, %d], num_stages:%d\n", block_m, block_n,
               block_k, expected_m, warp_m, warp_n, block_k, num_stages);
        printf("vreg:%d, stack:%d\n", int(numRegs), int(localSize));
        printf("kernel_strategy:%s\n", args.launch_info.kernel_strategy.c_str());
    }
}

inline bool masked_fp4_show_log() {
    const char* value = std::getenv("show_log");
    return value && std::strcmp(value, "1") == 0;
}

static std::pair<int, int> m_grouped_gemm_fp4_fp4_bf16_nt_masked_impl(
    const torch::Tensor& lhs, const torch::Tensor& lhs_scales,
    const torch::Tensor& rhs, const torch::Tensor& rhs_scales,
    const torch::Tensor& bias, const torch::Tensor& out,
    const torch::Tensor& masked_m, const int& m, const int& n, const int& k,
    const int& num_groups, const int& expected_m,
    std::optional<ConfigTuple> configs = std::nullopt,
    int max_block_n = 256,
    const torch::Tensor& out_scale = torch::Tensor(),
    float swiglu_limit = 0.0f,
    std::string activation_type = "silu_and_mul",
    bool swizzle_b = false) {
    check_fp4_scale_pitches(m, n);
    const bool enable_act_and_quant_fusing = out_scale.defined() && out_scale.numel() > 0;
    const bool hasBias = bias.numel() > 0;
    if (swizzle_b) {
        TORCH_CHECK(!hasBias && !enable_act_and_quant_fusing && n % 16 == 0,
                    "swizzle_b requires no bias, no fused epilogue, and N % 16 == 0");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr()) % 8 == 0,
                    "swizzle_b requires 8-byte aligned output pointer");
    }

    const int num_sms = get_num_sms();
    const auto plan = select_masked_fp4_plan(m, expected_m, n, k, num_groups, num_sms, hasBias,
                                             enable_act_and_quant_fusing, max_block_n, configs);
    const int kNumGroups = num_groups;
    static constexpr GemmType kGemmType = GemmType::MGroupedMasked;
    const EpilogueType kEpilogueType = enable_act_and_quant_fusing ? get_epilogue_type(activation_type) : EpilogueType::Default;

    using StrideA = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using StrideB = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using StrideSFA = cute::Stride<cute::Int<1>, int64_t, int64_t>;
    using StrideSFB = cute::Stride<cute::Int<1>, int64_t, int64_t>;
    using StrideC = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using StrideD = cute::Stride<int64_t, cute::Int<1>, int64_t>;

    // A/B data strides
    auto stride_A = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
    auto stride_B = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1));

    // SFA is M-major (ColumnMajor), shape (m, ceil_div(k, 32))
    auto stride_SFA = cutlass::make_cute_packed_stride(StrideSFA{}, cute::make_shape(m, ceil_div(k, 32), 1));
    // SFB is N-major (transposed), shape (n, ceil_div(k, 32))
    auto stride_SFB = cutlass::make_cute_packed_stride(StrideSFB{}, cute::make_shape(n, ceil_div(k, 32), 1));

    auto stride_C = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(m, 0, 1));
    auto stride_D = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(m, n, 1));

    // Get data pointers
    uint8_t* ptr_A = lhs.data_ptr<uint8_t>();
    uint16_t* ptr_scale_A = lhs_scales.data_ptr<uint16_t>();
    uint8_t* ptr_B = rhs.data_ptr<uint8_t>();
    uint16_t* ptr_scale_B = rhs_scales.data_ptr<uint16_t>();
    // In the fused epilogue `out` is uint8 (packed mxfp4) rather than bfloat16.
    cutlass::bfloat16_t* ptr_D = enable_act_and_quant_fusing
                                     ? nullptr
                                     : reinterpret_cast<cutlass::bfloat16_t*>(out.data_ptr<at::BFloat16>());
    uint8_t* ptr_D_fused = enable_act_and_quant_fusing ? out.data_ptr<uint8_t>() : nullptr;
    uint16_t* ptr_SFD = enable_act_and_quant_fusing ? out_scale.data_ptr<uint16_t>() : nullptr;
    float* ptr_C = nullptr;

    // Grouped layout for masked: masked_m contains per-group row counts
    int32_t* grouped_layout = reinterpret_cast<int32_t*>(masked_m.data_ptr<int32_t>());

    if (const auto* id = std::get_if<std::string>(&plan)) {
        const auto dyn_launch = dynamic_tile_launch_const(*id);
        FP4DynamicTileRuntime::Args dyn_args{};
        dyn_args.launch_info = {n, k, kNumGroups, *id, "MGroupedMasked",
                                "ppu0015_fp4_grouped_deep_gemm_masked_dynamic_tile",
                                EpilogueTypeS[static_cast<int>(kEpilogueType)],
                                enable_act_and_quant_fusing && swiglu_limit > 0.0f, swizzle_b};
        dim3 const dyn_block = dyn_launch.block_threads;
        dyn_args.launch_args = {get_grid_shape(num_sms), dyn_block, dyn_launch.shared_storage_size};

        if (enable_act_and_quant_fusing) {
            auto& params = dyn_args.kernel_params.init_dynamic_tile_silu_and_mul_post_quant();
            params.ptr_A = ptr_A;
            params.stride_A = stride_A;
            params.ptr_B = ptr_B;
            params.stride_B = stride_B;
            params.ptr_scale_A = ptr_scale_A;
            params.stride_SFA = stride_SFA;
            params.ptr_scale_B = ptr_scale_B;
            params.stride_SFB = stride_SFB;
            params.epi_params = {
                .thread = {1.0f, 0.0f, nullptr, nullptr, nullptr, nullptr,
                        1.0f, 1.0f, 1.0f, 1.0f, nullptr, nullptr, nullptr, nullptr},
                .ptr_C = ptr_C,
                .stride_C = stride_C,
                .ptr_D = ptr_D_fused,
                .stride_D = stride_D,
                .ptr_SFD = ptr_SFD,
                .shape_m = (uint32_t)m,
                .swiglu_limit = swiglu_limit,
            };
            params.shape_m = (uint32_t)m;
            params.grouped_layout = grouped_layout;
        } else {
            auto& params = dyn_args.kernel_params.init_dynamic_tile_no_tsm();
            params.ptr_A = ptr_A;
            params.stride_A = stride_A;
            params.ptr_B = ptr_B;
            params.stride_B = stride_B;
            params.ptr_scale_A = ptr_scale_A;
            params.stride_SFA = stride_SFA;
            params.ptr_scale_B = ptr_scale_B;
            params.stride_SFB = stride_SFB;
            params.epi_params = {
                .thread = {1.0f, 0.0f, nullptr, nullptr, nullptr, nullptr,
                        1.0f, 1.0f, 1.0f, 1.0f, nullptr, nullptr, nullptr, nullptr},
                .ptr_C = ptr_C,
                .stride_C = stride_C,
                .ptr_D = ptr_D,
                .stride_D = stride_D,
            };
            params.shape_m = (uint32_t)m;
            params.grouped_layout = grouped_layout;
        }

        const auto runtime = compiler->build_cached<FP4DynamicTileRuntime>(dyn_args.launch_info.kernel_name, dyn_args);
        const auto& kernel = runtime->kernel;

        int blocks_per_cu = 0;
        HGresult result = hgOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu, kernel, dyn_block.x,
                                                                     dyn_launch.shared_storage_size);
        DG_HOST_ASSERT(result == HGGC_SUCCESS && blocks_per_cu > 0);
        dyn_args.launch_args.grid_dim.x *= blocks_per_cu;

        DgProfParam dg_prof_params;
        if (deep_gemm::profiling_enabled()) {
            dg_prof_params.set_params(kGemmType, false, std::string("fp4"), kNumGroups, m, n, fp4_logical_k(k), expected_m,
                                      grouped_layout, current_stream());
            dg_prof_params.add_params("epilogue_type", EpilogueTypeS[static_cast<int>(kEpilogueType)]);
            dg_prof_params.add_params("swiglu_limit", swiglu_limit);
            dg_prof_params.add_params("swizzle_b", swizzle_b);
        }
        {
            auto profiling_guard = deep_gemm::show_gemm_ut(dg_prof_params);
            FP4DynamicTileRuntime::launch(runtime, dyn_args);
        }

        if (masked_fp4_show_log()) {
            int regs = 0, stack = 0;
            DG_HGGC_DRIVER_CHECK(hgFuncGetAttribute(&regs, HG_FUNC_ATTRIBUTE_NUM_REGS, kernel));
            DG_HGGC_DRIVER_CHECK(hgFuncGetAttribute(&stack, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel));
            printf("[GroupedMasked-FP4:] kernel:DynamicTile, dynamic_tile_id:%s, expected_m:%d, "
                   "num_sms:%d, blocks_per_cu:%d, grid:%u, block:%u, vreg:%d, stack:%d\n",
                   id->c_str(), expected_m, num_sms, blocks_per_cu, dyn_args.launch_args.grid_dim.x,
                   dyn_block.x, regs, stack);
        }
        // Preserve the legacy return value. Actual tile sizes vary by expert.
        return {128, static_cast<int>(fp4_ceil_div(n, 128))};
    }

    const auto& selected_config = std::get<deep_gemm_fp4_common::ConfigResult>(plan);
    const auto& [num_sms_new, block_m, block_n, block_k, warp_m, warp_n, num_stages, smem_config] = selected_config;
    const int SMSIZE = std::get<0>(smem_config);
    const int n_expand = k <= 512 && expected_m > 2 && n % (int64_t(block_n) * 4) == 0 &&
                         !hasBias && !enable_act_and_quant_fusing ? 4 : 1;
    const int64_t threads = int64_t(block_m / warp_m) * (block_n / warp_n) * 32;
    DG_HOST_ASSERT(threads > 0 && threads <= 1024 && SMSIZE > 0 && SMSIZE <= kPpuSmemCapacity);
    DG_HOST_ASSERT(num_sms_new > 0 && num_sms_new <= num_sms);
    cutlass::KernelHardwareInfo hw_info;
    hw_info.device_id = lhs.get_device();
    hw_info.cu_count = num_sms_new;
    dim3 const block = static_cast<unsigned>(threads);
    dim3 grid = get_grid_shape(hw_info.cu_count);
    constexpr bool enable_sbo_overlap = false;

    PPU0015_FP4GemmRuntime::MainLoopArguments mainloop_params_masked{
        cute::make_shape(m, n, k), ptr_A, stride_A, ptr_B, stride_B,
        ptr_scale_A, stride_SFA, ptr_scale_B, stride_SFB};

    // OverlapPrologue: continue the successor tile's loads from the current mainloop's tail.
    auto kernel_strategy = "Default";
    if (use_overlap_prologue(selected_config, kGemmType, kNumGroups, expected_m, m, n, k, n_expand, hasBias,
                             enable_sbo_overlap, enable_act_and_quant_fusing)) {
        kernel_strategy = "OverlapPrologue";
    }
    PPU0015_FP4GemmRuntime::Args args{};
    args.launch_info = {block_m, block_n, block_k, warp_m, warp_n, kNumGroups, num_stages,
                        n, k, "MGroupedMasked", kernel_strategy, "ppu0015_fp4_grouped_deep_gemm_masked",
                        hasBias, n_expand, enable_sbo_overlap,
                        EpilogueTypeS[static_cast<int>(kEpilogueType)],
                        enable_act_and_quant_fusing && swiglu_limit > 0.0f, swizzle_b};
    args.launch_args = {grid, block, SMSIZE};

    // Branch exactly like the device-side CollectiveEpilogue conditional in generate_impl:
    //   hasBias || SHAPE_N % 2 != 0 ? WithTsm : (fused ? SiluAndMulPostQuant : NoTsm)
    // The TSM fallback is checked first so host and device can never disagree on the layout.
    if (hasBias || n % 2 != 0) {
        auto& params = args.kernel_params.init_with_tsm();
        params.mode = cutlass::gemm::GemmUniversalMode::kGemm;
        params.problem_shape = {m, n, k, 1};
        params.collective_mainloop_params = mainloop_params_masked;
        params.collective_epilogue_params = {
            .thread = {1.0f, 0.0f, nullptr, nullptr, {}},
            .ptr_C = ptr_C,
            .stride_C = stride_C,
            .ptr_D = ptr_D,
            .stride_D = stride_D,
            .ptr_Bias = hasBias ? reinterpret_cast<float const*>(bias.data_ptr<float>()) : nullptr,
            .stride_Bias = {},
        };
        params.hw_info = hw_info;
        params.scheduler = TileSchedulerArguments((uint32_t)m, grouped_layout);
        params.workspace = nullptr;
        params.signal = nullptr;
    } else if (enable_act_and_quant_fusing) {
        auto& params = args.kernel_params.init_silu_and_mul_post_quant();
        params.mode = cutlass::gemm::GemmUniversalMode::kGemm;
        params.problem_shape = {m, n, k, 1};
        params.collective_mainloop_params = mainloop_params_masked;
        params.collective_epilogue_params = {
            .thread = {1.0f, 0.0f, nullptr, nullptr, nullptr, nullptr,
                       1.0f, 1.0f, 1.0f, 1.0f, nullptr, nullptr, nullptr, nullptr},
            .ptr_C = ptr_C,
            .stride_C = stride_C,
            .ptr_D = ptr_D_fused,
            .stride_D = stride_D,
            .ptr_SFD = ptr_SFD,
            .shape_m = (uint32_t)m,
            .swiglu_limit = swiglu_limit,
        };
        params.hw_info = hw_info;
        params.scheduler = TileSchedulerArguments((uint32_t)m, grouped_layout);
        params.workspace = nullptr;
        params.signal = nullptr;
    } else {
        auto& params = args.kernel_params.init_no_tsm();
        params.mode = cutlass::gemm::GemmUniversalMode::kGemm;
        params.problem_shape = {m, n, k, 1};
        params.collective_mainloop_params = mainloop_params_masked;
        params.collective_epilogue_params = {
            .thread = {1.0f, 0.0f, nullptr, nullptr, nullptr, nullptr,
                       1.0f, 1.0f, 1.0f, 1.0f, nullptr, nullptr, nullptr, nullptr},
            .ptr_C = ptr_C,
            .stride_C = stride_C,
            .ptr_D = ptr_D,
            .stride_D = stride_D,
        };
        params.hw_info = hw_info;
        params.scheduler = TileSchedulerArguments((uint32_t)m, grouped_layout);
        params.workspace = nullptr;
        params.signal = nullptr;
    }

    const auto& code = PPU0015_FP4GemmRuntime::generate(args);
    const auto& runtime = compiler->build("ppu0015_fp4_grouped_deep_gemm_masked", code);
    const auto& kernel = runtime->kernel;

    int blocks_per_cu = 0;
    HGresult result = hgOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu, kernel, block.x, SMSIZE);
    DG_HOST_ASSERT(result == HGGC_SUCCESS && blocks_per_cu > 0);
    args.launch_args.grid_dim.x *= blocks_per_cu;

    DgProfParam dg_prof_params;
    if (deep_gemm::profiling_enabled()) {
        dg_prof_params.set_params(kGemmType, false, std::string("fp4"), kNumGroups, m, n, fp4_logical_k(k), expected_m, grouped_layout,
                                  current_stream());
        dg_prof_params.add_params("epilogue_type", EpilogueTypeS[static_cast<int>(kEpilogueType)]);
        dg_prof_params.add_params("swiglu_limit", swiglu_limit);
        dg_prof_params.add_params("swizzle_b", swizzle_b);
    }
    {
        auto profiling_guard = deep_gemm::show_gemm_ut(dg_prof_params);
        PPU0015_FP4GemmRuntime::launch(runtime, args);
    }

    if (masked_fp4_show_log()) {
        int numRegs = 0, localSize = 0;
        hgFuncGetAttribute(&numRegs, HG_FUNC_ATTRIBUTE_NUM_REGS, kernel);
        hgFuncGetAttribute(&localSize, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel);

        printf("[GroupedMasked-FP4:] kernel:Static, epilogue:%s\n",
               hasBias || n % 2 != 0 ? "WithTsm" : (enable_act_and_quant_fusing ? "Fused" : "NoTsm"));
        printf("group:%d, problem:[%d, %d, %d]\n", num_groups, m, n, k);
        printf("num_sms:%d, max_active_tb_num:%d, threadblock_count:%d\n", num_sms_new, blocks_per_cu,
               args.launch_args.grid_dim.x);
        printf("ThreadblockShape[%d, %d, %d], expected_m:%d, WarpShape[%d, %d, %d], num_stages:%d, hasBias:%d\n", block_m, block_n,
               block_k, expected_m, warp_m, warp_n, block_k, num_stages, hasBias);
        printf("vreg:%d, stack:%d\n", int(numRegs), int(localSize));
        printf("kernel_strategy:%s\n", args.launch_info.kernel_strategy.c_str());
    }

    return {block_m, static_cast<int>(fp4_ceil_div(n, block_n))};
}

} // namespace deep_gemm
