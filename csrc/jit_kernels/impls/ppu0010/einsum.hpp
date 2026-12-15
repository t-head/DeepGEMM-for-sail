#pragma once

#include <torch/python.h>
#include <algorithm>
#include <cstdint>
#include <hggc_fp8.h>
#include "cute/tensor.hpp"
#include "../../../jit/compiler.hpp"
#include "../../../jit/device_runtime.hpp"
#include "../../../jit/kernel_runtime.hpp"
#include "../../../utils/exception.hpp"
#include "../../../utils/format.hpp"
#include "../../../utils/math.hpp"
#include "../../../utils/utils.hpp"
#include "../../../utils/layout_type_name.hpp"
#include "../../../utils/layout.hpp"
#include "../ppuxx_layout.hpp"
#include "cute/arch/mma.hpp"
#include "../../heuristics/ppu0015/common_fp8.hpp"
#include "../../heuristics/ppu0010/common_int8.hpp"
#include "cutlass/gemm/gemm.h"
#include "util/include/cutlass/util/packed_stride.hpp"
#include "cutlass/detail/blockwise_scale_layout.hpp"
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/common/profiling_interface.cuh>
#include "../ppu0015/fp8_gemm.hpp"
#include "int8_gemm.hpp"

using namespace deep_gemm_fp8_common;
namespace deep_gemm {

using ConfigTuple = std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>;

static void fp8_bmm_impl(const torch::Tensor& a, const torch::Tensor& sfa,
             const torch::Tensor& b, const torch::Tensor& sfb,
             const torch::Tensor& d,
             const std::optional<torch::Tensor>& c,
             std::optional<ConfigTuple> configs = std::nullopt,
             const std::string& expr = "") {
    DG_HOST_ASSERT(a.stride(-1) == 1);
    DG_HOST_ASSERT(b.stride(-1) == 1);
    const auto& [groups, m, k] = get_shape<3>(a);
    const auto& [_, n, __] = get_shape<3>(b);

    auto sfa_aligned = get_mn_major_tma_aligned_tensor(sfa);

    int num_sms = get_num_sms();
    ConfigTuple selected_config;
    if (configs.has_value()) {
        auto [ns, bm, bn, bk, wm, wn, nst, _sc] = *configs;
        selected_config = std::make_tuple(ns, bm, bn, bk, wm, wn, nst,
            deep_gemm_fp8_common::get_smem_config(nst, k, bm, bn, bk));
    } else {
        selected_config = deep_gemm_fp8_common::get_best_configs(
            m, n, k, groups, num_sms, GemmType::Batched);
    }

    auto [num_sms_new, block_m, block_n, block_k, warp_m, warp_n, num_stages, smem_config] = selected_config;
    auto SMSIZE = std::get<0>(smem_config);
    uint32_t kNumGroups = groups;

    using StrideA = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using StrideB = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using ScaleGranularityShape = cute::Shape<cute::_1, cute::_128, cute::_128>;
    using ScaleConfig =
        decltype(cutlass::detail::ppu_trivial_blockwise_scale_config<ScaleGranularityShape, false, true>(
            ScaleGranularityShape{}));
    using LayoutSFA = decltype(ScaleConfig::deduce_layoutSFA());
    using LayoutSFB = decltype(ScaleConfig::deduce_layoutSFB());

    auto stride_A = StrideA{a.stride(1), cute::Int<1>{}, a.stride(0)};
    auto stride_B = StrideB{b.stride(1), cute::Int<1>{}, b.stride(0)};
    auto stride_D = StrideA{d.stride(1), cute::Int<1>{}, d.stride(0)};

    LayoutSFA layout_SFA;
    LayoutSFB layout_SFB;
    layout_SFA = ScaleConfig::tile_atom_to_shape_SFA(cute::make_shape(m, n, k, groups));
    layout_SFB = ScaleConfig::tile_atom_to_shape_SFB(cute::make_shape(m, n, k, groups));

    cutlass::float_e4m3_t* converted_input_a =
        reinterpret_cast<cutlass::float_e4m3_t*>(a.data_ptr<at::Float8_e4m3fn>());
    cutlass::float_e4m3_t* converted_input_b =
        reinterpret_cast<cutlass::float_e4m3_t*>(b.data_ptr<at::Float8_e4m3fn>());
    cutlass::bfloat16_t* converted_output =
        reinterpret_cast<cutlass::bfloat16_t*>(d.data_ptr<at::BFloat16>());
    float* scales_a_ptr = sfa_aligned.data_ptr<float>();
    float* scales_b_ptr = sfb.data_ptr<float>();

    cutlass::KernelHardwareInfo hw_info;
    hw_info.device_id = 0;
    hw_info.cu_count = num_sms_new;
    dim3 const block = (block_m / warp_m) * (block_n / warp_n) * 32;
    dim3 grid = get_grid_shape(hw_info.cu_count);

    static constexpr GemmType kGemmType = GemmType::Batched;

    const auto gemm_args = PPU0015_FP8GemmRuntime::GemmArguments{
        .mode = cutlass::gemm::GemmUniversalMode::kGemm,
        .problem_shape = {m, n, k, groups},
        .mainloopargs = {converted_input_a, stride_A, converted_input_b, stride_B, 4,
                        scales_a_ptr, layout_SFA, scales_b_ptr, layout_SFB},
        .epilogueargs =
            {
                {1, 0},
                nullptr,
                stride_D,
                converted_output,
                stride_D,
            },
        .hw_info = hw_info,
        .scheduler = {(uint32_t)m, nullptr},
        .signal = nullptr};

    PPU0015_FP8GemmRuntime::GemmKernelParams params = PPU0015_FP8GemmRuntime::to_underlying_arguments_rtc(gemm_args, nullptr);

    auto args = PPU0015_FP8GemmRuntime::Args{.launch_info = {block_m, block_n, block_k, warp_m, warp_n, kNumGroups, num_stages,
                                                     "Batched", "Default", "ppu0015_batch_fp8_deep_gemm", false},
                                     .launch_args = {grid, block, SMSIZE},
                                     .kernel_params = params};

    const auto& code = PPU0015_FP8GemmRuntime::generate(args);
    const auto& runtime = compiler->build("ppu0015_batch_fp8_deep_gemm", code);
    const auto& kernel = runtime->kernel;
    int blocks_per_cu = 0;
    HGresult result = hgOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu, kernel, block.x, SMSIZE);
    args.launch_args.grid_dim.x *= blocks_per_cu;
    if (result != HGGC_SUCCESS || blocks_per_cu == 0) {
        throw std::runtime_error("Failed to get max active blocks per multiprocessor");
    }

    DgProfParam dg_prof_params;
    if (deep_gemm::profiling_enabled()) {
        dg_prof_params.set_params(kGemmType, false, std::string("fp8"), kNumGroups, m, n, k, 0, nullptr,
                                  current_stream());
        dg_prof_params.add_params("quant_type", "block");
        dg_prof_params.add_params("expr", expr);
    }
    {
        auto profiling_guard = deep_gemm::show_gemm_ut(dg_prof_params);
        PPU0015_FP8GemmRuntime::launch(runtime, args);
    }
    char* pEnv_params = std::getenv("show_log");
    if (pEnv_params && isdigit(*pEnv_params)) {
        int numRegs = 0, localSize = 0;
        hgFuncGetAttribute(&numRegs, HG_FUNC_ATTRIBUTE_NUM_REGS, kernel);
        hgFuncGetAttribute(&localSize, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel);

        printf("[BatchGemm_FP8:]\n");
        printf("group:%d, problem:[%d, %d, %d]\n", kNumGroups, m, n, k);
        printf("num_sms:%d, max_active_tb_num:%d, threadblock_count:%d\n", num_sms_new, blocks_per_cu,
                args.launch_args.grid_dim.x);
        printf("ThreadblockShape[%d, %d, %d], WarpShape[%d, %d, %d], num_stages:%d\n", block_m, block_n,
                block_k, warp_m, warp_n, block_k, num_stages);
        printf("SMSIZE:%d, vreg:%d, stack:%d\n", int(SMSIZE), int(numRegs), int(localSize));
    }
}

static void int8_bmm_impl(const torch::Tensor& a, const torch::Tensor& sfa,
              const torch::Tensor& b, const torch::Tensor& sfb,
              const torch::Tensor& d,
              const std::optional<torch::Tensor>& c,
              std::optional<ConfigTuple> configs = std::nullopt,
              const std::string& expr = "") {
    DG_HOST_ASSERT(a.stride(-1) == 1);
    DG_HOST_ASSERT(b.stride(-1) == 1);
    const auto& [groups, m, k] = get_shape<3>(a);
    const auto& [_, n, __] = get_shape<3>(b);

    int num_sms = get_num_sms();

    if (is_ppu1v5_device() && !configs.has_value() && !c.has_value() &&
        a.scalar_type() == torch::kFloat8_e4m3fn &&
        try_launch_fp8_cute_free<true>(a, sfa, b, sfb, d, m, n, k, groups, num_sms, expr)) {
        return;
    }

    ConfigTuple selected_config;
    if (configs.has_value()) {
        auto [ns, bm, bn, bk, wm, wn, nst, _sc] = *configs;
        selected_config = std::make_tuple(ns, bm, bn, bk, wm, wn, nst,
            deep_gemm_int8::get_smem_config(nst, k, bm, bn, bk, 1));
    } else {
        if (is_ppu1v5_device()) {
            selected_config = deep_gemm_int8::get_best_configs_dense_ppu1v5(m, n, k, groups, num_sms);
        } else {
            selected_config = deep_gemm_int8::get_best_configs(
                m, n, k, groups, num_sms, GemmType::Batched);
        }
    }

    auto [num_sms_new, block_m, block_n, block_k, warp_m, warp_n, num_stages, smem_config] = selected_config;
    auto SMSIZE = std::get<0>(smem_config);
    uint32_t kNumGroups = groups;
    torch::Dtype dtype = a.dtype().toScalarType();

    if (is_ppu1v5_device() && !configs.has_value() && dtype == torch::kFloat8_e4m3fn &&
        !c.has_value() && d.stride(2) == 1 && m >= 512) {
        const auto tail_splitk = get_dense_tail_splitk(
            dtype, m, n, k, groups, block_m, block_n, block_k,
            /*warp_k=*/block_k, num_stages, int(SMSIZE), num_sms_new);
        if (tail_splitk.second >= 2u) {
            launch_dense_cutlass3_ppu1v5<true>(
                a, sfa, b, sfb, d, groups, m, n, k,
                num_sms_new, block_m, block_n, block_k, warp_m, warp_n, /*warp_k=*/block_k,
                num_stages, /*dense_s2_opt=*/false, int(SMSIZE), /*has_explicit_configs=*/false,
                expr, tail_splitk);
            return;
        }
    }

    using StrideA = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using StrideB = cute::Stride<int64_t, cute::Int<1>, int64_t>;

    auto stride_A = StrideA{a.stride(1), cute::Int<1>{}, a.stride(0)};
    auto stride_B = StrideB{b.stride(1), cute::Int<1>{}, b.stride(0)};
    auto stride_D = StrideA{d.stride(1), cute::Int<1>{}, d.stride(0)};

    const void* converted_input_a = nullptr;
    const void* converted_input_b = nullptr;
    cutlass::bfloat16_t* converted_output =
        reinterpret_cast<cutlass::bfloat16_t*>(d.data_ptr<at::BFloat16>());
    std::string type_info;
    std::string kernel_name;
    std::string profile_type;

    if (dtype == torch::kInt8) {
        converted_input_a = a.data_ptr<int8_t>();
        converted_input_b = b.data_ptr<int8_t>();
        type_info = "int8_t";
        kernel_name = "ppu0010_batch_int8_deep_gemm";
        profile_type = "int8";
    } else {
        converted_input_a = reinterpret_cast<const void*>(a.data_ptr<at::Float8_e4m3fn>());
        converted_input_b = reinterpret_cast<const void*>(b.data_ptr<at::Float8_e4m3fn>());
        type_info = "cutlass::float_e4m3_t";
        kernel_name = "ppu0015_batch_fp8_deep_gemm_channelwise";
        profile_type = "fp8";
    }

    float* scales_a_ptr = sfa.data_ptr<float>();
    float* scales_b_ptr = sfb.data_ptr<float>();

    cutlass::KernelHardwareInfo hw_info;
    hw_info.device_id = 0;
    hw_info.cu_count = num_sms_new;
    dim3 const block = (block_m / warp_m) * (block_n / warp_n) * 32;
    dim3 grid = get_grid_shape(hw_info.cu_count);

    static constexpr GemmType kGemmType = GemmType::Batched;

    const auto gemm_args = INT8BatchGemmCutlass3Runtime::GemmArguments{
        .mode = cutlass::gemm::GemmUniversalMode::kGemm,
        .problem_shape = {m, n, k, groups},
        .mainloopargs = {{converted_input_a, stride_A, converted_input_b, stride_B,
                          scales_a_ptr, scales_b_ptr},
                         {sfa.stride(1), sfa.stride(0)}, {sfb.stride(1), sfb.stride(0)}},
        .epilogueargs =
            {
                {1, 0},
                nullptr,
                stride_D,
                converted_output,
                stride_D,
            },
        .hw_info = hw_info,
        .scheduler = {(uint32_t)m, nullptr},
        .signal = nullptr};

    INT8BatchGemmCutlass3Runtime::GemmKernelParams params =
        INT8BatchGemmCutlass3Runtime::to_underlying_arguments_rtc(gemm_args, nullptr);

    const int64_t total_batch_tiles = int64_t(ceil_div(m, block_m)) * ceil_div(n, block_n) * groups;
    bool use_overlap = false;
    if (is_ppu1v5_device() && (n % block_n == 0) && k > block_k * num_stages &&
        grid.x > 0 && block.x > 0 && total_batch_tiles > grid.x) {
        const auto prop = device_runtime->get_prop();
        // Use a hardware upper bound before JIT. Registers and other limits
        // can only reduce the active CTAs below this bound.
        int64_t resident_ctas_upper_bound = int64_t(prop->maxThreadsPerMultiProcessor) / block.x;
        if (SMSIZE > 0) {
            resident_ctas_upper_bound = std::min<int64_t>(
                resident_ctas_upper_bound, prop->sharedMemPerMultiprocessor / SMSIZE);
        }
        // The overlap schedule needs a successor tile for at least one CTA.
        use_overlap = resident_ctas_upper_bound > 0 &&
                      total_batch_tiles > int64_t(grid.x) * resident_ctas_upper_bound;
    }
    auto args = INT8BatchGemmCutlass3Runtime::Args{
        .launch_info = {block_m, block_n, block_k, warp_m, warp_n, kNumGroups, num_stages,
                        "Batched", use_overlap ? "OverlapPrologue" : "Default", kernel_name, false},
        .launch_args = {grid, block, SMSIZE},
        .kernel_params = params,
        .type_info = type_info};

    const auto& runtime = compiler->build(kernel_name, INT8BatchGemmCutlass3Runtime::generate(args));
    int blocks_per_cu = 0;
    // Actual occupancy sizes only the grid of the already selected kernel.
    const auto result = hgOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_cu, runtime->kernel, block.x, SMSIZE);
    if (result != HGGC_SUCCESS || blocks_per_cu <= 0) {
        throw std::runtime_error("Failed to get max active blocks per multiprocessor");
    }
    const auto& kernel = runtime->kernel;
    args.launch_args.grid_dim.x = grid.x * blocks_per_cu;

    DgProfParam dg_prof_params;
    if (deep_gemm::profiling_enabled()) {
        dg_prof_params.set_params(kGemmType, false, profile_type, kNumGroups, m, n, k, 0, nullptr,
                                  current_stream());
        dg_prof_params.add_params("quant_type", "channel");
        dg_prof_params.add_params("expr", expr);
    }
    {
        auto profiling_guard = deep_gemm::show_gemm_ut(dg_prof_params);
        INT8BatchGemmCutlass3Runtime::launch(runtime, args);
    }

    char* pEnv_params = std::getenv("show_log");
    if (pEnv_params && isdigit(*pEnv_params)) {
        int numRegs = 0, localSize = 0;
        hgFuncGetAttribute(&numRegs, HG_FUNC_ATTRIBUTE_NUM_REGS, kernel);
        hgFuncGetAttribute(&localSize, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel);

        printf("[BatchGemm_INT8:]\n");
        printf("group:%d, problem:[%d, %d, %d]\n", kNumGroups, m, n, k);
        printf("num_sms:%d, max_active_tb_num:%d, threadblock_count:%d\n", num_sms_new, blocks_per_cu,
               args.launch_args.grid_dim.x);
        printf("ThreadblockShape[%d, %d, %d], WarpShape[%d, %d, %d], num_stages:%d\n", block_m, block_n,
               block_k, warp_m, warp_n, block_k, num_stages);
        printf("SMSIZE:%d, vreg:%d, stack:%d\n", int(SMSIZE), int(numRegs), int(localSize));
    }

}

} // namespace deep_gemm
