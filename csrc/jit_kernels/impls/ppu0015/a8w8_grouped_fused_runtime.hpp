#pragma once

#include <torch/python.h>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>

#include "../../../jit/compiler.hpp"
#include "../../../jit/device_runtime.hpp"
#include "../../../jit/kernel_runtime.hpp"
#include "../../../utils/exception.hpp"
#include "../../../utils/format.hpp"
#include "../../../utils/math.hpp"
#include "../../../utils/system.hpp"
#include "../../heuristics/ppu0015/a8w8_grouped_fused_policy.hpp"
#include <deep_gemm/common/fused_gemm_common.cuh>
#include <deep_gemm/common/profiling_interface.cuh>
#include <deep_gemm/common/types.cuh>

namespace deep_gemm {

class A8W8PerchannelFusedMoePpu15Runtime final : public LaunchRuntime<A8W8PerchannelFusedMoePpu15Runtime> {
public:
    struct LaunchInfo {
        int shape_n, shape_k, num_groups;
        int block_m, block_n, block_k;
        int warp_m, warp_n;
        int block_size;
        int num_stages;
        bool aligned_c;
        std::string src_t;      // "int8_t" or "__hg_fp8_e4m3"
        std::string kernel_name;
    };

    struct Args {
        LaunchInfo launch_info;
        LaunchArgs launch_args;
        QuantGemmArgs kernel_params;
    };

    static auto compile_key(const Args& args) {
        const auto& i = args.launch_info;
        return std::make_tuple(
            i.shape_n, i.shape_k, i.num_groups,
            i.block_m, i.block_n, i.block_k,
            i.warp_m, i.warp_n, i.block_size, i.num_stages,
            i.aligned_c, i.src_t, i.kernel_name);
    }

    static std::string generate_impl(const Args& args) {
        const auto& i = args.launch_info;
        return fmt::format(
            R"(
#include <deep_gemm/impls/ppu0015_fused_moe_gemm_with_perchannel_quant.cuh>

namespace deep_gemm {{

constexpr uint32_t SHAPE_N    = {};
constexpr uint32_t SHAPE_K    = {};
constexpr uint32_t NUM_GROUPS = {};
constexpr uint32_t BLOCK_M    = {};
constexpr uint32_t BLOCK_N    = {};
constexpr uint32_t BLOCK_K    = {};
constexpr uint32_t WARP_M     = {};
constexpr uint32_t WARP_N     = {};
constexpr uint32_t BLOCK_SIZE = {};
constexpr int      STAGES     = {};
constexpr bool     ALIGNED_C  = {};

using SrcT = {};
static constexpr GemmType kGemmType = GemmType::MGroupedFused;

extern "C"
__launch_bounds__(BLOCK_SIZE, 1)
__global__ void {}(const QuantGemmArgs args) {{
    a8w8_perchannel_fused_moe_ppu15_fast_impl<
        SrcT, kGemmType,
        SHAPE_N, SHAPE_K, NUM_GROUPS,
        BLOCK_M, BLOCK_N, BLOCK_K,
        WARP_M, WARP_N, BLOCK_SIZE, STAGES, ALIGNED_C
    >(args);
}}

}}  // namespace deep_gemm
)",
            i.shape_n,
            i.shape_k,
            i.num_groups,
            i.block_m,
            i.block_n,
            i.block_k,
            i.warp_m,
            i.warp_n,
            i.block_size,
            i.num_stages,
            i.aligned_c ? "true" : "false",
            i.src_t,
            i.kernel_name);
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.kernel_params));
    }
};

// Attempt to dispatch a PPU0015 per-channel A8W8 MGroupedFused GEMM to the standalone
// single-CTA/CU warp-engine-saturated fast-path engine.
// Returns true if handled; false to fall back to the existing PPU0010 runtime.
inline bool try_launch_a8w8_grouped_fused_ppu15(
    const torch::Tensor& lhs,
    const torch::Tensor& lhs_scales,
    const torch::Tensor& rhs,
    const torch::Tensor& rhs_scales,
    const torch::Tensor& out,
    const torch::Tensor& m_rows,
    const torch::Tensor& expert_ids_and_cumsum,
    const torch::Tensor& sorted_token_ids,
    const torch::Tensor& aligned_num_m_blocks,
    int num_token, int m_sum, int n, int k, int num_groups,
    int num_sms, int block_m, int block_n, int block_k,
    int warp_m, int warp_n, int num_stages) {
    if (num_token <= 0 || m_sum <= 0 || n <= 0 || k <= 0 || num_groups <= 0) {
        return false;
    }
    // Shared copy_A_to_tsm indexes A with 32-bit token_offset * STRIDE_AM.
    if (static_cast<int64_t>(num_token) * static_cast<int64_t>(k) >
        static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    const torch::Dtype dtype = lhs.dtype().toScalarType();
    if (dtype != torch::kFloat8_e4m3fn && dtype != torch::kInt8) {
        return false;
    }
    if (rhs.dtype().toScalarType() != dtype) {
        return false;
    }
    if (out.dtype().toScalarType() != torch::kBFloat16) {
        return false;
    }
    if (lhs_scales.dtype().toScalarType() != torch::kFloat32 ||
        rhs_scales.dtype().toScalarType() != torch::kFloat32) {
        return false;
    }
    if (!lhs.is_contiguous() || !rhs.is_contiguous() || !out.is_contiguous() ||
        !lhs_scales.is_contiguous() || !rhs_scales.is_contiguous()) {
        return false;
    }
    if (!m_rows.is_contiguous() || !expert_ids_and_cumsum.is_contiguous() ||
        !sorted_token_ids.is_contiguous() || !aligned_num_m_blocks.is_contiguous()) {
        return false;
    }

    const int smem_size = static_cast<int>(
        gemm_smem_total_size(1, static_cast<uint32_t>(num_stages),
                             static_cast<uint32_t>(block_m),
                             static_cast<uint32_t>(block_n),
                             static_cast<uint32_t>(block_k)));
    if (!deep_gemm_ppu15_fused::should_use_a8w8_grouped_fused_ppu15(
            block_m, block_n, block_k, warp_m, warp_n, num_stages, n, k, smem_size)) {
        return false;
    }

    const int block_size = (block_m / warp_m) * (block_n / warp_n) * 32;
    const bool is_fp8 = (dtype == torch::kFloat8_e4m3fn);
    const char* src_t = is_fp8 ? "__hg_fp8_e4m3" : "int8_t";
    const char* type_tag = is_fp8 ? "fp8" : "int8";
    // Embed "fp8_deep_gemm" for FP8 so the JIT compiler enables warp-interleaving, while
    // keeping "fused_moe_gemm" so profiler traces attribute GEMM1 cleanly.
    const std::string kernel_name = is_fp8
        ? "ppu0015_fp8_deep_gemm_perchannel_fused_moe_gemm"
        : "ppu0015_int8_perchannel_fused_moe_gemm";

    QuantGemmArgs kernel_params{};
    kernel_params.a_ptr = lhs.data_ptr();
    kernel_params.b_ptr = rhs.data_ptr();
    kernel_params.c_ptr = out.data_ptr();
    kernel_params.expert_ids_and_cumsum = expert_ids_and_cumsum.data_ptr<int32_t>();
    kernel_params.sorted_token_ids = sorted_token_ids.data_ptr<int32_t>();
    kernel_params.aligned_num_m_blocks = aligned_num_m_blocks.data_ptr<int32_t>();
    kernel_params.shape_m = static_cast<uint32_t>(num_token);
    kernel_params.scale_a_ptr = lhs_scales.data_ptr();
    kernel_params.scale_b_ptr = rhs_scales.data_ptr();

    const bool aligned_c = (reinterpret_cast<uintptr_t>(out.data_ptr()) % 4u) == 0u;
    A8W8PerchannelFusedMoePpu15Runtime::Args args{
        .launch_info = {n, k, num_groups,
                        block_m, block_n, block_k,
                        warp_m, warp_n, block_size, num_stages,
                        aligned_c, src_t, kernel_name},
        .launch_args = {get_grid_shape(num_sms), dim3(static_cast<unsigned int>(block_size)), smem_size},
        .kernel_params = kernel_params,
    };

    const auto& runtime = compiler->build_cached<A8W8PerchannelFusedMoePpu15Runtime>(kernel_name, args);
    const auto& kernel = runtime->kernel;

    int blocks_per_cu = 0;
    DG_HGGC_UNIFIED_CHECK(hgOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_cu, kernel, block_size, smem_size));
    args.launch_args.grid_dim.x *= blocks_per_cu;

    const int topk = m_sum / num_token;
    DgProfParam dg_prof_params;
    if (deep_gemm::profiling_enabled()) {
        dg_prof_params.set_fused_moe_params(
            std::string(type_tag), std::string("channel"),
            num_groups, num_token, topk, n, k, m_rows.data_ptr<int32_t>(), current_stream());
    }
    {
        auto profiling_guard = deep_gemm::show_gemm_ut(dg_prof_params);
        A8W8PerchannelFusedMoePpu15Runtime::launch(runtime, args);
    }

    if (get_env<int>("show_log", 0)) {
        int numRegs = 0;
        int localSize = 0;
        hgFuncGetAttribute(&numRegs, HG_FUNC_ATTRIBUTE_NUM_REGS, kernel);
        hgFuncGetAttribute(&localSize, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel);
        printf("[C++ JIT FusedMoeGemm-Perchannel-%s-PPU15Fast:]\n", type_tag);
        printf("group:%d, problem:[%d, %d, %d]\n", num_groups, num_token, n, k);
        printf("ThreadblockShape[%d, %d, %d], WarpShape[%d, %d, %d], kNumStages:%d\n",
               block_m, block_n, block_k, warp_m, warp_n, block_k, num_stages);
        printf("grid:%d, block:%d, smem:%d, tb_per_cu:%d, vreg:%d, stack:%d\n",
               num_sms * blocks_per_cu, block_size, smem_size, blocks_per_cu, numRegs, localSize);
    }
    return true;
}

} // namespace deep_gemm
