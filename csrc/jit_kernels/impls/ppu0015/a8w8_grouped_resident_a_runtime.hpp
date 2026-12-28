#pragma once

#include <torch/python.h>
#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>

#include "../../../jit/compiler.hpp"
#include "../../../jit/device_runtime.hpp"
#include "../../../jit/kernel_runtime.hpp"
#include "../../../utils/exception.hpp"
#include "../../../utils/format.hpp"
#include "../../../utils/math.hpp"
#include "../../../utils/system.hpp"
#include "../../heuristics/ppu0015/a8w8_grouped_resident_a_policy.hpp"
#include "../ppu0010/compute_block_info.hpp"
#include <deep_gemm/common/a8w8_grouped_resident_a_params.cuh>
#include <deep_gemm/common/gemm_occ_model.cuh>
#include <deep_gemm/common/profiling_interface.cuh>
#include <deep_gemm/common/types.cuh>

namespace deep_gemm {

class A8W8GroupedResidentARuntime final : public LaunchRuntime<A8W8GroupedResidentARuntime> {
public:
    struct LaunchInfo {
        int shape_n, shape_k, num_groups;
        int block_m, block_n, block_k;
        int warp_m, warp_n, num_stages;
        bool aligned_d;
        std::string type_info;
        std::string kernel_name;
    };

    struct Args {
        LaunchInfo launch_info;
        LaunchArgs launch_args;
        A8W8GroupedResidentAParams kernel_params;
    };

    static auto compile_key(const Args& args) {
        const auto& i = args.launch_info;
        return std::make_tuple(
            i.type_info, i.shape_n, i.shape_k, i.num_groups,
            i.block_m, i.block_n, i.block_k, i.warp_m, i.warp_n, i.num_stages,
            i.aligned_d, i.kernel_name);
    }

    static std::string generate_impl(const Args& args) {
        const PpuHwParams& hw = PpuHwParams::instance();
        const auto& i = args.launch_info;
        return fmt::format(R"(
#include <deep_gemm/impls/ppu0015_int8_gemm_resident_a.cuh>
#include <deep_gemm/common/gemm_occ_model.cuh>

namespace deep_gemm {{

constexpr int kHwTsmPerCu         = {11};
constexpr int kHwMaxThreadsPerCta = {12};
constexpr int kHwMaxWarpsPerCu    = {13};
constexpr int kHwTotalVregPerCu   = {14};

using ElementAB = {0};
using KernelT = ppu15_resident_a::A8W8GroupedResidentAKernel<
    ElementAB, {1}u, {2}u, {3}u, {4}u, {5}u, {6}u, {7}u, {8}u, {9}, {16}>;

constexpr int kVregOverhead = 6;
using GemmOcc = GemmOccModel<{4}, {5}, {6}, {7}, {8}, {6}, KernelT::SharedStorageSize,
                             8, 8, 32,
                             kHwTsmPerCu, kHwMaxThreadsPerCta, kHwMaxWarpsPerCu, kHwTotalVregPerCu,
                             false, kVregOverhead>;

static_assert(sizeof(A8W8GroupedResidentAParams) == {15},
              "host/device A8W8GroupedResidentAParams size mismatch");

extern "C"
__launch_bounds__(KernelT::MaxThreadsPerBlock, GemmOcc::kMinBlocksPerMultiprocessor)
__global__ void {10}(A8W8GroupedResidentAParams params) {{
    extern __shared__ __align__(128) char smem[];
    KernelT op;
    op(params, smem);
}}

}} // namespace deep_gemm
)",
                           i.type_info,
                           i.shape_n, i.shape_k, i.num_groups,
                           i.block_m, i.block_n, i.block_k,
                           i.warp_m, i.warp_n, i.num_stages,
                           i.kernel_name,
                           hw.tsm_per_cu, hw.max_threads_per_cta, hw.max_warps_per_cu, hw.total_vreg_per_cu,
                           sizeof(A8W8GroupedResidentAParams),
                           i.aligned_d ? "true" : "false");
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& configs, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, configs, args.kernel_params));
    }
};

// Validate inputs and select a PPU0015 Resident-A tile config for MGroupedNoPad GEMM.
// Returns std::nullopt when any invariant or hardware-resource constraint is unmet so the
// caller falls back cleanly to the Cutlass3 path.
inline std::optional<deep_gemm_ppu15_resident_a::ResidentAConfig> select_a8w8_grouped_resident_a(
    const torch::Tensor& lhs, const torch::Tensor& lhs_scales,
    const torch::Tensor& rhs, const torch::Tensor& rhs_scales,
    const torch::Tensor& out, const std::optional<const torch::Tensor>& m_rows,
    int m, int n, int k, int num_groups,
    int base_bm, int base_bk, int base_smem_bytes) {
    if (m <= 0 || n <= 0 || k <= 0 || num_groups < 128) {
        return std::nullopt;
    }
    const torch::Dtype dtype = lhs.dtype().toScalarType();
    if (dtype != torch::kFloat8_e4m3fn && dtype != torch::kInt8) {
        return std::nullopt;
    }
    if (rhs.dtype().toScalarType() != dtype) {
        return std::nullopt;
    }
    if (out.dtype().toScalarType() != torch::kBFloat16) {
        return std::nullopt;
    }
    if (lhs_scales.dtype().toScalarType() != torch::kFloat32 ||
        rhs_scales.dtype().toScalarType() != torch::kFloat32) {
        return std::nullopt;
    }
    if (!lhs.is_contiguous() || !rhs.is_contiguous() ||
        !lhs_scales.is_contiguous() || !rhs_scales.is_contiguous()) {
        return std::nullopt;
    }
    if (out.stride(-1) != 1 || (out.stride(0) & 1) != 0) {
        return std::nullopt;
    }
    if (m_rows.has_value() && m_rows->defined() &&
        (!m_rows->is_contiguous() || m_rows->dtype().toScalarType() != torch::kInt32)) {
        return std::nullopt;
    }

    const auto pa = reinterpret_cast<uintptr_t>(lhs.data_ptr());
    const auto pb = reinterpret_cast<uintptr_t>(rhs.data_ptr());
    if (((pa | pb) & 15u) != 0u || (k & 15) != 0) {
        return std::nullopt;
    }

    const uint32_t prep_block_size = std::max(32, next_power_of_two(num_groups));
    if (prep_block_size > static_cast<uint32_t>(PpuHwParams::instance().max_threads_per_cta)) {
        return std::nullopt;
    }

    return deep_gemm_ppu15_resident_a::select_resident_a_config(
        base_bm, base_bk, base_smem_bytes, n, k, num_groups);
}

// Attempt to dispatch a PPU0015 A8W8 per-channel MGroupedNoPad GEMM to the standalone
// Resident-A + 3-Slot Ring-B + Seed-K Pipeline-Drain engine.
// Returns true if handled; false to fall back to the existing Cutlass3 path.
inline bool try_launch_a8w8_grouped_resident_a(
    const torch::Tensor& lhs, const torch::Tensor& lhs_scales,
    const torch::Tensor& rhs, const torch::Tensor& rhs_scales,
    const torch::Tensor& out, const torch::Tensor& m_indices,
    const std::optional<const torch::Tensor>& m_rows,
    int m, int n, int k, int num_groups, int num_sms,
    int base_bm, int base_bk, int base_smem_bytes) {
    const auto maybe_cfg = select_a8w8_grouped_resident_a(
        lhs, lhs_scales, rhs, rhs_scales, out, m_rows,
        m, n, k, num_groups, base_bm, base_bk, base_smem_bytes);
    if (!maybe_cfg) {
        return false;
    }
    const auto& cfg = *maybe_cfg;

    at::Tensor m_rows_tensor;
    if (!m_rows.has_value() || !m_rows->defined()) {
        at::Tensor counts = at::bincount(m_indices);
        const int64_t min_n = std::min<int64_t>(counts.size(0), num_groups);
        at::Tensor experts_for_rows =
            at::zeros({num_groups}, at::TensorOptions().dtype(at::kInt).device(m_indices.device()));
        if (min_n > 0) {
            experts_for_rows.narrow(0, 0, min_n).copy_(counts.narrow(0, 0, min_n).to(at::kInt));
        }
        m_rows_tensor = experts_for_rows;
    } else {
        m_rows_tensor = *m_rows;
    }

    const int64_t block_m_info_size = (static_cast<int64_t>(num_groups) + ceil_div(m, cfg.block_m) + 1) * 4;
    at::Tensor block_m_info =
        at::empty({block_m_info_size}, at::TensorOptions().dtype(at::kInt).device(m_rows_tensor.device()));

    const uint32_t prep_block_size = std::max(32, next_power_of_two(num_groups));
    auto compute_block_info_args = PPU0010_ComputeBlockInfoKernelRuntime::Args{
        .launch_attr_args = {reinterpret_cast<const uint32_t*>(m_rows_tensor.data_ptr<int32_t>()),
                             num_groups,
                             reinterpret_cast<uint32_t*>(block_m_info.data_ptr<int32_t>())},
        .launch_args = {1, prep_block_size, 0},
    };
    const auto& code_blockinfo = PPU0010_ComputeBlockInfoKernelRuntime::generate(cfg.block_m);
    const auto& runtime_blockinfo = compiler->build("ppu0010_computeBlockInfoKernel", code_blockinfo);
    PPU0010_ComputeBlockInfoKernelRuntime::launch(runtime_blockinfo, compute_block_info_args);

    const int threads = (cfg.block_m / cfg.warp_m) * (cfg.block_n / cfg.warp_n) * 32;
    const bool is_int8 = (lhs.dtype().toScalarType() == torch::kInt8);
    const std::string type_info = is_int8 ? "int8_t" : "cutlass::float_e4m3_t";
    const std::string kernel_name = is_int8
        ? "ppu0015_int8_grouped_deep_gemm_nopad"
        : "ppu0015_fp8_grouped_deep_gemm_nopad";
    const std::string profile_type = is_int8 ? "int8" : "fp8";

    A8W8GroupedResidentAParams params{
        lhs.data_ptr(),
        rhs.data_ptr(),
        lhs_scales.data_ptr<float>(),
        rhs_scales.data_ptr<float>(),
        out.data_ptr(),
        out.stride(0),
        block_m_info.data_ptr<int32_t>(),
    };

    const bool aligned_d = (reinterpret_cast<uintptr_t>(out.data_ptr()) % 4u) == 0u;
    A8W8GroupedResidentARuntime::Args args{
        .launch_info = {n, k, num_groups,
                        cfg.block_m, cfg.block_n, cfg.block_k,
                        cfg.warp_m, cfg.warp_n, cfg.num_stages,
                        aligned_d, type_info, kernel_name},
        .launch_args = {get_grid_shape(num_sms), dim3(static_cast<unsigned int>(threads)), cfg.smem_bytes},
        .kernel_params = params,
    };

    const auto& runtime = compiler->build_cached<A8W8GroupedResidentARuntime>(kernel_name, args);
    const auto& kernel = runtime->kernel;
    int blocks_per_cu = 0;
    DG_HGGC_UNIFIED_CHECK(hgOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_cu, kernel, threads, cfg.smem_bytes));
    args.launch_args.grid_dim.x *= blocks_per_cu;

    const int expected_m = ceil_div(m, num_groups);
    DgProfParam dg_prof_params;
    if (deep_gemm::profiling_enabled()) {
        dg_prof_params.set_params(GemmType::MGroupedNoPad, false, profile_type, num_groups, m, n, k,
                                  expected_m, m_rows_tensor.data_ptr<int32_t>(), current_stream());
        if (!is_int8) {
            dg_prof_params.add_params("quant_type", "channel");
        }
    }
    {
        auto profiling_guard = deep_gemm::show_gemm_ut(dg_prof_params);
        A8W8GroupedResidentARuntime::launch(runtime, args);
    }

    if (get_env<int>("show_log", 0)) {
        int numRegs = 0, localSize = 0;
        hgFuncGetAttribute(&numRegs, HG_FUNC_ATTRIBUTE_NUM_REGS, kernel);
        hgFuncGetAttribute(&localSize, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel);
        printf("[GroupedNoPad_PPU15_ResidentA:]\n");
        printf("group:%d, problem:[%d, %d, %d]\n", num_groups, m, n, k);
        printf("num_sms:%d, max_active_tb_num:%d, threadblock_count:%d\n", num_sms, blocks_per_cu,
               args.launch_args.grid_dim.x);
        printf("ThreadblockShape[%d, %d, %d], expected_m:%d, WarpShape[%d, %d, %d], num_stages:%d\n",
               cfg.block_m, cfg.block_n, cfg.block_k, expected_m, cfg.warp_m, cfg.warp_n, cfg.block_k,
               cfg.num_stages);
        printf("SMSIZE:%d, vreg:%d, stack:%d\n", cfg.smem_bytes, numRegs, localSize);
    }
    return true;
}

} // namespace deep_gemm
