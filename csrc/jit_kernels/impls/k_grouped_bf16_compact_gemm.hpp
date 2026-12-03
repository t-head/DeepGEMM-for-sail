#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <torch/python.h>
#include "../../jit/compiler.hpp"
#include "../../jit/device_runtime.hpp"
#include "../../jit/kernel_runtime.hpp"
#include "../../utils/exception.hpp"
#include "../../utils/format.hpp"
#include "../../utils/utils.hpp"
#include "../heuristics/common_bf16.hpp"
#include <deep_gemm/common/fused_gemm_common.cuh>
#include <deep_gemm/common/profiling_interface.cuh>
#include <deep_gemm/common/k_grouped_bf16_compact_args.cuh>
#include <deep_gemm/common/types.cuh>

namespace deep_gemm {

class Bf16KGroupedCompactRuntime final : public LaunchRuntime<Bf16KGroupedCompactRuntime> {
public:
    struct LaunchInfo {
        int shape_m, shape_n, num_groups;
        int block_m, block_n, block_k;
        int warp_m, warp_n;
        int num_stages;
        int swizzle_m;
        std::string kernel_name;
        bool use_psum_layout;
        bool use_compact_k;
        bool separate_c;
        bool one_tile;
        bool virtual_tail;
        bool packed_planes;
        bool rolling_c;
    };

    struct Args {
        LaunchInfo launch_info;
        LaunchArgs launch_args;
        KGroupedCompactGemmArgs kernel_params;
    };

    static auto compile_key(const Args& args) {
        const auto& l = args.launch_info;
        return std::make_tuple(l.shape_m, l.shape_n, l.num_groups, l.block_m, l.block_n,
                               l.block_k, l.warp_m, l.warp_n, l.num_stages, l.swizzle_m, l.use_psum_layout,
                               l.use_compact_k, l.separate_c, l.one_tile, l.virtual_tail, l.packed_planes, l.rolling_c);
    }

    static std::string generate_impl(const Args& args) {
        return fmt::format(
            R"(
#include <deep_gemm/impls/k_grouped_bf16_compact_gemm.cuh>

namespace deep_gemm {{

constexpr uint32_t SHAPE_M = {};
constexpr uint32_t SHAPE_N = {};
constexpr uint32_t NUM_GROUPS = {};
constexpr uint32_t BLOCK_M = {};
constexpr uint32_t BLOCK_N = {};
constexpr uint32_t BLOCK_K = {};
constexpr uint32_t WARP_M = {};
constexpr uint32_t WARP_N = {};
constexpr uint32_t NUM_STAGES = {};
constexpr uint32_t SWIZZLE_M = {};
constexpr bool COMPACT_K = {};
constexpr bool SEPARATE_C = {};
constexpr bool ONE_TILE = {};
constexpr bool VIRTUAL_TAIL = {};
constexpr bool PACKED_PLANES = {};
constexpr bool ROLLING_C = {};
constexpr uint32_t BLOCK_SIZE = 32 * (BLOCK_M / WARP_M) * (BLOCK_N / WARP_N);

extern "C"
__launch_bounds__(BLOCK_SIZE, 1)
__global__ void {}(const KGroupedCompactGemmArgs args) {{
    bf16_k_grouped_compact_gemm_impl<
        cutlass::bfloat16_t, float, GemmType::{},
        SHAPE_M, SHAPE_N, NUM_GROUPS, BLOCK_M, BLOCK_N, BLOCK_K,
        WARP_M, WARP_N, BLOCK_SIZE, NUM_STAGES, true,
        COMPACT_K, SEPARATE_C, ONE_TILE, SWIZZLE_M, VIRTUAL_TAIL, PACKED_PLANES, ROLLING_C
    >(args);
}}

}}  // namespace deep_gemm
)",
            args.launch_info.shape_m,
            args.launch_info.shape_n,
            args.launch_info.num_groups,
            args.launch_info.block_m,
            args.launch_info.block_n,
            args.launch_info.block_k,
            args.launch_info.warp_m,
            args.launch_info.warp_n,
            args.launch_info.num_stages,
            args.launch_info.swizzle_m,
            args.launch_info.use_compact_k,
            args.launch_info.separate_c,
            args.launch_info.one_tile,
            args.launch_info.virtual_tail,
            args.launch_info.packed_planes,
            args.launch_info.rolling_c,
            args.launch_info.kernel_name,
            args.launch_info.use_psum_layout ? "KGroupedContiguousWithPsumLayout" : "KGroupedContiguous");
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.kernel_params));
    }
};

static void k_grouped_bf16_compact_gemm_tn_contiguous_impl(
    const torch::Tensor& a, const torch::Tensor& b,
    const std::optional<torch::Tensor>& c, const torch::Tensor& d,
    const int& m, const int& n, const int& sum_k,
    const std::optional<std::vector<int>>& ks_cpu, const torch::Tensor& grouped_layout,
    bool use_psum_layout) {
    constexpr bool use_compact_k = true;
    const int k_capacity = std::min(a.size(0), b.size(0));
    const auto num_groups = static_cast<int>(d.size(0));
    const bool has_host_ks = ks_cpu.has_value() && !ks_cpu->empty();
    const int max_k = has_host_ks ? *std::max_element(ks_cpu->begin(), ks_cpu->end()) : k_capacity;
    const bool separate_c = use_compact_k && c->data_ptr() != d.data_ptr();
    const int sms = get_num_sms();
    auto config = [&] {
        if (use_compact_k && m <= 256 && n <= 256 && num_groups <= 32) {
            using Config = decltype(deep_gemm_bf16_common::get_k_grouped_device_configs(m, n, num_groups, sms));
            const bool use_narrow_tile = !separate_c && n <= 128 && (m % 64 != 0 || n % 64 != 0) &&
                num_groups * ceil_div(m, 32) * ceil_div(n, 32) <= 2 * sms;
            if (use_narrow_tile)
                return Config{sms, 32, 32, 64, 16, 16, 2, {}};
            return Config{sms, 64, n >= 256 ? 128 : 64, 64, 32, 32, 2, {}};
        }
        return has_host_ks
            ? deep_gemm_bf16_common::get_k_grouped_configs(m, n, sum_k, max_k, *ks_cpu, sms)
            : deep_gemm_bf16_common::get_k_grouped_device_configs(m, n, num_groups, sms);
    }();
    auto& [num_sms, block_m, block_n, block_k, warp_m, warp_n, num_stages, _smem_config] = config;
    const int mean_k = k_capacity / num_groups;
    const int m_tiles = ceil_div(m, block_m);
    const int n_tiles = ceil_div(n, block_n);
    const bool persistent = static_cast<int64_t>(num_groups) * m_tiles * n_tiles > 2LL * num_sms;
    const bool tall = m >= 2LL * n;
    const bool wide = n >= 2LL * m;
    const bool full_tiles = m % block_m == 0 && n % block_n == 0;
    const bool standard_tile = block_m == 256 && block_n == 256 && block_k == 64 &&
        warp_m == 64 && warp_n == 64;
    const bool tune_in_place = !separate_c && persistent && standard_tile;
    // Use the mean capacity only for tuning. Each CTA still uses the device prefix for K.
    constexpr int kDeepStages = 4;
    const bool short_k = mean_k >= block_k && mean_k < 2 * block_k;
    const bool moderate_k = mean_k >= kDeepStages * block_k && mean_k < 2 * kDeepStages * block_k;
    const bool long_k = mean_k >= 32 * block_k;
    // Bound virtual padding to panel-aligned mean capacities. Other routes
    // use the compact tail so a partial mean panel does not add another panel.
    const bool virtual_tail = tune_in_place && full_tiles && tall && moderate_k &&
        mean_k % (2 * block_k) == 0;
    // Estimate panel count from the nominal A/B capacity per expert. Allow
    // four stages at the four-panel boundary and with two pipeline depths.
    const bool wide_deep_pipeline = wide && m_tiles >= 2 && moderate_k &&
        (mean_k == kDeepStages * block_k || ceil_div(mean_k, block_k) >= 2 * kDeepStages);
    const bool large_output = m_tiles >= 8 && n_tiles >= 8;
    const bool long_rectangle = large_output && long_k && (tall || wide) && is_ppu1v5_device();
    // Shrink the M tile when a short reduction leaves the output traffic dominant.
    if (tune_in_place && tall && short_k && m % (block_m / 2) == 0 && n % block_n == 0) {
        block_m /= 2;
        num_stages = 2;
    } else if (tune_in_place && full_tiles &&
               (wide_deep_pipeline || (large_output && long_k && !long_rectangle)) &&
               gemm_smem_total_size(2, kDeepStages, block_m, block_n, block_k) <=
                   device_runtime->get_prop()->sharedMemPerBlockOptin) {
        num_stages = kDeepStages;
    }
    const bool tuned_s3 = tune_in_place && full_tiles && num_stages == 3 && is_ppu1v5_device();
    const bool thin_tall = tall && n_tiles <= 4;
    const bool thin_wide = wide && m_tiles <= 4;
    // The last physical panel can be partial. The descriptor still uses the
    // validated per-expert K for its bounds.
    const auto nominal_panels = ceil_div<int64_t>(k_capacity, static_cast<int64_t>(num_groups) * block_k);
    const bool medium_tall = m_tiles >= 8 && n_tiles >= 3 && !large_output && tall &&
        mean_k >= 8 * block_k && nominal_panels < 32;
    const bool tall_panel_boundary = m_tiles >= 8 && thin_tall &&
        !long_k && nominal_panels >= 32;
    const bool packed_medium_tall = tuned_s3 && medium_tall;
    const bool packed_tall = packed_medium_tall || (tuned_s3 && tall_panel_boundary);
    // Favor three contiguous M tiles when the swizzle group fits in a CU
    // wave and the output grid can be partitioned into complete groups.
    constexpr int kSquareSwizzleM = 3;
    const bool packed_square = tuned_s3 && !large_output && !tall && !wide &&
        m_tiles >= 2 * kSquareSwizzleM && n_tiles >= 2 * kSquareSwizzleM &&
        m_tiles % kSquareSwizzleM == 0 && n_tiles * kSquareSwizzleM <= num_sms &&
        mean_k >= 8 * block_k && nominal_panels <= 16;
    const bool packed_planes = packed_tall || packed_square || (tuned_s3 && long_k && (thin_tall || thin_wide));
    const bool swizzle_one = tune_in_place && thin_tall && mean_k >= 16 * block_k && !packed_medium_tall;
    const int swizzle_m = packed_square ? kSquareSwizzleM : (swizzle_one ? 1 : 2);
    // Overlap FP32 C loads and stores for output-heavy grids.
    const bool short_square = large_output && !tall && !wide &&
        mean_k >= 2 * block_k && mean_k <= kDeepStages * block_k;
    const bool rolling_c = tuned_s3 && (short_square || long_rectangle || packed_tall || packed_square);
    const int block_size = 32 * (block_m / warp_m) * (block_n / warp_n);
    const int64_t tiles = static_cast<int64_t>(num_groups) * ceil_div(m, block_m) * ceil_div(n, block_n);
    const bool one_tile = use_compact_k && tiles <= 2 * num_sms;
    const int smem_size = static_cast<int>(gemm_smem_total_size(
        2, num_stages, block_m, block_n, block_k));
    const std::string kernel_name = use_compact_k ? "bf16_k_grouped_gemm_compact" : "bf16_k_grouped_gemm";

    auto args = Bf16KGroupedCompactRuntime::Args{
        .launch_info = {m, n, num_groups, block_m, block_n, block_k,
                        warp_m, warp_n, num_stages, swizzle_m, kernel_name, use_psum_layout, use_compact_k,
                        separate_c, one_tile, virtual_tail, packed_planes, rolling_c},
        .launch_args = {get_grid_shape(num_sms), dim3(block_size), smem_size},
        .kernel_params = {
            .a_ptr = a.data_ptr(),
            .b_ptr = b.data_ptr(),
            .c_ptr = d.data_ptr(),
            .grouped_layout = grouped_layout.data_ptr<int32_t>(),
            .source_c_ptr = use_compact_k ? c->data_ptr() : d.data_ptr(),
            .k_capacity = k_capacity,
        }
    };

    const auto runtime = use_compact_k
        ? compiler->build_cached<Bf16KGroupedCompactRuntime>(kernel_name, args)
        : compiler->build(kernel_name, Bf16KGroupedCompactRuntime::generate(args));
    const auto& kernel = runtime->kernel;

    int blocks_per_cu = 1;
    if (!one_tile) {
#if HGGCRT_VERSION >= 12080 and defined(DG_JIT_USE_RUNTIME_API)
        DG_HGGC_RUNTIME_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_cu, kernel, block_size, smem_size));
#else
        DG_HGGC_DRIVER_CHECK(hgOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_cu, kernel, block_size, smem_size));
#endif
        DG_HOST_ASSERT(blocks_per_cu > 0 and "K-grouped tile exceeds the device's launch resources");
    }
    const int64_t grid = static_cast<int64_t>(num_sms) * blocks_per_cu;
    if (one_tile) {
        args.launch_args.grid_dim.x = tiles;
    } else {
        args.launch_args.grid_dim.x = use_compact_k ? std::min(grid, tiles) : grid;
    }

    DgProfParam dg_prof_params;
    if (deep_gemm::profiling_enabled()) {
        if (has_host_ks) {
            dg_prof_params.set_k_grouped_params(m, n, sum_k, *ks_cpu,
                                               c->data_ptr() != d.data_ptr(), current_stream());
        } else {
            dg_prof_params.set_params(GemmType::KGroupedContiguousWithPsumLayout, false, "bf16",
                                      num_groups, m, n, 0, 0, nullptr, current_stream());
            // Keep numeric K for trace parsers; zero is an unknown-length placeholder.
            dg_prof_params.add_params("ks_cpu", "None");
            dg_prof_params.add_params("a_capacity", a.size(0));
            dg_prof_params.add_params("b_capacity", b.size(0));
            dg_prof_params.add_params("separate_c", static_cast<int>(separate_c));
        }
        if (use_psum_layout)
            dg_prof_params.add_params("use_psum_layout", 1);
        if (use_compact_k)
            dg_prof_params.add_params("use_compact_k", 1);
    }
    {
        auto profiling_guard = deep_gemm::show_gemm_ut(dg_prof_params);
        Bf16KGroupedCompactRuntime::launch(runtime, args);
    }

    const char* p_env_params = std::getenv("show_log");
    if (p_env_params && std::isdigit(static_cast<unsigned char>(*p_env_params))) {
        int num_regs = 0, local_size = 0;
#if HGGCRT_VERSION >= 12080 and defined(DG_JIT_USE_RUNTIME_API)
        hggcFuncAttributes attributes;
        DG_HGGC_RUNTIME_CHECK(hggcFuncGetAttributes(&attributes, kernel));
        num_regs = attributes.numRegs;
        local_size = static_cast<int>(attributes.localSizeBytes);
#else
        DG_HGGC_DRIVER_CHECK(lazy_hgFuncGetAttribute(&num_regs, HG_FUNC_ATTRIBUTE_NUM_REGS, kernel));
        DG_HGGC_DRIVER_CHECK(lazy_hgFuncGetAttribute(&local_size, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel));
#endif

        std::printf("[KGroupedContiguous_BF16:]\n");
        std::printf("groups:%d, m:%d, n:%d, %s:%d, max_k_upper_bound:%d, use_psum_layout:%d\n",
                    num_groups, m, n, has_host_ks ? "sum_k" : "k_capacity", sum_k, max_k, use_psum_layout);
        std::printf("num_sms:%d, max_active_tb_num:%d, threadblock_count:%u, threads:%d\n",
                    num_sms, blocks_per_cu, args.launch_args.grid_dim.x, block_size);
        std::printf("ThreadblockShape[%d, %d, %d], WarpShape[%d, %d, %d], num_stages:%d\n",
                    block_m, block_n, block_k, warp_m, warp_n, block_k, num_stages);
        std::printf("dynamic_smem_bytes:%d, vreg:%d, local_size_bytes:%d\n", smem_size, num_regs, local_size);
    }
}

}  // namespace deep_gemm
