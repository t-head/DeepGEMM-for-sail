#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <torch/python.h>
#include "compiler_options.hpp"
#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "../../utils/format.hpp"
#include "../../utils/utils.hpp"
#include "../heuristics/common_bf16.hpp"
#include <deep_gemm/common/fused_gemm_common.cuh>
#include <deep_gemm/common/profiling_interface.cuh>
#include <deep_gemm/common/k_grouped_bf16_nopad_args.cuh>
#include <deep_gemm/common/types.cuh>

namespace deep_gemm {

class Bf16KGroupedNopadRuntime final : public LaunchRuntime<Bf16KGroupedNopadRuntime> {
public:
    static constexpr const char* kKernelName = "bf16_k_grouped_gemm_nopad";

    struct LaunchInfo {
        int shape_m, shape_n, num_groups;
        int block_m, block_n, block_k;
        int warp_m, warp_n;
        int num_stages;
        int swizzle_m;
        bool separate_c;
        bool one_tile;
        bool virtual_tail;
        bool packed_planes;
        bool rolling_c;
    };

    struct Args {
        LaunchInfo launch_info;
        LaunchArgs launch_args;
        KGroupedNopadGemmArgs kernel_params;
    };

    static auto compile_key(const Args& args) {
        const auto& l = args.launch_info;
        return std::make_tuple(l.shape_m, l.shape_n, l.num_groups, l.block_m, l.block_n,
                               l.block_k, l.warp_m, l.warp_n, l.num_stages, l.swizzle_m,
                               l.separate_c, l.one_tile, l.virtual_tail, l.packed_planes, l.rolling_c);
    }

    static std::string generate_impl(const Args& args) {
        return fmt::format(
            R"(
#include <deep_gemm/impls/k_grouped_bf16_nopad_gemm.cuh>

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
constexpr bool SEPARATE_C = {};
constexpr bool ONE_TILE = {};
constexpr bool VIRTUAL_TAIL = {};
constexpr bool PACKED_PLANES = {};
constexpr bool ROLLING_C = {};
constexpr uint32_t BLOCK_SIZE = 32 * (BLOCK_M / WARP_M) * (BLOCK_N / WARP_N);

extern "C"
__launch_bounds__(BLOCK_SIZE, 1)
__global__ void {}(const KGroupedNopadGemmArgs args) {{
    bf16_k_grouped_gemm_nopad_impl<
        cutlass::bfloat16_t, float,
        SHAPE_M, SHAPE_N, NUM_GROUPS, BLOCK_M, BLOCK_N, BLOCK_K,
        WARP_M, WARP_N, BLOCK_SIZE, NUM_STAGES, true,
        SEPARATE_C, ONE_TILE, SWIZZLE_M, VIRTUAL_TAIL, PACKED_PLANES, ROLLING_C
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
            args.launch_info.separate_c,
            args.launch_info.one_tile,
            args.launch_info.virtual_tail,
            args.launch_info.packed_planes,
            args.launch_info.rolling_c,
            kKernelName);
    }

    static void launch(const CompiledKernel& kernel, const Args& args, std::optional<hggcStream_t> stream = {}) {
        if (is_compile_only()) return;
        auto options = args.launch_args.options(stream);
        jit->launch(kernel, options, args.kernel_params);
    }
};

static void k_grouped_bf16_gemm_tn_nopad_impl(
    const torch::Tensor& a, const torch::Tensor& b,
    const torch::Tensor& c, const torch::Tensor& d,
    int m, int n, int k_capacity, const torch::Tensor& grouped_layout) {
    const auto num_groups = static_cast<int>(d.size(0));
    const bool separate_c = c.data_ptr() != d.data_ptr();
    const int sms = get_num_sms();
    auto config = [&] {
        if (m <= 256 && n <= 256 && num_groups <= 32) {
            using Config = decltype(deep_gemm_bf16_common::get_k_grouped_device_configs(m, n, num_groups, sms));
            const bool use_narrow_tile = !separate_c && n <= 128 && (m % 64 != 0 || n % 64 != 0) &&
                num_groups * ceil_div(m, 32) * ceil_div(n, 32) <= 2 * sms;
            if (use_narrow_tile)
                return Config{sms, 32, 32, 64, 16, 16, 2, {}};
            return Config{sms, 64, n >= 256 ? 128 : 64, 64, 32, 32, 2, {}};
        }
        return deep_gemm_bf16_common::get_k_grouped_device_configs(m, n, num_groups, sms);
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
                   deep_gemm::runtime->get_prop()->sharedMemPerBlockOptin) {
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
    const bool one_tile = tiles <= 2 * num_sms;
    const int smem_size = static_cast<int>(gemm_smem_total_size(
        2, num_stages, block_m, block_n, block_k));

    auto args = Bf16KGroupedNopadRuntime::Args{
        .launch_info = {m, n, num_groups, block_m, block_n, block_k,
                        warp_m, warp_n, num_stages, swizzle_m,
                        separate_c, one_tile, virtual_tail, packed_planes, rolling_c},
        .launch_args = {get_grid_shape(num_sms), dim3(block_size), smem_size},
        .kernel_params = {
            .a_ptr = a.data_ptr(),
            .b_ptr = b.data_ptr(),
            .c_ptr = d.data_ptr(),
            .grouped_layout = grouped_layout.data_ptr<int32_t>(),
            .source_c_ptr = c.data_ptr(),
            .k_capacity = k_capacity,
        }
    };

    const auto runtime = compile_cached<Bf16KGroupedNopadRuntime>(
        Bf16KGroupedNopadRuntime::kKernelName, args);
    if (!runtime) return;

    int blocks_per_cu = 1;
    if (!one_tile) {
        blocks_per_cu = runtime->max_active_blocks(block_size, smem_size);
        DG_HOST_ASSERT(blocks_per_cu > 0 and "K-grouped tile exceeds the device's launch resources");
    }
    const int64_t grid = static_cast<int64_t>(num_sms) * blocks_per_cu;
    args.launch_args.grid_dim.x = one_tile ? tiles : std::min(grid, tiles);

    DgProfParam dg_prof_params;
    if (deep_gemm::profiling_enabled()) {
        dg_prof_params.set_k_grouped_nopad_params(
            num_groups, m, n, a.size(0), b.size(0), separate_c,
            is_compile_only() ? nullptr : grouped_layout.data_ptr<int32_t>(), current_stream());
    }
    {
        auto profiling_guard = deep_gemm::show_gemm_ut(dg_prof_params);
        Bf16KGroupedNopadRuntime::launch(runtime, args);
    }

    const char* p_env_params = std::getenv("show_log");
    if (p_env_params && std::isdigit(static_cast<unsigned char>(*p_env_params))) {
        const auto resources = runtime->resources();

        std::printf("[%s_BF16:]\n", GemmTypeS[static_cast<int>(GemmType::KGroupedNopad)]);
        std::printf("groups:%d, m:%d, n:%d, k_capacity:%d, separate_c:%d\n",
                    num_groups, m, n, k_capacity, separate_c);
        std::printf("num_sms:%d, max_active_tb_num:%d, threadblock_count:%u, threads:%d\n",
                    num_sms, blocks_per_cu, args.launch_args.grid_dim.x, block_size);
        std::printf("ThreadblockShape[%d, %d, %d], WarpShape[%d, %d, %d], num_stages:%d\n",
                    block_m, block_n, block_k, warp_m, warp_n, block_k, num_stages);
        std::printf("dynamic_smem_bytes:%d, vreg:%d, local_size_bytes:%d\n", smem_size, resources.registers, resources.local_bytes);
    }
}

}  // namespace deep_gemm
