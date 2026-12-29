#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <torch/python.h>
#include "../../../jit/compiler.hpp"
#include "../../../jit/device_runtime.hpp"
#include "../../../jit/kernel_runtime.hpp"
#include "../../../utils/exception.hpp"
#include "../../../utils/format.hpp"
#include "../../../utils/utils.hpp"
#include "../../heuristics/ppu0010/common_bf16.hpp"
#include "../../heuristics/ppu0015/k_grouped_bf16_nopad_wgrad.hpp"
#include <deep_gemm/common/fused_gemm_common.cuh>
#include <deep_gemm/common/profiling_interface.cuh>
#include <deep_gemm/common/k_grouped_bf16_nopad_args.cuh>
#include <deep_gemm/common/types.cuh>

namespace deep_gemm {

enum class KGroupedNopadMode { DefaultFP32, PackedFP32Overwrite, BF16Overwrite, BF16Accumulate, PackedFP32, IndirectFP32, IndirectFP32Overwrite,
                               IndirectBF16Overwrite, IndirectBF16Accumulate };

static bool is_indirect_wgrad(KGroupedNopadMode mode) {
    return mode == KGroupedNopadMode::IndirectFP32 || mode == KGroupedNopadMode::IndirectFP32Overwrite || mode == KGroupedNopadMode::IndirectBF16Overwrite ||
           mode == KGroupedNopadMode::IndirectBF16Accumulate;
}

static bool is_fp32_wgrad(KGroupedNopadMode mode) {
    return mode == KGroupedNopadMode::PackedFP32Overwrite || mode == KGroupedNopadMode::PackedFP32 || mode == KGroupedNopadMode::IndirectFP32 || mode == KGroupedNopadMode::IndirectFP32Overwrite ||
           mode == KGroupedNopadMode::DefaultFP32;
}

class Bf16KGroupedNopadRuntime final : public LaunchRuntime<Bf16KGroupedNopadRuntime> {
public:
    static constexpr const char* kKernelName = "ppu0015_bf16_k_grouped_gemm_nopad";

    static constexpr const char* kWgradKernelName = "ppu0015_k_grouped_bf16_nopad_wgrad";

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
        KGroupedNopadMode mode = KGroupedNopadMode::DefaultFP32;
        int ctas_per_cu = 1;
        PackedWgradRows rows = PackedWgradRows::Any;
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
                               l.separate_c, l.one_tile, l.virtual_tail, l.packed_planes, l.rolling_c,
                               static_cast<int>(l.mode), l.ctas_per_cu, static_cast<int>(l.rows));
    }

    static std::string generate_impl(const Args& args) {
        // LaunchRuntime caches one include hash per runtime specialization.
        constexpr auto includes = R"(
#include <deep_gemm/impls/k_grouped_bf16_nopad_gemm.cuh>
)";
        const auto& l = args.launch_info;
        if (l.mode != KGroupedNopadMode::DefaultFP32) {
            return includes + fmt::format(R"(
using Output = deep_gemm::k_grouped_nopad_wgrad::WgradEpilogue<{}, {}, {}, {}, {}, {},
    static_cast<deep_gemm::PackedWgradRows>({}), {}, {}>;
extern "C" __launch_bounds__(Output::kThreads, {})
__global__ void {}(const deep_gemm::KGroupedNopadGemmArgs args) {{
    deep_gemm::bf16_k_grouped_gemm_nopad_impl<
        cutlass::bfloat16_t, float, {}, {}, {}, {}, {}, {}, 64, 64, Output::kThreads, {},
        true, false, false, 1, false, true, false, Output>(args);
}}
)", l.block_m, l.block_n, l.block_k, l.num_stages,
                is_fp32_wgrad(l.mode) ? "true" : "false",
                is_indirect_wgrad(l.mode) ? "true" : "false",
                static_cast<int>(l.rows), l.mode == KGroupedNopadMode::BF16Accumulate ||
                    l.mode == KGroupedNopadMode::IndirectBF16Accumulate ? "true" : "false",
                l.mode == KGroupedNopadMode::PackedFP32Overwrite || l.mode == KGroupedNopadMode::IndirectFP32Overwrite ? "true" : "false",
                l.ctas_per_cu, kWgradKernelName, l.shape_m, l.shape_n, l.num_groups,
                l.block_m, l.block_n, l.block_k, l.num_stages);
        }
        return includes + fmt::format(R"(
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

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.kernel_params));
    }
};

static void launch_profiled_k_grouped_nopad(const std::shared_ptr<KernelRuntime>& runtime,
                                          const Bf16KGroupedNopadRuntime::Args& args,
                                          int a_capacity, int b_capacity,
                                          const torch::Tensor& ends) {
    DgProfParam profile;
    const auto& info = args.launch_info;
    if (profiling_enabled()) {
        const bool indirect = is_indirect_wgrad(info.mode);
        const bool overwrite = info.mode == KGroupedNopadMode::PackedFP32Overwrite ||
                               info.mode == KGroupedNopadMode::IndirectFP32Overwrite ||
                               info.mode == KGroupedNopadMode::IndirectBF16Overwrite ||
                               info.mode == KGroupedNopadMode::BF16Overwrite;
        const auto& params = args.kernel_params;
        if (indirect) {
            // A pointer table cannot be reconstructed from a shape record.
            profile = DgProfParam("KGroupedNopad", "bf16");
            profile.add_params("groups", params.num_groups);
            profile.add_params("m", params.shape_m);
            profile.add_params("n", params.shape_n);
            profile.add_params("indirect", 1);
            profile.add_params("replayable", 0);
        } else {
            const bool separate = !overwrite && params.source_c_ptr != params.c_ptr;
            profile.set_k_grouped_nopad_params(params.num_groups, params.shape_m, params.shape_n,
                                              a_capacity, b_capacity, separate,
                                              is_compile_only() ? nullptr : ends.data_ptr<int32_t>(),
                                              current_stream());
        }
        profile.add_params("output_mode", overwrite ? "overwrite" :
                           indirect || params.source_c_ptr == params.c_ptr ? "alias" : "separate");
        if (!is_fp32_wgrad(info.mode))
            profile.add_params("bf16_output", 1);
    }
    auto range = show_gemm_ut(profile);
    Bf16KGroupedNopadRuntime::launch(runtime, args);
}

static void k_grouped_bf16_gemm_tn_nopad_impl(
    const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d,
    const torch::Tensor& grouped_layout, const void* source, KGroupedNopadMode mode) {
    const int num_groups = d.size(0), m = d.size(1), n = d.size(2);
    const int k_capacity = std::min(a.size(0), b.size(0));
    const int sms = get_num_sms();
    const bool indirect = is_indirect_wgrad(mode);
    Bf16KGroupedNopadRuntime::Args args{
        .kernel_params = {
            .a_ptr = a.data_ptr(),
            .b_ptr = b.data_ptr(),
            .c_ptr = indirect ? nullptr : d.data_ptr(),
            .grouped_layout = grouped_layout.data_ptr<int32_t>(),
            .source_c_ptr = source,
            .k_capacity = k_capacity,
            .shape_m = m,
            .shape_n = n,
            .num_groups = num_groups,
        },
    };

    if (mode != KGroupedNopadMode::DefaultFP32) {
        const auto launch_wgrad = [&](KGroupedNopadWgradTile tile, PackedWgradRows rows) {
            const int warps = (tile.m / 64) * (tile.n / 64);
            const int ring_bytes = tile.stages * (tile.m + tile.n) * tile.k * sizeof(uint16_t);
            const int scratch_bytes = warps * 8 * 72 * sizeof(float);
            const int smem = ceil_div(ring_bytes, 1024) * 1024 + ceil_div(scratch_bytes, 1024) * 1024;
            args.launch_info = {.shape_m = m, .shape_n = n, .num_groups = num_groups,
                                .block_m = tile.m, .block_n = tile.n, .block_k = tile.k,
                                .num_stages = tile.stages, .mode = mode, .ctas_per_cu = tile.ctas_per_cu, .rows = rows};
            args.launch_args = {dim3(sms * tile.ctas_per_cu), dim3(32 * warps), smem};
            const auto runtime = compiler->build_cached<Bf16KGroupedNopadRuntime>(
                Bf16KGroupedNopadRuntime::kWgradKernelName, args);
            if (is_compile_only()) return;
            launch_profiled_k_grouped_nopad(runtime, args, a.size(0), b.size(0), grouped_layout);
            if (get_env<int>("show_log")) {
                std::printf("[KGroupedNopad_BF16_Wgrad:] groups:%d, m:%d, n:%d, capacity:%d, fp32_accumulate:%d\n",
                            num_groups, m, n, k_capacity, is_fp32_wgrad(mode));
                std::printf("ThreadblockShape[%d, %d, %d], num_stages:%d, CTAs:%u, dynamic_smem_bytes:%d\n",
                            tile.m, tile.n, tile.k, tile.stages, args.launch_args.grid_dim.x, smem);
            }
        };
        if (mode == KGroupedNopadMode::IndirectFP32 && use_short_indirect_wgrad(m, n, num_groups, k_capacity)) {
            launch_wgrad({256, 128, 32, 3, 2}, PackedWgradRows::Any);
            return;
        }
        const bool tall = use_k_grouped_nopad_packed_wgrad(m, n, num_groups, k_capacity);
        const bool fp32_add = mode == KGroupedNopadMode::PackedFP32 || mode == KGroupedNopadMode::IndirectFP32;
        const auto tile = select_k_grouped_nopad_wgrad_tile(m, n, indirect && is_fp32_wgrad(mode), tall);
        if (tall && fp32_add && n == 640 && is_ppu1v5_device()) {
            // Capacity may exceed the live rows. The GPU selects one kernel without a host sync.
            launch_wgrad({256, 256, 64, 3, 1}, PackedWgradRows::Long);
            launch_wgrad(tile, PackedWgradRows::Short);
        } else {
            launch_wgrad(tile, PackedWgradRows::Any);
        }
        return;
    }

    const bool separate_c = source != d.data_ptr();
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
    const bool one_tile = tiles <= 2 * num_sms;
    const int smem_size = static_cast<int>(gemm_smem_total_size(
        2, num_stages, block_m, block_n, block_k));

    args.launch_info = {m, n, num_groups, block_m, block_n, block_k,
                        warp_m, warp_n, num_stages, swizzle_m,
                        separate_c, one_tile, virtual_tail, packed_planes, rolling_c};
    args.launch_args = {get_grid_shape(num_sms), dim3(block_size), smem_size};

    const auto runtime = compiler->build_cached<Bf16KGroupedNopadRuntime>(
        Bf16KGroupedNopadRuntime::kKernelName, args);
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
    args.launch_args.grid_dim.x = one_tile ? tiles : std::min(grid, tiles);

    launch_profiled_k_grouped_nopad(runtime, args, a.size(0), b.size(0), grouped_layout);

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

        std::printf("[%s_BF16:]\n", GemmTypeS[static_cast<int>(GemmType::KGroupedNopad)]);
        std::printf("groups:%d, m:%d, n:%d, k_capacity:%d, separate_c:%d\n",
                    num_groups, m, n, k_capacity, separate_c);
        std::printf("num_sms:%d, max_active_tb_num:%d, threadblock_count:%u, threads:%d\n",
                    num_sms, blocks_per_cu, args.launch_args.grid_dim.x, block_size);
        std::printf("ThreadblockShape[%d, %d, %d], WarpShape[%d, %d, %d], num_stages:%d\n",
                    block_m, block_n, block_k, warp_m, warp_n, block_k, num_stages);
        std::printf("dynamic_smem_bytes:%d, vreg:%d, local_size_bytes:%d\n", smem_size, num_regs, local_size);
    }
}

}  // namespace deep_gemm
