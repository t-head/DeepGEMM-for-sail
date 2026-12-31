#pragma once

#include <torch/python.h>
#include <cstdint>
#include <string>
#include <string_view>
#include <tuple>
#include "../../../jit/compiler.hpp"
#include "../../../jit/device_runtime.hpp"
#include "../../../jit/kernel_runtime.hpp"
#include "../../../utils/exception.hpp"
#include "../../../utils/format.hpp"
#include "../../../utils/system.hpp"
#include "../../heuristics/ppu0010/common_int8.hpp"
#include "../../heuristics/ppu0015/fp8_dense_cute_free_policy.hpp"
#include <deep_gemm/common/fp8_cute_free_params.cuh>
#include <deep_gemm/common/profiling_interface.cuh>

namespace deep_gemm {

template <bool kIsBatched = false>
class DenseFP8CuteFreeRuntimeT final : public LaunchRuntime<DenseFP8CuteFreeRuntimeT<kIsBatched>> {
public:
    static constexpr const char* kKernelName =
        kIsBatched ? "ppu0015_batch_fp8_dense_gemm_cute_free" : "ppu0015_fp8_dense_gemm_cute_free";

    struct LaunchInfo : deep_gemm_fp8_cf::Fp8CuteFreeConfig {
        bool is_aligned_n = true;
        std::string_view kernel_name = kKernelName;
    };

    struct Args {
        LaunchInfo launch_info;
        LaunchArgs launch_args;
        Fp8DenseCuteFreeParams kernel_params;
    };

    static bool promote(const Args& args) {
        return !kIsBatched && use_dense_fp8_promotion(args.kernel_params.K);
    }

    // A zero key uses the full final tile. Include a partially valid pair
    // in the count so the AIU can zero-fill its unused elements.
    static int tail_pairs(const Args& args) {
        const auto& i = args.launch_info;
        constexpr int pair_k = 2 * 32;
        if (kIsBatched || !i.nonpersistent || i.warps_k != 1 || i.block_k <= 0) return 0;
        const int k = args.kernel_params.K;
        const int tail = k % i.block_k;
        if (!tail) return 0;
        if (i.block_k % (2 * pair_k) == 0 && tail == i.block_k / 2) return tail / pair_k;
        // Only split the long, single-fragment drain for multi-row CTAs.
        // A two-stage drain must start with both stages populated.
        if (i.block_k != 512 || k <= i.block_k || i.block_m <= i.warp_m ||
            i.warp_m != 16 || i.warp_n != 16) return 0;
        const int pairs = (tail + pair_k - 1) / pair_k;
        return pairs * pair_k < i.block_k ? pairs : 0;
    }

    // Specialize compact panels for a full preload. Multi-row fragments
    // can also amortize one refill of the ring, except with small K steps.
    static int static_k_tiles(const Args& args) {
        const auto& i = args.launch_info;
        const int k = args.kernel_params.K;
        if (kIsBatched || !i.nonpersistent || i.warps_k != 1 || i.block_k <= 0 || k <= 0 || k > 12 * 128 ||
            i.block_n > 64 || i.warp_m * i.warp_n > 32 * 32) return 0;
        const int tiles = 1 + (k - 1) / i.block_k;
        // A single MMA pair per load already has a short instruction
        // sequence. Avoid increasing live registers for one fragment.
        if (i.block_k < 128 && i.warp_m * i.warp_n == 16 * 16 && tiles > 1) return 0;
        const int passes = i.warp_m >= 32 && i.block_k >= 128 ? 2 : 1;
        return tiles <= passes * i.num_stages ? tiles : 0;
    }

    static auto compile_key(const Args& args) {
        const auto& i = args.launch_info;
        return std::make_tuple(
            i.block_m, i.block_n, i.block_k, i.warp_m, i.warp_n, i.warps_k,
            i.num_stages, i.b_cache_policy, i.nonpersistent, i.is_aligned_n,
            i.min_occ, i.kernel_name, promote(args), tail_pairs(args), static_k_tiles(args));
    }

    static std::string generate_impl(const Args& args) {
        const auto& i = args.launch_info;
        return fmt::format(R"(
#include <deep_gemm/impls/fp8_dense_cute_free.cuh>

namespace deep_gemm {{
using KernelT = fp8_cute_free::Fp8DenseCuteFreeKernel<
    {0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}, {9}, {13}, {14}, {15}, {16}>;
static_assert(sizeof(Fp8DenseCuteFreeParams) == {11}, "Fp8DenseCuteFreeParams size mismatch");
}} // namespace deep_gemm

extern "C"
__launch_bounds__(deep_gemm::KernelT::MaxThreadsPerBlock, {10})
__global__ void {12}(deep_gemm::Fp8DenseCuteFreeParams params) {{
    extern __shared__ __align__(128) char smem[];
    deep_gemm::KernelT{{}}(params, smem);
}}
)",
            i.block_m, i.block_n, i.block_k, i.warp_m, i.warp_n,
            i.num_stages, i.b_cache_policy,
            i.nonpersistent ? "true" : "false",
            i.is_aligned_n ? "true" : "false",
            kIsBatched ? "true" : "false",
            i.min_occ, sizeof(Fp8DenseCuteFreeParams), i.kernel_name, promote(args), i.warps_k,
            tail_pairs(args), static_k_tiles(args));
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.kernel_params));
    }
};

using DenseFP8CuteFreeRuntime = DenseFP8CuteFreeRuntimeT<false>;
using BatchDenseFP8CuteFreeRuntime = DenseFP8CuteFreeRuntimeT<true>;

// Attempt to dispatch an FP8 E4M3 PTPC -> BF16 dense or batched GEMM to the Cute-Free engine.
// Returns true if handled; false to fall back to the existing Cutlass3 path.
template <bool kIsBatched>
inline bool try_launch_fp8_cute_free(
    const torch::Tensor& a, const torch::Tensor& sfa,
    const torch::Tensor& b, const torch::Tensor& sfb,
    const torch::Tensor& d,
    int m, int n, int k, int groups, int num_sms,
    const std::string& expr = "",
    std::optional<deep_gemm_fp8_cf::Fp8CuteFreeConfig> maybe_cfg = std::nullopt) {
    if (a.scalar_type() != torch::kFloat8_e4m3fn || b.scalar_type() != torch::kFloat8_e4m3fn ||
        sfa.scalar_type() != torch::kFloat32 || sfb.scalar_type() != torch::kFloat32 ||
        d.scalar_type() != torch::kBFloat16 ||
        a.stride(-1) != 1 || b.stride(-1) != 1 || d.stride(-1) != 1) {
        return false;
    }

    const int64_t stride_a_m = kIsBatched ? a.stride(1) : a.stride(0), stride_a_g = kIsBatched ? a.stride(0) : 0;
    const int64_t stride_b_n = kIsBatched ? b.stride(1) : b.stride(0), stride_b_g = kIsBatched ? b.stride(0) : 0;
    const auto pa = reinterpret_cast<uintptr_t>(a.data_ptr<at::Float8_e4m3fn>());
    const auto pb = reinterpret_cast<uintptr_t>(b.data_ptr<at::Float8_e4m3fn>());
    // AIU 2D bulk tensor loads require positive 16-byte aligned row/group strides and base pointers.
    if (((pa | pb) & 15u) != 0u || stride_a_m <= 0 || stride_b_n <= 0 ||
        ((stride_a_m | stride_b_n) & 15) != 0 ||
        (kIsBatched && (stride_a_g < 0 || stride_b_g < 0 || ((stride_a_g | stride_b_g) & 15) != 0)))
        return false;

    const int physical_sms = device_runtime->get_prop()->multiProcessorCount;
    const int64_t stride_d_m = kIsBatched ? d.stride(1) : d.stride(0);
    const int64_t stride_d_g = kIsBatched ? d.stride(0) : 0;
    const bool tail_safe = ((reinterpret_cast<uintptr_t>(d.data_ptr<at::BFloat16>()) & 3u) != 0u) ||
                           ((stride_d_m & 1) != 0) || (kIsBatched && ((stride_d_g & 1) != 0));
    if (!maybe_cfg) {
        maybe_cfg = kIsBatched
            ? deep_gemm_fp8_cf::select_fp8_batched_cute_free_config(m, n, k, groups, num_sms, physical_sms, tail_safe)
            : deep_gemm_fp8_cf::select_fp8_dense_cute_free_config(m, n, k, num_sms, physical_sms, tail_safe);
    }
    if (!maybe_cfg) return false;

    const auto& cfg = *maybe_cfg;
    // Only the sequential K loop supports periodic FP32 promotion.
    if (!kIsBatched && use_dense_fp8_promotion(k) &&
        (cfg.warps_k != 1 || cfg.warp_m * cfg.warp_n > kFp8PromotionMaxWarpArea || 512 % cfg.block_k != 0))
        return false;
    const int threads = cfg.num_warps() * 32;

    Fp8DenseCuteFreeParams params{
        a.data_ptr<at::Float8_e4m3fn>(), b.data_ptr<at::Float8_e4m3fn>(),
        sfa.data_ptr<float>(), sfb.data_ptr<float>(), d.data_ptr<at::BFloat16>(),
        m, n, k, groups, stride_a_m, stride_a_g, stride_b_n, stride_b_g,
        kIsBatched ? sfa.stride(1) : sfa.stride(0), kIsBatched ? sfa.stride(0) : 0,
        kIsBatched ? sfb.stride(1) : sfb.stride(0), kIsBatched ? sfb.stride(0) : 0,
        stride_d_m, stride_d_g,
    };

    using Runtime = DenseFP8CuteFreeRuntimeT<kIsBatched>;
    typename Runtime::Args args{
        typename Runtime::LaunchInfo{cfg, (n % cfg.block_n) == 0},
        LaunchArgs{dim3(static_cast<unsigned int>(cfg.grid_x)), dim3(static_cast<unsigned int>(threads)), cfg.smem_bytes},
        params};

    const auto& runtime = compiler->build_cached<Runtime>(Runtime::kKernelName, args);

    int driver_blocks_per_cu = 0;
    if (!cfg.nonpersistent && !is_compile_only()) {
        DG_HOST_ASSERT(runtime && runtime->kernel);
#if HGGCRT_VERSION >= 12080 and defined(DG_JIT_USE_RUNTIME_API)
        DG_HGGC_RUNTIME_CHECK(hggcFuncSetAttribute(
            runtime->kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, cfg.smem_bytes));
        DG_HGGC_RUNTIME_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(
            &driver_blocks_per_cu, runtime->kernel, threads, cfg.smem_bytes));
#else
        DG_HGGC_DRIVER_CHECK(lazy_hgFuncSetAttribute(
            runtime->kernel, HG_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, cfg.smem_bytes));
        DG_HGGC_DRIVER_CHECK(hgOccupancyMaxActiveBlocksPerMultiprocessor(
            &driver_blocks_per_cu, runtime->kernel, threads, cfg.smem_bytes));
#endif
        DG_HOST_ASSERT(driver_blocks_per_cu > 0);
        const int64_t total_tiles = static_cast<int64_t>(groups) *
                                    deep_gemm_fp8_cf::cf_ceil_div(m, cfg.block_m) *
                                    deep_gemm_fp8_cf::cf_ceil_div(n, cfg.block_n);
        const int64_t max_grid = static_cast<int64_t>(std::max(1, num_sms)) * driver_blocks_per_cu;
        args.launch_args.grid_dim.x = static_cast<unsigned int>(std::max<int64_t>(1, std::min(total_tiles, max_grid)));
    }

    DgProfParam dg_prof_params;
    if (deep_gemm::profiling_enabled()) {
        dg_prof_params.set_params(
            kIsBatched ? GemmType::Batched : GemmType::Normal, false, "fp8",
            static_cast<uint32_t>(groups), m, n, k, 0, nullptr, current_stream());
        dg_prof_params.add_params("quant_type", "channel");
        if constexpr (kIsBatched) dg_prof_params.add_params("expr", expr);
    }
    {
        auto profiling_guard = deep_gemm::show_gemm_ut(dg_prof_params);
        Runtime::launch(runtime, args);
    }

    if (get_env<int>("show_log", 0)) {
        int numRegs = 0, localSize = 0, blocks_per_cu = driver_blocks_per_cu;
        if (!is_compile_only() && runtime && runtime->kernel) {
#if HGGCRT_VERSION >= 12080 and defined(DG_JIT_USE_RUNTIME_API)
            hggcFuncAttributes attributes{};
            DG_HGGC_RUNTIME_CHECK(hggcFuncGetAttributes(&attributes, runtime->kernel));
            numRegs = attributes.numRegs;
            localSize = static_cast<int>(attributes.localSizeBytes);
            if (blocks_per_cu <= 0) {
                DG_HGGC_RUNTIME_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(
                    &blocks_per_cu, runtime->kernel, threads, cfg.smem_bytes));
            }
#else
            DG_HGGC_DRIVER_CHECK(lazy_hgFuncGetAttribute(&numRegs, HG_FUNC_ATTRIBUTE_NUM_REGS, runtime->kernel));
            DG_HGGC_DRIVER_CHECK(lazy_hgFuncGetAttribute(&localSize, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, runtime->kernel));
            if (blocks_per_cu <= 0) {
                DG_HGGC_DRIVER_CHECK(hgOccupancyMaxActiveBlocksPerMultiprocessor(
                    &blocks_per_cu, runtime->kernel, threads, cfg.smem_bytes));
            }
#endif
        }
        printf("[%s:]\ngroup:%d, problem:[%d, %d, %d]\n"
               "num_sms:%d, max_active_tb_num:%d, grid:%u, np:%d, policy:%d\n"
               "ThreadblockShape[%d, %d, %d], WarpShape[%d, %d, %d], num_stages:%d\n"
               "SMSIZE:%d, vreg:%d, stack:%d\n",
               kIsBatched ? "BatchDenseGemm_FP8_CuteFree" : "DenseGemm_FP8_CuteFree",
               groups, m, n, k, num_sms, blocks_per_cu, args.launch_args.grid_dim.x,
               int(cfg.nonpersistent), cfg.b_cache_policy,
               cfg.block_m, cfg.block_n, cfg.block_k, cfg.warp_m, cfg.warp_n, cfg.block_k / cfg.warps_k,
               cfg.num_stages, cfg.smem_bytes, numRegs, localSize);
    }
    return true;
}

} // namespace deep_gemm
