#pragma once

#include <tuple>
#include <torch/python.h>

#include "../../../jit/compiler.hpp"
#include "../../../jit/device_runtime.hpp"
#include "../../../jit/kernel_runtime.hpp"
#include "../../../utils/utils.hpp"
#include "../../heuristics/ppu0015/k_grouped_bf16_nopad_wgrad.hpp"
#include <deep_gemm/common/profiling_interface.cuh>

namespace deep_gemm {

class KGroupedNopadWgradRuntime final : public LaunchRuntime<KGroupedNopadWgradRuntime> {
public:
    struct Params {
        const void* dy;
        const void* x;
        void* out;
        const int64_t* grad_ptrs;
        const int* offsets;
        int groups, m, n, rows;
    };

    struct Args {
        KGroupedNopadWgradTile tile;
        LaunchArgs launch_args;
        Params params;
        bool accumulate;
    };

    static auto compile_key(const Args& args) {
        const auto& tile = args.tile;
        return std::make_tuple(tile.m, tile.n, tile.k, tile.stages, tile.ctas_per_cu,
                               args.accumulate, args.params.grad_ptrs != nullptr);
    }

    static std::string generate_impl(const Args& args) {
        const auto& tile = args.tile;
        return fmt::format(R"(
#include <deep_gemm/impls/ppu0015_k_grouped_bf16_nopad_wgrad.cuh>
using Kernel = deep_gemm::k_grouped_nopad_wgrad::WgradKernel<{}, {}, {}, {}, {}, {}>;
extern "C" __launch_bounds__(Kernel::kThreads, {})
__global__ void ppu0015_k_grouped_bf16_nopad_wgrad(deep_gemm::k_grouped_nopad_wgrad::WgradParams params) {{
    extern __shared__ char shared[];
    Kernel::run(params, shared);
}}
)", tile.m, tile.n, tile.k, tile.stages, args.accumulate ? "true" : "false",
    args.params.grad_ptrs != nullptr ? "true" : "false", tile.ctas_per_cu);
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.params));
    }
};

static void k_grouped_bf16_nopad_wgrad_impl(const torch::Tensor& a, const torch::Tensor& b,
                                          const torch::Tensor& d, const torch::Tensor& ends,
                                          int groups, int m, int n, int capacity,
                                          const torch::Tensor* d_ptrs, bool packed_accumulate) {
    const auto tile = select_k_grouped_nopad_wgrad_tile(m, n, d_ptrs != nullptr, packed_accumulate);
    const int warps = (tile.m / 64) * (tile.n / 64);
    const int threads = 32 * warps;
    const int ring_bytes = tile.stages * (tile.m + tile.n) * tile.k * sizeof(uint16_t);
    const int scratch_bytes = warps * 8 * 72 * sizeof(float);
    const int smem = ceil_div(ring_bytes, 1024) * 1024 + ceil_div(scratch_bytes, 1024) * 1024;
    const auto sms = get_num_sms();
    KGroupedNopadWgradRuntime::Args args{
        tile, {dim3(sms * tile.ctas_per_cu), dim3(threads), smem},
        {a.data_ptr(), b.data_ptr(), d_ptrs ? nullptr : d.data_ptr(),
         d_ptrs ? d_ptrs->data_ptr<int64_t>() : nullptr, ends.data_ptr<int>(), groups, m, n, capacity}, d_ptrs != nullptr || packed_accumulate};
    const auto runtime = compiler->build_cached<KGroupedNopadWgradRuntime>("ppu0015_k_grouped_bf16_nopad_wgrad", args);
    if (is_compile_only()) return;
    DgProfParam profile;
    // The replay format represents contiguous destinations only.
    if (!d_ptrs && profiling_enabled()) {
        profile.set_k_grouped_nopad_params(groups, m, n, a.size(0), b.size(0),
                                          false, ends.data_ptr<int>(), current_stream());
        if (!packed_accumulate) profile.add_params("bf16_output", 1);
    }
    auto range = show_gemm_ut(profile);
    KGroupedNopadWgradRuntime::launch(runtime, args);
    if (get_env<int>("show_log")) {
        std::printf("[KGroupedNopad_BF16_Wgrad:] groups:%d, m:%d, n:%d, capacity:%d, fp32_accumulate:%d\n",
                    groups, m, n, capacity, args.accumulate);
        std::printf("ThreadblockShape[%d, %d, %d], num_stages:%d, CTAs:%u, dynamic_smem_bytes:%d\n",
                    tile.m, tile.n, tile.k, tile.stages, args.launch_args.grid_dim.x, smem);
    }
}

}  // namespace deep_gemm
