#pragma once

#include "../../../jit/compiler.hpp"
#include "../../../jit/kernel_runtime.hpp"

namespace deep_gemm {

class BF16ExpertDgradRuntime final : public LaunchRuntime<BF16ExpertDgradRuntime> {
public:
    struct Args {
        LaunchArgs launch_args;
        const void* dy;
        const int64_t* weights;
        void* dx;
        const int* ends;
        int groups, m, n, k;
    };

    static auto compile_key(const Args&) {
        return std::make_tuple(256, 256, 64);
    }

    static std::string generate_impl(const Args&) {
        return R"(
#include <deep_gemm/impls/ppu0015_m_grouped_bf16_nopad_gemm.cuh>
extern "C" __launch_bounds__(512)
__global__ void ppu0015_m_grouped_bf16_nn_nopad(const cutlass::bfloat16_t* dy, const int64_t* weights,
                                               cutlass::bfloat16_t* dx, const int* ends,
                                               int groups, int m, int n, int k) {
    extern __shared__ char shared[];
    deep_gemm::run_expert_dgrad(dy, weights, dx, ends, groups, m, n, k, shared);
}
)";
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.dy, args.weights, args.dx, args.ends,
                                            args.groups, args.m, args.n, args.k));
    }
};

}  // namespace deep_gemm
