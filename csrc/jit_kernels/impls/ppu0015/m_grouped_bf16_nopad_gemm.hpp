#pragma once

#include <c10/core/DeviceGuard.h>
#include <torch/python.h>
#include "../../../jit/compiler.hpp"
#include "../../../jit/kernel_runtime.hpp"

namespace deep_gemm {

template <bool TransposeWeight>
class BF16ExpertProjectionRuntime final : public LaunchRuntime<BF16ExpertProjectionRuntime<TransposeWeight>> {
public:
    static constexpr const char* kName = TransposeWeight ? "ppu0015_m_grouped_bf16_nt_indirect"
                                                          : "ppu0015_m_grouped_bf16_nn_nopad";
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
        return std::string("#define EXPERT_KERNEL ") + kName + "\n#define TRANSPOSE_WEIGHT " +
               (TransposeWeight ? "true" : "false") + R"(
#include <deep_gemm/impls/ppu0015_m_grouped_bf16_nopad_gemm.cuh>
extern "C" __launch_bounds__(512)
__global__ void EXPERT_KERNEL(const cutlass::bfloat16_t* dy, const int64_t* weights,
                                               cutlass::bfloat16_t* dx, const int* ends,
                                               int groups, int m, int n, int k) {
    extern __shared__ char shared[];
    deep_gemm::run_expert_projection<TRANSPOSE_WEIGHT>(dy, weights, dx, ends, groups, m, n, k, shared);
}
)";
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.dy, args.weights, args.dx, args.ends,
                                            args.groups, args.m, args.n, args.k));
    }
};

template <bool TransposeWeight>
static void grouped_bf16_expert_projection(const torch::Tensor& input, const torch::Tensor& weight_ptrs,
                                          const torch::Tensor& output, const torch::Tensor& ends) {
    TORCH_CHECK(input.is_cuda() && input.dim() == 2 && output.dim() == 2 && input.device() == output.device() &&
                input.scalar_type() == torch::kBFloat16 && output.scalar_type() == torch::kBFloat16 &&
                input.is_contiguous() && output.is_contiguous() && !input.is_neg() && !output.is_neg() && input.size(0) == output.size(0),
                "expected contiguous BF16 input and output on the same device with matching row counts");
    TORCH_CHECK(weight_ptrs.device() == input.device() && weight_ptrs.scalar_type() == torch::kInt64 &&
                weight_ptrs.dim() == 1 && weight_ptrs.is_contiguous() && !weight_ptrs.is_neg() &&
                ends.device() == input.device() && ends.scalar_type() == torch::kInt32 && ends.dim() == 1 &&
                ends.is_contiguous() && !ends.is_neg() && ends.numel() == weight_ptrs.numel() && ends.numel() > 0,
                "one device int64 weight address and int32 exclusive end per expert required");
    const auto m = input.size(0), n = output.size(1), k = input.size(1);
    TORCH_CHECK(m <= INT_MAX && n > 0 && n <= INT_MAX && n % 128 == 0 && k >= 192 && k <= INT_MAX &&
                k % 64 == 0 && ends.numel() <= INT_MAX - m / 128 && n / 128 <= 65535,
                "BF16 expert projection requires N divisible by 128 and K divisible by 64 with at least three stages");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(input.data_ptr()) | reinterpret_cast<uintptr_t>(output.data_ptr())) % 128 == 0,
                "BF16 expert projection requires aligned input and output");
    TORCH_CHECK(!output.is_alias_of(input) && !output.is_alias_of(ends) && !output.is_alias_of(weight_ptrs),
                "expert projection output requires separate storage");
    const c10::DeviceGuard guard(input.device());
    TORCH_CHECK(get_ppu_arch() == AC_PPU0015, "expert projection requires PPU1.5");
    if (m == 0) return;
    using Runtime = BF16ExpertProjectionRuntime<TransposeWeight>;
    typename Runtime::Args args{
        {dim3(m / 256 + ends.numel(), (n + 255) / 256), dim3(512), 3 * 512 * 64 * 2},
        input.data_ptr(), weight_ptrs.data_ptr<int64_t>(), output.data_ptr(), ends.data_ptr<int>(),
        int(ends.numel()), int(m), int(n), int(k)};
    const auto runtime = compiler->build_cached<Runtime>(Runtime::kName, args);
    if (!is_compile_only()) Runtime::launch(runtime, args);
}

}  // namespace deep_gemm
