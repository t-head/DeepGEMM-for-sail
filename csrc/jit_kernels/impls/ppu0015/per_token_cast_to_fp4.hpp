#pragma once

#include <algorithm>
#include <limits>
#include <optional>
#include <torch/extension.h>
#include "../../../jit/compiler.hpp"
#include "../../../jit/kernel_runtime.hpp"
#include "../../../utils/utils.hpp"

namespace deep_gemm {

struct TokenCastFP4Runtime final : LaunchRuntime<TokenCastFP4Runtime> {
    struct Args {
        LaunchArgs launch_args;
        const void* input;
        void* output;
        void* scales;
        int64_t m;
        int n;
        int64_t stride_m, stride_k;
        int negate;
        int vec;
        int gran_k;
        const char* dtype;
        bool ue8m0;
        bool packed;
        bool flat;
        bool backward;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/ppu0015_per_token_cast_to_fp4.cuh>
extern "C" __global__ void ppu0015_per_token_cast_to_fp4(
        const void* input, void* output, void* scales, int64_t m, int n,
        int64_t stride_m, int64_t stride_k, int negate) {{
    deep_gemm::per_token_cast_to_fp4<deep_gemm::FP4Input::{}, {}, {}, {}, {}, {}, {}>(
        input, output, scales, m, n, stride_m, stride_k, negate);
}}
)", args.dtype, args.vec, args.gran_k, args.ue8m0, args.packed, args.flat, args.backward);
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, const Args& args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.input, args.output, args.scales, args.m, args.n,
                                            args.stride_m, args.stride_k, args.negate));
    }
};

static std::optional<TokenCastFP4Runtime::Args> token_fp4_args(
        const torch::Tensor& x, int gran_k, bool ue8m0, bool packed, bool backward) {
    // This utility also prepares real inputs during compile-only warm-up.
    // A skipped launch would leave them uninitialized.
    if (!x.is_cuda() || x.dim() != 2 || (packed && !ue8m0) ||
        x.layout() != torch::kStrided || !x.numel() || x.size(1) % 2 ||
        (gran_k != 32 && gran_k != 128) || is_compile_only())
        return std::nullopt;
    const char* dtype;
    switch (x.scalar_type()) {
        case torch::kBFloat16: dtype = "BF16"; break;
        case torch::kFloat16: dtype = "FP16"; break;
        case torch::kFloat32: dtype = "FP32"; break;
        default: return std::nullopt;
    }
    int device;
    DG_HGGC_RUNTIME_CHECK(hggcGetDevice(&device));
    if (x.get_device() != device || !is_ppu1v5_device())
        return std::nullopt;

    constexpr int threads = 64;
    const auto m = x.size(0), n = x.size(1);
    if (n > std::numeric_limits<int>::max() - threads * 8)
        return std::nullopt;
    // Each lane owns eight values. Choose a load width that divides every
    // row, including its tail, and keeps successive row starts aligned.
    const int max_vec = 16 / x.element_size();
    int vec = x.stride(1) == 1 ? max_vec : 1;
    while (vec > 1 && (n % vec || (m > 1 && x.stride(0) % vec) ||
                       reinterpret_cast<uintptr_t>(x.data_ptr()) % (vec * x.element_size())))
        vec /= 2;
    const auto tiles = (n + threads * 8 - 1) / (threads * 8);
    // Whole scale groups and packed words can be indexed across rows.
    const auto blocks = x.numel() / (threads * 8);
    const bool flat = x.is_contiguous() && !x.is_neg() && vec == max_vec &&
                      n % (gran_k * (packed ? 4 : 1)) == 0 &&
                      x.numel() % (threads * 8) == 0 && blocks <= std::numeric_limits<int>::max();
    const dim3 grid = flat ? dim3(blocks) : dim3(tiles, std::min<int64_t>(m, 65535));
    return TokenCastFP4Runtime::Args{{grid, dim3(threads), 0}, x.data_ptr(), nullptr, nullptr,
                                     m, int(n), x.stride(0), x.stride(1), x.is_neg(), vec,
                                     gran_k, dtype, ue8m0, packed, flat, backward};
}

static void launch_token_fp4(TokenCastFP4Runtime::Args& args, const torch::Tensor& output,
                             const torch::Tensor& scales) {
    args.output = output.data_ptr();
    args.scales = scales.data_ptr();
    const auto& runtime = compiler->build("ppu0015_per_token_cast_to_fp4", TokenCastFP4Runtime::generate(args));
    TokenCastFP4Runtime::launch(runtime, args);
}

static std::optional<std::pair<torch::Tensor, torch::Tensor>> try_per_token_cast_to_fp4(
        const torch::Tensor& x, int gran_k, bool ue8m0, bool packed) {
    auto args = token_fp4_args(x, gran_k, ue8m0, packed, false);
    if (!args) return std::nullopt;
    const auto groups = (args->n + gran_k - 1) / gran_k;
    auto output = at::empty({args->m, args->n / 2}, x.options().dtype(torch::kInt8));
    auto scales = at::empty({args->m, packed ? (groups + 3) / 4 : groups},
                            x.options().dtype(packed ? torch::kInt32 : torch::kFloat32));
    launch_token_fp4(*args, output, scales);
    return std::make_pair(output, scales);
}

static std::optional<torch::Tensor> try_token_fp4_scale_backward(
        const torch::Tensor& x, const torch::Tensor& grad_scale, int gran_k) {
    auto args = token_fp4_args(x, gran_k, false, false, true);
    if (!args) return std::nullopt;
    // Autograd can run on a worker with the right device but no current
    // driver context. Bind it before loading a JIT module on this thread.
    DG_HGGC_RUNTIME_CHECK(hggcSetDevice(x.get_device()));
    TORCH_CHECK(grad_scale.device() == x.device() && grad_scale.scalar_type() == torch::kFloat32 &&
                grad_scale.dim() == 2 && grad_scale.size(0) == args->m &&
                grad_scale.size(1) == (args->n + gran_k - 1) / gran_k, "Invalid FP4 scale gradient");
    auto grad_x = at::empty(x.sizes(), x.options());
    // A sum loss typically supplies a broadcast gradient with zero strides.
    launch_token_fp4(*args, grad_x, grad_scale.resolve_neg().contiguous());
    return grad_x;
}

} // namespace deep_gemm
