#pragma once

#include "compiler_options.hpp"

#include <torch/extension.h>
#include "mega_moe_runtime.hpp"
#include <deep_gemm/layout/sym_buffer.cuh>
#include "../heuristics/mega_moe.hpp"

namespace deep_gemm::mega {

class MegaMoECombineRuntime final : public LaunchRuntime<MegaMoECombineRuntime> {
public:
    struct LaunchInfo {
        int num_topk;
        bool fp8, scaled;
    };

    struct KernelParams {
        const void* combine_buffer;
        const uint64_t* combine_scales;
        const float* topk_weights;
        const int64_t* topk_idx;
        at::BFloat16* y;
        int num_tokens, hidden, num_max_tokens_per_rank, num_experts;
        int scale_tiles, scale_block_n, shift;
        layout::SymBuffer<> sym_buffer;
        int rank_idx, num_ranks;
        layout::RoutedMoESignals* signals;
    };

    struct Args {
        LaunchInfo launch_info;
        LaunchArgs launch_args;
        KernelParams kernel_params;
    };

    static std::string generate_impl(const Args& args) {
        const auto& info = args.launch_info;
        return fmt::format(R"(
#include <deep_gemm/impls/mega_moe_combine.cuh>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_gemm::mega_moe::detail::sm89_mega_moe_barrier_reduce<{}, {}, {}, {}>);
}}
)", info.num_topk, info.fp8, info.scaled, args.launch_args.block_dim.x);
    }

    static void launch(const CompiledKernel& kernel, const Args& args, std::optional<hggcStream_t> stream = {}) {
        if (is_compile_only()) return;
        auto options = args.launch_args.options(stream);
        auto& p = args.kernel_params;
        jit->launch(kernel, options, p.combine_buffer, p.combine_scales,
            p.topk_weights, p.topk_idx, p.y, p.num_tokens, p.hidden, p.num_max_tokens_per_rank, p.num_experts, p.scale_tiles,
            p.scale_block_n, p.shift, p.sym_buffer, p.rank_idx, p.num_ranks, p.signals);
    }
};

inline void reset_done(int32_t* barrier_done) {
    if (!is_compile_only())
        DG_HGGC_RUNTIME_CHECK(hggcMemsetAsync(barrier_done, 0, sizeof(int32_t), current_stream()));
}

inline MegaMoECombineRuntime::Args make_mega_moe_combine_args(
    uint8_t* base, const layout::RoutedMoEBuffer& buffer, const DispatchConfig& config,
    const layout::SymBuffer<>& sym_buffer, const torch::Tensor& y, int rank_idx, int num_tokens) {
    const int hidden = y.size(1), threads = combine_num_threads(num_tokens, hidden);
    return {
        {config.num_topk, false, false}, {dim3(std::max(num_tokens, 1), 1), dim3(threads), 0},
        {base + buffer.combine, nullptr, math::advance_ptr<float>(base, buffer.topk_weights),
         math::advance_ptr<int64_t>(base, buffer.topk_idx), y.data_ptr<at::BFloat16>(),
         num_tokens, hidden, config.nmtpr, config.num_experts, 0, 0, 0,
         sym_buffer, rank_idx, config.num_ranks, reinterpret_cast<layout::RoutedMoESignals*>(base)}};
}

inline void combine_mega_moe(
    uint8_t* base, const layout::RoutedMoEBuffer& buffer, const DispatchConfig& config,
    const layout::SymBuffer<>& sym_buffer, const torch::Tensor& y, int rank_idx, int num_tokens) {
    auto args = make_mega_moe_combine_args(base, buffer, config, sym_buffer, y, rank_idx, num_tokens);
    const auto runtime = jit->compile("ppu_mega_moe_barrier_reduce", MegaMoECombineRuntime::generate(args), compiler_options("ppu_mega_moe_barrier_reduce"));
    reset_done(&args.kernel_params.signals->combine_done);
    MegaMoECombineRuntime::launch(runtime, args);
}

} // namespace deep_gemm::mega
