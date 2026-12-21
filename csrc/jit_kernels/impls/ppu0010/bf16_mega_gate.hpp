#pragma once
#include <torch/python.h>
#include <deep_gemm/layout/mega_gate.cuh>
#include <deep_gemm/common/profiling_interface.cuh>
#include "../../../jit/compiler.hpp"
#include "../../../jit/kernel_runtime.hpp"
#include "../../heuristics/ppu0010/mega_gate.hpp"

namespace deep_gemm {
#if !(HGGCRT_VERSION >= 12080 and defined(DG_JIT_USE_RUNTIME_API))
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgOccupancyMaxActiveBlocksPerMultiprocessor);
#endif

class PPUMegaGateRuntime final : public LaunchRuntime<PPUMegaGateRuntime> {
public:
    struct Args {
        int hidden, aligned_experts, num_topk, num_split_k, block_experts, block_k, stages, warp_k;
        LaunchArgs launch_args;
        mega_gate_layout::KernelArgs kernel_args;
        bool cooperative = false;
        bool persistent = false;
        int block_tokens = 16;
        int warp_n = 16;
        int warp_m = 16;
        mega_gate_layout::ScoreFunc score = mega_gate_layout::kSqrtSoftplusScore;
        bool round_logits_to_bf16 = false;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/ppu0010_bf16_mega_gate.cuh>
static_assert(sizeof(deep_gemm::mega_gate_layout::KernelArgs) == {}, "Mega Gate argument layout mismatch");
extern "C" __global__ __launch_bounds__({})
void ppu0010_bf16_mega_gate(deep_gemm::mega_gate_layout::KernelArgs args) {{
    deep_gemm::ppu_bf16_mega_gate_impl<
        {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {},
        {}, {}, {}, {}, {}, {}, {}, {},
        static_cast<deep_gemm::mega_gate_layout::ScoreFunc>({}), {}
    >(args);
}}
)", sizeof(mega_gate_layout::KernelArgs), args.launch_args.block_dim.x, args.hidden, args.aligned_experts,
            args.num_split_k, args.num_topk, args.block_experts, args.block_k, args.stages, args.warp_k,
            args.block_tokens, args.warp_n, args.warp_m, args.cooperative, args.persistent,
            args.kernel_args.bias != nullptr, args.kernel_args.image_token_mask != nullptr,
            args.kernel_args.mask != nullptr, args.kernel_args.fix_routing_mask != nullptr,
            args.kernel_args.force_random != nullptr, args.kernel_args.routing.num_shared_experts != 0,
            args.kernel_args.routing.to_physical_map != nullptr, args.kernel_args.routing.unmapped_topk_idx != nullptr,
            static_cast<int>(args.score), args.round_logits_to_bf16);
    }

    static int resident_blocks_per_cu(const KernelHandle& kernel, const LaunchArgs& args) {
        // Query the cooperative specialization itself: routing and warp layout
        // can change its register/shared-memory footprint.
        int blocks = 0;
#if HGGCRT_VERSION >= 12080 and defined(DG_JIT_USE_RUNTIME_API)
        DG_HGGC_RUNTIME_CHECK(hggcFuncSetAttribute(
            kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, args.smem_size));
        DG_HGGC_RUNTIME_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks, kernel, args.block_dim.x, args.smem_size));
#else
        DG_HGGC_DRIVER_CHECK(lazy_hgFuncSetAttribute(
            kernel, HG_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, args.smem_size));
        DG_HGGC_DRIVER_CHECK(lazy_hgOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks, kernel, args.block_dim.x, args.smem_size));
#endif
        return blocks;
    }

    static void launch_impl(const KernelHandle& kernel, LaunchConfigHandle config, Args args) {
        LaunchAttrHandle cooperative{};
        if (args.cooperative) {
#if HGGCRT_VERSION >= 12080 and defined(DG_JIT_USE_RUNTIME_API)
            cooperative.id = hggcLaunchAttributeCooperative;
            cooperative.val.cooperative = 1;
#else
            cooperative.id = HG_LAUNCH_ATTRIBUTE_COOPERATIVE;
            cooperative.value.cooperative = 1;
#endif
            config.attrs = &cooperative;
            config.numAttrs = 1;
        }
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.kernel_args));
    }
};

class PPU0015_MegaGatePass1Runtime final : public LaunchRuntime<PPU0015_MegaGatePass1Runtime> {
public:
    struct Args {
        int hidden, experts, num_split_k, block_m, block_n, block_k;
        int warp_m, warp_n, stages;
        LaunchArgs launch_args;
        const void* x;
        const void* weight;
        float* scratch;
        int num_tokens;
    };

    static auto compile_key(const Args& args) {
        return std::make_tuple(
            args.hidden, args.experts, args.num_split_k,
            args.block_m, args.block_n, args.block_k,
            args.warp_m, args.warp_n, args.stages,
            args.launch_args.block_dim.x);
    }

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/ppu0015_bf16_mega_gate_twopass.cuh>
extern "C" __global__ __launch_bounds__({})
void ppu0015_bf16_mega_gate_p1(
    const cutlass::bfloat16_t* __restrict__ x,
    const cutlass::bfloat16_t* __restrict__ weight,
    float* __restrict__ scratch,
    int num_tokens) {{
    deep_gemm::mega_gate_twopass::ppu_bf16_mega_gate_p1_impl<
        {}, {}, {}, {}, {}, {}, {}, {}, {}
    >(x, weight, scratch, num_tokens);
}}
)", args.launch_args.block_dim.x,
            args.hidden, args.experts, args.num_split_k,
            args.block_m, args.block_n, args.block_k,
            args.warp_m, args.warp_n, args.stages);
    }

    static void launch_impl(const KernelHandle& kernel, LaunchConfigHandle config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.x, args.weight, args.scratch, args.num_tokens));
    }
};

class PPU0015_MegaGatePass2Runtime final : public LaunchRuntime<PPU0015_MegaGatePass2Runtime> {
public:
    struct Args {
        int experts, num_split_k, num_topk, warps;
        mega_gate_layout::ScoreFunc score;
        bool has_bias, round_logits_to_bf16, has_mask, has_physical_map, has_unmapped;
        LaunchArgs launch_args;
        const float *scratch, *bias;
        const bool *mask, *force_random;
        mega_gate_layout::RoutingArgs routing;
        int num_tokens;
    };

    static auto compile_key(const Args& args) {
        return std::make_tuple(
            args.experts, args.num_split_k, args.num_topk, args.warps, static_cast<int>(args.score),
            args.has_bias, args.round_logits_to_bf16,
            args.has_mask, args.has_physical_map, args.has_unmapped, args.force_random != nullptr,
            args.launch_args.block_dim.x);
    }

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/epilogue/ppu0010_mega_gate.cuh>
#include <deep_gemm/impls/ppu0015_bf16_mega_gate_twopass.cuh>
static_assert(sizeof(deep_gemm::mega_gate_layout::RoutingArgs) == {}, "Mega Gate routing layout mismatch");
extern "C" __global__ __launch_bounds__({})
void ppu0015_bf16_mega_gate_p2(
    const float* __restrict__ scratch, const float* __restrict__ bias, const bool* __restrict__ mask,
    const bool* __restrict__ force_random, deep_gemm::mega_gate_layout::RoutingArgs routing, int num_tokens) {{
    deep_gemm::mega_gate_twopass::ppu_bf16_mega_gate_p2_impl<
        {}, {}, {}, {}, static_cast<deep_gemm::mega_gate_layout::ScoreFunc>({}), {}, {}, {}, {}, {}, {}
    >(scratch, bias, mask, force_random, routing, num_tokens);
}}
)", sizeof(mega_gate_layout::RoutingArgs), args.launch_args.block_dim.x,
            args.experts, args.num_split_k, args.num_topk, args.warps, static_cast<int>(args.score),
            args.has_bias, args.round_logits_to_bf16,
            args.has_mask, args.has_physical_map, args.has_unmapped, args.force_random != nullptr);
    }

    static void launch_impl(const KernelHandle& kernel, LaunchConfigHandle config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.scratch, args.bias, args.mask,
                                            args.force_random, args.routing, args.num_tokens));
    }
};

inline HgtxRangeGuard profile_mega_gate(
        int tokens, int hidden, int experts, int topk, bool use_shared_as_routed, int num_shared_experts,
        const std::string& scoring_func, bool round_logits_to_bf16, const mega_gate_layout::RoutingArgs& routing,
        const std::optional<torch::Tensor>& bias, const std::optional<torch::Tensor>& image_bias,
        const std::optional<torch::Tensor>& image_token_mask, const std::optional<torch::Tensor>& mask,
        const std::optional<torch::Tensor>& fix_routing_mask, const std::optional<torch::Tensor>& force_random) {
    if (not profiling_enabled())
        return HgtxRangeGuard{};
    DgProfParam params;
    params.set_mega_gate_params(tokens, hidden, experts, topk, use_shared_as_routed, num_shared_experts,
                                routing.routed_scaling_factor, static_cast<int>(routing.rank_idx), current_stream());
    params.add_params("with_bias", bias.has_value());
    params.add_params("with_physical_map", routing.to_physical_map != nullptr);
    params.add_params("with_image_bias", image_bias.has_value());
    params.add_params("with_mask", mask.has_value());
    params.add_params("with_unmapped_topk_idx", routing.unmapped_topk_idx != nullptr);
    params.add_params("scoring_func", scoring_func);
    params.add_params("round_logits_to_bf16", round_logits_to_bf16);
    params.add_params("with_fix_routing_mask", fix_routing_mask.has_value());
    params.add_params("with_force_random", force_random.has_value());
    return show_gemm_ut(params);
}

inline void ppu0010_bf16_mega_gate(const torch::Tensor& x, const torch::Tensor& weight,
        const std::optional<torch::Tensor>& bias, const std::optional<torch::Tensor>& image_bias,
        const std::optional<torch::Tensor>& image_token_mask, const std::optional<torch::Tensor>& mask,
        const std::optional<torch::Tensor>& fix_routing_mask, const std::optional<torch::Tensor>& force_random,
        const mega_gate_layout::RoutingArgs& routing, int tokens, int hidden, int experts, int topk,
        bool use_shared_as_routed, int num_shared_experts, const std::string& scoring_func,
        bool single_producer = false, bool round_logits_to_bf16 = false) {
    using namespace mega_gate_layout;
    DG_HOST_ASSERT(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16u == 0u);
    DG_HOST_ASSERT(reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16u == 0u);
    DG_HOST_ASSERT(get_ppu_arch() == AC_PPU0010 or get_ppu_arch() == AC_PPU0015);
    const ScoreFunc score = scoring_func == "sigmoid" ? kSigmoidScore :
                            scoring_func == "softmax" ? kSoftmaxScore : kSqrtSoftplusScore;
    const KernelArgs kernel_args{
        x.data_ptr(), weight.data_ptr(), bias ? bias->data_ptr<float>() : nullptr,
        image_bias ? image_bias->data_ptr<float>() : nullptr,
        image_token_mask ? image_token_mask->data_ptr<bool>() : nullptr,
        mask ? mask->data_ptr<bool>() : nullptr,
        fix_routing_mask ? fix_routing_mask->data_ptr<bool>() : nullptr,
        force_random ? force_random->data_ptr<bool>() : nullptr,
        routing, nullptr, nullptr, uint32_t(tokens)};
    const int sms = device_runtime->get_num_sms();
    if (get_ppu_arch() == AC_PPU0015) {
        const int physical_sms = device_runtime->get_prop()->multiProcessorCount;
        const auto tp = mega_gate::try_get_ppu0015_twopass_config(
            tokens, hidden, experts, sms, physical_sms, topk, single_producer, kernel_args, score, round_logits_to_bf16);
        if (tp.enabled) {
            auto scratch = torch::empty({int64_t(tokens) * tp.num_split_k * experts},
                                        x.options().dtype(torch::kFloat));
            float* scratch_ptr = scratch.data_ptr<float>();

            PPU0015_MegaGatePass1Runtime::Args p1_args{
                hidden, experts, tp.num_split_k, tp.block_m, tp.block_n, tp.block_k,
                tp.warp_m, tp.warp_n, tp.stages,
                {dim3(tp.p1_grid), dim3(tp.p1_threads), tp.smem_size},
                x.data_ptr(), weight.data_ptr(), scratch_ptr, tokens};
            const int p2_grid = (tokens + tp.p2_warps - 1) / tp.p2_warps;
            PPU0015_MegaGatePass2Runtime::Args p2_args{
                experts, tp.num_split_k, topk, tp.p2_warps, score,
                bias.has_value(), round_logits_to_bf16,
                mask.has_value(), routing.to_physical_map != nullptr, routing.unmapped_topk_idx != nullptr,
                {dim3(p2_grid), dim3(tp.p2_warps * 32), 0},
                scratch_ptr, bias ? bias->data_ptr<float>() : nullptr, mask ? mask->data_ptr<bool>() : nullptr,
                kernel_args.force_random, routing, tokens};

            auto k1 = compiler->build_cached<PPU0015_MegaGatePass1Runtime>("ppu0015_bf16_mega_gate_p1", p1_args);
            auto k2 = compiler->build_cached<PPU0015_MegaGatePass2Runtime>("ppu0015_bf16_mega_gate_p2", p2_args);
            const auto profiling_range = profile_mega_gate(tokens, hidden, experts, topk, use_shared_as_routed,
                num_shared_experts, scoring_func, round_logits_to_bf16, routing, bias, image_bias, image_token_mask,
                mask, fix_routing_mask, force_random);
            PPU0015_MegaGatePass1Runtime::launch(k1, p1_args);
            PPU0015_MegaGatePass2Runtime::launch(k2, p2_args);
            return;
        }
    }
    const auto config = get_ppu_arch() == AC_PPU0010 && !single_producer
        ? mega_gate::get_ppu0010_mega_gate_config(tokens, hidden, experts, sms, topk, kernel_args, score)
        : mega_gate::get_ppu0015_mega_gate_config(tokens, hidden, experts, sms, topk, single_producer,
                                               kernel_args, score, round_logits_to_bf16);
    const auto& [num_sms, m, n, k, wm, wn, stages, smem] = config.gemm;
    const int blocks = (tokens + m - 1) / m;
    const int padded_experts = config.aligned_experts, producers = config.producers;
    const bool cooperative = producers > 1 and device_runtime->get_prop()->cooperativeLaunch;
    const int launch_blocks = blocks * producers;
    PPUMegaGateRuntime::Args args{
        hidden, padded_experts, topk, config.num_split_k, n, k, stages, config.warp_k,
        {dim3(launch_blocks), dim3(config.threads()), std::get<0>(smem)},
        kernel_args};
    args.cooperative = cooperative;
    args.persistent = cooperative and config.num_split_k == 1 and producers > 1;
    args.block_tokens = m;
    args.warp_n = wn;
    args.warp_m = wm;
    args.score = score;
    args.round_logits_to_bf16 = round_logits_to_bf16;
    // Devices or CU budgets that cannot hold a producer group use one CTA per token tile.
    if (producers > 1 and !cooperative) {
        ppu0010_bf16_mega_gate(x, weight, bias, image_bias, image_token_mask, mask, fix_routing_mask, force_random,
                          routing, tokens, hidden, experts, topk, use_shared_as_routed, num_shared_experts, scoring_func, true, round_logits_to_bf16);
        return;
    }
    auto kernel = compiler->build("ppu0010_bf16_mega_gate", PPUMegaGateRuntime::generate(args));
    if (producers > 1) {
        const auto capacity_for_kernel = [&] {
            return PPUMegaGateRuntime::resident_blocks_per_cu(kernel->kernel, args.launch_args) * sms;
        };
        // Grid sync requires every producer to be resident. Respect the caller's
        // CU budget while allowing multiple CTAs per CU when resources permit.
        int capacity = capacity_for_kernel();
        if (!args.persistent and launch_blocks > capacity) {
            args.persistent = true;
            kernel = compiler->build("ppu0010_bf16_mega_gate", PPUMegaGateRuntime::generate(args));
            capacity = capacity_for_kernel();
        }
        if (args.persistent) {
            const int resident_groups = std::min(blocks, capacity / producers);
            if (resident_groups == 0) {
                ppu0010_bf16_mega_gate(x, weight, bias, image_bias, image_token_mask, mask, fix_routing_mask, force_random,
                                  routing, tokens, hidden, experts, topk, use_shared_as_routed, num_shared_experts, scoring_func, true, round_logits_to_bf16);
                return;
            }
            args.launch_args.grid_dim = dim3(resident_groups * producers);
        }
    }
    auto scratch = torch::empty({producers == 1 ? 0 : int64_t(blocks) * m, config.num_split_k, padded_experts},
                                 x.options().dtype(torch::kFloat));
    // Only resident groups need counters. The fused kernel initializes them
    // before a grid barrier, so every call and Graph replay starts safely.
    auto barriers = torch::empty({args.persistent ? int64_t(args.launch_args.grid_dim.x) / producers : 0},
                                 x.options().dtype(torch::kInt));
    args.kernel_args.scratch = scratch.data_ptr<float>();
    args.kernel_args.score_barriers = barriers.data_ptr<int>();
    const auto profiling_range = profile_mega_gate(tokens, hidden, experts, topk, use_shared_as_routed,
        num_shared_experts, scoring_func, round_logits_to_bf16, routing, bias, image_bias, image_token_mask,
        mask, fix_routing_mask, force_random);
    PPUMegaGateRuntime::launch(kernel, args);
}
} // namespace deep_gemm
