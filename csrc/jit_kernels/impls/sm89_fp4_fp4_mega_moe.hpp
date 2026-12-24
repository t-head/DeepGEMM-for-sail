#pragma once

#include <array>
#include <cstdio>
#include <string>
#include "../../utils/layout.hpp"
#include <limits>
#include <string_view>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/scheduler/sm89_mega_moe.cuh>
#include <deep_gemm/epilogue/gated_activation.cuh>
#include "fp4_gemm.hpp"
#include "mega_moe_runtime.hpp"
#include "sm89_fp4_fp4_mega_moe_staged.hpp"
#include "../heuristics/mega_moe.hpp"

namespace deep_gemm::mega {

struct ScatterEpilogueParams {
    decltype(FP4GemmRuntime::EpilogueArgsNoTsm{}.thread) thread{};
    const layout::TokenSrcMetadata* src_info = nullptr;
    const int32_t* masked_m = nullptr;
    uint32_t token_capacity = 0;
};

// Mirror the device epilogue ABI, with an activation-specific parameter tail.
// SwiGLU stays byte-for-byte compatible with the grouped FP4 epilogue.
template <GatedActivation Activation>
struct Linear1EpilogueArguments {
    decltype(FP4GemmRuntime::EpilogueArgsNoTsm{}.thread) thread{};
    const float* ptr_C = nullptr;
    cute::Stride<int64_t, cute::Int<1>, int64_t> stride_C;
    uint8_t* ptr_D = nullptr;
    cute::Stride<int64_t, cute::Int<1>, int64_t> stride_D;
    uint16_t* ptr_SFD = nullptr;
    uint32_t shape_m = 0;
    typename GatedActivationOp<Activation>::Params activation{};
};
static_assert(sizeof(Linear1EpilogueArguments<GatedActivation::SwiGLU>) ==
              sizeof(FP4GemmRuntime::EpilogueArgsSiluAndMulPostQuant));
static_assert(offsetof(Linear1EpilogueArguments<GatedActivation::SwiGLU>, activation) ==
              offsetof(FP4GemmRuntime::EpilogueArgsSiluAndMulPostQuant, swiglu_limit));

static constexpr char kReduceKernelName[] = "sm89_fp4_fp4_mega_moe_reduce";

template <MegaMoEPhaseKind Stage, int Ranks, GatedActivation Activation = GatedActivation::SwiGLU>
class GemmRuntime final : public LaunchRuntime<GemmRuntime<Stage, Ranks, Activation>> {
public:
    static_assert(Stage == MegaMoEPhaseKind::Linear1 || Stage == MegaMoEPhaseKind::Linear2,
                  "unsupported MegaMoE stage");
    static constexpr bool kIsLinear1 = Stage == MegaMoEPhaseKind::Linear1;
    static constexpr int kRanks = Ranks;

    struct LaunchInfo {
        int n, k, block_m, block_n, block_k, warp_m, warp_n, num_groups, num_stages, num_sms;
        int copy_blocks = 0, k_tiles_per_flag = 0, topk = 1;
        bool apply_clamp = false, wide_offsets = false, warp_pipeline = false;
        bool has_linear_beta = true;
        bool fast_math = true;
        Stage1RoutePolicy routes = Stage1RoutePolicy::PerToken;
        bool l2_overlap_prologue = false;
        int l2_pipeline_slots = 0;
    };

    struct Args {
        const char* kernel_name;
        LaunchInfo launch_info;
        LaunchArgs launch_args;
        FP4GemmRuntime::MainLoopArguments mainloop{};
        std::conditional_t<kIsLinear1, Linear1EpilogueArguments<Activation>, ScatterEpilogueParams> epilogue{};
        std::conditional_t<kIsLinear1, sched::MegaMoESchedulerArguments, TileSchedulerArguments> scheduler{};
        layout::MegaMoESignals* signals = nullptr;
        layout::SymBuffer<Ranks> scatter_buffer{};
        MegaMoEReplicaWeights replica_weights{};
        const int64_t* reduce_ids = nullptr;
        const float* reduce_weights = nullptr;
        void* reduce_output = nullptr;
        int tokens = 0, topk = 0;
        bool split_sync = false;
        bool register_quant = false;
    };

    static bool configure_register_quant(Args& a) {
        if constexpr (!kIsLinear1)
            return false;
        auto& info = a.launch_info;
        if (a.split_sync || a.replica_weights.weights)
            return false;

        // No partial N tiles. Two BN64 tiles share one 16-bit scale word.
        if (info.n % 128 != 0 || info.n % info.block_n != 0)
            return false;
        // A complete MXFP4 group requires 64 gate/up columns per warp.
        // For BN64, split the two warps along M instead of N. CTA size is unchanged.
        if (info.block_m == 32 && info.block_n == 64 && info.block_k == 128 &&
            info.warp_m == 32 && info.warp_n == 32 && info.num_stages == 2) {
            info.warp_m = 16;
            info.warp_n = 64;
            return true;
        }
        if (info.block_n != 256 || info.warp_n != 64 || info.num_stages != 3)
            return false;
        if (info.block_k == 64)
            return ((info.block_m == 32 || info.block_m == 64) && info.warp_m == 32) ||
                   (info.block_m == 128 && info.warp_m == 64);
        return info.block_m == 256 && info.block_k == 128 && info.warp_m == 64;
    }

    static bool use_adaptive_rows(const Args& a) {
        const auto& info = a.launch_info;
        if (a.split_sync || a.replica_weights.weights || info.block_n != 256 || info.block_k != 128 ||
            info.warp_m != 64 || info.warp_n != 64 || info.num_stages != 3 || info.n % 256 != 0)
            return false;
        if constexpr (kIsLinear1)
            return !info.warp_pipeline && info.block_m == 256;
        // make_linear2_args halves BM for the warp-specialized scatter pipeline.
        return info.warp_pipeline && info.block_m == 128;
    }

    static std::string generate_impl(const Args& a) {
        const auto& info = a.launch_info;
        mega::ReduceConfig reduce;
        if constexpr (!kIsLinear1)
            reduce = mega::select_reduce_config(
                a.tokens, info.n, static_cast<int>(a.launch_args.block_dim.x), info.num_sms);
        const auto l2_extra_targs = kIsLinear1 ? std::string{} :
            fmt::format(", {}, {}", info.l2_overlap_prologue, info.l2_pipeline_slots);
        const auto kernel_args = kIsLinear1 ? std::string{"Kernel"} :
            fmt::format("Kernel, {}, {}, {}, {}, {}, {}, {}", Ranks, a.topk, info.n, info.num_groups,
                        reduce.column_splits, reduce.group_threads, is_bf16x8_aligned(a.reduce_output));
        return fmt::format(R"(
#define DG_MEGAMOE_OWNER_MODE {}
#define DG_MEGAMOE_SPLIT_SYNC {}
#define DG_MEGAMOE_L1_REGISTER_QUANT {}
#include <deep_gemm/impls/sm89_fp4_fp4_mega_moe.cuh>
using Builder = deep_gemm::MegaMoEMxfp4Kernel<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, deep_gemm::GatedActivation::{}, {}, {}, {}, static_cast<deep_gemm::Stage1RoutePolicy>({}), {}{}>;
using Kernel = Builder::Kernel;
static_assert(Kernel::SharedStorageSize == {}, "MegaMoE shared storage size differs from host");
static_assert(sizeof(Kernel::MainloopArguments) == {}, "MegaMoE mainloop size differs from host");
static_assert(sizeof(Kernel::EpilogueParams) == {}, "MegaMoE epilogue size differs from host");
static_assert(sizeof(Kernel::SchedulerParams) == {}, "MegaMoE scheduler size differs from host");
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_gemm::{}<{}>);
}}
)", static_cast<int>(!kIsLinear1), static_cast<int>(a.split_sync), static_cast<int>(a.register_quant),
            info.n, info.k, info.block_m, info.block_n, info.block_k, info.warp_m, info.warp_n, info.num_groups, info.num_stages,
            Ranks, kIsLinear1 ? "deep_gemm::MegaMoEPhaseKind::Linear1" : "deep_gemm::MegaMoEPhaseKind::Linear2",
            info.copy_blocks, info.k_tiles_per_flag, info.topk,
            info.apply_clamp, info.wide_offsets, info.warp_pipeline,
            Activation == GatedActivation::SiTU ? "SiTU" :
            Activation == GatedActivation::SwiGLUStep ? "SwiGLUStep" :
            Activation == GatedActivation::SwiGLUOAI ? "SwiGLUOAI" : "SwiGLU", info.has_linear_beta, info.fast_math,
            a.replica_weights.weights != nullptr, static_cast<int>(info.routes), use_adaptive_rows(a),
            l2_extra_targs,
            a.launch_args.smem_size, sizeof(a.mainloop), sizeof(a.epilogue), sizeof(a.scheduler),
            a.kernel_name, kernel_args);
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args a) {
        if constexpr (kIsLinear1) {
            DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, a.mainloop, a.epilogue, a.scheduler,
                                                a.signals, a.replica_weights));
        } else {
            MegaMoEReduceParams reduce{a.reduce_ids, a.reduce_weights, a.reduce_output, a.tokens};
            if (a.split_sync && std::string_view(a.kernel_name) == kReduceKernelName) {
                DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, a.scatter_buffer, a.epilogue.token_capacity,
                                                    a.signals, reduce));
            } else {
                DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, a.mainloop, a.epilogue, a.scheduler,
                                                    a.signals, a.scatter_buffer, reduce, a.replica_weights));
            }
        }
    }
};

static FP4GemmRuntime::MainLoopArguments make_mainloop_arguments(int m, int n, int k, int sfa_m,
                        uint8_t* lhs, uint16_t* lhs_scales,
                        const torch::Tensor& rhs, const torch::Tensor& rhs_scales) {
    using S = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using SF = cute::Stride<cute::Int<1>, int64_t, int64_t>;
    return {
        cute::make_shape(m, n, k), lhs,
        cutlass::make_cute_packed_stride(S{}, cute::make_shape(m, k, 1)),
        rhs.data_ptr<uint8_t>(), cutlass::make_cute_packed_stride(S{}, cute::make_shape(n, k, 1)),
        lhs_scales,
        cutlass::make_cute_packed_stride(SF{}, cute::make_shape(sfa_m, ceil_div(k, 32), 1)),
        rhs_scales.data_ptr<uint16_t>(),
        cutlass::make_cute_packed_stride(SF{}, cute::make_shape(n, ceil_div(k, 32), 1))};
}

template <typename Runtime>
static void launch_gemm(typename Runtime::Args& args, int expected_m) {
    const auto& info = args.launch_info;
    const auto name = args.kernel_name;
    const auto runtime = compiler->build(name, Runtime::generate(args));
    if (!Runtime::kIsLinear1 && std::string_view(name) == kReduceKernelName) {
        args.launch_args.smem_size = 0;
    }
    const int blocks = get_kernel_occupancy(runtime, args.launch_args.block_dim.x, args.launch_args.smem_size);
    args.launch_args.grid_dim.x = info.num_sms * blocks;
    if constexpr (Runtime::kIsLinear1) {
        if (args.split_sync)
            launch_dispatch_prepare<false>({
                info.k * 2, info.n / 2, info.block_m, info.num_groups, Runtime::kRanks,
                info.topk, info.routes, args.launch_args, args.scheduler,
                args.launch_args.grid_dim.x - info.copy_blocks});
    }
    const MegaMoEGemmProfile profile{
        "fp4", info.num_groups, cute::get<0>(args.mainloop.problem_shape), info.n, info.k, expected_m,
        {info.num_sms, info.block_m, info.block_n, info.block_k, info.warp_m, info.warp_n,
         info.num_stages, args.launch_args.smem_size}};
    launch_profiled<Runtime>(runtime, args, profile);
    log_gemm(runtime, name, args.launch_args, profile, blocks);
}

template <int Ranks, GatedActivation Activation>
static auto make_linear1_args(
    const torch::Tensor& l1_weights, const torch::Tensor& l1_weights_sf,
    const MegaMoEReplicaWeights& replicas, int num_experts_per_rank,
    uint8_t* l2_acts, uint16_t* l2_acts_sf, int compact_m, int num_topk,
    const sched::MegaMoESchedulerArguments& scheduler, layout::MegaMoESignals* signals,
    const typename GatedActivationOp<Activation>::Params& activation_params,
    const MegaMoEL1Config& config, bool fast_math, Stage1RoutePolicy routes) {
    using Runtime = GemmRuntime<MegaMoEPhaseKind::Linear1, Ranks, Activation>;
    bool apply_clamp = false;
    bool has_linear_beta = true;
    if constexpr (Activation == GatedActivation::SiTU)
        has_linear_beta = activation_params.linear_beta > 0.0f;
    if constexpr (Activation == GatedActivation::SwiGLUOAI)
        apply_clamp = std::isfinite(activation_params.limit);
    else if constexpr (Activation != GatedActivation::SiTU)
        apply_clamp = std::isfinite(activation_params);
    DG_HOST_ASSERT(config.num_sms > config.copy_blocks &&
                   config.num_sms <= device_runtime->get_prop()->multiProcessorCount);
    const int n = l1_weights.size(1), k = l1_weights.size(2);
    const int m = scheduler.shape_m;
    using S = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    return typename Runtime::Args{
        .kernel_name = "sm89_fp4_fp4_mega_moe_l1",
        .launch_info = {.n = n, .k = k, .block_m = config.block_m, .block_n = config.block_n, .block_k = config.block_k,
                        .warp_m = config.warp_m, .warp_n = config.warp_n, .num_groups = num_experts_per_rank, .num_stages = config.num_stages,
                        .num_sms = config.num_sms,
                        .copy_blocks = config.copy_blocks, .k_tiles_per_flag = config.k_tiles_per_flag,
                        .topk = num_topk,
                        .apply_clamp = apply_clamp, .has_linear_beta = has_linear_beta, .fast_math = fast_math,
                        .routes = routes},
        .launch_args = {dim3(1), dim3((config.block_m / config.warp_m) * (config.block_n / config.warp_n) * 32), config.smem_size},
        .mainloop = make_mainloop_arguments(m, n, k, compact_m,
            scheduler.local_data_buf, scheduler.local_sfa_buf, l1_weights, l1_weights_sf),
        .epilogue = {
            .stride_C = cutlass::make_cute_packed_stride(S{}, cute::make_shape(m, 0, 1)),
            .ptr_D = l2_acts,
            .stride_D = cutlass::make_cute_packed_stride(S{}, cute::make_shape(m, n, 1)),
            .ptr_SFD = l2_acts_sf, .shape_m = static_cast<uint32_t>(compact_m),
            .activation = activation_params},
        .scheduler = scheduler, .signals = signals,
        .replica_weights = replicas};
}

template <int Ranks>
static void launch_linear1(
    GatedActivation activation, float activation_clamp, float situ_beta, float situ_linear_beta, float activation_alpha,
    const torch::Tensor& l1_weights, const torch::Tensor& l1_weights_sf,
    const MegaMoEReplicaWeights& replicas, int num_experts_per_rank,
    uint8_t* l2_acts, uint16_t* l2_acts_sf, int compact_m, int num_topk,
    const sched::MegaMoESchedulerArguments& scheduler, layout::MegaMoESignals* signals,
    const MegaMoEL1Config& config, bool fast_math, int expected_m, bool split_sync) {
    auto launch = [&](auto activation_tag) {
        constexpr auto kind = decltype(activation_tag)::value;
        using Runtime = GemmRuntime<MegaMoEPhaseKind::Linear1, Ranks, kind>;
        typename GatedActivationOp<kind>::Params activation_params;
        if constexpr (kind == GatedActivation::SiTU)
            activation_params = {situ_beta, situ_linear_beta};
        else if constexpr (kind == GatedActivation::SwiGLUOAI)
            activation_params = {activation_clamp, activation_alpha};
        else
            activation_params = activation_clamp;

        constexpr int vector_bytes = kFp4PackedBytesPerScale * FusedSfaPartitionLayout::kScaleBlocksPerVector;
        const auto routes = select_stage1_routes(scheduler.num_source_tokens, Ranks, num_topk,
                                                 l1_weights.size(2) / vector_bytes, config, true);
        auto args = make_linear1_args<Ranks, kind>(l1_weights, l1_weights_sf, replicas, num_experts_per_rank, l2_acts, l2_acts_sf,
                                                   compact_m, num_topk, scheduler, signals, activation_params, config, fast_math, routes);
        args.split_sync = split_sync;
        args.register_quant = Runtime::configure_register_quant(args);
        launch_gemm<Runtime>(args, expected_m);
    };

    if (activation == GatedActivation::SiTU)
        launch(std::integral_constant<GatedActivation, GatedActivation::SiTU>{});
    else if (activation == GatedActivation::SwiGLUStep)
        launch(std::integral_constant<GatedActivation, GatedActivation::SwiGLUStep>{});
    else if (activation == GatedActivation::SwiGLUOAI)
        launch(std::integral_constant<GatedActivation, GatedActivation::SwiGLUOAI>{});
    else
        launch(std::integral_constant<GatedActivation, GatedActivation::SwiGLU>{});
}

template <int Ranks>
static auto make_linear2_args(
    uint8_t* l2_acts, uint16_t* l2_acts_sf, int m,
    const torch::Tensor& l2_weights, const torch::Tensor& l2_weights_sf,
    const MegaMoEReplicaWeights& replicas, int num_experts_per_rank,
    int32_t* masked_m, const layout::TokenSrcMetadata* src_info, const layout::SymBuffer<Ranks>& scatter_buffer,
    layout::MegaMoESignals* signals, int num_max_tokens_per_rank, bool wide_offsets, MegaMoEL2Config config,
    int expected_m = 0) {
    using Runtime = GemmRuntime<MegaMoEPhaseKind::Linear2, Ranks>;
    const int n = l2_weights.size(1), k = l2_weights.size(2);
    const bool use_l2_pipeline = n == 5120 && k == 1152 && num_experts_per_rank >= 24;
    const bool small_wp = use_l2_pipeline &&
        config.block_m == 64 && config.block_n == 256 && config.block_k == 64 &&
        config.warp_m == 32 && config.warp_n == 64 && config.num_stages == 4;
    const bool big_wp = config.block_m == 256 && config.block_n == 256;
    const bool warp_pipeline = small_wp || big_wp;
    int l2_pipeline_slots = 0;
    if (small_wp) {
        l2_pipeline_slots = 2;
        config.smem_size = std::get<0>(deep_gemm_fp4_common::get_smem_config_fp4(
            config.num_stages, config.block_m, config.block_n, config.warp_m,
            config.warp_n, config.block_k, n, false, false)) + l2_pipeline_slots * 32 * 256 * 2;
    } else if (big_wp) {
        config.block_m = 128;
        l2_pipeline_slots = (use_l2_pipeline && expected_m > 0 && expected_m <= 300) ? 4 : 3;
        config.smem_size = std::get<0>(deep_gemm_fp4_common::get_smem_config_fp4(
            config.num_stages, config.block_m, config.block_n, config.warp_m,
            config.warp_n, config.block_k, n, false, false)) + l2_pipeline_slots * 32 * 256 * 2;
    }
    const bool l2_overlap_prologue = use_l2_pipeline && warp_pipeline &&
        (ceil_div(k, config.block_k) > config.num_stages);
    return typename Runtime::Args{
        .kernel_name = "sm89_fp4_fp4_mega_moe_l2",
        .launch_info = {.n = n, .k = k, .block_m = config.block_m, .block_n = config.block_n, .block_k = config.block_k,
                        .warp_m = config.warp_m, .warp_n = config.warp_n, .num_groups = num_experts_per_rank, .num_stages = config.num_stages,
                        .num_sms = config.num_sms,
                        .wide_offsets = wide_offsets,
                        .warp_pipeline = warp_pipeline,
                        .l2_overlap_prologue = l2_overlap_prologue,
                        .l2_pipeline_slots = l2_pipeline_slots},
        .launch_args = {dim3(1), dim3(warp_pipeline ? scatter_pipeline::kCtaThreads :
            (config.block_m / config.warp_m) * (config.block_n / config.warp_n) * 32), config.smem_size},
        .mainloop = make_mainloop_arguments(m, n, k, m, l2_acts, l2_acts_sf, l2_weights, l2_weights_sf),
        .epilogue = {.src_info = src_info, .masked_m = masked_m,
                     .token_capacity = static_cast<uint32_t>(num_max_tokens_per_rank)},
        .scheduler = TileSchedulerArguments(m, masked_m), .signals = signals,
        .scatter_buffer = scatter_buffer, .replica_weights = replicas};
}

template <int Ranks, bool SharedSeed>
struct Fp4DecodeRuntime final : LaunchRuntime<Fp4DecodeRuntime<Ranks, SharedSeed>> {
    struct Args {
        const char* kernel_name;
        LaunchArgs launch_args;
        typename GemmRuntime<MegaMoEPhaseKind::Linear1, Ranks>::Args up;
        typename GemmRuntime<MegaMoEPhaseKind::Linear2, Ranks>::Args down;
        const void* shared_output = nullptr;
    };

    static std::string generate_impl(const Args& a) {
        const auto& t = a.up.launch_info;
        const auto& d = a.down.launch_info;
        const auto r = select_reduce_config(a.down.tokens, d.n,
                                            a.launch_args.block_dim.x, t.num_sms);
        const bool up_register_quant = get_env<int>("DG_MEGAMOE_FP4_DECODE_REG_QUANT", 1) != 0 &&
            t.n % 128 == 0 && t.n % t.block_n == 0 &&
            t.block_n == 256 && t.warp_n == 64 && t.block_k == 64;
        return fmt::format(R"(
#define DG_MEGAMOE_OWNER_MODE 1
#define DG_MEGAMOE_FP4_DECODE 1
#include <deep_gemm/impls/sm89_fp4_mega_moe_decode.cuh>
static void __instantiate_kernel() {{
    auto ptr = &deep_gemm::sm89_fp4_mega_moe_decode<{}, {}, {}, {}, {}, {}, {},
        {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {},
        {}, {}, {}, static_cast<deep_gemm::Stage1RoutePolicy>({}), {}, {}>;
}}
)", t.n, t.k, d.n, d.k, t.num_groups, Ranks, t.topk,
            t.block_m, t.block_n, t.block_k, t.warp_m, t.warp_n, t.num_stages,
            t.copy_blocks, t.k_tiles_per_flag, a.launch_args.smem_size, r.column_splits, r.group_threads,
            d.block_n, d.warp_n, d.num_stages, static_cast<int>(t.routes),
            SharedSeed ? "true" : "false", up_register_quant ? "true" : "false");
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, const Args& a) {
        const auto& d = a.down;
        MegaMoEReduceParams reduce{d.reduce_ids, d.reduce_weights, d.reduce_output, d.tokens};
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, a.up.mainloop, a.up.epilogue, a.up.scheduler,
                                           d.mainloop, d.epilogue, d.signals, d.scatter_buffer, reduce,
                                           a.shared_output));
    }
};

static inline std::string& fp4_decode_status() {
    static std::string status = "not launched";
    return status;
}

static void sm89_fp4_fp4_mega_moe(
    const torch::Tensor& y,
    const torch::Tensor& l1_weights, const torch::Tensor& l2_weights,
    const torch::Tensor& l1_weights_sf, const torch::Tensor& l2_weights_sf,
    const MegaMoEReplicaWeights& l1_replicas, const MegaMoEReplicaWeights& l2_replicas,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    uint8_t* base, const layout::MegaMoEBuffer& mega_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs,
    int rank_idx, int num_max_tokens_per_rank,
    int num_experts_per_rank, int num_tokens, int num_topk, int hidden, int intermediate_hidden,
    float activation_clamp, int expected_m, GatedActivation activation,
    float situ_beta, float situ_linear_beta, float activation_alpha, bool fast_math,
    const torch::Tensor* shared_output,
    const unsigned long long* staged_peer_bases, uint8_t* staged_scratch,
    const void* staged_shared_ptr) {
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_sms = device_runtime->get_num_sms();
    const bool prefer_non_staged = get_env<int>("DG_MEGAMOE_FP4_PREFER_STAGED", 1) == 0;
    const bool mega_moe_staged_requested = !prefer_non_staged && mega_moe_staged_env_enabled();
    if (mega_moe_staged_requested) {
        std::string fallback_reason = mega_moe_staged_support_reason(
            num_ranks, num_experts_per_rank, num_topk, hidden, intermediate_hidden,
            num_max_tokens_per_rank, num_sms);
        if (fallback_reason.empty() && (l1_replicas.weights != nullptr || l2_replicas.weights != nullptr))
            fallback_reason = "separate replica weights are not supported";
        if (fallback_reason.empty() && activation != GatedActivation::SwiGLU)
            fallback_reason = "only swiglu activation is supported";
        if (fallback_reason.empty())
            fallback_reason = mega_moe_staged_schedule_reason(
                num_tokens, num_experts_per_rank, num_topk, num_ranks);
        if (fallback_reason.empty() &&
            (staged_peer_bases == nullptr || staged_scratch == nullptr))
            fallback_reason = "staged workspace tensors were not provided";
        if (fallback_reason.empty() &&
            (l1_weights_sf.scalar_type() != torch::kUInt16 || l1_weights_sf.dim() != 3 ||
             l2_weights_sf.scalar_type() != torch::kUInt16 || l2_weights_sf.dim() != 3))
            fallback_reason = "requires preprocessed packed weight scales";
        if (fallback_reason.empty()) {
            const float clamp_val = std::isfinite(activation_clamp) ? activation_clamp : -1.0f;
            launch_mega_moe_staged(
                base, mega_buffer, l1_weights, l1_weights_sf, l2_weights, l2_weights_sf,
                cumulative_local_expert_recv_stats, y.data_ptr(),
                num_tokens, num_ranks, rank_idx, num_experts_per_rank, num_topk,
                hidden, intermediate_hidden, num_max_tokens_per_rank,
                staged_peer_bases, staged_scratch,
                staged_shared_ptr, num_sms, clamp_val);
            return;
        }
        if (staged_shared_ptr != nullptr)
            DG_HOST_UNREACHABLE("shared_out fusion requires the supported staged MegaMoE path: " + fallback_reason);
        static bool fallback_logged = false;
        if (!fallback_logged) {
            fallback_logged = true;
            fprintf(stderr, "[deep_gemm] MegaMoE staged fallback: %s\n", fallback_reason.c_str());
        }
    }
    const auto& phase_cfg = mega_moe_phase_state();
    const int phase = phase_cfg.phase;
    const int full_sms = (phase == 4 || phase == 7 || phase == 8)
        ? device_runtime->get_prop()->multiProcessorCount : num_sms;
    auto config = get_mega_moe_config(num_ranks, num_experts_per_rank, num_max_tokens_per_rank,
                                      hidden, intermediate_hidden, expected_m, full_sms,
                                      num_tokens, num_topk, activation);
    MegaMoEL2Config l2_config = config.l2;
    if (phase == 8) {
        // Phase state follows the host thread, not the current device.
        TORCH_CHECK(phase_cfg.l2_sms > 0 && phase_cfg.l2_sms <= full_sms,
                    "Invalid L2 SM budget ", phase_cfg.l2_sms, " for launch device with ", full_sms, " SMs");
        l2_config.num_sms = phase_cfg.l2_sms;
    }
    const bool split_sync = get_env<int>("DG_MEGAMOE_SPLIT_SYNC", 0) != 0;
    const bool l2_split_sync = (phase == 4 || phase == 8) || split_sync;
    const bool wide_offsets = int64_t(num_topk) * num_max_tokens_per_rank * l2_weights.size(1) > UINT32_MAX;
    const int decode_bm = fp4_decode_bm(num_experts_per_rank, num_topk, num_tokens, prefer_non_staged);
    std::string fallback;
    if (!prefer_non_staged && !get_env<int>("DG_MEGAMOE_FP4_DECODE", 0))
        fallback = "DG_MEGAMOE_FP4_DECODE is disabled";
    else if (!supports_fp4_decode_ranks(num_ranks))
        fallback = "rank count is not 8/32 or EP64 decode is not enabled";
    else if (split_sync)
        fallback = "DG_MEGAMOE_SPLIT_SYNC is enabled";
    else if (phase != 0)
        fallback = "split execution requires the two-stage path";
    else if (wide_offsets)
        fallback = "offsets require wide addressing";
    else if (num_tokens < 0 || num_tokens > num_max_tokens_per_rank)
        fallback = "token count exceeds workspace capacity";
    else if (num_max_tokens_per_rank < layout::kTokenAlignment)
        fallback = "token capacity is not aligned";
    else if (!supports_fp4_decode_base(config, hidden, intermediate_hidden, num_experts_per_rank, num_topk, num_tokens))
        fallback = "geometry or tile is unsupported";
    else if (!fp4_decode_ep64_avg_m_supported(num_ranks, num_experts_per_rank, num_topk, num_tokens)) {
        const int expected_m = fp4_decode_expected_m_per_expert(num_tokens, num_topk, num_experts_per_rank);
        fallback = "EP64 expected_m_per_expert (" + std::to_string(expected_m) +
                   ") exceeds EP64 decode threshold (" +
                   std::to_string(get_fp4_decode_ep64_max_avg_m()) + ")";
    }
    else if (!prefer_non_staged && !supports_fp4_decode(config, hidden, intermediate_hidden, num_experts_per_rank, num_topk, num_tokens)) {
        const int expected_m = fp4_decode_expected_m_per_expert(num_tokens, num_topk, num_experts_per_rank);
        const int max_avg_m = get_fp4_decode_max_avg_m();
        fallback = "expected_m_per_expert (" + std::to_string(expected_m) +
                   ") exceeds bm<=64 decode threshold (" + std::to_string(max_avg_m) + ")";
    }
    else if (activation != GatedActivation::SwiGLU)
        fallback = "activation is not SwiGLU";
    else if (!std::isfinite(activation_clamp))
        fallback = "activation clamp is not finite";
    else if (!fast_math)
        fallback = "fast_math is disabled";
    else if (l1_replicas.weights || l2_replicas.weights)
        fallback = "separate replica weights are not supported";
    else if (!is_bf16x8_aligned(y.data_ptr()))
        fallback = "output is not 16-byte aligned";
    else if (shared_output != nullptr && !is_bf16x8_aligned(shared_output->data_ptr()))
        fallback = "shared output is not 16-byte aligned";
    else if (!mega_buffer.fits_decode_metadata(decode_bm))
        fallback = "decode completion metadata does not fit the block table";
    const bool decode = fallback.empty();
    fp4_decode_status() = decode ? "hit" : ("fallback: " + fallback);
    Stage1RoutePolicy routes = Stage1RoutePolicy::PerToken;
    if (decode) {
        std::tie(config, routes) = get_fp4_decode_config(
            config, l1_weights.size(2), num_experts_per_rank, num_topk, num_tokens, prefer_non_staged);
        l2_config = config.l2;
    }
    const auto& l1_config = config.l1;

    auto scheduler = make_mega_moe_scheduler<uint16_t>(mega_buffer, base, num_ranks * num_max_tokens_per_rank);
    auto* masked_m = scheduler.grouped_layout;
    scheduler.sym_buffer = layout::SymBuffer<>(sym_buffer_ptrs, rank_idx);
    scheduler.num_copy_blocks = l1_config.copy_blocks;
    scheduler.num_source_tokens = num_tokens;
    scheduler.cumulative_local_expert_recv_stats = cumulative_local_expert_recv_stats
        ? cumulative_local_expert_recv_stats->data_ptr<int32_t>() : nullptr;
    auto* signals = reinterpret_cast<layout::MegaMoESignals*>(base);
    auto* l2_acts = mega_buffer.l2_acts.data(base);
    auto* l2_acts_sf = mega_buffer.l2_acts_sf.data<uint16_t>(base);
    const int compact_m = static_cast<int>(mega_buffer.compact);
    for_ranks(num_ranks, [&](auto r) {
        constexpr int Ranks = decltype(r)::value;
        using Linear2Runtime = GemmRuntime<MegaMoEPhaseKind::Linear2, Ranks>;
        auto scatter_buffer = layout::SymBuffer<Ranks>(sym_buffer_ptrs, rank_idx);
        scatter_buffer.base += mega_buffer.scatter_storage.offset;
        auto l2_args = make_linear2_args<Ranks>(
            l2_acts, l2_acts_sf, compact_m, l2_weights, l2_weights_sf, l2_replicas, num_experts_per_rank,
            masked_m, scheduler.src_info, scatter_buffer, signals, num_max_tokens_per_rank, wide_offsets, l2_config,
            expected_m);
        l2_args.reduce_ids = mega_buffer.topk_idx.data<int64_t>(base);
        l2_args.reduce_weights = mega_buffer.topk_weights.data<float>(base);
        l2_args.reduce_output = y.data_ptr();
        l2_args.tokens = num_tokens;
        l2_args.topk = num_topk;
        l2_args.split_sync = l2_split_sync;

        if (phase == 4) {
            l2_args.launch_info.num_sms = full_sms;
            l2_args.kernel_name = kReduceKernelName;
            launch_gemm<Linear2Runtime>(l2_args, expected_m);
            return;
        }
        if (phase == 8) {
            launch_gemm<Linear2Runtime>(l2_args, expected_m);
            launch_scatter_sync(num_ranks, signals);
            return;
        }

        if constexpr (Ranks == 8 || Ranks == 32 || Ranks == 64) {
            if (decode) {
                auto up = make_linear1_args<Ranks, GatedActivation::SwiGLU>(
                    l1_weights, l1_weights_sf, l1_replicas, num_experts_per_rank, l2_acts, l2_acts_sf,
                    compact_m, num_topk, scheduler, signals, activation_clamp, l1_config, fast_math, routes);
                // launch_mega_moe_kernel multiplies this base grid by measured occupancy.
                up.launch_args.grid_dim.x = l1_config.num_sms;
                const MegaMoEGemmProfile profile{"fp4", num_experts_per_rank, static_cast<int>(scheduler.shape_m),
                                                  up.launch_info.n, up.launch_info.k, expected_m, l1_config};
                const void* shared_ptr = shared_output != nullptr ? shared_output->data_ptr() : nullptr;
                auto launch_decode = [&](auto seed_tag) {
                    constexpr bool kSeed = decltype(seed_tag)::value;
                    launch_mega_moe_kernel<Fp4DecodeRuntime<Ranks, kSeed>, false, -1>(
                        {"sm89_fp4_mega_moe_decode", up.launch_args, up, l2_args, shared_ptr}, profile);
                };
                if (shared_ptr != nullptr)
                    launch_decode(std::true_type{});
                else
                    launch_decode(std::false_type{});
                return;
            }
        }
        launch_linear1<Ranks>(activation, activation_clamp, situ_beta, situ_linear_beta, activation_alpha,
                              l1_weights, l1_weights_sf, l1_replicas, num_experts_per_rank,
                              l2_acts, l2_acts_sf, compact_m, num_topk, scheduler, signals, l1_config, fast_math, expected_m, split_sync);
        if (phase == 7)
            return;
        if (l2_split_sync) {
            launch_gemm<Linear2Runtime>(l2_args, expected_m);
            launch_scatter_sync(num_ranks, signals);
            l2_args.launch_info.num_sms = full_sms;
            l2_args.kernel_name = kReduceKernelName;
        }
        launch_gemm<Linear2Runtime>(l2_args, expected_m);
    });
}

}  // namespace deep_gemm::mega
