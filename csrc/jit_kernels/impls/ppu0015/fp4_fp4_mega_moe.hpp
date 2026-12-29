#pragma once

#include <array>
#include "../../../utils/layout.hpp"
#include <limits>
#include <string_view>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/scheduler/ppu0015_mega_moe.cuh>
#include <deep_gemm/epilogue/gated_activation.cuh>
#include "fp4_gemm.hpp"
#include "../ppu0010/mega_moe_runtime.hpp"
#include "../../heuristics/ppu0010/mega_moe.hpp"

namespace deep_gemm::mega {

struct ScatterEpilogueParams {
    decltype(PPU0015_FP4GemmRuntime::EpilogueArgsNoTsm{}.thread) thread{};
    const layout::TokenSrcMetadata* src_info = nullptr;
    const int32_t* masked_m = nullptr;
    uint32_t token_capacity = 0;
};

// Mirror the device epilogue ABI, with an activation-specific parameter tail.
// SwiGLU stays byte-for-byte compatible with the grouped FP4 epilogue.
template <GatedActivation Activation>
struct Linear1EpilogueArguments {
    decltype(PPU0015_FP4GemmRuntime::EpilogueArgsNoTsm{}.thread) thread{};
    const float* ptr_C = nullptr;
    cute::Stride<int64_t, cute::Int<1>, int64_t> stride_C;
    uint8_t* ptr_D = nullptr;
    cute::Stride<int64_t, cute::Int<1>, int64_t> stride_D;
    uint16_t* ptr_SFD = nullptr;
    uint32_t shape_m = 0;
    typename GatedActivationOp<Activation>::Params activation{};
};
static_assert(sizeof(Linear1EpilogueArguments<GatedActivation::SwiGLU>) ==
              sizeof(PPU0015_FP4GemmRuntime::EpilogueArgsSiluAndMulPostQuant));
static_assert(offsetof(Linear1EpilogueArguments<GatedActivation::SwiGLU>, activation) ==
              offsetof(PPU0015_FP4GemmRuntime::EpilogueArgsSiluAndMulPostQuant, swiglu_limit));

static constexpr char kReduceKernelName[] = "ppu0015_fp4_fp4_mega_moe_reduce";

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
    };

    struct Args {
        const char* kernel_name;
        LaunchInfo launch_info;
        LaunchArgs launch_args;
        PPU0015_FP4GemmRuntime::MainLoopArguments mainloop{};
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

        // One warp owns 64 gate/up columns. Two MXFP4 groups share a scale word.
        if (info.n % 128 != 0 || info.block_n % 64 != 0 || info.n % info.block_n != 0)
            return false;
        // For a single group, move the two N warps to M without changing the CTA size.
        if (info.block_n == 64 && info.warp_n == 32 && info.warp_m % 32 == 0) {
            info.warp_m /= 2;
            info.warp_n = 64;
        }
        return info.warp_n == 64 && info.warp_m % 16 == 0 && info.block_m % info.warp_m == 0;
    }

    static bool use_l1_prefetch(const Args& a) {
        const auto& info = a.launch_info;
        // Register quantization leaves operand slot zero intact across the epilogue.
        return a.register_quant && get_env<int>("DG_MEGAMOE_L1_PREFETCH_ONE", 1) != 0 &&
               info.block_m >= 128 && info.num_stages == 3 && info.k_tiles_per_flag > 0 &&
               info.k > info.block_k &&
               FusedSfaPartitionLayout::first_k_tile(ceil_div(info.k, 32), info.block_k, 1) >= 1;
    }

    static bool merge_l1_copy_stripes(const LaunchInfo& info) {
        // K and block_k are packed bytes. Merge a partial second stripe only for full bulk waves.
        constexpr int wave_bytes = 32 * sizeof(int4);
        const int stripe_bytes = info.k_tiles_per_flag * info.block_k;
        return stripe_bytes >= 3 * wave_bytes && info.k > stripe_bytes && info.k < 2 * stripe_bytes &&
               info.k % wave_bytes == 0 && info.k % info.block_k == 0;
    }

    static bool use_adaptive_rows(const Args& a) {
        const auto& info = a.launch_info;
        if (a.split_sync || a.replica_weights.weights || info.warp_pipeline)
            return false;

        return info.block_m == 256 && info.block_n == 256 &&
               info.block_k == 128 && info.num_stages == 3 &&
               info.warp_m == 64 && info.warp_n == 64 &&
               info.n % info.block_n == 0;
    }

    static std::string generate_impl(const Args& a) {
        const auto& info = a.launch_info;
        const bool prefetch = use_l1_prefetch(a);
        const bool merge = prefetch && merge_l1_copy_stripes(info);
        const int k_tiles_per_flag = merge ? info.k / info.block_k : info.k_tiles_per_flag;
        // Keep the smaller load window on the wide tile without splitting the merged stripe.
        const bool wide_tile = info.block_m == 128 && info.block_n == 512 && info.block_k == 128;
        const int copy_load_budget = merge && !wide_tile ? 40 : 16;
        mega::ReduceConfig reduce;
        if constexpr (!kIsLinear1)
            reduce = mega::select_reduce_config(
                a.tokens, info.n, static_cast<int>(a.launch_args.block_dim.x), info.num_sms);
        const auto kernel_args = kIsLinear1 ? std::string{"Kernel"} :
            fmt::format("Kernel, {}, {}, {}, {}, {}, {}, {}", Ranks, a.topk, info.n, info.num_groups,
                        reduce.column_splits, reduce.group_threads, is_bf16x8_aligned(a.reduce_output));
        return fmt::format(R"(
#define DG_MEGAMOE_OWNER_MODE {}
#define DG_MEGAMOE_SPLIT_SYNC {}
#define DG_MEGAMOE_L1_REGISTER_QUANT {}
#define DG_MEGAMOE_L1_PREFETCH_ONE {}
#include <deep_gemm/impls/ppu0015_fp4_fp4_mega_moe.cuh>
using Builder = deep_gemm::MegaMoEMxfp4Kernel<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, deep_gemm::GatedActivation::{}, {}, {}, {}, static_cast<deep_gemm::Stage1RoutePolicy>({}), {}, {}>;
using Kernel = Builder::Kernel;
static_assert(Kernel::SharedStorageSize == {}, "MegaMoE shared storage size differs from host");
static_assert(sizeof(Kernel::MainloopArguments) == {}, "MegaMoE mainloop size differs from host");
static_assert(sizeof(Kernel::EpilogueParams) == {}, "MegaMoE epilogue size differs from host");
static_assert(sizeof(Kernel::SchedulerParams) == {}, "MegaMoE scheduler size differs from host");
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_gemm::{}<{}>);
}}
)", static_cast<int>(!kIsLinear1), static_cast<int>(a.split_sync), static_cast<int>(a.register_quant),
            static_cast<int>(prefetch),
            info.n, info.k, info.block_m, info.block_n, info.block_k, info.warp_m, info.warp_n, info.num_groups, info.num_stages,
            Ranks, kIsLinear1 ? "deep_gemm::MegaMoEPhaseKind::Linear1" : "deep_gemm::MegaMoEPhaseKind::Linear2",
            info.copy_blocks, k_tiles_per_flag, kIsLinear1 ? info.topk : a.topk,
            info.apply_clamp, info.wide_offsets, info.warp_pipeline,
            Activation == GatedActivation::SiTU ? "SiTU" :
            Activation == GatedActivation::SwiGLUStep ? "SwiGLUStep" :
            Activation == GatedActivation::SwiGLUOAI ? "SwiGLUOAI" : "SwiGLU", info.has_linear_beta, info.fast_math,
            a.replica_weights.weights != nullptr, static_cast<int>(info.routes), use_adaptive_rows(a), copy_load_budget,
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

static PPU0015_FP4GemmRuntime::MainLoopArguments make_mainloop_arguments(int m, int n, int k, int sfa_m,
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
    const MegaMoEL1Config& config, bool fast_math) {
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
        .kernel_name = "ppu0015_fp4_fp4_mega_moe_l1",
        .launch_info = {.n = n, .k = k, .block_m = config.block_m, .block_n = config.block_n, .block_k = config.block_k,
                        .warp_m = config.warp_m, .warp_n = config.warp_n, .num_groups = num_experts_per_rank, .num_stages = config.num_stages,
                        .num_sms = config.num_sms,
                        .copy_blocks = config.copy_blocks, .k_tiles_per_flag = config.k_tiles_per_flag,
                        .topk = num_topk,
                        .apply_clamp = apply_clamp, .has_linear_beta = has_linear_beta, .fast_math = fast_math,
                        .routes = select_stage1_routes(scheduler.num_source_tokens, Ranks, num_topk, k / 256, config, true)},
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

        auto args = make_linear1_args<Ranks, kind>(l1_weights, l1_weights_sf, replicas, num_experts_per_rank, l2_acts, l2_acts_sf,
                                                   compact_m, num_topk, scheduler, signals, activation_params, config, fast_math);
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
    layout::MegaMoESignals* signals, int num_max_tokens_per_rank, int num_topk, const MegaMoEL2Config& config) {
    using Runtime = GemmRuntime<MegaMoEPhaseKind::Linear2, Ranks>;
    const int n = l2_weights.size(1), k = l2_weights.size(2);
    return typename Runtime::Args{
        .kernel_name = "ppu0015_fp4_fp4_mega_moe_l2",
        .launch_info = {.n = n, .k = k, .block_m = config.block_m, .block_n = config.block_n, .block_k = config.block_k,
                        .warp_m = config.warp_m, .warp_n = config.warp_n, .num_groups = num_experts_per_rank, .num_stages = config.num_stages,
                        .num_sms = config.num_sms,
                        .wide_offsets = static_cast<int64_t>(num_topk) * num_max_tokens_per_rank * n > UINT32_MAX,
                        .warp_pipeline = config.warp_pipeline},
        .launch_args = {dim3(1), dim3(config.warp_pipeline ? scatter_pipeline::kCtaThreads :
            config.num_warps() * 32), config.smem_size},
        .mainloop = make_mainloop_arguments(m, n, k, m, l2_acts, l2_acts_sf, l2_weights, l2_weights_sf),
        .epilogue = {.src_info = src_info, .masked_m = masked_m,
                     .token_capacity = static_cast<uint32_t>(num_max_tokens_per_rank)},
        .scheduler = TileSchedulerArguments(m, masked_m), .signals = signals,
        .scatter_buffer = scatter_buffer, .replica_weights = replicas};
}

static void ppu0015_fp4_fp4_mega_moe(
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
    float situ_beta, float situ_linear_beta, float activation_alpha, bool fast_math) {
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto& phase_cfg = mega_moe_phase_state();
    const int phase = phase_cfg.phase;
    const int full_sms = (phase == 4 || phase == 7 || phase == 8)
        ? device_runtime->get_prop()->multiProcessorCount
        : device_runtime->get_num_sms();
    const auto& config = get_mega_moe_config(num_ranks, num_experts_per_rank, num_max_tokens_per_rank,
                                            hidden, intermediate_hidden, expected_m, full_sms,
                                            num_tokens, num_topk, activation);
    const auto& l1_config = config.l1;
    MegaMoEL2Config l2_config = config.l2;
    if (phase == 8) {
        // Phase state follows the host thread, not the current device.
        TORCH_CHECK(phase_cfg.l2_sms > 0 && phase_cfg.l2_sms <= full_sms,
                    "Invalid L2 SM budget ", phase_cfg.l2_sms, " for launch device with ", full_sms, " SMs");
        l2_config.num_sms = phase_cfg.l2_sms;
    }
    const bool split_sync = get_env<int>("DG_MEGAMOE_SPLIT_SYNC", 0) != 0;
    const bool l2_split_sync = (phase == 4 || phase == 8) || split_sync;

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
            masked_m, scheduler.src_info, scatter_buffer, signals, num_max_tokens_per_rank, num_topk, l2_config);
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

        launch_linear1<Ranks>(activation, activation_clamp, situ_beta, situ_linear_beta, activation_alpha,
                              l1_weights, l1_weights_sf, l1_replicas, num_experts_per_rank,
                              l2_acts, l2_acts_sf, compact_m, num_topk, scheduler, signals, l1_config, fast_math, expected_m, split_sync);
        if (phase == 7) {
            return;
        }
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
