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
        int copy_blocks = 0, k_tiles_per_flag = 0, copy_workers = 1, topk = 1;
        int weight_group_m = 1;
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
        // Retiled 48-row warps keep the shared-memory epilogue, including their narrower N tails.
        if (a.split_sync || a.replica_weights.weights || info.warp_m == 48)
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
        // 0: upstream (bm>=128, stages==3); 1: allow stages>=3; 2: revert 128x256x64 s4->s3;
        // 3: allow stages>=3 and bm>=64.
        const int mode = get_env<int>("DG_MEGAMOE_L1_PREFETCH_MODE", 0);
        const bool stage_ok = (mode == 1 || mode == 3) ? (info.num_stages >= 3) : (info.num_stages == 3);
        const bool bm_ok = (mode == 3) ? (info.block_m >= 64) : (info.block_m >= 128);
        // Register quantization leaves operand slot zero intact across the epilogue.
        return a.register_quant && get_env<int>("DG_MEGAMOE_L1_PREFETCH_ONE", 1) != 0 &&
               bm_ok && stage_ok && info.k_tiles_per_flag > 0 &&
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
        const int ktpf_override = get_env<int>("DG_MEGAMOE_FP4_KTPF", 0);
        const bool merge = ktpf_override <= 0 && prefetch && merge_l1_copy_stripes(info);
        const int k_tiles_per_flag = merge ? info.k / info.block_k : info.k_tiles_per_flag;
        // Keep the smaller load window on the wide tile without splitting the merged stripe.
        const bool wide_tile = info.block_m == 128 && info.block_n == 512 && info.block_k == 128;
        const int budget_override = get_env<int>("DG_MEGAMOE_FP4_COPY_LOAD_BUDGET", 0);
        const int copy_load_budget = budget_override > 0 ? budget_override : (merge && !wide_tile ? 40 : 16);
        mega::ReduceConfig reduce;
        if constexpr (!kIsLinear1)
            reduce = mega::select_reduce_config(
                a.tokens, info.n, static_cast<int>(a.launch_args.block_dim.x), info.num_sms);
        const auto kernel_args = kIsLinear1 ? std::string{"Kernel"} :
            fmt::format("Kernel, {}, {}, {}, {}, {}, {}, {}", Ranks, a.topk, info.n, info.num_groups,
                        reduce.column_splits, reduce.group_threads, is_bf16x8_aligned(a.reduce_output));
        const int l2_wait_by_rank = get_env<int>("DG_MEGAMOE_L2_WAIT_BY_RANK", -1);
        const int l2_scatter_swizzle = get_env<int>("DG_MEGAMOE_L2_SCATTER_SWIZZLE", 0);
        const int l2_scatter_wait_kib = std::max(0, get_env<int>("DG_MEGAMOE_L2_SCATTER_WAIT_KIB", 0));
        return fmt::format(R"(
#define DG_MEGAMOE_OWNER_MODE {}
#define DG_MEGAMOE_SPLIT_SYNC {}
#define DG_MEGAMOE_L1_REGISTER_QUANT {}
#define DG_MEGAMOE_L1_PREFETCH_ONE {}
#define DG_MEGAMOE_L2_WAIT_BY_RANK {}
#define DG_MEGAMOE_L2_SCATTER_SWIZZLE {}
#define DG_MEGAMOE_L2_SCATTER_WAIT_KIB {}
#include <deep_gemm/impls/ppu0015_fp4_fp4_mega_moe.cuh>
using Builder = deep_gemm::MegaMoEMxfp4Kernel<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, deep_gemm::GatedActivation::{}, {}, {}, {}, static_cast<deep_gemm::Stage1RoutePolicy>({}), {}, {}, {}, {}>;
using Kernel = Builder::Kernel;
static_assert(Kernel::SharedStorageSize == {}, "MegaMoE shared storage size differs from host");
static_assert(sizeof(Kernel::MainloopArguments) == {}, "MegaMoE mainloop size differs from host");
static_assert(sizeof(Kernel::EpilogueParams) == {}, "MegaMoE epilogue size differs from host");
static_assert(sizeof(Kernel::SchedulerParams) == {}, "MegaMoE scheduler size differs from host");
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_gemm::{}<{}>);
}}
)", static_cast<int>(!kIsLinear1), static_cast<int>(a.split_sync), static_cast<int>(a.register_quant),
            static_cast<int>(prefetch), l2_wait_by_rank, l2_scatter_swizzle, l2_scatter_wait_kib,
            info.n, info.k, info.block_m, info.block_n, info.block_k, info.warp_m, info.warp_n, info.num_groups, info.num_stages,
            Ranks, kIsLinear1 ? "deep_gemm::MegaMoEPhaseKind::Linear1" : "deep_gemm::MegaMoEPhaseKind::Linear2",
            info.copy_blocks, k_tiles_per_flag, kIsLinear1 ? info.topk : a.topk,
            info.apply_clamp, info.wide_offsets, info.warp_pipeline,
            Activation == GatedActivation::SiTU ? "SiTU" :
            Activation == GatedActivation::SwiGLUStep ? "SwiGLUStep" :
            Activation == GatedActivation::SwiGLUOAI ? "SwiGLUOAI" : "SwiGLU", info.has_linear_beta, info.fast_math,
            a.replica_weights.weights != nullptr, static_cast<int>(info.routes), use_adaptive_rows(a), copy_load_budget,
            info.copy_workers, info.weight_group_m,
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
    int num_stages = config.num_stages;
    int smem_size = config.smem_size;
    if (get_env<int>("DG_MEGAMOE_L1_PREFETCH_MODE", 0) == 2 &&
        config.block_m == 128 && config.block_n == 256 && config.block_k == 64 &&
        num_stages == 4) {
        num_stages = 3;
        smem_size = std::max(
            std::get<0>(deep_gemm_fp4_common::get_smem_config_fp4(
                num_stages, config.block_m, config.block_n, config.warp_m, config.warp_n,
                config.block_k, n, false, false)),
            expert_metadata_smem_bytes(num_experts_per_rank, Ranks));
    }
    MegaMoEL1Config eff_config = config;
    eff_config.num_stages = num_stages;
    eff_config.smem_size = smem_size;
    using S = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    return typename Runtime::Args{
        .kernel_name = "ppu0015_fp4_fp4_mega_moe_l1",
        .launch_info = {.n = n, .k = k, .block_m = config.block_m, .block_n = config.block_n, .block_k = config.block_k,
                        .warp_m = config.warp_m, .warp_n = config.warp_n, .num_groups = num_experts_per_rank, .num_stages = num_stages,
                        .num_sms = config.num_sms,
                        .copy_blocks = config.copy_blocks, .k_tiles_per_flag = config.k_tiles_per_flag,
                        .copy_workers = config.copy_workers, .topk = num_topk,
                        .weight_group_m = config.weight_group_m,
                        .apply_clamp = apply_clamp, .has_linear_beta = has_linear_beta, .fast_math = fast_math,
                        .routes = select_stage1_routes(scheduler.num_source_tokens, Ranks, num_topk, k / 256, eff_config, true)},
        .launch_args = {dim3(1), dim3((config.block_m / config.warp_m) * (config.block_n / config.warp_n) * 32), smem_size},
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
        if (const int cb = get_env<int>("DG_MEGAMOE_FP4_COPY_BLOCKS", 0); cb > 0) {
            const int clamped = std::clamp(cb, 1, args.launch_info.num_sms - 1);
            args.launch_info.copy_blocks = clamped;
            args.scheduler.num_copy_blocks = static_cast<uint32_t>(clamped);
        }
        if (const int ktpf = get_env<int>("DG_MEGAMOE_FP4_KTPF", 0); ktpf > 0) {
            const int bk = args.launch_info.block_k, k = args.launch_info.k;
            if (int64_t(ktpf) * bk % 512 == 0 && ceil_div(k / bk, ktpf) <= 7)
                args.launch_info.k_tiles_per_flag = ktpf;
        }
        if (const int rp = get_env<int>("DG_MEGAMOE_FP4_ROUTE_POLICY", 0); rp == 1 || rp == 2) {
            args.launch_info.routes = rp == 1 ? Stage1RoutePolicy::PerToken : Stage1RoutePolicy::PerPeer;
        }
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
                        .wide_offsets = static_cast<int64_t>(num_topk) * num_max_tokens_per_rank * n > UINT32_MAX},
        .launch_args = {dim3(1), dim3((config.block_m / config.warp_m) * (config.block_n / config.warp_n) * 32), config.smem_size},
        .mainloop = make_mainloop_arguments(m, n, k, m, l2_acts, l2_acts_sf, l2_weights, l2_weights_sf),
        .epilogue = {.src_info = src_info, .masked_m = masked_m,
                     .token_capacity = static_cast<uint32_t>(num_max_tokens_per_rank)},
        .scheduler = TileSchedulerArguments(m, masked_m), .signals = signals,
        .scatter_buffer = scatter_buffer, .replica_weights = replicas};
}

static void apply_fp4_tile_policy_override(
    MegaMoEL1Config& l1, MegaMoEL2Config& l2,
    int num_ranks, int num_experts_per_rank,
    int hidden, int intermediate_hidden, int expected_m) {
    // 0: upstream default; 1: L1 256x256x128 for em>128 (avoids 2x weight refetch at k==1024);
    // 2: L1+L2 256x256x128 for em>128; 3: mode 2 plus 32x256x64 for small em<=28.
    const int policy = get_env<int>("DG_MEGAMOE_FP4_TILE_POLICY", 0);
    if (policy <= 0) return;

    const int l1_n = intermediate_hidden * 2, l1_k = hidden / 2;
    const int l2_n = hidden, l2_k = intermediate_hidden / 2;
    const auto apply_l1_tile = [&](int bm, int bn, int bk, int wm, int wn, int stages) {
        if (l1_k % bk != 0 || l1_k % 256 != 0 || l1_n % bn != 0) return;
        MegaMoEPhaseConfig cand{l1.num_sms, bm, bn, bk, wm, wn, stages, 0};
        cand.smem_size = std::max(
            std::get<0>(deep_gemm_fp4_common::get_smem_config_fp4(
                stages, bm, bn, wm, wn, bk, l1_n, false, false)),
            expert_metadata_smem_bytes(num_experts_per_rank, num_ranks));
        if (cand.smem_size > 256 * 1024 || !fused_tile_fits(cand, num_ranks, num_experts_per_rank))
            return;
        MegaMoEL1GemmConfig gemm{cand, false};
        gemm.slots = l1_cta_slots(*device_runtime->get_prop(), cand);
        gemm.m_blocks = int64_t(num_experts_per_rank) * ceil_div(expected_m, cand.block_m);
        gemm.tasks = gemm.m_blocks * ceil_div(l1_n, cand.block_n);
        auto copy = select_l1_copy_config(gemm, l1_n, l1_k, num_experts_per_rank, expected_m);
        const int total_k_tiles = l1_k / bk;
        if (l1_k % 512 == 0 && copy.k_tiles_per_flag > total_k_tiles)
            copy.k_tiles_per_flag = total_k_tiles;
        l1 = {cand, copy.num_blocks, copy.k_tiles_per_flag};
    };
    const auto apply_l2_tile = [&](int bm, int bn, int bk, int wm, int wn, int stages) {
        if (l2_k % bk != 0 || l2_n % bn != 0) return;
        MegaMoEPhaseConfig cand{l2.num_sms, bm, bn, bk, wm, wn, stages, 0};
        cand.smem_size = std::max(
            std::get<0>(deep_gemm_fp4_common::get_smem_config_fp4(
                stages, bm, bn, wm, wn, bk, l2_n, false, false)),
            bf16_scatter_smem_size(cand));
        if (cand.smem_size > 256 * 1024) return;
        l2 = {cand};
    };

    if (expected_m > 128) {
        if (l1_k >= 1024)
            apply_l1_tile(256, 256, 128, 64, 64, 3);
        if ((policy == 2 || policy == 3) && l2_k >= 1024)
            apply_l2_tile(256, 256, 128, 64, 64, 3);
    } else if (policy == 3 && expected_m <= 28) {
        if (l1_k >= 256)
            apply_l1_tile(32, 256, 64, 32, 64, 3);
        if (l2_k >= 256)
            apply_l2_tile(32, 256, 64, 32, 64, 3);
    }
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
    const auto& config = get_mega_moe_config(num_ranks, num_experts_per_rank, num_max_tokens_per_rank,
                                             hidden, intermediate_hidden, expected_m, device_runtime->get_num_sms(),
                                             num_tokens, num_topk, activation);
    auto l1_config = config.l1;
    auto l2_config = config.l2;
    apply_fp4_tile_policy_override(l1_config, l2_config, num_ranks, num_experts_per_rank,
                                   hidden, intermediate_hidden, expected_m);
    const bool split_sync = get_env<int>("DG_MEGAMOE_SPLIT_SYNC", 0) != 0;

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
        l2_args.split_sync = split_sync;

        launch_linear1<Ranks>(activation, activation_clamp, situ_beta, situ_linear_beta, activation_alpha,
                              l1_weights, l1_weights_sf, l1_replicas, num_experts_per_rank,
                              l2_acts, l2_acts_sf, compact_m, num_topk, scheduler, signals, l1_config, fast_math, expected_m, split_sync);
        if (split_sync) {
            launch_gemm<Linear2Runtime>(l2_args, expected_m);
            launch_scatter_sync(num_ranks, signals);
            l2_args.kernel_name = kReduceKernelName;
        }
        launch_gemm<Linear2Runtime>(l2_args, expected_m);
    });
}

}  // namespace deep_gemm::mega
