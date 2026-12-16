#pragma once

#include "compiler_options.hpp"

#include "bf16_gemm.hpp"
#include "gemm_comm.hpp"
#include "../heuristics/common_bf16_gemm_comm.hpp"
#include <deep_gemm/gemm_comm/bf16_gemm_comm.cuh>

namespace deep_gemm::gemm_comm {
enum class Bf16GemmRSPhase { Fused, PeerShard, LocalShard };

template <class Native> class Bf16GemmRSRuntime final {
  public:
    static constexpr const char* DataType = "bf16";
    static constexpr const char* QuantType = "non_quantized";
    struct Args : Native::Args {
        int m, n, k, rank, world;
        Bf16GemmRSKernelConfig plan{};
        Bf16GemmRSPhase phase = Bf16GemmRSPhase::Fused;
    };
    static auto compile_key(const Args &args) {
        if constexpr (std::is_same_v<Native, DenseBF16GemmCuteFreeRuntimeT<cutlass::bfloat16_t>>) {
            return std::make_tuple(Native::compile_key(args), args.m, args.n, args.k, args.rank, args.world, int(args.phase),
                                   args.launch_args.num_smem_bytes.value_or(0), is_ppu1v5_device(), args.plan.shared_packets, args.plan.compact_min_m);
        } else {
            // The old-generation native BF16 runtime has no compile_key.
            const auto &i = args.launch_info;
            const auto &shape = is_ppu1v5_device() ? args.kernel_params.no_tsm.problem_shape
                                                     : args.kernel_params.with_tsm.problem_shape;
            return std::make_tuple(i.block_m, i.block_n, i.block_k, i.warp_m, i.warp_n, i.num_groups, i.num_stages,
                                   i.gemm_type, i.kernel_strategy, i.kernel_name, i.enable_sbo_overlap,
                                   cute::get<1>(shape), cute::get<2>(shape), args.m, args.n, args.k, args.rank,
                                   args.world, args.launch_args.num_smem_bytes.value_or(0), is_ppu1v5_device(), args.plan.shared_packets, args.plan.compact_min_m);
        }
    }

    static CompilerTuning tuning(const Args& args) { return {.prefer_mma = args.phase != Bf16GemmRSPhase::LocalShard}; }

    static std::string generate(const Args &args) {
        const std::string phase = args.phase == Bf16GemmRSPhase::PeerShard ? "#define DG_BF16_RS_PEER_SHARD\n" :
            args.phase == Bf16GemmRSPhase::LocalShard ? "#define DG_BF16_RS_LOCAL_SHARD\n" : "";
        return phase + "#define DG_BF16_RS_SHARED_PACKETS " + std::to_string(args.plan.shared_packets) + "\n" +
               gemm_rs_defines(args, 0, args.plan.compact_min_m) +
               Native::generate(args, "deep_gemm/gemm_comm/bf16_gemm_comm.cuh", "gemm_comm::Bf16GemmRS");
    }
    static void launch(const CompiledKernel& kernel, const Args& args) {
        auto options = args.launch_args;
        options.cooperative = true;
        if constexpr (std::is_same_v<Native, DenseBF16GemmCuteFreeRuntimeT<cutlass::bfloat16_t>>) {
            const auto& p = args.kernel_params;
            // Shapes and contiguous strides are compiled into the fused kernel.
            const Bf16GemmRSParams params{p.collective_mainloop_params.ptr_A, p.collective_mainloop_params.ptr_B,
                                          p.collective_epilogue_params.ptr_D, p.workspace};
            jit->launch(kernel, options, params);
        } else {
            jit->launch(kernel, options, args.kernel_params);
        }
    }
};

// The split path resolves both grids before either kernel can run.
using Bf16GemmRSCuteFreeRuntime = Bf16GemmRSRuntime<DenseBF16GemmCuteFreeRuntimeT<cutlass::bfloat16_t>>;
struct Bf16GemmRSLaunchPlan {
    using Launch = GemmCommLaunchPlan<Bf16GemmRSCuteFreeRuntime>;
    Launch producer;
    std::optional<Launch> local;
};

inline Bf16GemmRSLaunchPlan resolve_bf16_gemm_rs_launch(Bf16GemmRSCuteFreeRuntime::Args producer) {
    using Runtime = Bf16GemmRSCuteFreeRuntime;
    const auto& plan = producer.plan;
    const int tiles = plan.launch.tiles;
    if (plan.split_owner_shards) {
        producer.phase = Bf16GemmRSPhase::PeerShard;
        auto local = producer;
        local.phase = Bf16GemmRSPhase::LocalShard;
        local.launch_info.kernel_name = "bf16_gemm_rs_local_gemm";
        auto local_plan = resolve_gemm_rs_launch<Runtime>(std::move(local), tiles);
        TORCH_CHECK(local_plan.args.launch_args.grid_dim->x > 0, "BF16 local GEMM cannot reside");
        return {resolve_gemm_rs_launch<Runtime>(std::move(producer), tiles), std::move(local_plan)};
    }
    auto launch = resolve_gemm_rs_launch<Runtime>(std::move(producer), tiles);
    TORCH_CHECK(!launch.kernel || !launch.args.plan.nonpersistent || launch.args.launch_args.grid_dim->x == tiles,
                "BF16 GEMM/RS one-tile grid exceeds resident capacity");
    return {std::move(launch), std::nullopt};
}

inline auto launch_bf16_gemm_rs(const torch::Tensor &a, const torch::Tensor &b, const torch::Tensor &out,
                                const torch::Tensor &state, GemmRSShape shape, int rank, int world,
                                const Bf16GemmRSConfig &selected, bool launch = true) {
    const auto [m, n, k] = shape;
    auto [config, wk] = selected;
    const auto [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    validate_bf16_gemm_rs_config(config);
    TORCH_CHECK(wk >= 64 && wk % 64 == 0 && bk % wk == 0 && (is_ppu1v5_device() || wk == bk), "invalid BF16 warp K");
    TORCH_CHECK(int64_t(bm / wm) * (bn / wn) * (bk / wk) * 32 <=
                    at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock,
                "BF16 GEMM/RS warp K exceeds block capacity");
    using Stride = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    const auto sa = cutlass::make_cute_packed_stride(Stride{}, cute::make_shape(m, k, 1));
    const auto sb = cutlass::make_cute_packed_stride(Stride{}, cute::make_shape(n, k, 1));
    const auto sd = cutlass::make_cute_packed_stride(Stride{}, cute::make_shape(m, n, 1));
    auto *pa = reinterpret_cast<cutlass::bfloat16_t *>(a.data_ptr<at::BFloat16>());
    auto *pb = reinterpret_cast<cutlass::bfloat16_t *>(b.data_ptr<at::BFloat16>());
    auto *pd = reinterpret_cast<cutlass::bfloat16_t *>(out.data_ptr<at::BFloat16>());
    if (is_ppu1v5_device()) {
        using Native = DenseBF16GemmCuteFreeRuntimeT<cutlass::bfloat16_t>;
        const Native::GemmArguments ga{.mode = cutlass::gemm::GemmUniversalMode::kGemm,
                                       .problem_shape = {m, n, k, 1},
                                       .mainloopargs = {pa, sa, pb, sb},
                                       .epilogueargs = {{1, 0}, nullptr, sd, pd, sd},
                                       .hw_info = {0, sms},
                                       .scheduler = {(uint32_t)m, (uint32_t)n, (uint32_t)k, nullptr}};
        const auto plan = get_bf16_gemm_rs_kernel_config(selected, m, n, k, world);
        const Native::Args base{
            .launch_info = {bm, bn, bk, wm, wn, wk, true, stages, "Normal", "Default", "bf16_gemm_rs", false,
                            plan.input_overlap, plan.nonpersistent, plan.b_cache_policy},
            .launch_args = {dim3(sms), dim3(plan.launch.threads), plan.launch.smem_size},
            .kernel_params = Native::to_underlying_arguments_rtc(ga, state.data_ptr())};
        using Runtime = Bf16GemmRSCuteFreeRuntime;
        const auto launch_plan = resolve_bf16_gemm_rs_launch({base, m, n, k, rank, world, plan});
        // Record the operation once, including when it launches two kernels.
        const auto& producer = launch_plan.producer;
        return inspect_or_launch_gemm_rs<Runtime>(producer, launch, producer.args.plan.shared_packets, wk,
                                                  launch_plan.local ? &*launch_plan.local : nullptr);
    }
    using Native = BF16GemmCutlass3RuntimeT<cutlass::bfloat16_t>;
    const Native::GemmArguments ga{.mode = cutlass::gemm::GemmUniversalMode::kGemm,
                                   .problem_shape = {m, n, k, 1},
                                   .mainloopargs = {pa, sa, pb, sb},
                                   .epilogueargs = {{1, 0}, nullptr, sd, pd, sd},
                                   .hw_info = {0, sms},
                                   .scheduler = {(uint32_t)m, nullptr},
                                   .signal = nullptr};
    const auto [tiles, threads, smem_size] = gemm_rs_tile_resources(config).launch_geometry(m, n);
    const Native::Args base{.launch_info = {bm, bn, bk, wm, wn, 1, stages, "Normal", "Default", "bf16_gemm_rs", false},
                            .launch_args = {dim3(sms), dim3(threads), smem_size},
                            .kernel_params = Native::to_underlying_arguments_rtc(ga, state.data_ptr())};
    using Runtime = Bf16GemmRSRuntime<Native>;
    const auto plan = resolve_gemm_rs_launch<Runtime>({base, m, n, k, rank, world}, tiles);
    return inspect_or_launch_gemm_rs<Runtime>(plan, launch, 0, wk);
}

inline void bf16_gemm_rs(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& out,
                         const torch::Tensor& state, GemmRSShape shape, int rank, int world, GemmRSConfigCache& configs) {
    if (world == 1) {
        const auto [m, n, k] = shape;
        bf16_gemm(a, b, out, m, n, k);
        return;
    }
    launch_bf16_gemm_rs(a, b, out, state, shape, rank, world, configs.get(GemmRSKind::BF16, shape, world));
}

} // namespace deep_gemm::gemm_comm
