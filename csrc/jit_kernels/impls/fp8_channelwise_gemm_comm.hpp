#pragma once

#include "int8_gemm.hpp"
#include "gemm_comm.hpp"
#include "../heuristics/common_fp8_channelwise_gemm_comm.hpp"

namespace deep_gemm::gemm_comm {

class Fp8ChannelwiseGemmRSRuntime final : public LaunchRuntime<Fp8ChannelwiseGemmRSRuntime> {
  public:
    static constexpr const char* DataType = "fp8";
    static constexpr const char* QuantType = "channel";
    using Native = DenseINT8GemmCutlass3Runtime;
    struct Args : Native::Args {
        int m, n, k, rank, world, shared_packets;
        bool whole_owner_tiles;
    };

    static auto compile_key(const Args& args) {
        return std::make_tuple(Native::compile_key(args), args.m, args.n, args.k, args.rank, args.world,
                               args.shared_packets, args.launch_args.smem_size, args.whole_owner_tiles);
    }

    static std::string generate_impl(const Args& args) {
        return gemm_rs_defines(args, args.shared_packets) +
               fmt::format("#define DG_GEMM_RS_WHOLE_OWNER_TILES {}\n", int(args.whole_owner_tiles)) +
               Native::generate_impl(args, "deep_gemm/gemm_comm/fp8_channelwise_gemm_comm.cuh",
                                     "gemm_comm::Fp8ChannelwiseGemmRS", "GemmKernel::MinBlocksPerMultiprocessor");
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        launch_cooperative_gemm_comm(kernel, config, args);
    }
};

inline auto make_channelwise_gemm_args(const std::pair<torch::Tensor, torch::Tensor>& a,
                                       const std::pair<torch::Tensor, torch::Tensor>& b, const torch::Tensor& out,
                                       int m, int sms) {
    using Native = DenseINT8GemmCutlass3Runtime;
    using Stride = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    const int n = b.first.size(0), k = b.first.size(1);
    const auto sa = cutlass::make_cute_packed_stride(Stride{}, cute::make_shape(m, k, 1));
    const auto sb = cutlass::make_cute_packed_stride(Stride{}, cute::make_shape(n, k, 1));
    const auto sd = cutlass::make_cute_packed_stride(Stride{}, cute::make_shape(m, n, 1));
    Native::GemmArguments args{};
    args.mode = cutlass::gemm::GemmUniversalMode::kGemm;
    args.problem_shape = {m, n, k, 1};
    args.mainloopargs = {a.first.data_ptr(), sa, b.first.data_ptr(), sb, a.second.data_ptr<float>(),
                         b.second.data_ptr<float>()};
    args.epilogueargs = {{1, 0}, nullptr, sd, reinterpret_cast<cutlass::bfloat16_t*>(out.data_ptr<at::BFloat16>()), sd};
    args.hw_info = {0, sms};
    args.scheduler = {(uint32_t)m, (uint32_t)n, (uint32_t)k, nullptr};
    return args;
}

inline auto launch_channelwise_gemm_rs(const std::pair<torch::Tensor, torch::Tensor>& a,
                                       const std::pair<torch::Tensor, torch::Tensor>& b, const torch::Tensor& out,
                                       const torch::Tensor& state, GemmRSShape shape, int rank, int world,
                                       const Fp8GemmRSConfig& config, bool launch = true) {
    const auto [m, n, k] = shape;
    validate_gemm_rs_config(config, true);
    using Runtime = Fp8ChannelwiseGemmRSRuntime;
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    const auto kernel_config = get_channelwise_gemm_rs_kernel_config(config, m, n, k, world);
    const auto [tiles, threads, smem_size] = kernel_config.launch;
    const auto native_args = make_channelwise_gemm_args(a, b, out, m, sms);
    const Runtime::Args args{
        {{bm, bn, bk, wm, wn, bk, kernel_config.dense_s2_opt, stages, "Normal", "Default", "fp8_channelwise_gemm_rs", false},
         {dim3(sms), dim3(threads), smem_size},
         Runtime::Native::to_underlying_arguments_rtc(native_args, state.data_ptr()),
         "cutlass::float_e4m3_t"},
        m, n, k, rank, world, kernel_config.shared_packets, kernel_config.whole_owner_tiles};
    const auto plan = resolve_gemm_rs_launch<Runtime>(args, tiles);
    return inspect_or_launch_gemm_rs<Runtime>(plan, launch, kernel_config.shared_packets);
}

inline void fp8_channelwise_gemm_rs(const GemmRSFp8Operand& a, const GemmRSFp8Operand& b, const torch::Tensor& out,
                                    const torch::Tensor& state, GemmRSShape shape, int rank, int world,
                                    GemmRSConfigCache& configs) {
    if (world == 1) {
        const auto [m, n, k] = shape;
        int8_gemm(a.first, a.second, b.first, b.second, out, m, n, k);
        return;
    }
    launch_channelwise_gemm_rs(a, b, out, state, shape, rank, world,
                               configs.get(GemmRSKind::FP8Channelwise, shape, world).first);
}


using Fp8ChannelwiseGemmAGRuntime = Fp8GemmAGRuntime<DenseINT8GemmCutlass3Runtime, true>;

inline auto prepare_channelwise_gemm_ag_kernel(const std::pair<torch::Tensor, torch::Tensor>& a,
                                               const std::pair<torch::Tensor, torch::Tensor>& b,
                                               const torch::Tensor& out, const Fp8GemmAGWorkspace& workspace) {
    const int m = workspace.m, rank = workspace.rank, world = workspace.world;
    const auto& config = workspace.config;
    const auto& operation = workspace.operation;
    const auto& state = workspace.state;
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    const Fp8GemmAGProtocol protocol(operation, true, workspace.k);
    const auto [n, k, rows, warps, padding, tiles, quant_tasks, comm_ctas, resident_sms, math_tiles] =
        resolve_fp8_gemm_ag_launch(a, b, out, state, m, rank, world, true, config, operation);
    using Native = DenseINT8GemmCutlass3Runtime;
    using Runtime = Fp8ChannelwiseGemmAGRuntime;
    auto native_args = make_channelwise_gemm_args(a, b, out, m, sms);
    if (protocol.packet)
        native_args.mainloopargs.stride_A = cute::make_stride(int64_t(k + padding), cute::Int<1>{}, int64_t(m) * (k + padding));
    // The native two-stage load schedule is valid for complete K tiles.
    // Select it from the pipeline contract, without a second shape policy.
    const bool dense_s2 = !protocol.quantize && stages == 2 && bk >= 128 && k % bk == 0;
    Native::Args base{.launch_info = {bm, bn, bk, wm, wn, bk / operation.warp_k, dense_s2, stages, "Normal", "Default",
                                      "fp8_channelwise_all_gather_gemm", false},
                      .launch_args = {dim3(resident_sms), dim3(warps * 32), std::get<0>(smem)},
                      .kernel_params = Native::to_underlying_arguments_rtc(native_args, state.data_ptr()),
                      .type_info = "cutlass::float_e4m3_t"};
    typename Runtime::Args args{base, m, n, k, rank, world, padding, operation};
    auto kernel = compiler->build_cached<Runtime>(args.launch_info.kernel_name, args);
    args.launch_args.grid_dim.x = get_gemm_comm_grid(kernel, args.launch_args, math_tiles);
    TORCH_CHECK(int(args.launch_args.grid_dim.x) > comm_ctas, "FP8 AllGather kernel cannot reside");
    return GemmCommLaunchPlan<Runtime>{std::move(args), std::move(kernel), sms};
}

inline pybind11::dict get_channelwise_gemm_ag_config(int m, int n, int k, int world,
                                                       std::optional<GemmCommTileConfig> configs, bool quantize) {
    const auto promote = &DenseINT8GemmCutlass3Runtime::constrain_fp8_promotion_config<GemmCommTileConfig>;
    if (quantize) {
        TORCH_CHECK(!configs, "BF16-input FP8 requires automatic configs; omit configs");
        return fp8_gemm_ag_config_dict(select_channelwise_gemm_ag_config(m, n, k, world, promote));
    }
    pybind11::dict result;
    result["config"] = get_fp8_gemm_ag_native_config(m, n, k, world, true, configs, promote);
    return result;
}

inline auto launch_channelwise_gemm_ag(const std::pair<torch::Tensor, torch::Tensor> &a,
                                       const std::pair<torch::Tensor, torch::Tensor> &b, const torch::Tensor &out,
                                       const pybind11::dict &workspace, bool launch = true) {
    auto owner =
        gemm_ag_cached<Fp8GemmAGWorkspace>(workspace, "deep_gemm.Fp8GemmAGWorkspace", make_fp8_gemm_ag_workspace);
    TORCH_CHECK(owner->channelwise == true, "FP8 AllGather workspace precision mismatch");
    return owner->run(a, b, out, launch, prepare_channelwise_gemm_ag_kernel);
}

} // namespace deep_gemm::gemm_comm
