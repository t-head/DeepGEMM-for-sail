#pragma once

#include "compiler_options.hpp"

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

    static void launch(const CompiledKernel& kernel, const Args& args, std::optional<hggcStream_t> stream = {}) {
        if (is_compile_only()) return;
        auto options = args.launch_args.options(stream);
        options.cooperative = true;
        jit->launch(kernel, options, args.kernel_params);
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

} // namespace deep_gemm::gemm_comm
