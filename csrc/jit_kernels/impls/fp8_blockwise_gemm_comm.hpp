#pragma once

#include <cstring>
#include "fp8_gemm.hpp"
#include "gemm_comm.hpp"
#include "../heuristics/common_fp8_blockwise_gemm_comm.hpp"

namespace deep_gemm::gemm_comm {

class Fp8BlockwiseGemmRSRuntime final : public LaunchRuntime<Fp8BlockwiseGemmRSRuntime> {
  public:
    static constexpr const char* DataType = "fp8";
    static constexpr const char* QuantType = "block";
    using Args = Fp8GemmRSArgs<FP8GemmRuntime>;

    static auto compile_key(const Args& args) {
        return std::make_tuple(FP8GemmRuntime::compile_key({args.launch_info, args.launch_args, args.kernel_params}),
                               args.m, args.rank, args.world,
                               at::cuda::getCurrentDeviceProperties()->multiProcessorCount);
    }

    static std::string generate_impl(const Args& args) {
        FP8GemmRuntime::SourceConfig source;
        source.header = "deep_gemm/gemm_comm/fp8_blockwise_gemm_comm.cuh";
        source.kernel = "gemm_comm::Fp8BlockwiseGemmRS";
        source.kernel_arguments = gemm_rs_problem(args) + ", ";
        source.scale_n = args.launch_info.block_n == 192 ? 64 : 128;
        return FP8GemmRuntime::generate_impl({args.launch_info, args.launch_args, args.kernel_params}, source);
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        launch_cooperative_gemm_comm(kernel, config, args);
    }
};

inline auto launch_blockwise_gemm_rs(const std::pair<torch::Tensor, torch::Tensor>& a,
                                     const std::pair<torch::Tensor, torch::Tensor>& b, const torch::Tensor& out,
                                     const torch::Tensor& state, int m, int rank, int world,
                                     const GemmCommTileConfig& rs_config, bool launch = true) {
    const auto [n, k] = validate_fp8_gemm_rs(a, b, out, state, m, rank, world, false);
    const auto& config = rs_config;
    validate_gemm_rs_config(config, false);
    TORCH_CHECK(std::get<3>(config) == 128, "blockwise FP8 GEMM/RS requires BK128");
    const auto& lhs = a.first;
    const auto& lhs_scales = a.second;
    const auto& rhs = b.first;
    const auto& rhs_scales = b.second;
    // BN192 needs N64 loader coordinates while preserving original W128 scales.
    // This is a tile property shared by all fused-tail launches.
    const bool refine_sfb = std::get<2>(config) == 192;
    auto lhs_scales_aligned = get_mn_major_tma_aligned_tensor(lhs_scales);
    const auto& [num_sms_new, block_m, block_n, block_k, warp_m, warp_n, num_stages, smem_config] = config;
    TORCH_CHECK(block_n != 192 || 64 % (16 * (block_n / warp_n)) == 0,
                "BN192 N64 scales require the tiled MMA N atom to divide 64; choose a compatible WN such as 48 or 96");
    const auto smem_size = std::get<0>(smem_config);
    uint32_t kNumGroups = 1;

    using StrideA = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using StrideB = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using ScaleGranularityShape = cute::Shape<cute::_1, cute::_128, cute::_128>;
    using ScaleConfig =
        decltype(cutlass::detail::ppu_trivial_blockwise_scale_config<ScaleGranularityShape, false, true>(
            ScaleGranularityShape{}));
    using LayoutSFA = decltype(ScaleConfig::deduce_layoutSFA()); // Layout type for SFA matrix operand
    using LayoutSFB = decltype(ScaleConfig::deduce_layoutSFB());
    auto stride_A = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
    auto stride_B = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1));
    auto stride_D = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, n, 1));

    LayoutSFA layout_SFA;
    LayoutSFB layout_SFB;
    layout_SFA = ScaleConfig::tile_atom_to_shape_SFA(cute::make_shape(m, n, k, 1));
    layout_SFB = ScaleConfig::tile_atom_to_shape_SFB(cute::make_shape(m, n, k, 1));
    if (refine_sfb) {
        using Granularity64 = cute::Shape<cute::_1, cute::_64, cute::_128>;
        using Config64 =
            decltype(cutlass::detail::ppu_trivial_blockwise_scale_config<Granularity64, false, true>(Granularity64{}));
        using SFB64 = decltype(Config64::deduce_layoutSFB());
        static_assert(sizeof(SFB64) == sizeof(LayoutSFB) && alignof(SFB64) == alignof(LayoutSFB),
                      "SFB64/128 erased ABI mismatch");
        static_assert(cute::is_same_v<LayoutSFA, decltype(Config64::deduce_layoutSFA())>,
                      "N-scale refinement must preserve LHS layout");
        const auto refined = Config64::tile_atom_to_shape_SFB(cute::make_shape(m, n, k, 1));
        // Layout static constants occupy no bytes. Copy all runtime counts and
        // strides together; preserve every runtime count and stride.
        std::memcpy(&layout_SFB, &refined, sizeof(refined));
    }
    static constexpr GemmType kGemmType = GemmType::Normal;

    cutlass::float_e4m3_t* converted_input_b =
        reinterpret_cast<cutlass::float_e4m3_t*>(rhs.data_ptr<at::Float8_e4m3fn>());
    cutlass::float_e4m3_t* converted_input_a =
        reinterpret_cast<cutlass::float_e4m3_t*>(lhs.data_ptr<at::Float8_e4m3fn>());
    cutlass::bfloat16_t* converted_output = reinterpret_cast<cutlass::bfloat16_t*>(out.data_ptr<at::BFloat16>());
    float* scales_a_ptr = lhs_scales_aligned.data_ptr<float>();
    float* scales_b_ptr = rhs_scales.data_ptr<float>();
    cutlass::KernelHardwareInfo hw_info;
    hw_info.device_id = 0;
    hw_info.cu_count = num_sms_new;
    dim3 const block = (block_m / warp_m) * (block_n / warp_n) * 32;
    dim3 grid = get_grid_shape(hw_info.cu_count);
    const auto gemm_args =
        FP8GemmRuntime::GemmArguments{.mode = cutlass::gemm::GemmUniversalMode::kGemm,
                                      .problem_shape = {m, n, k, 1},
                                      .mainloopargs = {converted_input_a, stride_A, converted_input_b, stride_B, 4,
                                                       scales_a_ptr, layout_SFA, scales_b_ptr, layout_SFB},
                                      .epilogueargs =
                                          {
                                              {1, 0},
                                              nullptr,
                                              stride_D,
                                              converted_output,
                                              stride_D,
                                          },
                                      .hw_info = hw_info,
                                      .scheduler = {(uint32_t)m, nullptr},
                                      .signal = nullptr};

    FP8GemmRuntime::GemmKernelParams params = FP8GemmRuntime::to_underlying_arguments_rtc(gemm_args, state.data_ptr());

    auto args = Fp8BlockwiseGemmRSRuntime::Args{.launch_info = {block_m, block_n, block_k, warp_m, warp_n, kNumGroups,
                                                                num_stages, "Normal", "Default",
                                                                "fp8_blockwise_gemm_rs", false},
                                                .launch_args = {grid, block, smem_size},
                                                .kernel_params = params};
    args.m = m;
    args.n = n;
    args.k = k;
    args.rank = rank;
    args.world = world;
    const int tiles = ((m + block_m - 1) / block_m) * ((n + block_n - 1) / block_n);
    using Runtime = Fp8BlockwiseGemmRSRuntime;
    const auto plan = resolve_gemm_rs_launch<Runtime>(std::move(args), tiles);
    return inspect_or_launch_gemm_rs<Runtime>(plan, launch);
}

using Fp8BlockwiseGemmAGRuntime = Fp8GemmAGRuntime<FP8GemmRuntime, false>;

inline auto prepare_blockwise_gemm_ag_kernel(const std::pair<torch::Tensor, torch::Tensor>& a,
                                               const std::pair<torch::Tensor, torch::Tensor>& b,
                                               const torch::Tensor& out, const Fp8GemmAGWorkspace& workspace) {
    const int m = workspace.m, rank = workspace.rank, world = workspace.world;
    const auto& config = workspace.config;
    const auto& operation = workspace.operation;
    const auto& state = workspace.state;
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    const Fp8GemmAGProtocol protocol(operation, false, workspace.k);
    const auto [n, k, rows, warps, padding, tiles, quant_tasks, comm_ctas, resident_sms, math_tiles] =
        resolve_fp8_gemm_ag_launch(a, b, out, state, m, rank, world, false, config, operation);
    using Native = FP8GemmRuntime;
    using Runtime = Fp8BlockwiseGemmAGRuntime;
    using Stride = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    const auto sa = cute::make_stride(protocol.packet ? a.first.stride(0) : int64_t(k), cute::Int<1>{},
                                     int64_t(m) * (protocol.packet ? a.first.stride(0) : k));
    const auto sb = cutlass::make_cute_packed_stride(Stride{}, cute::make_shape(n, k, 1));
    const auto sd = cutlass::make_cute_packed_stride(Stride{}, cute::make_shape(m, n, 1));
    using ScaleConfig = Native::ScaleConfig;
    const auto la = ScaleConfig::tile_atom_to_shape_SFA(cute::make_shape(m, n, k, 1));
    const auto lb = ScaleConfig::tile_atom_to_shape_SFB(cute::make_shape(m, n, k, 1));
    Native::GemmArguments native_args{
        .mode = cutlass::gemm::GemmUniversalMode::kGemm, .problem_shape = {m, n, k, 1},
        .mainloopargs = {reinterpret_cast<cutlass::float_e4m3_t *>(a.first.data_ptr()), sa,
                         reinterpret_cast<cutlass::float_e4m3_t *>(b.first.data_ptr()), sb, 4,
                         a.second.data_ptr<float>(), la, b.second.data_ptr<float>(), lb},
        .epilogueargs = {{1, 0}, nullptr, sd, reinterpret_cast<cutlass::bfloat16_t *>(out.data_ptr()), sd},
        .hw_info = {0, sms},
        // Reuse the native L2 swizzle over padded owner tiles. Device input
        // and output predicates retain each owner's actual row extent.
        .scheduler = {uint32_t(protocol.tile_packet && rows % bm ? world * ceil_div(rows, bm) * bm : m), nullptr},
        .signal = nullptr};
    Native::Args base{.launch_info = {bm, bn, bk, wm, wn, 1, stages, "Normal", "Default", "fp8_deep_gemm_all_gather", false},
                      .launch_args = {dim3(resident_sms), dim3((bm / wm) * (bn / wn) * 32), std::get<0>(smem)},
                      .kernel_params = Native::to_underlying_arguments_rtc(native_args, state.data_ptr())};
    typename Runtime::Args args{base, m, n, k, rank, world, padding, operation};
    auto kernel = compiler->build_cached<Runtime>(args.launch_info.kernel_name, args);
    const int work = Runtime::use_ce_column_reuse(args) ? tiles / Runtime::ce_column_expand(args) : math_tiles;
    const int grid = get_gemm_comm_grid(kernel, args.launch_args, work);
    args.launch_args.grid_dim.x = grid;
    if (operation.native_mma) {
        auto producers = args.launch_args;
        producers.grid_dim.x = get_num_sms();
        const int tasks = std::max(grid, std::min(operation.producer_ctas, quant_tasks));
        args.launch_args.grid_dim.x = std::min(get_gemm_comm_grid(kernel, producers, tasks), get_num_sms() * 8);
    }
    TORCH_CHECK(int(args.launch_args.grid_dim.x) > comm_ctas, "FP8 AllGather kernel cannot reside");
    return GemmCommLaunchPlan<Runtime>{std::move(args), std::move(kernel), sms};
}

inline pybind11::dict get_blockwise_gemm_ag_config(int m, int n, int k, int world,
                                                       std::optional<GemmCommTileConfig> configs, bool quantize) {
    if (quantize) {
        TORCH_CHECK(!configs, "BF16-input FP8 requires automatic configs; omit configs");
        return fp8_gemm_ag_config_dict(select_blockwise_gemm_ag_config(m, n, k, world));
    }
    pybind11::dict result;
    result["config"] = get_fp8_gemm_ag_native_config(m, n, k, world, false, configs);
    return result;
}

inline auto launch_blockwise_gemm_ag(const std::pair<torch::Tensor, torch::Tensor> &a,
                                     const std::pair<torch::Tensor, torch::Tensor> &b, const torch::Tensor &out,
                                     const pybind11::dict &workspace, bool launch = true) {
    auto owner =
        gemm_ag_cached<Fp8GemmAGWorkspace>(workspace, "deep_gemm.Fp8GemmAGWorkspace", make_fp8_gemm_ag_workspace);
    TORCH_CHECK(owner->channelwise == false, "FP8 AllGather workspace precision mismatch");
    return owner->run(a, b, out, launch, prepare_blockwise_gemm_ag_kernel);
}

} // namespace deep_gemm::gemm_comm
