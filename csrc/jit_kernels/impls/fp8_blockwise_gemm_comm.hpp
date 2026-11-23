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
        const bool refined_sfb = args.launch_info.block_n == 192;
        return gemm_rs_defines(args) +
               fmt::format("#define DG_GEMM_RS_REFINED_SFB {}\n", int(refined_sfb)) +
               FP8GemmRuntime::generate_impl({args.launch_info, args.launch_args, args.kernel_params},
                    "deep_gemm/gemm_comm/fp8_blockwise_gemm_comm.cuh", "gemm_comm::Fp8BlockwiseGemmRS",
                    refined_sfb ? "cute::Int<64>" : "cute::Int<128>");
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        launch_cooperative_gemm_comm(kernel, config, args);
    }
};

inline auto launch_blockwise_gemm_rs(const std::pair<torch::Tensor, torch::Tensor>& a,
                                     const std::pair<torch::Tensor, torch::Tensor>& b, const torch::Tensor& out,
                                     const torch::Tensor& state, GemmRSShape shape, int rank, int world,
                                     const Fp8GemmRSConfig& rs_config, bool launch = true) {
    const auto [m, n, k] = shape;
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

    auto gemm_args = make_fp8_dense_gemm_args(lhs, lhs_scales_aligned, rhs, rhs_scales, out, m, n, k, num_sms_new);
    if (refine_sfb) {
        using LayoutSFA = FP8GemmRuntime::LayoutSFA;
        using LayoutSFB = FP8GemmRuntime::LayoutSFB;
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
        std::memcpy(&gemm_args.mainloopargs.layout_SFB, &refined, sizeof(refined));
    }
    dim3 const block = (block_m / warp_m) * (block_n / warp_n) * 32;
    dim3 grid = get_grid_shape(num_sms_new);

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

inline void fp8_blockwise_gemm_rs(const GemmRSFp8Operand& a, const GemmRSFp8Operand& b, const torch::Tensor& out,
                                  const torch::Tensor& state, GemmRSShape shape, int rank, int world,
                                  GemmRSConfigCache& configs) {
    if (world == 1) {
        const auto [m, n, k] = shape;
        fp8_gemm(a.first, a.second, b.first, b.second, out, m, n, k);
        return;
    }
    launch_blockwise_gemm_rs(a, b, out, state, shape, rank, world,
                             configs.get(GemmRSKind::FP8Blockwise, shape, world).first);
}

} // namespace deep_gemm::gemm_comm
