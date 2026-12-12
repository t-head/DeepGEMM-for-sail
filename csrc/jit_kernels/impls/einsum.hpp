#pragma once

#include <torch/python.h>
#include <algorithm>
#include <cstdint>
#include <hggc_fp8.h>
#include "cute/tensor.hpp"
#include "../../jit/compiler.hpp"
#include "../../jit/device_runtime.hpp"
#include "../../jit/kernel_runtime.hpp"
#include "../../utils/exception.hpp"
#include "../../utils/format.hpp"
#include "../../utils/math.hpp"
#include "../../utils/utils.hpp"
#include "../../utils/layout_type_name.hpp"
#include "../../utils/layout.hpp"
#include "ppuxx_layout.hpp"
#include "cute/arch/mma.hpp"
#include "../heuristics/common_fp8.hpp"
#include "../heuristics/common_int8.hpp"
#include "cutlass/gemm/gemm.h"
#include "util/include/cutlass/util/packed_stride.hpp"
#include "cutlass/detail/blockwise_scale_layout.hpp"
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/common/profiling_interface.cuh>
#include "fp8_gemm.hpp"
#include "int8_gemm.hpp"

using namespace deep_gemm_fp8_common;
namespace deep_gemm {

using ConfigTuple = std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>;

static ConfigTuple get_sm89_einsum_config(int m, int n, int k, int groups, int num_sms) {
    const int block_k = k <= 256 ? 64 : 128;
    // Keep small batches in one M tile to avoid another pass over the weights.
    int block_m = 256;
    if (m <= 16) {
        block_m = 16;
    } else if (m <= 32) {
        block_m = 32;
    } else if (m <= 64) {
        block_m = 64;
    } else if (m <= 128) {
        block_m = 128;
    } else if (m <= 192 || (m > 256 && m <= 384)) {
        block_m = 192;
    }

    // Use three M tiles when 256 rows would require a fourth. Once 320
    // rows also require four tiles, the smaller M tile is faster again.
    if (k >= 2048 && n % 256 == 0 && m > 3 * 256 && m <= 3 * 320)
        block_m = 320;

    int block_n = n <= 64 ? 64 : n <= 128 ? 128 : 256;
    // A wide N tile already fills the device at high group counts. For a
    // partially filled M tile, narrower tiles can overlap more weight loads.
    if (block_m == 16 ||
        (block_m == 64 && m <= 3 * block_m / 4 && int64_t(groups) * ceil_div(n, block_n) >= num_sms)) {
        block_n = 64;
    }
    if (k >= 2048 && n % 512 == 0 && block_m == 192 && m > 256) {
        const int64_t grouped_width = int64_t(groups) * n;
        if (grouped_width / 128 >= num_sms) {
            // One M tile reuses B across the full token range. Widen N only
            // near a full M tile and when there are enough tiles for all SMs.
            block_m = 384;
            block_n = m > block_m - 32 && grouped_width / 256 >= num_sms ? 256 : 128;
        }
    }
    const bool wide_single_m_tile = block_m == 384 && block_n == 256;
    const int warp_m = block_m <= 32 ? block_m : block_m == 64 ? 32 : block_m / (wide_single_m_tile ? 8 : 4);
    const bool use_wide_warp = block_n == 256 || (block_m >= 128 && block_m <= 256 && block_n == 128);
    const int warp_n = wide_single_m_tile ? 128 : block_m <= 32 ? block_n / 4 : use_wide_warp ? 64 : 32;
    int target_stages = block_m <= 32 ? 5 : 4;
    if (wide_single_m_tile || (m > 512 && block_n == 256))
        target_stages = 3;
    const int stages = std::clamp(k / block_k, 2, target_stages);
    const auto smem = deep_gemm_int8::get_smem_config(stages, k, block_m, block_n, block_k);
    return {num_sms, block_m, block_n, block_k, warp_m, warp_n, stages, smem};
}

static ConfigTuple get_ppu1v5_fp8_einsum_bf16_config(int m, int n, int k, int groups, int num_sms) {
    auto baseline = get_sm89_einsum_config(m, n, k, groups, num_sms);
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = baseline;
    if (k < 16 * bk || k % bk != 0 || n % bn != 0)
        return baseline;

    const auto config = [=](int tile_m, int tile_n, int warp_m, int warp_n, int depth) -> ConfigTuple {
        return {sms, tile_m, tile_n, bk, warp_m, warp_n, depth,
                deep_gemm_int8::get_smem_config(depth, k, tile_m, tile_n, bk, 1)};
    };
    const int64_t tiles = int64_t(groups) * (n / bn);
    // A full, wide tile can use more N warps without another wave of CTAs.
    if (m == bm && wm == bm && wn >= 2 * wm && wn % 32 == 0 &&
        tiles <= sms && 4 * tiles >= 3 * sms)
        return config(bm, bn, wm, wn / 2, stages);

    if (bm == wm && wm == wn && bn % (2 * wn) == 0) {
        const auto narrow = config(bm, bn / 2, wm, wn, stages);
        const auto shared_per_cu = device_runtime->get_prop()->sharedMemPerMultiprocessor;
        const auto resident_tiles = int64_t(sms) * int64_t(shared_per_cu / std::get<0>(std::get<7>(narrow)));
        // Use narrower weight tiles when the device can still run them all in one wave.
        if (int64_t(groups) * (n / (bn / 2)) <= resident_tiles)
            return narrow;
    }
    if (bm == 128 && bn == 256 && m <= bm && tiles <= sms) {
        const int short_m = 3 * bm / 4;
        if (m <= short_m)
            return config(short_m, bn, short_m / 2, wn, stages - 1);
        return config(bm, bn, wm, wn, stages - 1);
    }
    return baseline;
}

static std::optional<ConfigTuple> get_ppu1v5_int8_einsum_bf16_config(
    int m, int n, int k, int groups, int num_sms) {
    if (m < 1 || n != 1024 || k != 4096 || (groups != 8 && groups != 16))
        return std::nullopt;

    const auto config = [=](int bm, int bn, int bk, int wm, int wn, int stages) -> ConfigTuple {
        return {num_sms, bm, bn, bk, wm, wn, stages,
                deep_gemm_int8::get_smem_config(stages, k, bm, bn, bk, 1)};
    };

    if (groups == 8) {
        if (m <= 8)
            return config(16, 32, 128, 16, 16, 6);
        if (m <= 16)
            return config(16, 32, 256, 16, 16, 3);
        if (m <= 32)
            return config(32, 256, 128, 32, 64, 4);
        if (m <= 64)
            return config(64, 256, 128, 32, 64, 4);
        if (m <= 96)
            return config(96, 256, 128, 48, 64, 4);
        if (m <= 128)
            return config(128, 256, 128, 32, 64, 3);
        if (m <= 144)
            return config(144, 256, 128, 48, 64, 3);
    } else {
        if (m < 16)
            return config(16, 32, 256, 16, 16, 3);
        if (m <= 32)
            return config(32, 64, 128, 32, 16, 5);
        if (m <= 64)
            return config(64, 256, 64, 32, 64, 5);
        if (m <= 96)
            return config(96, 256, 128, 48, 64, 4);
        if (m == 128)
            return config(128, 256, 64, 32, 64, 4);
        if (m < 128)
            return config(128, 256, 128, 32, 64, 4);
    }

    // Avoid an extra M tile once the smaller configuration runs out of rows.
    if ((m > 256 && m <= 320) || (groups == 8 && m > 512 && m <= 640))
        return config(320, 256, 128, 80, 64, 3);
    if (m > 320 && m <= 384)
        return config(384, 128, 128, 96, 32, 3);
    if (m > 384 && m <= 448)
        return config(448, 128, 128, 112, 32, 3);
    if (m > 768 && m <= 960) {
        if (groups == 8 && m <= 896)
            return config(448, 128, 128, 112, 32, 3);
        return config(320, 256, 128, 80, 64, 3);
    }
    return std::nullopt;
}

static bool can_try_einsum_register_rows(int m, int n, int groups, int num_sms, int bm, int bn) {
    if (m > bm || n % bn != 0)
        return false;
    const int64_t row_tiles = int64_t(groups) * (n / bn);
    // The epilogue reduces pairs of BF16 partial maxima.
    if (row_tiles % 2 != 0)
        return false;
    const bool fills_device = row_tiles >= num_sms;
    return bm == 16 || (fills_device ? bm <= 64 && m == bm
                                    : bm >= 64 && bm <= 128 && 4 * m >= 3 * bm);
}

static ConfigTuple get_sm89_per_token_einsum_config(
    int m, int n, int k, int groups, int num_sms) {
    auto base = get_sm89_einsum_config(m, n, k, groups, num_sms);
    // Calibrated GEMM tiles and stages for the 1024x4096 projection.
    if (m < 1 || n != 1024 || k != 4096 || (groups != 8 && groups != 16))
        return base;

    const auto config = [=](int bm, int bn, int bk, int wm, int wn, int stages) -> ConfigTuple {
        return {num_sms, bm, bn, bk, wm, wn, stages,
                deep_gemm_int8::get_smem_config(stages, k, bm, bn, bk, 1)};
    };
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = base;
    const bool fills_device = groups * ceil_div(n, 256) >= num_sms;

    if (bm == 16) {
        const bool nearly_full = m >= 3 * bm / 4;
        if (fills_device) {
            const bool widen_n = m > 3 * bm / 4;
            return config(bm, widen_n ? 128 : 64, 128, bm, widen_n ? 16 : 32, 3);
        }
        if (m <= bm / 4)
            return config(bm, 32, 256, bm, 16, 3);
        return config(bm, 256, 64, bm, 32, nearly_full ? 5 : 4);
    }

    // A short pipeline leaves room for the register epilogue CTAs.
    if (bn == 256 && can_try_einsum_register_rows(m, n, groups, num_sms, bm, bn))
        return config(bm, bn, bk, wm, wn, fills_device || bm > 64 ? 3 : stages);

    if (fills_device)
        return base;
    if (bm == 32)
        return config(bm, bn, bk, wm, wn, 4);

    const auto waves = [=](int m_tiles, int tile_n) {
        return ceil_div(int64_t(m_tiles) * groups * ceil_div(n, tile_n), int64_t(num_sms));
    };
    const int m_tiles_320 = ceil_div(m, 320);
    const int m_tiles_384 = ceil_div(m, 384);
    const int m_tiles_448 = ceil_div(m, 448);
    if (bm == 320 && int64_t(m_tiles_448) * 448 < int64_t(m_tiles_320) * 320 &&
        waves(m_tiles_448, 128) <= waves(m_tiles_320, 256) + 1)
        return config(448, 128, bk, 112, 32, 3);

    const int m_tiles_256 = ceil_div(m, 256);
    if (int64_t(m_tiles_320) * 320 < int64_t(m_tiles_256) * 256 &&
        waves(m_tiles_320, 256) < waves(m_tiles_256, 256))
        return config(320, 256, bk, 80, 64, 3);
    if (m_tiles_320 > 3 && m_tiles_384 <= 3)
        return config(384, 128, bk, 96, 32, 3);
    if ((m_tiles_384 > 1 && m_tiles_448 == 1) || (m_tiles_384 > 3 && m_tiles_448 <= 3))
        return config(448, 128, bk, 112, 32, 3);
    return base;
}

template <bool kFP8Output = false>
static void fp8_bmm_impl(const torch::Tensor& a, const torch::Tensor& sfa,
             const torch::Tensor& b, const torch::Tensor& sfb,
             const torch::Tensor& d,
             const std::optional<torch::Tensor>& c,
             std::optional<ConfigTuple> configs = std::nullopt,
             const std::string& expr = "",
             const std::shared_ptr<EpilogueClass>& epilogue_class = nullptr) {
    using Runtime = std::conditional_t<kFP8Output, FP8OutputGemmRuntime, FP8GemmRuntime>;
    DG_HOST_ASSERT(a.stride(-1) == 1);
    DG_HOST_ASSERT(b.stride(-1) == 1);
    const auto& [groups, m, k] = get_shape<3>(a);
    const auto& [_, n, __] = get_shape<3>(b);

    auto sfa_aligned = get_mn_major_tma_aligned_tensor(sfa);

    int num_sms = get_num_sms();
    ConfigTuple selected_config;
    if (configs.has_value()) {
        auto [ns, bm, bn, bk, wm, wn, nst, _sc] = *configs;
        selected_config = std::make_tuple(ns, bm, bn, bk, wm, wn, nst,
            deep_gemm_fp8_common::get_smem_config(nst, k, bm, bn, bk));
    } else {
        selected_config = deep_gemm_fp8_common::get_best_configs(
            m, n, k, groups, num_sms, GemmType::Batched);
    }

    auto [num_sms_new, block_m, block_n, block_k, warp_m, warp_n, num_stages, smem_config] = selected_config;
    auto SMSIZE = std::get<0>(smem_config);
    if constexpr (kFP8Output) {
        const int output_smem = block_m * block_n * int(sizeof(cutlass::bfloat16_t));
        // Small-K kernels may retain prefetches across N tiles; large-K kernels
        // reuse mainloop storage after its outstanding copies have completed.
        SMSIZE = k <= 512 ? SMSIZE + output_smem : std::max(SMSIZE, output_smem);
    }
    uint32_t kNumGroups = groups;

    using StrideA = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using StrideB = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using ScaleGranularityShape = cute::Shape<cute::_1, cute::_128, cute::_128>;
    using ScaleConfig =
        decltype(cutlass::detail::ppu_trivial_blockwise_scale_config<ScaleGranularityShape, false, true>(
            ScaleGranularityShape{}));
    using LayoutSFA = decltype(ScaleConfig::deduce_layoutSFA());
    using LayoutSFB = decltype(ScaleConfig::deduce_layoutSFB());

    auto stride_A = StrideA{a.stride(1), cute::Int<1>{}, a.stride(0)};
    auto stride_B = StrideB{b.stride(1), cute::Int<1>{}, b.stride(0)};
    auto stride_D = StrideA{d.stride(1), cute::Int<1>{}, d.stride(0)};

    LayoutSFA layout_SFA;
    LayoutSFB layout_SFB;
    layout_SFA = ScaleConfig::tile_atom_to_shape_SFA(cute::make_shape(m, n, k, groups));
    layout_SFB = ScaleConfig::tile_atom_to_shape_SFB(cute::make_shape(m, n, k, groups));

    cutlass::float_e4m3_t* converted_input_a =
        reinterpret_cast<cutlass::float_e4m3_t*>(a.data_ptr<at::Float8_e4m3fn>());
    cutlass::float_e4m3_t* converted_input_b =
        reinterpret_cast<cutlass::float_e4m3_t*>(b.data_ptr<at::Float8_e4m3fn>());
    auto* converted_output = [&] {
        if constexpr (kFP8Output)
            return reinterpret_cast<cutlass::float_e4m3_t*>(d.data_ptr<at::Float8_e4m3fn>());
        else
            return reinterpret_cast<cutlass::bfloat16_t*>(d.data_ptr<at::BFloat16>());
    }();
    float* scales_a_ptr = sfa_aligned.data_ptr<float>();
    float* scales_b_ptr = sfb.data_ptr<float>();

    cutlass::KernelHardwareInfo hw_info;
    hw_info.device_id = 0;
    hw_info.cu_count = num_sms_new;
    dim3 const block = (block_m / warp_m) * (block_n / warp_n) * 32;
    dim3 grid = get_grid_shape(hw_info.cu_count);

    static constexpr GemmType kGemmType = GemmType::Batched;

    auto gemm_args = typename Runtime::GemmArguments{
        .mode = cutlass::gemm::GemmUniversalMode::kGemm,
        .problem_shape = {m, n, k, groups},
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

    if constexpr (kFP8Output)
        gemm_args.epilogueargs.epilogue_args = epilogue_class->make_epilogue_operator_args(m, n);

    typename Runtime::GemmKernelParams params = Runtime::to_underlying_arguments_rtc(gemm_args, nullptr);

    auto args = typename Runtime::Args{.launch_info = {block_m, block_n, block_k, warp_m, warp_n, kNumGroups, num_stages,
                                                     "Batched", "Default", "batch_fp8_deep_gemm", false},
                                     .launch_args = {grid, block, SMSIZE},
                                     .kernel_params = params,
                                     .epilogue_class = epilogue_class};

    const auto& code = Runtime::generate(args);
    const auto& runtime = compiler->build("batch_fp8_deep_gemm", code);
    const auto& kernel = runtime->kernel;
    int blocks_per_cu = 0;
    HGresult result = hgOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu, kernel, block.x, SMSIZE);
    if (result != HGGC_SUCCESS || blocks_per_cu == 0)
        throw std::runtime_error("Failed to get BMM kernel occupancy");
    args.launch_args.grid_dim.x *= blocks_per_cu;

    DgProfParam dg_prof_params;
    if (deep_gemm::profiling_enabled()) {
        dg_prof_params.set_params(kGemmType, false, std::string("fp8"), kNumGroups, m, n, k, 0, nullptr,
                                  current_stream());
        dg_prof_params.add_params("quant_type", "block");
        dg_prof_params.add_params("expr", expr);
    }
    {
        auto profiling_guard = deep_gemm::show_gemm_ut(dg_prof_params);
        Runtime::launch(runtime, args);
    }
    char* pEnv_params = std::getenv("show_log");
    if (pEnv_params && isdigit(*pEnv_params)) {
        int numRegs = 0, localSize = 0;
        hgFuncGetAttribute(&numRegs, HG_FUNC_ATTRIBUTE_NUM_REGS, kernel);
        hgFuncGetAttribute(&localSize, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel);

        printf("[BatchGemm_FP8:]\n");
        printf("group:%d, problem:[%d, %d, %d]\n", kNumGroups, m, n, k);
        printf("num_sms:%d, max_active_tb_num:%d, threadblock_count:%d\n", num_sms_new, blocks_per_cu,
                args.launch_args.grid_dim.x);
        printf("ThreadblockShape[%d, %d, %d], WarpShape[%d, %d, %d], num_stages:%d\n", block_m, block_n,
                block_k, warp_m, warp_n, block_k, num_stages);
        printf("SMSIZE:%d, vreg:%d, stack:%d\n", int(SMSIZE), int(numRegs), int(localSize));
    }
}

template <class QuantizedOutput = void>
static void int8_bmm_impl(const torch::Tensor& a, const torch::Tensor& sfa,
              const torch::Tensor& b, const torch::Tensor& sfb,
              const torch::Tensor& d,
              const std::optional<torch::Tensor>& c,
              std::optional<ConfigTuple> configs = std::nullopt,
              const std::string& expr = "",
              const std::shared_ptr<EpilogueClass>& epilogue_class = nullptr) {
    constexpr bool kPerTokenOutput = !std::is_void_v<QuantizedOutput>;
    using Runtime = INT8GemmCutlass3RuntimeT<true, QuantizedOutput>;
    DG_HOST_ASSERT(a.stride(-1) == 1);
    DG_HOST_ASSERT(b.stride(-1) == 1);
    const auto& [groups, m, k] = get_shape<3>(a);
    const auto& [_, n, __] = get_shape<3>(b);

    int num_sms = get_num_sms();
    const bool tune_bf16_einsum = !kPerTokenOutput && !configs && expr == "bhr,hdr->bhd" &&
        a.scalar_type() == torch::kFloat8_e4m3fn && d.scalar_type() == torch::kBFloat16 && is_ppu1v5_device();
    ConfigTuple selected_config;
    if (configs.has_value()) {
        auto [ns, bm, bn, bk, wm, wn, nst, _sc] = *configs;
        selected_config = std::make_tuple(ns, bm, bn, bk, wm, wn, nst,
            deep_gemm_int8::get_smem_config(nst, k, bm, bn, bk, 1));
    } else if (is_ppu1v5_device()) {
        if constexpr (kPerTokenOutput) {
            if (expr == "bhr,hdr->bhd")
                selected_config = get_sm89_per_token_einsum_config(m, n, k, groups, num_sms);
            else
                selected_config = get_sm89_einsum_config(m, n, k, groups, num_sms);
        } else {
            const auto tuned = expr == "bhr,hdr->bhd" && a.scalar_type() == torch::kInt8 &&
                d.scalar_type() == torch::kBFloat16
                ? get_ppu1v5_int8_einsum_bf16_config(m, n, k, groups, num_sms)
                : std::nullopt;
            if (tune_bf16_einsum) {
                selected_config = get_ppu1v5_fp8_einsum_bf16_config(m, n, k, groups, num_sms);
            } else {
                selected_config = tuned ? *tuned : a.scalar_type() == torch::kFloat8_e4m3fn
                    ? get_sm89_einsum_config(m, n, k, groups, num_sms)
                    : deep_gemm_int8::get_best_configs_dense_ppu1v5(m, n, k, groups, num_sms);
            }
        }
    } else {
        selected_config = deep_gemm_int8::get_best_configs(
            m, n, k, groups, num_sms, GemmType::Batched);
    }

    // In a single wave, split the head/column range across the available CTAs.
    // A head boundary consumes another BM rows of shared memory for the second A.
    int stripe_rows = 0;
    const bool compact_params = tune_bf16_einsum && !c.has_value() && b.is_contiguous() &&
        d.stride(0) == n && d.stride(1) == int64_t(groups) * n &&
        sfa.stride(0) == 1 && sfa.stride(1) == groups && sfb.is_contiguous();
    if (compact_params && m > 0 && m <= 128 && n > 0 && n % 256 == 0 && k % 128 == 0) {
        const auto full = m < 32 ? get_ppu1v5_fp8_einsum_bf16_config(32, n, k, groups, num_sms) : selected_config;
        const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = full;
        const auto slots = get_grid_shape(sms).x;
        const auto tiles = int64_t(groups) * (n / bn);
        const bool narrow = bm == 32 && wm == bm && wn == 32;
        const bool wide = bm >= 64 && bm <= 128 && bm % 32 == 0 && wm % 16 == 0 && wn == 64;
        const int rows = ceil_div<int>(m, 16) * 16;
        // Full tiles store eight BF16 values per lane. Partial tiles store pairs.
        const auto store_alignment = m == bm ? 16 : alignof(uint32_t);
        const bool aligned_d = reinterpret_cast<uintptr_t>(d.data_ptr()) % store_alignment == 0;
        const bool aligned_sfb = (narrow && m < bm) || reinterpret_cast<uintptr_t>(sfb.data_ptr()) % alignof(float2) == 0;
        const bool vector_a = narrow || (wm > 32 && rows < bm);
        const bool aligned_a = reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0 &&
                               a.stride(0) % 16 == 0 && a.stride(1) % 16 == 0 &&
                               a.stride(1) <= (INT32_MAX - k) / (bm - 1);
        if ((narrow || wide) && aligned_d && aligned_sfb && (!vector_a || aligned_a) &&
            bn == 256 && bk == 128 && m <= bm && k / bk >= stages &&
            tiles < slots && slots <= tiles + groups - 1 &&
            int64_t(groups) * (n + bm) <= int64_t(slots) * (narrow ? bn - bm : bn)) {
            selected_config = full;
            stripe_rows = rows;
        }
    }

    auto [num_sms_new, block_m, block_n, block_k, warp_m, warp_n, num_stages, smem_config] = selected_config;
    const bool register_rows = kPerTokenOutput && !configs &&
        is_ppu1v5_device() && expr == "bhr,hdr->bhd" &&
        can_try_einsum_register_rows(m, n, groups, num_sms_new, block_m, block_n) &&
        reinterpret_cast<uintptr_t>(d.data_ptr()) % alignof(uint16_t) == 0 &&
        d.stride(0) % 2 == 0 && d.stride(1) % 2 == 0;
    torch::Tensor row_values;
    if constexpr (kPerTokenOutput) {
        // The BF16 epilogue stores pairs, including the last pair of an odd-width head.
        if (register_rows) {
            DG_HOST_ASSERT(m <= block_m && n % block_n == 0);
            row_values = torch::empty({int64_t(m) * groups * (n / block_n)}, d.options().dtype(torch::kBFloat16));
        } else {
            row_values = torch::empty({m, groups, int64_t(n) + n % 2}, d.options().dtype(torch::kBFloat16));
        }
    }
    const auto SMSIZE = std::get<0>(smem_config);
    uint32_t kNumGroups = groups;

    using StrideA = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using StrideB = cute::Stride<int64_t, cute::Int<1>, int64_t>;

    auto stride_A = StrideA{a.stride(1), cute::Int<1>{}, a.stride(0)};
    auto stride_B = StrideB{b.stride(1), cute::Int<1>{}, b.stride(0)};
    auto stride_D = StrideA{d.stride(1), cute::Int<1>{}, d.stride(0)};
    if constexpr (kPerTokenOutput)
        if (!register_rows)
            stride_D = StrideA{row_values.stride(0), cute::Int<1>{}, row_values.stride(1)};

    torch::Dtype dtype = a.dtype().toScalarType();
    const void* converted_input_a = nullptr;
    const void* converted_input_b = nullptr;
    auto* converted_output = [&] {
        if constexpr (kPerTokenOutput)
            return static_cast<QuantizedOutput*>(d.data_ptr());
        else
            return reinterpret_cast<cutlass::bfloat16_t*>(d.data_ptr<at::BFloat16>());
    }();
    std::string type_info;
    std::string kernel_name;
    std::string profile_type;

    if (dtype == torch::kInt8) {
        converted_input_a = a.data_ptr<int8_t>();
        converted_input_b = b.data_ptr<int8_t>();
        type_info = "int8_t";
        kernel_name = "batch_int8_deep_gemm";
        profile_type = "int8";
    } else {
        converted_input_a = reinterpret_cast<const void*>(a.data_ptr<at::Float8_e4m3fn>());
        converted_input_b = reinterpret_cast<const void*>(b.data_ptr<at::Float8_e4m3fn>());
        type_info = "cutlass::float_e4m3_t";
        kernel_name = "batch_fp8_deep_gemm_channelwise";
        profile_type = "fp8";
    }

    float* scales_a_ptr = sfa.data_ptr<float>();
    float* scales_b_ptr = sfb.data_ptr<float>();

    cutlass::KernelHardwareInfo hw_info;
    hw_info.device_id = 0;
    hw_info.cu_count = num_sms_new;
    dim3 const block = (block_m / warp_m) * (block_n / warp_n) * 32;
    dim3 grid = get_grid_shape(hw_info.cu_count);

    static constexpr GemmType kGemmType = GemmType::Batched;

    auto gemm_args = typename Runtime::GemmArguments{
        .mode = cutlass::gemm::GemmUniversalMode::kGemm,
        .problem_shape = {m, n, k, groups},
        .mainloopargs = {{converted_input_a, stride_A, converted_input_b, stride_B,
                          scales_a_ptr, scales_b_ptr},
                         {sfa.stride(1), sfa.stride(0)}, {sfb.stride(1), sfb.stride(0)}},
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

    if constexpr (kPerTokenOutput) {
        DG_HOST_ASSERT(device_runtime->get_prop()->cooperativeLaunch);
        gemm_args.epilogueargs.epilogue_args = epilogue_class->make_epilogue_operator_args(m, n);
    }

    typename Runtime::GemmKernelParams params =
        Runtime::to_underlying_arguments_rtc(gemm_args, row_values.defined() ? row_values.data_ptr() : nullptr);

    const auto m_tiles = ceil_div<int64_t>(m, block_m);
    const auto n_tiles = ceil_div<int64_t>(n, block_n);
    const bool fp8 = dtype == torch::kFloat8_e4m3fn;
    // One warp can issue both loads when B dominates and M spans one warp.
    const bool wide_b = fp8 && !register_rows && block_m == warp_m && block_n >= 8 * block_m;
    const bool compact_m = m_tiles <= 2LL * grid.x;
    const BatchGemmPolicy policy{
        .single_loader = prefer_single_aiu_loader(block_m, block_n) || wide_b || stripe_rows != 0,
        .single_m_tile = tune_bf16_einsum && m_tiles == 1 && groups * n_tiles <= grid.x,
        .stripe_rows = stripe_rows,
        .compact_params = compact_params,
        // Traverse M first when several M tiles can reuse each B tile.
        .m_first = fp8 && !kPerTokenOutput && is_ppu1v5_device() && n_tiles > 1 &&
                   m_tiles >= 2 * n_tiles && compact_m,
    };

    // Overlap the next tile's prologue with BF16 writeback on a persistent grid.
    // Keep wide N warps on their existing writeback path.
    const auto columns = n_tiles * groups;
    const auto work = m_tiles * columns;
    const bool overlap_prologue = tune_bf16_einsum && !c.has_value() && work > grid.x && warp_n <= 64 &&
        n % block_n == 0 && k % block_k == 0 && k / block_k >= num_stages &&
        2 * SMSIZE > device_runtime->get_prop()->sharedMemPerMultiprocessor;

    auto args = typename Runtime::Args{
        .launch_info = {block_m, block_n, block_k, warp_m, warp_n, kNumGroups, num_stages,
                        "Batched", overlap_prologue ? "OverlapPrologue" : "Default", kernel_name, false},
        .launch_args = {grid, block, SMSIZE},
        .kernel_params = params,
        .type_info = type_info,
        .epilogue_class = epilogue_class,
        .register_rows = register_rows,
        .policy = policy};

    // Short tiles also traverse M first. Keep N-first traversal for long M sweeps.
    if (overlap_prologue && compact_m && warp_m > 16 && columns <= grid.x) {
        const int fragment_m = 16 * (block_m / warp_m);
        const auto capacity = ceil_div<int64_t>(work, grid.x) * grid.x;
        const auto fragments = ceil_div<int64_t>(m, fragment_m) * columns;
        // Keep the column traversal for short M sweeps. Otherwise split only if
        // every CTA can save at least one 16-row MMA fragment per M warp.
        const bool short_sweep = m_tiles > 2 && m_tiles < 2 * n_tiles;
        if (short_sweep || capacity * (warp_m / 16) - fragments >= grid.x) {
            args.policy.short_m = block_m - fragment_m;
            args.policy.short_only = ceil_div<int64_t>(m, args.policy.short_m) * columns <= capacity;
        }
    }

    const auto& code = Runtime::generate(args);
    auto runtime = compiler->build(kernel_name, code);
    auto kernel = runtime->kernel;
    int blocks_per_cu = 0;
    HGresult result = hgOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu, kernel, block.x, SMSIZE);
    if (result != HGGC_SUCCESS || (blocks_per_cu == 0 && !register_rows))
        throw std::runtime_error("Failed to get BMM kernel occupancy");
    if constexpr (kPerTokenOutput)
        args.launch_args.grid_dim.x = std::min<unsigned>(args.launch_args.grid_dim.x, device_runtime->get_prop()->multiProcessorCount);
    args.launch_args.grid_dim.x *= blocks_per_cu;
    if (args.policy.single_m_tile) {
        const unsigned tiles = groups * n_tiles;
        // Leave a free CTA slot between heads only when all tiles still fit in one wave.
        const unsigned spaced = tiles + groups - 1;
        args.launch_args.grid_dim.x = stripe_rows ? grid.x : (spaced <= grid.x ? spaced : tiles);
    }
    if (register_rows) {
        const int row_tiles = groups * (n / block_n);
        if (args.launch_args.grid_dim.x < row_tiles) {
            const auto fallback = get_sm89_einsum_config(m, n, k, groups, num_sms);
            return int8_bmm_impl<QuantizedOutput>(a, sfa, b, sfb, d, c, fallback, expr, epilogue_class);
        }
        args.launch_args.grid_dim.x = row_tiles;
    }


    DgProfParam dg_prof_params;
    if (deep_gemm::profiling_enabled()) {
        dg_prof_params.set_params(kGemmType, false, profile_type, kNumGroups, m, n, k, 0, nullptr,
                                  current_stream());
        dg_prof_params.add_params("quant_type", "channel");
        dg_prof_params.add_params("expr", expr);
    }
    {
        auto profiling_guard = deep_gemm::show_gemm_ut(dg_prof_params);
        Runtime::launch(runtime, args);
    }

    char* pEnv_params = std::getenv("show_log");
    if (pEnv_params && isdigit(*pEnv_params)) {
        int numRegs = 0, localSize = 0;
        hgFuncGetAttribute(&numRegs, HG_FUNC_ATTRIBUTE_NUM_REGS, kernel);
        hgFuncGetAttribute(&localSize, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel);

        printf("[BatchGemm_INT8:]\n");
        printf("group:%d, problem:[%d, %d, %d]\n", kNumGroups, m, n, k);
        printf("num_sms:%d, max_active_tb_num:%d, threadblock_count:%d\n", num_sms_new, blocks_per_cu,
               args.launch_args.grid_dim.x);
        printf("ThreadblockShape[%d, %d, %d], WarpShape[%d, %d, %d], num_stages:%d\n", block_m, block_n,
               block_k, warp_m, warp_n, block_k, num_stages);
        printf("SMSIZE:%d, vreg:%d, stack:%d\n", int(SMSIZE), int(numRegs), int(localSize));
    }

}

} // namespace deep_gemm
