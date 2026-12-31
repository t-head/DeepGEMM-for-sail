#pragma once

#include <torch/python.h>
#include <cstdint>
#include "cute/tensor.hpp"
#include "../../../jit/compiler.hpp"
#include "../../../jit/device_runtime.hpp"
#include "../../../jit/kernel_runtime.hpp"
#include "../../../utils/exception.hpp"
#include "../../../utils/format.hpp"
#include "../../../utils/math.hpp"
#include "../../../utils/utils.hpp"
#include "../../../utils/layout.hpp"
#include "../../../utils/layout_type_name.hpp"
#include "cute/arch/mma.hpp"
#include "../../heuristics/ppu0010/common_bf16.hpp"
#include "cutlass/kernel_hardware_info.hpp"
#include "cutlass/gemm/gemm.h"
#include "util/include/cutlass/util/packed_stride.hpp"
#include "compute_block_info.hpp"
#include "bf16_gemm.hpp"
#include "m_grouped_int8_gemm.hpp"

using namespace deep_gemm_bf16_common;
namespace deep_gemm {

using Config = std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>;

// A wide padded tile visiting multiple experts consumes one span per expert.
// An expert aligned to the full tile uses a single mainloop pass.
static Config get_grouped_bf16_with_c_config(int m, int n, int k, int num_sms,
                                             bool use_psum_layout, bool aligned_cd) {
    bool from_lut = false;
    auto fallback = deep_gemm_bf16_common::get_best_configs(
        m, n, k, 1, num_sms, GemmType::MGroupedContiguous, 256, &from_lut);
    constexpr int bm = 256, wide_bn = 256, bk = 64;
    if (from_lut || !aligned_cd || n % 8 != 0 || k % 8 != 0 || m % bm != 0)
        return fallback;
    const auto prop = device_runtime->get_prop();
    if (prop->major != 8 || prop->minor != 9)
        return fallback;

    int bn = wide_bn, stages = 3;
    const int64_t k_tiles = ceil_div(int64_t(k), int64_t(bk));
    const int64_t wide_tiles = int64_t(m / bm) * ceil_div(int64_t(n), int64_t(bn));
    const int64_t waves = ceil_div(wide_tiles, int64_t(num_sms));
    // For compact groups, use a narrow full-C tile when A/B traffic per wide
    // tile is at most twice the cost of reading C and writing D.
    if (use_psum_layout && int64_t(k) * (bm + bn) <= 4LL * bm * bn) {
        bn = 64;
        stages = 2;
    } else if (use_psum_layout) {
        if (n % bn != 0)
            return fallback;
        // Prefer S4 for smaller output footprints or many output waves per K loop.
        // Sustained wide reductions on larger grids measured faster with S3.
        const int64_t output_bytes = 2LL * m * n;
        if (output_bytes < 2LL * prop->l2CacheSize || waves >= k_tiles)
            stages = 4;
    } else if (k_tiles >= 4 && k_tiles >= 2 * waves) {
        stages = 4;
    }
    const int64_t n_tiles = ceil_div(int64_t(n), int64_t(bn));
    // A wide compact tile with a long reduction can pay off even at half a wave.
    const int min_ctas = use_psum_layout && bn == wide_bn ? ceil_div(num_sms, 2) : num_sms;
    if (int64_t(m / bm) * n < int64_t(min_ctas) * bn ||
        4LL * n < 3 * n_tiles * bn || k_tiles < stages)
        return fallback;
    const auto smem = deep_gemm_bf16_common::get_smem_config(stages, k, bm, bn, bk, 2);
    if (std::get<0>(smem) > prop->sharedMemPerBlockOptin)
        return fallback;
    return {num_sms, bm, bn, bk, 64, bn == 64 ? 32 : 64, stages, smem};
}

class ValidateCompactGroupEndsRuntime final : public LaunchRuntime<ValidateCompactGroupEndsRuntime> {
public:
    struct Args {
        const int32_t* ends;
        int64_t groups;
        int64_t row_capacity;
        LaunchArgs launch_args;
    };

    static std::tuple<> compile_key(const Args&) { return {}; }

    static std::string generate_impl(const Args&) {
        return R"(
#include <deep_gemm/common/exception.cuh>
extern "C" __global__ void ppu0010_validate_compact_group_ends(const int32_t* ends, int64_t groups, int64_t row_capacity) {
    const int64_t group = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (group >= groups) return;
    const int32_t end = ends[group];
    const int32_t begin = group == 0 ? 0 : ends[group - 1];
    DG_DEVICE_ASSERT(end >= begin && end <= row_capacity &&
                     "cu_seqlens must be nonnegative, nondecreasing and fit in A and D");
}
)";
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.ends, args.groups, args.row_capacity));
    }
};

static void validate_compact_group_ends(const torch::Tensor& ends, int64_t row_capacity) {
    constexpr int threads = 128;
    const auto groups = ends.numel();
    ValidateCompactGroupEndsRuntime::Args args{ends.data_ptr<int32_t>(), groups, row_capacity,
        {dim3(ceil_div<int64_t>(groups, threads)), dim3(threads), 0}};
    const auto runtime = compiler->build_cached<ValidateCompactGroupEndsRuntime>("ppu0010_validate_compact_group_ends", args);
    ValidateCompactGroupEndsRuntime::launch(runtime, args);
}

template <bool BIsMNMajor, bool ScalarNoC>
static void m_grouped_gemm_bf16_bf16_bf16_nt_contiguous_impl(const torch::Tensor& lhs, const torch::Tensor& rhs,
                                                             const torch::Tensor& out, const torch::Tensor& m_indices,
                                                             const int& m, const int& n, const int& k,
                                                             const int& num_groups, std::optional<ConfigTuple> configs,
                                                             const std::optional<torch::Tensor>& c = std::nullopt,
                                                             bool use_psum_layout = false) {
    using Runtime = PPU0010_BF16GemmCutlass3RuntimeT<cutlass::bfloat16_t, BIsMNMajor, ScalarNoC>;
    int num_sms = get_num_sms();
    Config cfg;
    if (configs.has_value()) {
        auto [ns, bm, bn, bk, wm, wn, nst, _sc] = *configs;
        cfg = std::make_tuple(ns, bm, bn, bk, wm, wn, nst,
            deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk, 2));
    } else if (c.has_value()) {
        const auto cd_address_bits = reinterpret_cast<uintptr_t>(c->data_ptr()) |
                                     reinterpret_cast<uintptr_t>(out.data_ptr());
        cfg = get_grouped_bf16_with_c_config(m, n, k, num_sms, use_psum_layout, cd_address_bits % 16 == 0);
    } else {
        cfg = deep_gemm_bf16_common::get_best_configs(
            m, n, k, 1, num_sms, GemmType::MGroupedContiguous);
    }

    auto [num_sms_new, block_m, block_n, block_k, warp_m, warp_n, num_stages, smem_config] = cfg;
    const int expected_m = ceil_div<int64_t>(m, num_groups);
    auto SMSIZE = std::get<0>(smem_config);

    int kNumGroups = num_groups;
    const GemmType gemm_type = use_psum_layout ? GemmType::MGroupedContiguousWithPsumLayout
                                              : GemmType::MGroupedContiguous;
    using StrideA = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using StrideB = typename Runtime::InputStrideB;

    auto stride_A = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
    auto stride_B = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1));
    auto stride_D = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, n, 1));

    int32_t* grouped_layout = reinterpret_cast<int32_t*>(m_indices.data_ptr<int32_t>());
    // The validated no-pad overload passes one device address per expert in B.
    const bool indirect_b = rhs.scalar_type() == torch::kInt64;
    if (indirect_b) {
        // Sum of ceil(rows_i / block_m) is bounded by rounding once plus
        // one extra tile per split. Reserve a final grid stride for termination.
        const int64_t row_tiles = std::min<int64_t>(m, ceil_div<int64_t>(m, block_m) + num_groups - 1);
        const int64_t column_tiles = ceil_div<int64_t>(n, block_n);
        TORCH_CHECK(row_tiles * column_tiles + num_sms_new <= INT_MAX,
                    "expert projection exceeds the scheduler tile limit");
    }
    const auto* input_b = reinterpret_cast<const cutlass::bfloat16_t*>(rhs.data_ptr());
    cutlass::bfloat16_t* input_a = reinterpret_cast<cutlass::bfloat16_t*>(lhs.data_ptr<at::BFloat16>());
    cutlass::bfloat16_t* output = reinterpret_cast<cutlass::bfloat16_t*>(out.data_ptr<at::BFloat16>());

    const bool with_c = c.has_value();
    auto* source = with_c ? reinterpret_cast<cutlass::bfloat16_t*>(c->data_ptr<at::BFloat16>()) : output;
    // Stage C only in retired A/B slots; the epilogue reads any excess from C.
    // Both paths keep the shared-memory budget chosen by the A/B configuration.
    const bool stage_c = with_c && is_ppu1v5_device() && num_stages >= 2 &&
                         block_m % 16 == 0 && block_n % 16 == 0 &&
                         reinterpret_cast<uintptr_t>(source) % 16 == 0 && n % 8 == 0 &&
                         reinterpret_cast<uintptr_t>(output) % 16 == 0 &&
                         SMSIZE <= device_runtime->get_prop()->sharedMemPerBlockOptin;
    const char* kernel_name = stage_c ? "ppu0015_bf16_grouped_deep_gemm_contiguous_stage_c" :
                              with_c  ? "ppu0010_bf16_grouped_deep_gemm_contiguous_add_c" :
                              ScalarNoC ? "ppu0015_bf16_grouped_deep_gemm_contiguous_scalar" :
                                        "ppu0010_bf16_grouped_deep_gemm_contiguous";
    cutlass::KernelHardwareInfo hw_info;
    hw_info.device_id = 0;
    hw_info.cu_count = num_sms_new;
    dim3 const block = (block_m / warp_m) * (block_n / warp_n) * 32;
    dim3 grid = get_grid_shape(hw_info.cu_count);
    bool enable_sbo_overlap = false;
    const auto gemm_args = typename Runtime::GemmArguments{
        .mode = cutlass::gemm::GemmUniversalMode::kGemm,
        .problem_shape = {m, n, k, 1},
        .mainloopargs = {input_a, stride_A, input_b, stride_B},
        .epilogueargs =
            {
                {1.0f, with_c ? 1.0f : 0.0f},
                source,
                stride_D,
                output,
                stride_D,
            },
        .hw_info = hw_info,
        .scheduler = {(uint32_t)m, grouped_layout},
        .signal = nullptr};

    auto params = Runtime::to_underlying_arguments_rtc(gemm_args, nullptr, with_c);
    auto args = typename Runtime::Args{
        .launch_info = {block_m, block_n, block_k, warp_m, warp_n, kNumGroups, num_stages,
                        indirect_b ? "MGroupedIndirect" : use_psum_layout ? "MGroupedContiguousWithPsumLayout" : "MGroupedContiguous",
                        "Default", kernel_name, enable_sbo_overlap, with_c, stage_c},
        .launch_args = {grid, block, SMSIZE},
        .kernel_params = params};
    const auto& code = Runtime::generate(args);
    const auto& runtime = compiler->build(kernel_name, code);
    const auto& kernel = runtime->kernel;
    int blocks_per_cu = 0;
    if (SMSIZE > 0) {
        DG_HGGC_DRIVER_CHECK(lazy_hgFuncSetAttribute(kernel, HG_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, SMSIZE));
    }
    DG_HGGC_DRIVER_CHECK(hgOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu, kernel, block.x, SMSIZE));
    DG_HOST_ASSERT(blocks_per_cu > 0);
    args.launch_args.grid_dim.x *= blocks_per_cu;

    DgProfParam dg_prof_params;
    if (deep_gemm::profiling_enabled()) {
        dg_prof_params.set_params(gemm_type, false, std::string("bf16"), kNumGroups, m, n, k, expected_m,
                                  grouped_layout, current_stream());
        dg_prof_params.add_params("b_layout", BIsMNMajor ? "mn_major" : "k_major");
        if (use_psum_layout) {
            dg_prof_params.add_params("use_psum_layout", 1);
            dg_prof_params.add_params("replayable", 0);
        }
        if (with_c) {
            dg_prof_params.add_params("accumulate", source == output ? "alias" : "separate");
            dg_prof_params.add_params("stage_c", int(stage_c));
        }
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

        printf("[GroupedContiguous:]\n");
        printf("WithC:%d, StageC:%d\n", int(with_c), int(stage_c));
        printf("group:%d, problem:[%d, %d, %d]\n", num_groups, m, n, k);
        printf("num_sms:%d, max_active_tb_num:%d, threadblock_count:%d\n", num_sms_new, blocks_per_cu,
               args.launch_args.grid_dim.x);
        printf("ThreadblockShape[%d, %d, %d], expected_m:%d, WarpShape[%d, %d, %d], num_stages:%d\n", block_m,
               block_n, block_k, expected_m, warp_m, warp_n, block_k, num_stages);
        printf("SMSIZE:%d, vreg:%d, stack:%d\n",int(SMSIZE), int(numRegs), int(localSize));
    }

}

template <bool TransposeWeight>
static void grouped_bf16_expert_projection(const torch::Tensor& input, const torch::Tensor& weight_ptrs,
                                          const torch::Tensor& output, const torch::Tensor& ends) {
    TORCH_CHECK(input.is_cuda() && input.dim() == 2 && output.dim() == 2 && input.device() == output.device() &&
                input.scalar_type() == torch::kBFloat16 && output.scalar_type() == torch::kBFloat16 &&
                input.is_contiguous() && output.is_contiguous() && !input.is_neg() && !output.is_neg() && input.size(0) == output.size(0),
                "expected contiguous BF16 input and output on the same device with matching row counts");
    TORCH_CHECK(weight_ptrs.device() == input.device() && weight_ptrs.scalar_type() == torch::kInt64 &&
                weight_ptrs.dim() == 1 && weight_ptrs.is_contiguous() && !weight_ptrs.is_neg() &&
                ends.device() == input.device() && ends.scalar_type() == torch::kInt32 && ends.dim() == 1 &&
                ends.is_contiguous() && !ends.is_neg() && ends.numel() == weight_ptrs.numel() && ends.numel() > 0,
                "one device int64 weight address and int32 exclusive end per expert required");
    const auto m = input.size(0), n = output.size(1), k = input.size(1);
    TORCH_CHECK(m <= INT_MAX && n > 0 && n <= INT_MAX && n % 128 == 0 && k >= 192 && k <= INT_MAX &&
                k % 64 == 0 && ends.numel() <= INT_MAX - m / 128 && n / 128 <= 65535,
                "BF16 expert projection requires N divisible by 128 and K divisible by 64 with at least three stages");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(input.data_ptr()) | reinterpret_cast<uintptr_t>(output.data_ptr())) % 128 == 0,
                "BF16 expert projection requires aligned input and output");
    TORCH_CHECK(!contiguous_ranges_overlap(output, input) && !contiguous_ranges_overlap(output, ends) &&
                !contiguous_ranges_overlap(output, weight_ptrs),
                "expert projection output overlaps an input");
    const c10::DeviceGuard guard(input.device());
    TORCH_CHECK(get_ppu_arch() == AC_PPU0015, "expert projection requires PPU1.5");
    validate_compact_group_ends(ends, m);
    if (m == 0) return;
    // Large expert projections can use a full 256 x 256 tile and three load stages.
    std::optional<ConfigTuple> configs;
    if (m >= 256 * ends.numel() && n >= 256 && k >= 256)
        configs = ConfigTuple{get_num_sms(), 256, 256, 64, 64, 64, 3, {}};

    m_grouped_gemm_bf16_bf16_bf16_nt_contiguous_impl<!TransposeWeight, false>(
        input, weight_ptrs, output, ends, m, n, k, ends.numel(), configs, std::nullopt, /*use_psum_layout=*/true);
}

static std::pair<int, int> m_grouped_gemm_bf16_bf16_bf16_nt_masked_impl(const torch::Tensor& lhs, const torch::Tensor& rhs,
                                                         const torch::Tensor& out, const torch::Tensor& masked_m,
                                                         const int& m, const int& n, const int& k,
                                                         const int& num_groups, const int& expected_m,
                                                         std::optional<ConfigTuple> configs, int max_block_n,
                                                         bool enable_sbo_overlap, const torch::Tensor& signal) {
    int num_sms = get_num_sms();

    Config cfg;
    if (configs.has_value()) {
        auto [ns, bm, bn, bk, wm, wn, nst, _sc] = *configs;
        cfg = std::make_tuple(ns, bm, bn, bk, wm, wn, nst,
            deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk, 2));
    } else {
        cfg = deep_gemm_bf16_common::get_best_configs(
            expected_m, n, k, num_groups, num_sms, GemmType::MGroupedMasked, max_block_n);
    }

    auto [num_sms_new, block_m, block_n, block_k, warp_m, warp_n, num_stages, smem_config] = cfg;

    // int expected_m = ceil_div(m, num_groups);
    auto SMSIZE = std::get<0>(smem_config);

    int kNumGroups = num_groups;
    static constexpr GemmType kGemmType = GemmType::MGroupedMasked;
    using StrideA = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using StrideB = cute::Stride<int64_t, cute::Int<1>, int64_t>;

    auto stride_A = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
    auto stride_B = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1));
    auto stride_D = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, n, 1));

    int32_t* grouped_layout = reinterpret_cast<int32_t*>(masked_m.data_ptr<int32_t>());
    int32_t* signal_ptr = reinterpret_cast<int32_t*>(signal.data_ptr<int32_t>());

    cutlass::bfloat16_t* input_b = reinterpret_cast<cutlass::bfloat16_t*>(rhs.data_ptr<at::BFloat16>());
    cutlass::bfloat16_t* input_a = reinterpret_cast<cutlass::bfloat16_t*>(lhs.data_ptr<at::BFloat16>());
    cutlass::bfloat16_t* output = reinterpret_cast<cutlass::bfloat16_t*>(out.data_ptr<at::BFloat16>());

    cutlass::KernelHardwareInfo hw_info;
    hw_info.device_id = 0;
    hw_info.cu_count = num_sms_new;
    dim3 const block = (block_m / warp_m) * (block_n / warp_n) * 32;
    dim3 grid = get_grid_shape(hw_info.cu_count);
    const auto gemm_args = BF16GemmCutlass3Runtime::GemmArguments{
        .mode = cutlass::gemm::GemmUniversalMode::kGemm,
        .problem_shape = {m, n, k, 1},
        .mainloopargs = {input_a, stride_A, input_b, stride_B},
        .epilogueargs =
            {
                {1, 0},
                output,
                stride_D,
                output,
                stride_D,
            },
        .hw_info = hw_info,
        .scheduler = {(uint32_t)m, grouped_layout},
        .signal = signal_ptr};

    BF16GemmCutlass3Runtime::GemmKernelParams params =
        BF16GemmCutlass3Runtime::to_underlying_arguments_rtc(gemm_args, nullptr);

    auto args = BF16GemmCutlass3Runtime::Args{.launch_info = {block_m, block_n, block_k, warp_m, warp_n, kNumGroups,
                                                              num_stages, "MGroupedMasked", "Default",
                                                              "ppu0010_bf16_grouped_deep_gemm_masked", enable_sbo_overlap},
                                              .launch_args = {grid, block, SMSIZE},
                                              .kernel_params = params};
    const auto& code = BF16GemmCutlass3Runtime::generate(args);
    const auto& runtime = compiler->build("ppu0010_bf16_grouped_deep_gemm_masked", code);
    const auto& kernel = runtime->kernel;
    int blocks_per_cu = 0;
    HGresult result = hgOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu, kernel, block.x, SMSIZE);
    args.launch_args.grid_dim.x *= blocks_per_cu;

    DgProfParam dg_prof_params;
    if (deep_gemm::profiling_enabled()) {
        dg_prof_params.set_params(kGemmType, false, std::string("bf16"), kNumGroups, m, n, k, expected_m,
                                  grouped_layout, current_stream());
    }
    {
        auto profiling_guard = deep_gemm::show_gemm_ut(dg_prof_params);
        BF16GemmCutlass3Runtime::launch(runtime, args);
    }

    char* pEnv_params = std::getenv("show_log");
    if (pEnv_params && isdigit(*pEnv_params)) {
        int numRegs = 0, localSize = 0;
        hgFuncGetAttribute(&numRegs, HG_FUNC_ATTRIBUTE_NUM_REGS, kernel);
        hgFuncGetAttribute(&localSize, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel);

        printf("[GroupedMasked:]\n");
        printf("group:%d, problem:[%d, %d, %d]\n", num_groups, m, n, k);
        printf("num_sms:%d, max_active_tb_num:%d, threadblock_count:%d\n", num_sms_new, blocks_per_cu,
               args.launch_args.grid_dim.x);
        printf("ThreadblockShape[%d, %d, %d], expected_m:%d, WarpShape[%d, %d, %d], num_stages:%d\n", block_m,
               block_n, block_k, expected_m, warp_m, warp_n, block_k, num_stages);
        printf("SMSIZE:%d, vreg:%d, stack:%d\n",int(SMSIZE), int(numRegs), int(localSize));
    }

    return std::make_pair(block_m, ceil_div(n, block_n));
}

static void m_grouped_gemm_bf16_bf16_bf16_nt_nopad_impl(const torch::Tensor& lhs, const torch::Tensor& rhs,
                                                        const torch::Tensor& out, const torch::Tensor& m_indices,
                                                        const int& m, const int& n, const int& k, const int& num_groups,
                                                        std::optional<const torch::Tensor> m_rows,
                                                        std::optional<ConfigTuple> configs) {
    int BlockSize, ThreadPerN, NUM_UNROLL, SWZL_SIZE_M, NPerThread;
    bool SMALL_K;
    int num_sms = get_num_sms();
    int expected_m = ceil_div(m, num_groups);
    static constexpr GemmType kGemmType = GemmType::MGroupedNoPad;
    bool use_gemv = false;
    if ((k % 16 == 0 && ((m <= 2 * num_groups * 0.75 && k <= 32 * 8) || (m < 0.65 * num_groups && k > 256)) &&
         !is_ppu1v5_device()) ||
        (m < 0.8 * num_groups && is_ppu1v5_device())) {
        std::tie(BlockSize, ThreadPerN, NUM_UNROLL, SWZL_SIZE_M, NPerThread, SMALL_K) =
            deep_gemm_bf16_common::get_gemv_best_configs(m, n, k, num_groups, num_sms, torch::kBFloat16);
        if (ThreadPerN != -1) {
            // GemV kernel requires N % NPerBlock == 0: both the host-side grid_y
            // and the per-thread boundary check assume full N-tiles.  Fall back to
            // the general GEMM path when N is not a multiple of NPerBlock.
            int NPerBlock = NPerThread * BlockSize / ThreadPerN;
            if (n % NPerBlock == 0) {
                use_gemv = true;
            }
        }
    }
    int* layout_info = reinterpret_cast<int32_t*>(m_indices.data_ptr<int32_t>());
    if (use_gemv) {
        DgProfParam dg_prof_params;
        if (deep_gemm::profiling_enabled()) {
            dg_prof_params.set_params(GemmType::MGroupedNoPad, true, std::string("bf16"), num_groups, m, n, k, expected_m,
                                      layout_info, current_stream());
        }
        cutlass::bfloat16_t* converted_output = reinterpret_cast<cutlass::bfloat16_t*>(out.data_ptr<at::BFloat16>());
        auto gemmv_args = GemvRuntime::GemvtArgs{
            .N = n,
            .K = k,
            .a_ptr = lhs.data_ptr<at::BFloat16>(),
            .b_ptr = rhs.data_ptr<at::BFloat16>(),
            .c_ptr = converted_output,
            .topk_weights_ptr = nullptr,
            .alphaCol = nullptr,
            .alphaRow = nullptr,
            .num_tokens = m,
            .num_experts = num_groups,
            .expert_ids_ptr = layout_info,
            .stride_am = k,
            .stride_ak = 1,
            .stride_be = n * k,
            .stride_bk = 1,
            .stride_bn = k,
            .stride_cm = n,
            .stride_cn = 1,
        };
        using load_atype = int4;
        using src_type = __ppu_bfloat16;
        if (SMALL_K == false) {
            size_t grid_x = m;
            int NPerBlock = NPerThread * BlockSize / ThreadPerN;
            size_t grid_y = ceil_div(n, NPerBlock);
            gemmv_args.total_blocks = grid_x * grid_y;
            dim3 grid = grid_x * grid_y;
            dim3 block = BlockSize;
            // check GEMM_K alignment
            if (gemmv_args.K % (NUM_UNROLL * ThreadPerN * sizeof(load_atype) / sizeof(src_type)) != 0) {
                printf("K alignment mismatch, K = %d, NUM_UNROLL = %d, ThreadPerN = %d, sizeof(load_atype) = %d, "
                       "sizeof(src_type) = %d",
                       gemmv_args.K, NUM_UNROLL, ThreadPerN, sizeof(load_atype), sizeof(src_type));
                return;
            }
            auto args = GemvRuntime::Args{.launch_info = {BlockSize, ThreadPerN, NPerThread, NUM_UNROLL, SWZL_SIZE_M,
                                                          SMALL_K, "__ppu_bfloat16", "float", "ppu0010_batched_gemvt_kernel"},
                                          .launch_args = {grid, block, 0},
                                          .kernel_params = gemmv_args};
            const auto& code = GemvRuntime::generate(args);
            const auto& runtime = compiler->build("ppu0010_batched_gemvt_kernel", code);
            const auto& kernel = runtime->kernel;
            {
                auto profiling_guard = deep_gemm::show_gemm_ut(dg_prof_params);
                GemvRuntime::launch(runtime, args);
            }

            char* pEnv_params = std::getenv("show_log");
            if (pEnv_params && isdigit(*pEnv_params)) {
                int numRegs = 0, localSize = 0;
                hgFuncGetAttribute(&numRegs, HG_FUNC_ATTRIBUTE_NUM_REGS, kernel);
                hgFuncGetAttribute(&localSize, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel);

                printf("[GemV-BF16:]\n");
                printf("group:%d, problem:[%d, %d, %d]\n", num_groups, m, n, k);
                printf("BlockSize:%d, NPerThread:%d, ThreadPerN:%d, NPerBlock:%d, NUM_UNROLL:%d, SWZL_SIZE_M:%d\n",
                       BlockSize, NPerThread, ThreadPerN, NPerBlock, NUM_UNROLL, SWZL_SIZE_M);
                printf("threadblock_count:%d, vreg:%d, stack:%d\n", gemmv_args.total_blocks, int(numRegs),
                       int(localSize));
            }
            return;
        } else {
            size_t grid_x = gemmv_args.num_tokens;
            int NPerBlock = NPerThread * BlockSize / ThreadPerN;
            size_t grid_y = ceil_div(n, NPerBlock);
            gemmv_args.total_blocks = grid_x * grid_y;
            int MAX_K = NUM_UNROLL * ThreadPerN * sizeof(load_atype) / sizeof(src_type);
            int MIN_ALIGNMENT = 16 / sizeof(src_type); // for int4 copy

            if (gemmv_args.K > MAX_K) {
                printf("unsupported K, K = %d, MAX_K = %d, NUM_UNROLL = %d, ThreadPerN = %d, sizeof(load_atype) = %d, "
                       "sizeof(src_type) = %d",
                       gemmv_args.K, MAX_K, NUM_UNROLL, ThreadPerN, sizeof(load_atype), sizeof(src_type));
                return;
            }

            if (gemmv_args.stride_am % MIN_ALIGNMENT != 0 || gemmv_args.stride_bn % MIN_ALIGNMENT != 0) {
                printf("unsupported stride, stride_am = %d, stride_bn = %d\n", gemmv_args.stride_am,
                       gemmv_args.stride_bn);
                return;
            }
            dim3 grid = grid_x * grid_y;
            dim3 block = BlockSize;
            auto args =
                GemvRuntime::Args{.launch_info = {BlockSize, ThreadPerN, NPerThread, NUM_UNROLL, SWZL_SIZE_M, SMALL_K,
                                                  "__ppu_bfloat16", "float", "ppu0010_batched_gemvt_small_k_kernel"},
                                  .launch_args = {grid_x * grid_y, block, 0},
                                  .kernel_params = gemmv_args};
            const auto& code = GemvRuntime::generate(args);
            const auto& runtime = compiler->build("ppu0010_batched_gemvt_small_k_kernel", code);
            const auto& kernel = runtime->kernel;
            {
                auto profiling_guard = deep_gemm::show_gemm_ut(dg_prof_params);
                GemvRuntime::launch(runtime, args);
            }

            char* pEnv_params = std::getenv("show_log");
            if (pEnv_params && isdigit(*pEnv_params)) {
                int numRegs = 0, localSize = 0;
                hgFuncGetAttribute(&numRegs, HG_FUNC_ATTRIBUTE_NUM_REGS, kernel);
                hgFuncGetAttribute(&localSize, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel);

                printf("[GemV-BF16:]\n");
                printf("group:%d, problem:[%d, %d, %d]\n", num_groups, m, n, k);
                printf("BlockSize:%d, NPerThread:%d, ThreadPerN:%d, NPerBlock:%d, NUM_UNROLL:%d, SWZL_SIZE_M:%d\n",
                       BlockSize, NPerThread, ThreadPerN, NPerBlock, NUM_UNROLL, SWZL_SIZE_M);
                printf("threadblock_count:%d, vreg:%d, stack:%d\n", gemmv_args.total_blocks, int(numRegs),
                       int(localSize));
            }
            return;
        }
    }
    Config cfg;
    if (configs.has_value()) {
        auto [ns, bm, bn, bk, wm, wn, nst, _sc] = *configs;
        cfg = std::make_tuple(ns, bm, bn, bk, wm, wn, nst,
            deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk, 2));
    } else {
        cfg = deep_gemm_bf16_common::get_best_configs(
            expected_m, n, k, num_groups, num_sms, GemmType::MGroupedNoPad);
    }

    auto [num_sms_new, block_m, block_n, block_k, warp_m, warp_n, num_stages, smem_config] = cfg;

    // int expected_m = ceil_div(m, num_groups);
    auto SMSIZE = std::get<0>(smem_config);

    int kNumGroups = num_groups;

    using StrideA = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using StrideB = cute::Stride<int64_t, cute::Int<1>, int64_t>;

    auto stride_A = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
    auto stride_B = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1));
    auto stride_D = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, n, 1));

    cutlass::bfloat16_t* input_b = reinterpret_cast<cutlass::bfloat16_t*>(rhs.data_ptr<at::BFloat16>());
    cutlass::bfloat16_t* input_a = reinterpret_cast<cutlass::bfloat16_t*>(lhs.data_ptr<at::BFloat16>());
    cutlass::bfloat16_t* output = reinterpret_cast<cutlass::bfloat16_t*>(out.data_ptr<at::BFloat16>());

    cutlass::KernelHardwareInfo hw_info;
    hw_info.device_id = 0;
    hw_info.cu_count = num_sms_new;
    dim3 const block = (block_m / warp_m) * (block_n / warp_n) * 32;
    dim3 grid = get_grid_shape(hw_info.cu_count);
    bool enable_sbo_overlap = false;
    at::Tensor m_rows_tensor;

    if (!m_rows.has_value() || !m_rows->defined()) {
        // counts = torch.bincount(m_indices)
        at::Tensor counts = at::bincount(m_indices);

        int64_t min_n = std::min<int64_t>(counts.size(0), num_groups);

        at::Tensor experts_for_rows =
            at::zeros({num_groups}, at::TensorOptions().dtype(at::kInt).device(m_indices.device()));

        if (min_n > 0) {
            // experts_for_rows[:min_n] = counts[:min_n]
            experts_for_rows.narrow(0, 0, min_n).copy_(counts.narrow(0, 0, min_n).to(at::kInt));
        }

        m_rows_tensor = experts_for_rows;
    } else {
        m_rows_tensor = *m_rows;
    }
    int64_t block_m_info_size = (num_groups + ceil_div(m + 1 - num_groups, block_m)) * 4;

    at::Tensor block_m_info =
        at::empty({block_m_info_size}, at::TensorOptions().dtype(at::kInt).device(m_rows_tensor.device()));
    // int* layout_info = grouped_layout;
    layout_info = reinterpret_cast<int32_t*>(m_rows_tensor.data_ptr<int32_t>());
    bool kIsNoPadPreprocessLayout = kNumGroups >= 128;
    if (kIsNoPadPreprocessLayout) {
        uint32_t block_size = std::max(32, next_power_of_two(kNumGroups));
        auto compute_block_info_args = PPU0010_ComputeBlockInfoKernelRuntime::Args{
            // reinterpret_cast<const uint32_t*>(m_rows_tensor.data_ptr<int32_t>())
            .launch_attr_args = {reinterpret_cast<const uint32_t*>(m_rows_tensor.data_ptr<int32_t>()), kNumGroups,
                                 reinterpret_cast<uint32_t*>(
                                     block_m_info.data_ptr<
                                         int32_t>())}, // reinterpret_cast<uint32_t*>(block_m_info.data_ptr<int32_t>())
            .launch_args = {1, block_size, 0},
        };
        const auto& code_blockinfo = PPU0010_ComputeBlockInfoKernelRuntime::generate(block_m);
        const auto& runtime_blockinfo = compiler->build("ppu0010_computeBlockInfoKernel", code_blockinfo);
        PPU0010_ComputeBlockInfoKernelRuntime::launch(runtime_blockinfo, compute_block_info_args);
        layout_info = reinterpret_cast<int32_t*>(block_m_info.data_ptr<int32_t>());
    }
    const auto gemm_args = BF16GemmCutlass3Runtime::GemmArguments{
        .mode = cutlass::gemm::GemmUniversalMode::kGemm,
        .problem_shape = {m, n, k, 1},
        .mainloopargs = {input_a, stride_A, input_b, stride_B},
        .epilogueargs =
            {
                {1, 0},
                output,
                stride_D,
                output,
                stride_D,
            },
        .hw_info = hw_info,
        .scheduler = {(uint32_t)m, layout_info},
        .signal = nullptr};

    BF16GemmCutlass3Runtime::GemmKernelParams params =
        BF16GemmCutlass3Runtime::to_underlying_arguments_rtc(gemm_args, nullptr);
    auto args = BF16GemmCutlass3Runtime::Args{.launch_info = {block_m, block_n, block_k, warp_m, warp_n, kNumGroups,
                                                              num_stages, "MGroupedNoPad", "Default",
                                                              "ppu0010_bf16_grouped_deep_gemm_NoPad", false},
                                              .launch_args = {grid, block, SMSIZE},
                                              .kernel_params = params};
    const auto& code = BF16GemmCutlass3Runtime::generate(args);
    const auto& runtime = compiler->build("ppu0010_bf16_grouped_deep_gemm_NoPad", code);
    const auto& kernel = runtime->kernel;
    int blocks_per_cu = 0;
    HGresult result = hgOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu, kernel, block.x, SMSIZE);
    args.launch_args.grid_dim.x *= blocks_per_cu;

    DgProfParam dg_prof_params;
    if (deep_gemm::profiling_enabled()) {
        dg_prof_params.set_params(kGemmType, false, std::string("bf16"), kNumGroups, m, n, k, expected_m,
                                  m_rows_tensor.data_ptr<int32_t>(), current_stream());
    }
    {
        auto profiling_guard = deep_gemm::show_gemm_ut(dg_prof_params);
        BF16GemmCutlass3Runtime::launch(runtime, args);
    }

    char* pEnv_params = std::getenv("show_log");
    if (pEnv_params && isdigit(*pEnv_params)) {
        int numRegs = 0, localSize = 0;
        hgFuncGetAttribute(&numRegs, HG_FUNC_ATTRIBUTE_NUM_REGS, kernel);
        hgFuncGetAttribute(&localSize, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel);

        printf("[GroupedNoPad:]\n");
        printf("group:%d, problem:[%d, %d, %d]\n", num_groups, m, n, k);
        printf("num_sms:%d, max_active_tb_num:%d, threadblock_count:%d\n", num_sms_new, blocks_per_cu,
               args.launch_args.grid_dim.x);
        printf("ThreadblockShape[%d, %d, %d], expected_m:%d, WarpShape[%d, %d, %d], num_stages:%d\n", block_m,
               block_n, block_k, expected_m, warp_m, warp_n, block_k, num_stages);
        printf("SMSIZE:%d, vreg:%d, stack:%d\n",int(SMSIZE), int(numRegs), int(localSize));
    }


}

} // namespace deep_gemm
