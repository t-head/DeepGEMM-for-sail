#pragma once

#include <torch/python.h>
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
#include "../../utils/layout.hpp"
#include "ppuxx_layout.hpp"
#include "../../utils/layout_type_name.hpp"
#include "cute/arch/mma.hpp"
#include "../heuristics/common_fp8.hpp"
#include <deep_gemm/scheduler/scheduler_cutlass3.cuh>
#include <deep_gemm/common/gemm_occ_model.cuh>
#include "cutlass/gemm/gemm.h"
#include "util/include/cutlass/util/packed_stride.hpp"
#include "cutlass/detail/blockwise_scale_layout.hpp"
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/common/profiling_interface.cuh>
#include "int8_gemm.hpp"

using namespace deep_gemm_fp8_common;
namespace deep_gemm {

class ComputeBlockInfoKernelRuntime final : public LaunchRuntime<ComputeBlockInfoKernelRuntime> {
public:
    struct ComputeBlockInfoArguments {
        const uint32_t* grouped_layout;
        const uint32_t num_groups;
        uint32_t* block_m_info;
    };

    struct Args {
        ComputeBlockInfoArguments launch_attr_args;
        LaunchArgs launch_args;
    };

    static std::string generate_impl(const int BlockM) {
        return fmt::format(
            R"(
extern "C"
__global__ void computeBlockInfoKernel(
    const uint32_t* __restrict__ group_num_list,
    const uint32_t group_num,
    uint32_t* __restrict__ block_info)
{{
    constexpr int32_t BlockM = {};
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t warp_id = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
    const uint32_t num_warps = blockDim.x / 32;
    uint32_t group_val = tid < group_num ? group_num_list[tid] : 0;
    uint32_t block_val = (group_val + BlockM - 1) / BlockM;
    uint32_t warp_group_scan = group_val;
    uint32_t warp_block_scan = block_val;

    for (uint32_t offset = 1; offset < 32; offset *= 2) {{
        uint32_t tmp_group = __shfl_up_sync(0xFFFFFFFF, warp_group_scan, offset);
        uint32_t tmp_block = __shfl_up_sync(0xFFFFFFFF, warp_block_scan, offset);
        if (lane >= offset) {{
            warp_group_scan += tmp_group;
            warp_block_scan += tmp_block;
        }}
    }}

    __shared__ uint32_t warp_group_totals[32];
    __shared__ uint32_t warp_block_totals[32];

    if (lane == 31) {{
        warp_group_totals[warp_id] = warp_group_scan;
        warp_block_totals[warp_id] = warp_block_scan;
    }}
    __syncthreads();

    __shared__ uint32_t warp_group_prefix[32];
    __shared__ uint32_t warp_block_prefix[32];

    if (warp_id == 0) {{
        uint32_t group_sum = 0;
        uint32_t block_sum = 0;
        for (uint32_t w = 0; w < num_warps; ++w) {{
            warp_group_prefix[w] = group_sum;
            warp_block_prefix[w] = block_sum;
            group_sum += warp_group_totals[w];
            block_sum += warp_block_totals[w];
        }}
        if (tid == 0) {{
            *block_info = block_sum;
        }}
    }}
    __syncthreads();

    uint32_t group_prefix = warp_group_prefix[warp_id];
    uint32_t block_prefix = warp_block_prefix[warp_id];
    uint32_t warp_group_exclusive = warp_group_scan - group_val;
    uint32_t warp_block_exclusive = warp_block_scan - block_val;
    uint32_t global_group_prefix = group_prefix + warp_group_exclusive;
    uint32_t global_block_prefix = block_prefix + warp_block_exclusive;

    uint32_t base_offset = global_block_prefix * 4;
    uint32_t* output_info = block_info + 4;
    for (uint32_t i = 0; i < block_val; ++i) {{
        uint32_t block_idx = base_offset + i * 4;
        output_info[block_idx]     = tid;          // group_idx
        output_info[block_idx + 1] = group_val;    // group_num
        output_info[block_idx + 2] = global_block_prefix; // block_in_group
        output_info[block_idx + 3] = global_group_prefix; // prefix_group_sum
    }}
}}
)",
            BlockM);
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.launch_attr_args.grouped_layout,
                                            args.launch_attr_args.num_groups, args.launch_attr_args.block_m_info));
    }
};

template <bool ScaleAKMajor, bool RowBias = false>
class FP8GemmRuntimeT final : public LaunchRuntime<FP8GemmRuntimeT<ScaleAKMajor, RowBias>> {
public:
    using ScaleGranularityShape = cute::Shape<cute::_1, cute::_128, cute::_128>;
    using ScaleConfig =
        decltype(cutlass::detail::ppu_trivial_blockwise_scale_config<ScaleGranularityShape, ScaleAKMajor, true>(
            ScaleGranularityShape{}));
    using LayoutSFA = decltype(ScaleConfig::deduce_layoutSFA()); // Layout type for SFA matrix operand
    using LayoutSFB = decltype(ScaleConfig::deduce_layoutSFB());
    using GemmUniversalMode = cutlass::gemm::GemmUniversalMode;

    using GemmProblemSize = cute::tuple<int32_t, int32_t, int32_t, int32_t>;

    struct MainLoopArguments {
        cutlass::float_e4m3_t* ptr_A;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_A;
        cutlass::float_e4m3_t* ptr_B;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_B;
        uint32_t mma_promotion_interval = 4;
        float* ptr_scale_A;
        LayoutSFA layout_SFA;
        float* ptr_scale_B;
        LayoutSFB layout_SFB;
    };

    struct LinearCombinationArgs {
        float alpha = 1.0f;               ///< scales accumulators
        float beta = 0.0f;                ///< scales source tensor
        float const* alpha_ptr = nullptr; ///< pointer to accumulator scalar - if not null, loads it from memory
        float const* beta_ptr = nullptr;  ///< pointer to source scalar - if not null, loads it from memory
        float const* const* alpha_ptr_array = nullptr; ///< array of pointers to accumulator scalar per group/batch
        float const* const* beta_ptr_array = nullptr;  ///< array of pointers to source scalar per group/batch
                                                       // float scale_a = float(1);
                                                       // float scale_b = float(1);
                                                       // float scale_c = float(1);
                                                       // float scale_d = float(1);
                                                       // float const* scale_a_ptr = nullptr;
                                                       // float const* scale_b_ptr = nullptr;
                                                       // float const* scale_c_ptr = nullptr;
                                                       // float const* scale_d_ptr = nullptr;
    };

    // Epilogue
    struct EpilogueArgs {
        LinearCombinationArgs callback;
        cutlass::bfloat16_t* ptr_C;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_C;

        cutlass::bfloat16_t* ptr_D;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_D;
    };

    struct LaunchInfo {
        int block_m, block_n, block_k, warp_m, warp_n, num_groups, num_stages;
        std::string gemm_type, kernel_strategy, kernel_name;
        bool enable_sbo_overlap;
        bool row_first_store = false;
        bool segmented_a = false;
        int row_tile_group = 2;
        bool group_columns = false;
        bool segmented_column_pipeline = false;
    };

    // Main Arguments
    struct GemmArguments {
        GemmUniversalMode mode;
        GemmProblemSize problem_shape;
        MainLoopArguments mainloopargs;
        EpilogueArgs epilogueargs;
        cutlass::KernelHardwareInfo hw_info;
        TileSchedulerArguments scheduler{};
        int32_t* signal{nullptr};
    };

    using CollectiveMainloopParams = MainLoopArguments;
    using CollectiveEpilogueParams = EpilogueArgs;

    struct GemmKernelParams {
        GemmUniversalMode mode;
        GemmProblemSize problem_shape;
        CollectiveMainloopParams collective_mainloop_params;
        CollectiveEpilogueParams collective_epilogue_params;
        cutlass::KernelHardwareInfo hw_info;
        TileSchedulerArguments scheduler;
        void* workspace{nullptr}; // workspace,
        int32_t* signal{nullptr};
    };

    struct Args {
        LaunchInfo launch_info;
        LaunchArgs launch_args;
        GemmKernelParams kernel_params;
    };

    static GemmKernelParams to_underlying_arguments_rtc(GemmArguments args, void* workspace) {
        auto problem_shape = args.problem_shape;
        auto problem_shape_MNKL = cute::append<4>(problem_shape, 1);
        // Get SM count if needed, otherwise use user supplied SM count
        int sm_count = args.hw_info.cu_count;
        if (sm_count <= 0) {
            CUTLASS_TRACE_HOST(
                "  WARNING: Arguments do not include a valid SM count.\n"
                "  For optimal performance, populate the arguments KernelHardwareInfo struct with the SM count.");
            sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(args.hw_info.device_id);
        }

        CUTLASS_TRACE_HOST("to_underlying_arguments(): Setting persistent grid SM count to " << sm_count);

        cutlass::KernelHardwareInfo hw_info{args.hw_info.device_id, sm_count};

        uint32_t problem_shape_m = cute::get<0>(problem_shape_MNKL);

        return {args.mode, problem_shape,  args.mainloopargs, args.epilogueargs,
                hw_info,   args.scheduler, workspace,         args.signal};
    }

    // Keep this key in sync with the arguments formatted by generate_impl below.
    // PpuHwParams is an immutable process singleton, as is the generated include hash.
    static auto compile_key(const Args& args) {
        const auto& info = args.launch_info;
        return std::make_tuple(cute::get<1>(args.kernel_params.problem_shape),
                               cute::get<2>(args.kernel_params.problem_shape),
                               info.block_m, info.block_n, info.block_k, info.num_groups,
                               info.warp_m, info.warp_n, info.num_stages, info.gemm_type,
                               info.kernel_strategy, info.enable_sbo_overlap,
                               info.kernel_name, args.launch_args.smem_size, ScaleAKMajor, info.row_first_store,
                               info.segmented_a, info.row_tile_group, info.group_columns, info.segmented_column_pipeline);
    }

    static std::string generate_impl(const Args& args, const char* header = "deep_gemm/impls/fp8_gemm.cuh",
                                     const char* kernel = "DeepGemmUniversal", const char* scale_n = "cute::_128",
                                     const char* extra_header = "", const char* op = "GemmKernel") {
        // Query device hardware constants from the driver and inject into generated kernel (see gemm_occ_model.cuh).
        const PpuHwParams& hw = PpuHwParams::instance();
        return fmt::format(
            R"(
#include <{18}>
#define DG_SEGMENTED_LAYOUT_ONLY
#include <deep_gemm/experimental/fp8_gemm_nt_segmented_k.cuh>
#undef DG_SEGMENTED_LAYOUT_ONLY
{29}#include <deep_gemm/common/gemm_occ_model.cuh>
namespace deep_gemm {{
using namespace cute;
using cutlass::KernelHardwareInfo;

// Injected device hardware constants (host-side hggcDeviceGetAttribute query).
constexpr int kHwTsmPerCu         = {13};
constexpr int kHwMaxThreadsPerCta = {14};
constexpr int kHwMaxWarpsPerCu    = {15};
constexpr int kHwTotalVregPerCu   = {16};

constexpr int SHAPE_N = {0};
constexpr int SHAPE_K = {1};
constexpr int BLOCK_M = {2};
constexpr int BLOCK_N = {3};
constexpr int BLOCK_K = {4};
constexpr int NUM_GROUPS = {5};
constexpr int WARP_M = {6};
constexpr int WARP_N = {7};
constexpr int STAGES = {8};

static constexpr GemmType kGemmType = GemmType::{9};
static constexpr KernelStrategy kKernelStrategy = KernelStrategy::{10}; //Default;
static constexpr bool kEnableSboOverlap = {11};

using ScaleGranularityShape = cute::Shape<cute::_1,{20},cute::_128>;
using ScaleConfig         = decltype(cutlass::detail::ppu_trivial_blockwise_scale_config<ScaleGranularityShape, {22}, true>(ScaleGranularityShape{{}}));
using LayoutSFA           = decltype(ScaleConfig::deduce_layoutSFA());                     // Layout type for SFA matrix operand
using LayoutSFB           = decltype(ScaleConfig::deduce_layoutSFB());
static constexpr bool kUseNStageKernel = (!{25} || {28}) && SHAPE_K <= 512 && (SHAPE_N % (BLOCK_N * KernelAiuMultistageOnN::N_EXPAND) == 0)
                                          && (BLOCK_K == 128) && (SHAPE_K % BLOCK_K == 0) && STAGES == 2;
constexpr int N_EXPAND = kUseNStageKernel ? KernelAiuMultistageOnN::N_EXPAND : 1;

using TileScheduler = DeepGemmScheduler<
  kGemmType,
  SHAPE_N,
  SHAPE_K,
  BLOCK_M,
  BLOCK_N * N_EXPAND,
  NUM_GROUPS,
  ceil_div((uint32_t)SHAPE_N, (uint32_t)(BLOCK_N * N_EXPAND)),
  {26},
  EpilogueType::Default,
  false,
  {27}
>;

static constexpr bool UseAIU = true;
// A matrix configuration
using         ElementA    = cutlass::float_e4m3_t;                          // Element type for A matrix operand
using         LayoutA     = cutlass::layout::RowMajor;                      // Layout type for A matrix operand
static constexpr int AlignmentA  = UseAIU ? 1 : 128 / cutlass::sizeof_bits<ElementA>::value;    // Memory access granularity/alignment of A matrix in units of elements (up to 16 bytes)

// B matrix configuration
using         ElementB    = cutlass::float_e4m3_t;                          // Element type for B matrix operand
using         LayoutB     = cutlass::layout::ColumnMajor;                   // Layout type for B matrix operand
static constexpr int AlignmentB  = UseAIU ? 1 : 128 / cutlass::sizeof_bits<ElementB>::value;    // Memory access granularity/alignment of B matrix in units of elements (up to 16 bytes)

// D matrix configuration
using         ElementD    = cutlass::bfloat16_t;
using         LayoutD     = cutlass::layout::RowMajor;
static constexpr int AlignmentD  = 128 / cutlass::sizeof_bits<ElementD>::value;

// C matrix configuration
using         ElementC    = ElementD;
using         LayoutC     = LayoutD;
static constexpr int AlignmentC  = AlignmentD;

using ArchTag = cutlass::arch::PPU0015;

// Core kernel configurations
using ElementAccumulator  = float;                                          // Element type for internal accumulation
using ElementCompute      = float;                                          // Element type for epilogue computation
using ElementScalar    = ElementCompute;
using DenseMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
  ArchTag, cutlass::arch::OpClassTensorOp,
  ElementA, cute::tuple<LayoutA, LayoutSFA>, AlignmentA,
  ElementB, cute::tuple<LayoutB, LayoutSFB>, AlignmentB,
  ElementAccumulator,  // ElementAccumulator
  Shape<Int<BLOCK_M>, Int<BLOCK_N>, Int<BLOCK_K>>,
  Shape<Int<WARP_M>, Int<WARP_N>, Int<BLOCK_K>>,
  Int<STAGES>,
  cutlass::gemm::KernelAiuMultistageWithBlockWiseScale
>::CollectiveOp;
using CollectiveMainloop = cute::conditional_t<{25}, dense_fused::SegmentedFp8Mainloop<DenseMainloop, SHAPE_K>, DenseMainloop>;

using EpilogueDispatchPolicy = cutlass::epilogue::EpilogueSimtVectorized;
using EpilogueTileType = cutlass::epilogue::collective::EpilogueTileAuto;
using CollectiveEpilogueWithTsm = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag, cutlass::arch::OpClassTensorOp,
    Shape<Int<BLOCK_M>, Int<BLOCK_N>, Int<BLOCK_K>>, 
    Shape<Int<WARP_M>, Int<WARP_N>, Int<BLOCK_K>>,
    EpilogueTileType,
    ElementCompute, ElementCompute,
    ElementC, LayoutC, AlignmentC,
    ElementD, LayoutD, AlignmentD,
    EpilogueDispatchPolicy
  >::CollectiveOp;

// Epilogue
static constexpr bool IsAligedN = SHAPE_N % BLOCK_N == 0 ? true : false;
// reduce vreg to use ScaleType::Nothing for alpha=1 & beta=0
using DefaultEpilogueNoTsm = typename cutlass::epilogue::collective::DefaultEpilogueNoTsm<
    cutlass::detail::TagToStrideA_t<LayoutC>,
    cutlass::detail::TagToStrideA_t<LayoutC>,
    cutlass::epilogue::thread::LinearCombination<ElementC, 2, float, float, cutlass::epilogue::thread::ScaleType::Nothing>,
    cutlass::gemm::EpilogueDefault,
    IsAligedN>;
using CollectiveEpilogueNoTsm = cute::conditional_t<{23}, Fp8RowBiasEpilogue<DefaultEpilogueNoTsm, {24}>, DefaultEpilogueNoTsm>;
static constexpr bool EpilogueWithTsm = false;
using CollectiveEpilogue = typename cutlass::platform::conditional<
    EpilogueWithTsm,
    CollectiveEpilogueWithTsm,
    CollectiveEpilogueNoTsm
>::type;

using GemmKernel = {19}<
  Shape<int,int,int,int>,
  cute::conditional_t<{23} && BLOCK_K == 128 && SHAPE_K >= STAGES * 128 && !kUseNStageKernel,
                      cutlass::gemm::collective::BiasPipeline<CollectiveMainloop, (SHAPE_K + 127) / 128>,
                      CollectiveMainloop>,
  CollectiveEpilogue,
  TileScheduler,
  kEnableSboOverlap,
  kUseNStageKernel
>;
static_assert(GemmKernel::SharedStorageSize == {17}, "FP8 shared storage size differs from host");
static_assert(sizeof(typename CollectiveEpilogue::Params) == {21}, "FP8 epilogue ABI differs from host");

// scale-A cp.async address keeps a 64-bit global address and a 32-bit shared
// address, for 3 VREGs; A/B use the AIU load path.
constexpr int kVregOverhead = 3;
using GemmOcc = GemmOccModel<BLOCK_M, BLOCK_N, BLOCK_K, WARP_M, WARP_N, BLOCK_K, GemmKernel::SharedStorageSize,
                            cute::sizeof_bits_v<ElementA>, cute::sizeof_bits_v<ElementB>,
                            cute::sizeof_bits_v<ElementCompute>,
                            kHwTsmPerCu, kHwMaxThreadsPerCta, kHwMaxWarpsPerCu, kHwTotalVregPerCu,
                            true, kVregOverhead>;

extern "C"
__launch_bounds__(GemmKernel::MaxThreadsPerBlock, GemmOcc::kMinBlocksPerMultiprocessor)
__global__ void {12}(
  typename GemmKernel::Params params
) {{
  extern __shared__ char smem[];
  {30} op;
  op(params, smem);
}}
}}
)",
            cute::get<1>(args.kernel_params.problem_shape), cute::get<2>(args.kernel_params.problem_shape),
            args.launch_info.block_m, args.launch_info.block_n, args.launch_info.block_k, args.launch_info.num_groups,
            args.launch_info.warp_m, args.launch_info.warp_n, args.launch_info.num_stages, args.launch_info.gemm_type,
            args.launch_info.kernel_strategy, args.launch_info.enable_sbo_overlap, args.launch_info.kernel_name,
            hw.tsm_per_cu, hw.max_threads_per_cta, hw.max_warps_per_cu, hw.total_vreg_per_cu,
            args.launch_args.smem_size, header, kernel, scale_n, sizeof(EpilogueArgs), ScaleAKMajor,
            RowBias, args.launch_info.row_first_store, args.launch_info.segmented_a, args.launch_info.row_tile_group,
            args.launch_info.group_columns, args.launch_info.segmented_column_pipeline, extra_header, op);
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.kernel_params));
    }
};

// Separate runtime types keep the include hash and the cooperative launch
// attributes local to segmented A. The dense launch stays unchanged.
template <class Base>
struct SegmentedTailRuntime final : LaunchRuntime<SegmentedTailRuntime<Base>> {
    using Args = typename Base::Args;
    static auto compile_key(const Args& args) { return Base::compile_key(args); }

    static std::string generate_impl(const Args& args) {
        return Base::generate_impl(args, "deep_gemm/impls/fp8_gemm.cuh", "DeepGemmUniversal", "cute::_128",
                                   "#include <deep_gemm/experimental/segmented_tail.cuh>\n",
                                   "dense_fused::SegmentedTail<GemmKernel, SHAPE_N, SHAPE_K>");
    }

    static void launch_impl(const KernelHandle& kernel, LaunchConfigHandle config, Args args) {
        LaunchAttrHandle attr{};
#if HGGCRT_VERSION >= 12080 and defined(DG_JIT_USE_RUNTIME_API)
        attr.id = hggcLaunchAttributeCooperative;
        attr.val.cooperative = 1;
#else
        attr.id = HG_LAUNCH_ATTRIBUTE_COOPERATIVE;
        attr.value.cooperative = 1;
#endif
        config.attrs = &attr;
        config.numAttrs = 1;
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.kernel_params));
    }
};

template <class Base>
struct SegmentedPanelRuntime final : LaunchRuntime<SegmentedPanelRuntime<Base>> {
    using Args = typename Base::Args;
    static auto compile_key(const Args& args) { return Base::compile_key(args); }
    static std::string generate_impl(const Args& args) {
        return Base::generate_impl(args, "deep_gemm/impls/fp8_gemm.cuh", "DeepGemmUniversal", "cute::_128",
                                   "#include <deep_gemm/experimental/segmented_panel.cuh>\n",
                                   "dense_fused::SegmentPanelKernel<GemmKernel, SHAPE_K>");
    }
    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        Base::launch_impl(kernel, config, args);
    }
};

using ConfigTuple = std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>;

using FP8GemmRuntime = FP8GemmRuntimeT<false>;

template <typename Runtime = FP8GemmRuntime>
inline typename Runtime::GemmArguments make_fp8_dense_gemm_args(
        const torch::Tensor& lhs, const torch::Tensor& lhs_scales,
        const torch::Tensor& rhs, const torch::Tensor& rhs_scales,
        const torch::Tensor& out, int m, int n, int k, int num_sms) {
    using Stride = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using ScaleConfig = typename Runtime::ScaleConfig;
    const auto shape = cute::make_shape(m, n, k, 1);
    const auto sd = cutlass::make_cute_packed_stride(Stride{}, cute::make_shape(m, n, 1));
    return {
        .mode = cutlass::gemm::GemmUniversalMode::kGemm,
        .problem_shape = shape,
        .mainloopargs = {reinterpret_cast<cutlass::float_e4m3_t*>(lhs.data_ptr<at::Float8_e4m3fn>()),
                         cutlass::make_cute_packed_stride(Stride{}, cute::make_shape(m, k, 1)),
                         reinterpret_cast<cutlass::float_e4m3_t*>(rhs.data_ptr<at::Float8_e4m3fn>()),
                         cutlass::make_cute_packed_stride(Stride{}, cute::make_shape(n, k, 1)), 4,
                         lhs_scales.data_ptr<float>(), ScaleConfig::tile_atom_to_shape_SFA(shape),
                         rhs_scales.data_ptr<float>(), ScaleConfig::tile_atom_to_shape_SFB(shape)},
        .epilogueargs = {{1, 0}, nullptr, sd, reinterpret_cast<cutlass::bfloat16_t*>(out.data_ptr<at::BFloat16>()), sd},
        .hw_info = {0, num_sms},
        .scheduler = {static_cast<uint32_t>(m), nullptr},
    };
}

struct SegmentedNStageTile {
    static constexpr int kSegmentWidth = 256;
    static constexpr int kSegments = 2;
    static constexpr int kRows = 64, kColumns = 128, kReduction = 128;
    static constexpr int kWarpRows = 32, kWarpColumns = 32, kStages = 2;
    static constexpr int kColumnPanels = 4;
    static constexpr int kMinimumRowPanels = 2, kTilesPerCu = 3;
    static constexpr int kColumnsPerCta = kColumnPanels * kColumns;

    static bool has_work(int m, int n, int k, int num_sms) {
        const int64_t row_panels = ceil_div(m, kRows);
        return k == kSegments * kSegmentWidth && n % kColumnsPerCta == 0 &&
            m >= kMinimumRowPanels * kRows &&
            row_panels * (n / kColumnsPerCta) >= kTilesPerCu * num_sms;
    }
};

template <bool ScaleAKMajor = false, bool RowBias = false>
static bool fp8_gemm(const torch::Tensor& lhs, const torch::Tensor& lhs_scales, const torch::Tensor& rhs,
                     const torch::Tensor& rhs_scales, const torch::Tensor& out, const int& m, const int& n,
                     const int& k, std::optional<ConfigTuple> configs = std::nullopt,
                     std::optional<int64_t> lhs_row_stride = std::nullopt,
                     const torch::Tensor* bias = nullptr) {
    using Runtime = FP8GemmRuntimeT<ScaleAKMajor, RowBias>;
    const auto scale_a = [&] {
        if constexpr (ScaleAKMajor) return lhs_scales;
        else return get_mn_major_tma_aligned_tensor(lhs_scales);
    }();
    int num_sms = get_num_sms();

    ConfigTuple selected_config;
    if (configs.has_value()) {
        auto [ns, bm, bn, bk, wm, wn, nst, _sc] = *configs;
        selected_config = std::make_tuple(ns, bm, bn, bk, wm, wn, nst,
            deep_gemm_fp8_common::get_smem_config(nst, k, bm, bn, bk));
    } else {
        selected_config = deep_gemm_fp8_common::get_best_configs(m, n, k, 1, num_sms);
    }

    if constexpr (RowBias) {
        constexpr int kDecodeRows = 16, kDecodeColumns = 64, kDecodeWarpColumns = 16;
        constexpr int kDecodeK = 128, kDecodeStages = 4, kMinRings = 2;
        const auto props = device_runtime->get_prop();
        const bool full_device = num_sms == props->multiProcessorCount;
        const bool adaptive = !configs && full_device && get_ppu_arch() == AC_PPU0015;
        // Decode fits in one row tile. A narrower column tile can fill idle
        // CUs without rereading the weights across multiple row tiles.
        if (adaptive && m <= kDecodeRows && n % kDecodeColumns == 0 && n / kDecodeColumns >= num_sms &&
            k % kDecodeK == 0 && k / kDecodeK >= kMinRings * kDecodeStages) {
            const int64_t cache = props->l2CacheSize;
            const int64_t scales = (int64_t(m) + ceil_div(n, kDecodeK)) * (k / kDecodeK) * sizeof(float);
            const int64_t inputs = (int64_t(m) + n) * k;
            const int64_t output = out.nbytes() + n * out.element_size();
            const bool resident = inputs + scales + output <= cache;
            const bool underfilled = std::get<0>(selected_config) < num_sms &&
                int64_t(n) * k >= 2 * cache && n / kDecodeColumns >= 2 * num_sms;
            if (resident || underfilled) {
                selected_config = deep_gemm_fp8_common::make_config_result(
                    num_sms, k, kDecodeRows, kDecodeColumns, kDecodeK, kDecodeRows, kDecodeWarpColumns, kDecodeStages);
            }
        }

        // When a partial K panel follows a full ring, double the N span
        // to amortize the final panel and bias loads over a wider tile.
        if (adaptive && k % 128 && k >= 512 && n % 256 == 0 &&
            int64_t(m / 192) * (n / 256) >= num_sms) {
            selected_config = deep_gemm_fp8_common::make_config_result(
                num_sms, k, 192, 256, 128, 48, 64, 4);
        }
        constexpr int kBlockM = 96, kBlockN = 128, kBlockK = 128;
        constexpr int kWarpM = 48, kWarpN = 32;
        constexpr int kStages = 2, kTailStages = 3, kWaves = 2;
        const int panels = ceil_div(k, kBlockK);
        const bool partial_k = k % kBlockK != 0;
        const int stages = partial_k ? kTailStages : kStages;
        const int64_t tiles = int64_t(ceil_div(m, kBlockM)) * (n / kBlockN);
        // Issue the partial last K panel together with the full panels.
        // A complete reduction can instead reuse two stages for two rings.
        // Keep enough resident blocks to overlap the row stores with loads.
        if (adaptive && n % kBlockN == 0 && panels <= (partial_k ? kTailStages : 2 * kStages)) {
            const auto storage = deep_gemm_fp8_common::get_smem_config(stages, k, kBlockM, kBlockN, kBlockK);
            const int smem = std::get<0>(storage);
            const int capacity = props->sharedMemPerMultiprocessor;
            const int resident = smem > 0 ? capacity / smem : 0;
            if (resident && tiles >= int64_t(kWaves) * resident * num_sms)
                selected_config = ConfigTuple{num_sms, kBlockM, kBlockN, kBlockK, kWarpM, kWarpN, stages, storage};
        }
    }

    auto [num_sms_new, block_m, block_n, block_k, warp_m, warp_n, num_stages, smem_config] = selected_config;
    constexpr int kSegmentK = 256;
    const bool segmented_a = lhs_row_stride && k > kSegmentK;
    if (segmented_a && (block_k <= 0 || kSegmentK % block_k != 0)) return false;
    auto SMSIZE = std::get<0>(smem_config);
    uint32_t kNumGroups = 1;

    dim3 const block = (block_m / warp_m) * (block_n / warp_n) * 32;
    // The dense scheduler minimizes the number of CUs for a fixed
    // number of waves. Here spare CUs can instead split the final wave.
    // Decide before constructing the scheduler so grid and strides agree.
    bool split_tail = false;
    if constexpr (!RowBias && !ScaleAKMajor) {
        constexpr int kMinGroups = 32, kMaxFullWaves = 12;
        const int64_t blocks = int64_t(ceil_div(m, block_m)) * ceil_div(n, block_n);
        split_tail = segmented_a && block.x == 16 * 32 && block_k == 128 &&
            k / block_k >= kMinGroups && num_sms > 0 &&
            (block_m == 128 || block_m == 192) && (block_n == 256 || block_n == 384) &&
            blocks > num_sms && blocks < int64_t(kMaxFullWaves + 1) * num_sms &&
            blocks % num_sms && 2 * (blocks % num_sms) <= num_sms;
        if (split_tail) num_sms_new = num_sms;
    }
    dim3 grid = get_grid_shape(num_sms_new);
    auto gemm_args = make_fp8_dense_gemm_args<Runtime>(lhs, scale_a, rhs, rhs_scales, out, m, n, k, num_sms_new);
    if (lhs_row_stride) {
        const auto row_stride = lhs_row_stride.value();
        cute::get<0>(gemm_args.mainloopargs.stride_A) = row_stride;
        cute::get<2>(gemm_args.mainloopargs.stride_A) = m * row_stride;
    }

    if constexpr (RowBias) {
        // The existing epilogue reads C through its tensor strides. A zero
        // row stride reads one bias vector and adds it before BF16 conversion.
        gemm_args.epilogueargs.callback.beta = 1;
        gemm_args.epilogueargs.ptr_C = reinterpret_cast<cutlass::bfloat16_t*>(bias->data_ptr<at::BFloat16>());
        gemm_args.epilogueargs.stride_C = {0, cute::Int<1>{}, 0};
    }
    const auto params = Runtime::to_underlying_arguments_rtc(gemm_args, nullptr);

    constexpr int kMaxRingsForRowStore = 2;
    // Favor consecutive column stores when K is short enough for the
    // epilogue to matter and most CTAs have an unmasked M tile.
    const bool row_first_store = RowBias && m >= 2 * block_m &&
        n % block_n == 0 && k % block_k == 0 && k / block_k <= kMaxRingsForRowStore * num_stages;
    constexpr int kDefaultRowTileGroup = 2;
    bool group_columns = false;
    constexpr int kColumnTileGroup = 8;
    if (segmented_a && block_m < 192) {
        // The 16-warp 192x256 mainloop reuses a B panel across an adjacent
        // pair of row tiles while K is in flight. Preserve this order there.
        // For shorter rows switch to an N group only when it reduces the
        // wave's cached operand footprint below the L2 capacity.
        const int rows_per_wave = ceil_div(num_sms_new, kColumnTileGroup);
        const int64_t a_bytes = int64_t(block_m) * k;
        const int64_t b_bytes = int64_t(block_n) * k;
        const int64_t row_bytes = kDefaultRowTileGroup * a_bytes +
            ceil_div(num_sms_new, kDefaultRowTileGroup) * b_bytes;
        const int64_t col_bytes = rows_per_wave * a_bytes + kColumnTileGroup * b_bytes;
        const auto l2 = device_runtime->get_prop()->l2CacheSize;
        group_columns = ceil_div(m, block_m) >= 2 * rows_per_wave &&
                        ceil_div(n, block_n) >= kColumnTileGroup && col_bytes <= l2 && row_bytes > l2;
    }
    const int row_tile_group = group_columns ? kColumnTileGroup : kDefaultRowTileGroup;
    constexpr unsigned kWarpsPerInterleaveGroup = 8;
    constexpr unsigned kInterleaveGroups = 2;
    constexpr unsigned kThreadsPerWarp = 32;
    constexpr unsigned kWarpInterleavedCta = kInterleaveGroups * kWarpsPerInterleaveGroup * kThreadsPerWarp;
    // Use the native FP8 compiler schedule when two warp groups share
    // the same CTA and alternate tensor work and asynchronous copies.
    const bool warp_interleaved = segmented_a && block.x == kWarpInterleavedCta;
    using NStageTile = SegmentedNStageTile;
    const bool column_pipeline = segmented_a && NStageTile::has_work(m, n, k, num_sms) &&
        block_m == NStageTile::kRows && block_n == NStageTile::kColumns &&
        block_k == NStageTile::kReduction && num_stages == NStageTile::kStages &&
        warp_m == NStageTile::kWarpRows && warp_n == NStageTile::kWarpColumns;
    const char* name = !segmented_a ? "fp8_deep_gemm" :
        column_pipeline ? "fp8_gemm_segmented_a_short_k" :
        warp_interleaved ? "fp8_deep_gemm_segmented_a" : "fp8_gemm_segmented_a";
    const char* kernel_name = !RowBias ? name :
        row_first_store ? "fp8_deep_gemm_row_bias_row_first" : "fp8_deep_gemm_row_bias";
    auto args = typename Runtime::Args{.launch_info = {block_m, block_n, block_k, warp_m, warp_n, kNumGroups, num_stages,
                                                     "Normal", "Default", kernel_name, false, row_first_store,
                                                     segmented_a, row_tile_group, group_columns, column_pipeline},
                                     .launch_args = {grid, block, SMSIZE},
                                     .kernel_params = params};

    if constexpr (!RowBias && !ScaleAKMajor) {
        const int64_t blocks = int64_t(ceil_div(m, block_m)) * ceil_div(n, block_n);
        if (split_tail) {
            using Tail = SegmentedTailRuntime<Runtime>;
            constexpr const char* tail_name = "fp8_deep_gemm_segmented_tail";
            auto split = args;
            split.launch_info.kernel_name = tail_name;
            split.launch_args.grid_dim.x = num_sms;
            const auto& kernel = compiler->build_cached<Tail>(tail_name, split);
            int active = 0;
            if (hgOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel->kernel, block.x, SMSIZE) == 0 &&
                active > 0) {
                auto partials = torch::empty({num_sms, block_m, block_n}, lhs.options().dtype(torch::kFloat));
                split.kernel_params.workspace = partials.data_ptr();
                Tail::launch(kernel, split);
                return true;
            }
        }
        // Keep the four-stage ring live across adjacent output tiles. Limit
        // the accumulator footprint to 72 floats per thread so the next
        // tile's descriptors do not cause a register spill.
        constexpr int kPanelStages = 4;
        const bool compact = (block_m == 128 && block_n == 256 && warp_m == 32 && warp_n == 64) ||
                             (block_m == 96 && block_n == 384 && warp_m == 48 && warp_n == 48);
        if (warp_interleaved && compact && block_k == 128 && num_stages == kPanelStages &&
            k >= 2 * kPanelStages * block_k && k % (kPanelStages * block_k) == 0 &&
            num_sms_new > 0 && blocks > num_sms_new) {
            using Panel = SegmentedPanelRuntime<Runtime>;
            // With at least three waves, most CTAs overlap the next tile's
            // loads with the current promotion and store. Leave register
            // reuse to the scheduler to avoid lengthening operand lifetimes.
            const char* panel_name = blocks > 2LL * num_sms_new ?
                "fp8_deep_gemm_segmented_panel_stream" : "fp8_deep_gemm_segmented_panel";
            auto panel_args = args;
            panel_args.launch_info.kernel_name = panel_name;
            const auto& kernel = compiler->build_cached<Panel>(panel_name, panel_args);
            int active = 0;
            if (hgOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel->kernel, block.x, SMSIZE) == 0 &&
                active > 0) {
                panel_args.launch_args.grid_dim.x *= active;
                Panel::launch(kernel, panel_args);
                return true;
            }
        }
    }
    const auto& runtime = compiler->build_cached<Runtime>(kernel_name, args);
    const auto& kernel = runtime->kernel;
    int blocks_per_cu = 0;
    HGresult result = hgOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu, kernel, block.x, SMSIZE);
    if (segmented_a && blocks_per_cu <= 0) return false;
    args.launch_args.grid_dim.x *= blocks_per_cu;
    DgProfParam dg_prof_params;
    if (deep_gemm::profiling_enabled()) {
        dg_prof_params.set_params(GemmType::Normal, false, std::string("fp8"), kNumGroups, m, n, k, 0, nullptr,
                                  current_stream());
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

        printf("[DenseGemm_FP8:]\n");
        printf("group:%d, problem:[%d, %d, %d]\n", kNumGroups, m, n, k);
        printf("num_sms:%d, max_active_tb_num:%d, threadblock_count:%d\n", num_sms_new, blocks_per_cu,
               args.launch_args.grid_dim.x);
        printf("ThreadblockShape[%d, %d, %d], WarpShape[%d, %d, %d], num_stages:%d\n", block_m, block_n, block_k,
               warp_m, warp_n, block_k, num_stages);
        printf("SMSIZE:%d, vreg:%d, stack:%d\n", int(SMSIZE), int(numRegs), int(localSize));
    }
    return true;
}
} // namespace deep_gemm
