#pragma once

#include <torch/python.h>
#include <ATen/TensorSubclassLikeUtils.h>
#include <c10/core/InferenceMode.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>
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
#include "cute/arch/mma.hpp"
#include "../heuristics/common_bf16.hpp"
#include "../heuristics/runtime.hpp"
#include "../heuristics/bf16_memory_policy.hpp"
#include "../heuristics/bf16_buffered_output.hpp"
// #include "../heuristics/gemm_search_space.hpp"
#include <deep_gemm/scheduler/scheduler_cutlass3.cuh>
#include <deep_gemm/cute_free/kernel/dense_gemm_params.cuh>
#include <deep_gemm/common/gemm_occ_model.cuh>
#include <deep_gemm/common/profiling_interface.cuh>
#include "cutlass/gemm/gemm.h"
#include "util/include/cutlass/util/packed_stride.hpp"

using namespace deep_gemm_bf16_common;
namespace deep_gemm {

static bool is_810e_device() {
    return std::string(device_runtime->get_prop()->name).find("ZW810E") != std::string::npos;
}

// Output type and B layout are part of the generated source (and JIT cache key).
// Keep the host stride type in sync with the generated device LayoutB.
// Existing callers retain packed K-major B through the default specialization.
template <typename ElementOutput, bool BIsMNMajor = false, bool ScalarNoC = false>
class BF16GemmCutlass3RuntimeT final : public LaunchRuntime<BF16GemmCutlass3RuntimeT<ElementOutput, BIsMNMajor, ScalarNoC>> {
public:
    using GemmUniversalMode = cutlass::gemm::GemmUniversalMode;
    using GemmProblemSize = cute::tuple<int32_t, int32_t, int32_t, int32_t>;

    using InputStrideB = std::conditional_t<BIsMNMajor,
        cute::Stride<cute::Int<1>, int64_t, int64_t>,
        cute::Stride<int64_t, cute::Int<1>, int64_t>>;
    struct MainLoopArguments {
        cutlass::bfloat16_t const* ptr_A;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_A;
        cutlass::bfloat16_t const* ptr_B;
        InputStrideB stride_B;
    };

    struct LinearCombinationArgs {
        float alpha = 1.0f;               ///< scales accumulators
        float beta = 0.0f;                ///< scales source tensor
        float const* alpha_ptr = nullptr; ///< pointer to accumulator scalar - if not null, loads it from memory
        float const* beta_ptr = nullptr;  ///< pointer to source scalar - if not null, loads it from memory
        float const* const* alpha_ptr_array = nullptr; ///< array of pointers to accumulator scalar per group/batch
        float const* const* beta_ptr_array = nullptr;  ///< array of pointers to source scalar per group/batch
        float scale_a = float(1);
        float scale_b = float(1);
        float scale_c = float(1);
        float scale_d = float(1);
        float const* scale_a_ptr = nullptr;
        float const* scale_b_ptr = nullptr;
        float const* scale_c_ptr = nullptr;
        float const* scale_d_ptr = nullptr;
    };

    // Epilogue
    struct EpilogueArgs {
        LinearCombinationArgs callback;
        ElementOutput* ptr_C;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_C;

        ElementOutput* ptr_D;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_D;
    };

    struct LaunchInfo {
        int block_m, block_n, block_k, warp_m, warp_n, num_groups, num_stages;
        std::string gemm_type, kernel_strategy, kernel_name;
        bool enable_sbo_overlap;
        bool with_c = false;
        bool stage_c = false;
        bool denseS2Opt = false;
    };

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

    // One epilogue-params layout per device generation (must match the device Params bytes).
    using EpilogueParamNoTsm = EpilogueArgs;  // PPU1.5: the args are the params, as-is
    struct EpilogueParamWithTsm {
        struct {} thread{};
        ElementOutput* ptr_C{};
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_C{};
        ElementOutput* ptr_D{};
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_D{};
    };

    template <typename EpilogueParamsT>
    struct GemmKernelParamsT {
        GemmUniversalMode mode;
        GemmProblemSize problem_shape;
        CollectiveMainloopParams collective_mainloop_params;
        EpilogueParamsT collective_epilogue_params;
        cutlass::KernelHardwareInfo hw_info;
        TileSchedulerArguments scheduler{};
        void* workspace{nullptr}; // workspace,
        int32_t* signal{nullptr};
    };
    // Same prefix for both generations; the member filled by to_underlying_arguments_rtc must match the device compile.
    union KernelParams {
        GemmKernelParamsT<EpilogueParamWithTsm> with_tsm;
        GemmKernelParamsT<EpilogueParamNoTsm> no_tsm;
    };
    using GemmKernelParams = KernelParams;

    struct Args {
        LaunchInfo launch_info;
        LaunchArgs launch_args;
        GemmKernelParams kernel_params;
    };

    // The 810E register-store epilogue shares the EVT parameter layout.
    // Its template arguments specialize the generated source and thus the JIT key.
    static std::string get_evt_epilogue_type(const Args& args, int min_k, bool grid_covers_tensor_cus = false) {
        if (args.launch_info.gemm_type != "Normal" || !is_810e_device())
            return "CollectiveEpilogue_withTsm";

        const auto& params = args.kernel_params.with_tsm;
        const int m = cute::get<0>(params.problem_shape), n = cute::get<1>(params.problem_shape);
        const int block_m = args.launch_info.block_m, block_n = args.launch_info.block_n;
        const bool full_n = n % block_n == 0;
        const bool m_tail = m % block_m != 0;
        // Use packed stores on an M tail when enough CTAs cover the device.
        const bool pack_m_tail = m_tail && full_n && (grid_covers_tensor_cus ||
            (m <= block_m && n / block_n >= device_runtime->get_prop()->multiProcessorCount));
        // A uniform CTA guard avoids register spills under HGCC's short-K register cap.
        const bool full_m = !m_tail && min_k > 64;
        const auto& output = params.collective_epilogue_params;
        const bool pair_aligned = reinterpret_cast<uintptr_t>(output.ptr_D) % (2 * sizeof(ElementOutput)) == 0 &&
                                  cute::get<0>(output.stride_D) % 2 == 0 && cute::get<2>(output.stride_D) % 2 == 0;
        return fmt::format("BF16GemmNoTsmEpilogue810E<CollectiveEpilogue_withTsm, {}, {}, {}, {}>",
                           pack_m_tail, full_m, full_n, pair_aligned);
    }

    static GemmKernelParams to_underlying_arguments_rtc(GemmArguments args, void* workspace, bool with_c = false) {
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

        // The with-C specialization adds C in FP32. Other kernels overwrite D.
        DG_HOST_ASSERT(args.epilogueargs.callback.alpha == 1.0f && args.epilogueargs.callback.alpha_ptr == nullptr &&
                       args.epilogueargs.callback.beta == (with_c ? 1.0f : 0.0f) &&
                       args.epilogueargs.callback.beta_ptr == nullptr);

        // Keep the active Params layout in sync with generate_impl.
        // Initialize the selected union member directly to start its lifetime.
        if (with_c || is_ppu1v5_device()) {
            return KernelParams{.no_tsm = GemmKernelParamsT<EpilogueParamNoTsm>{
                args.mode, problem_shape, args.mainloopargs, args.epilogueargs,
                hw_info, args.scheduler, workspace, args.signal}};
        } else {
            // Map the flat inputs on the host (once per launch); the device converts nothing.
            return KernelParams{.with_tsm = GemmKernelParamsT<EpilogueParamWithTsm>{
                args.mode, problem_shape, args.mainloopargs,
                {{},
                 args.epilogueargs.ptr_C, args.epilogueargs.stride_C,
                 args.epilogueargs.ptr_D, args.epilogueargs.stride_D},
                hw_info, args.scheduler, workspace, args.signal}};
        }
    }

    static std::string generate_impl(const Args& args,
                                     const char* header = "deep_gemm/impls/bf16_gemm_cutlass3.cuh",
                                     const char* kernel = "cutlass::gemm::kernel::DeepGemmUniversal") {
        if (args.launch_info.with_c || is_ppu1v5_device()) {
            const auto& params = args.kernel_params.no_tsm;
            const char* epilogue = args.launch_info.with_c
                ? "GroupedBf16AddCEpilogueNoTsm<CollectiveEpilogue_noTsm, GroupedCStage, SHAPE_N>"
                : ScalarNoC ? "Bf16ScalarEpilogueNoTsm<CollectiveEpilogue_noTsm>" : "CollectiveEpilogue_noTsm";
            return generate_source(args.launch_info, cute::get<1>(params.problem_shape), cute::get<2>(params.problem_shape),
                                   sizeof(params), epilogue, header, kernel);
        }
        const auto& params = args.kernel_params.with_tsm;
        const int n = cute::get<1>(params.problem_shape), k = cute::get<2>(params.problem_shape);
        return generate_source(args.launch_info, n, k, sizeof(params), get_evt_epilogue_type(args, k), header, kernel);
    }

    static std::string generate_source(const LaunchInfo& info, int scheduler_n, int scheduler_k,
                                       size_t host_params_size, const std::string& epilogue_type,
                                       const char* header = "deep_gemm/impls/bf16_gemm_cutlass3.cuh",
                                       const char* kernel = "cutlass::gemm::kernel::DeepGemmUniversal") {
        const PpuHwParams& hw = PpuHwParams::instance();
        return fmt::format(
            R"(
#include <{23}>
#include <deep_gemm/epilogue/bf16_gemm_notsm_810e.cuh>
#include <deep_gemm/common/gemm_occ_model.cuh>
#include <deep_gemm/epilogue/m_grouped_bf16_with_c.cuh>
{22}namespace deep_gemm {{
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
static constexpr bool kEnableSboOverlap = {11};// false;

using ElementA    = cutlass::bfloat16_t;
using ElementB    = cutlass::bfloat16_t;
using ElementC    = {19};
using LayoutA     = cutlass::layout::RowMajor;
using LayoutB     = {20};
using LayoutC     = cutlass::layout::RowMajor;
using ElementD    = ElementC;
using LayoutD     = cutlass::layout::RowMajor;
using ElementCompute      = float;
using ElementScalar       = ElementCompute;
using LinearCombOutType   = ElementD;
using OperatorClass = cutlass::arch::OpClassTensorOp;
#if __HGGC_ARCH__ == 100
using ArchTag = cutlass::arch::PPU0010;
#else
using ArchTag = cutlass::arch::PPU0015;
#endif

using TileShape = Shape<Int<BLOCK_M>, Int<BLOCK_N>, Int<BLOCK_K>>;
using WarpShape = Shape<Int<WARP_M>, Int<WARP_N>, Int<BLOCK_K>>;
static constexpr int WarpOnM = BLOCK_M / WARP_M;
static constexpr int WarpOnN = BLOCK_N / WARP_N;

using MmaInst = typename cutlass::gemm::config::GetAiuMmaInst<ArchTag, cutlass::bfloat16_t, cutlass::bfloat16_t, float>::type;
using GroupedCStage = {25};
using TiledMma = TiledMMA<
    MMA_Atom<MmaInst>,
    Layout<Shape<Int<WarpOnM>, Int<WarpOnN>, _1>>,
    decltype(grouped_bf16_mma_tile<GroupedCStage, WarpOnM, WarpOnN>())>;

static constexpr int N_EXPAND = kKernelStrategy == KernelStrategy::MultistageOnN && (SHAPE_N % (BLOCK_N) == 0) ? KernelAiuMultistageOnN::N_EXPAND : 1;

using KernelSchedule = cute::conditional_t<kKernelStrategy == KernelStrategy::MultistageOnN, KernelAiuMultistageOnN, cutlass::gemm::KernelAiuMultistage>;
using DispatchPolicy = cutlass::gemm::MainloopPPUAiuOpt<STAGES, KernelSchedule>;

static constexpr bool TransA = cutlass::platform::is_same<LayoutA, cutlass::layout::RowMajor>::value ? false : true;
static constexpr bool TransB = cutlass::platform::is_same<LayoutB, cutlass::layout::ColumnMajor>::value ? false : true;
static constexpr int TSM_LD_NUM = BLOCK_M == 8 ? 2 : 4;

static constexpr int SmemLayoutStageStrideA = BLOCK_M * BLOCK_K;
static constexpr int SmemLayoutStageStrideB = BLOCK_N * BLOCK_K;
using DefaultOperandA = cutlass::gemm::config::DefaultGemm_AIU_Operand<ArchTag, ElementA, TransA, Int<BLOCK_M>, Int<BLOCK_K>, false, SmemLayoutStageStrideA>;
using DefaultOperandB = cutlass::gemm::config::DefaultGemm_AIU_Operand<ArchTag, ElementB, TransB, Int<BLOCK_N>, Int<BLOCK_K>, true, SmemLayoutStageStrideB>;
// using t1 = DefaultOperandB::xhzhao;
// A
using SmemLayoutAtomA = typename DefaultOperandA::SmemLayoutAtom; // M, K
using SmemCopyAtomA = typename DefaultOperandA::SmemCopyAtom;
using GmemTiledCopyA = typename DefaultOperandA::GmemTiledCopy;
// B
using SmemLayoutAtomB = typename DefaultOperandB::SmemLayoutAtom; // N, K
using SmemCopyAtomB = typename DefaultOperandB::SmemCopyAtom;
using GmemTiledCopyB = typename DefaultOperandB::GmemTiledCopy;

// Mainloop
using CollectiveMainloop = cutlass::gemm::collective::CollectiveMma<
    ArchTag,
    DispatchPolicy, TileShape,
    ElementA, cutlass::detail::TagToStrideA_t<LayoutA>,
    ElementB, cutlass::detail::TagToStrideB_t<LayoutB>,
    TiledMma,
    GmemTiledCopyA, SmemLayoutAtomA, SmemCopyAtomA, cute::identity,  // A
    GmemTiledCopyB, SmemLayoutAtomB, SmemCopyAtomB, cute::identity   // B
>;

// Epilogue
static constexpr bool IsAlignedN = SHAPE_N % BLOCK_N == 0 ? true : false;
using CollectiveEpilogue_noTsm = cutlass::epilogue::collective::DefaultEpilogueNoTsm<
    cutlass::detail::TagToStrideA_t<LayoutC>,
    cutlass::detail::TagToStrideA_t<LayoutC>,
    cutlass::epilogue::thread::LinearCombination<ElementC, 2, float, float, cutlass::epilogue::thread::ScaleType::Nothing>,
    cutlass::gemm::EpilogueDefault,
    IsAlignedN>;

// TSM epilogue for alpha=1, beta=0;
static constexpr int AlignmentC = 16 / sizeof(ElementC);
using DefaultOperation = cutlass::epilogue::fusion::PPUEVT<
    cutlass::epilogue::fusion::PPUCompute<cutlass::epilogue::thread::Identity, ElementD, ElementCompute,
                                       cutlass::FloatRoundStyle::round_to_nearest>,
    cutlass::epilogue::fusion::PPUAccFetch>;
using EpilogueSchedule = typename cutlass::epilogue::EpilogueSimtVectorized;
using CollectiveEpilogue_withTsm = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag, cutlass::arch::OpClassTensorOp,
    TileShape, WarpShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    float, float,
    ElementC, LayoutC, AlignmentC,
    ElementC, LayoutC, AlignmentC,
    EpilogueSchedule,
    DefaultOperation
>::CollectiveOp;

using CollectiveEpilogue = {17};

using TileScheduler = DeepGemmScheduler<kGemmType, SHAPE_N, SHAPE_K, BLOCK_M, BLOCK_N * N_EXPAND, NUM_GROUPS>;
using GemmKernel = {24}<
    Shape<int,int,int,int>,
    {21},
    CollectiveEpilogue,
    TileScheduler,
    kEnableSboOverlap>;

// Host/device Params ABI check (the driver copies sizeof(device Params) bytes from the host struct).
static_assert(sizeof(GemmKernel::Params) == {18}, "host/device kernel Params size mismatch");

// Derive MinBlocksPerMultiprocessor from GemmOccModel with device hardware
// constants injected by the host-side query (see kHw* above).
using GemmOcc = GemmOccModel<BLOCK_M, BLOCK_N, BLOCK_K, WARP_M, WARP_N, BLOCK_K, GemmKernel::SharedStorageSize,
                            cute::sizeof_bits_v<ElementA>, cute::sizeof_bits_v<ElementB>,
                            cute::sizeof_bits_v<ElementCompute>,
                            kHwTsmPerCu, kHwMaxThreadsPerCta, kHwMaxWarpsPerCu, kHwTotalVregPerCu>;

extern "C"
__launch_bounds__(GemmKernel::MaxThreadsPerBlock, GemmOcc::kMinBlocksPerMultiprocessor)
__global__ void {12}(
  typename GemmKernel::Params params
) {{
  extern __shared__ char smem[];
  GemmKernel op;
  op(params, smem);
}}
}}
)",
            scheduler_n, scheduler_k,
            info.block_m, info.block_n, info.block_k, info.num_groups,
            info.warp_m, info.warp_n, info.num_stages, info.gemm_type,
            info.kernel_strategy, info.enable_sbo_overlap, info.kernel_name,
            hw.tsm_per_cu, hw.max_threads_per_cta, hw.max_warps_per_cu, hw.total_vreg_per_cu,
            epilogue_type, host_params_size, std::is_same_v<ElementOutput, float> ? "float" : "cutlass::bfloat16_t",
            BIsMNMajor ? "cutlass::layout::RowMajor" : "cutlass::layout::ColumnMajor",
            info.denseS2Opt ? "BF16GemmMainloop810E<CollectiveMainloop>" : "CollectiveMainloop",
            ScalarNoC ? "#include <deep_gemm/epilogue/bf16_scalar.cuh>\n" : "", header, kernel,
            info.stage_c ? "GroupedBf16CStage<BLOCK_M, BLOCK_N, BLOCK_K, STAGES, SHAPE_K>" : "void");
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.kernel_params));
    }
};

using BF16GemmCutlass3Runtime = BF16GemmCutlass3RuntimeT<cutlass::bfloat16_t>;

template <typename ElementOutput, bool WithC = false>
class DenseBF16GemmCuteFreeRuntimeT final : public LaunchRuntime<DenseBF16GemmCuteFreeRuntimeT<ElementOutput, WithC>> {
public:
    using GemmUniversalMode = cutlass::gemm::GemmUniversalMode;
    using GemmProblemSize = cute::tuple<int32_t, int32_t, int32_t, int32_t>;

    struct MainLoopArguments {
        cutlass::bfloat16_t const* ptr_A;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_A;
        cutlass::bfloat16_t const* ptr_B;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_B;
    };

    struct LinearCombinationArgs {
        float alpha = 1.0f;               ///< scales accumulators
        float beta = 0.0f;                ///< scales source tensor
        float const* alpha_ptr = nullptr; ///< pointer to accumulator scalar - if not null, loads it from memory
        float const* beta_ptr = nullptr;  ///< pointer to source scalar - if not null, loads it from memory
        float const* const* alpha_ptr_array = nullptr; ///< array of pointers to accumulator scalar per group/batch
        float const* const* beta_ptr_array = nullptr;  ///< array of pointers to source scalar per group/batch
        float scale_a = float(1);
        float scale_b = float(1);
        float scale_c = float(1);
        float scale_d = float(1);
        float const* scale_a_ptr = nullptr;
        float const* scale_b_ptr = nullptr;
        float const* scale_c_ptr = nullptr;
        float const* scale_d_ptr = nullptr;
    };

    // Epilogue
    struct EpilogueArgs {
        LinearCombinationArgs callback;
        ElementOutput* ptr_C;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_C;

        ElementOutput* ptr_D;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_D;
    };

    struct LaunchInfo {
        int block_m, block_n, block_k, warp_m, warp_n;
        int warp_k;           // WARP_K tile size for K-dim split (= block_k / WarpOnK). Used in WarpShape as Int<WARP_K>.
        bool dense_s2_opt;
        int num_stages;
        std::string gemm_type, kernel_strategy, kernel_name;
        bool enable_sbo_overlap;
        bool overlap_prologue;
        bool nonpersistent = false;
        int b_cache_policy = 1;
        bool prefetch_c_in_prologue = false;
        DenseBf16Layout layout{};
        bool row_bias = false;
        bool add_residual = false;
        bool bias_partial = false;
    };

    struct GemmArguments {
        GemmUniversalMode mode;
        GemmProblemSize problem_shape;
        MainLoopArguments mainloopargs;
        EpilogueArgs epilogueargs;
        cutlass::KernelHardwareInfo hw_info;
        DenseGemmTileSchedulerArguments scheduler{};
        // Carried for API uniformity with bf16/fp8 GemmArguments and the grouped BF16 paths.
        // The dense path leaves it null; to_underlying_arguments_rtc ignores it (GemmKernelParams has no signal field).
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
        DenseGemmTileSchedulerArguments scheduler;
        void* workspace{nullptr}; // workspace,
    };

    struct Args {
        LaunchInfo launch_info;
        LaunchArgs launch_args;
        GemmKernelParams kernel_params;
    };

    static GemmKernelParams to_underlying_arguments_rtc(GemmArguments args, void* workspace) {
        auto problem_shape = args.problem_shape;
        auto problem_shape_MNKL = cute::append<4>(problem_shape, 1);

        int sm_count = args.hw_info.cu_count;
        if (sm_count <= 0) {
            CUTLASS_TRACE_HOST(
                "  WARNING: Arguments do not include a valid SM count.\n"
                "  For optimal performance, populate the arguments KernelHardwareInfo struct with the SM count.");
            sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(args.hw_info.device_id);
        }

        CUTLASS_TRACE_HOST("to_underlying_arguments(): Setting persistent grid SM count to " << sm_count);

        cutlass::KernelHardwareInfo hw_info{args.hw_info.device_id, sm_count};

        return {args.mode, problem_shape,  args.mainloopargs, args.epilogueargs,
                hw_info,   args.scheduler, workspace};
    }

    // ElementOutput and WithC specialize this runtime and its cache. Keep every codegen
    // field here, including alignment and next-tile prologue overlap.
    static auto compile_key(const Args& args) {
        const auto& info = args.launch_info;
        const int shape_n = cute::get<1>(args.kernel_params.problem_shape);
        const bool is_aligned_n = shape_n % info.block_n == 0;
        const bool use_packed_store = shape_n % 2 == 0 &&
            reinterpret_cast<uintptr_t>(args.kernel_params.collective_epilogue_params.ptr_D) % (2 * sizeof(ElementOutput)) == 0;
        auto key = std::make_tuple(info.gemm_type, info.block_m, info.block_n, info.block_k,
                               info.warp_m, info.warp_n, info.warp_k, info.num_stages,
                               info.dense_s2_opt, is_aligned_n, use_packed_store, info.kernel_name, info.overlap_prologue,
                               info.b_cache_policy, info.nonpersistent, info.layout.a_m_major, info.layout.b_n_major,
                               info.row_bias, info.add_residual, info.bias_partial);
        if constexpr (WithC)
            return std::tuple_cat(key, std::make_tuple(info.prefetch_c_in_prologue));
        else
            return key;
    }

    static std::string generate_impl(const Args& args,
                                     const char* header = "deep_gemm/impls/bf16_gemm_cute_free.cuh",
                                     const char* kernel = "BF16GemmCuteFreeKernel") {
        const auto& info = args.launch_info;
        const int shape_n = cute::get<1>(args.kernel_params.problem_shape);
        const bool is_aligned_n = (shape_n % info.block_n == 0);
        const bool use_packed_store = shape_n % 2 == 0 &&
            reinterpret_cast<uintptr_t>(args.kernel_params.collective_epilogue_params.ptr_D) % (2 * sizeof(ElementOutput)) == 0;

        return fmt::format(
            R"(
#include <{16}>

namespace deep_gemm {{

using GemmTypeTag = cutlass::platform::integral_constant<GemmType, GemmType::{0}>;

using Kernel = {17}<{1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}, {11}, {9}, {13}, GemmTypeTag, {12}, {14}, {15}{18}>;

}} // namespace deep_gemm

extern "C"
__launch_bounds__(deep_gemm::Kernel::MaxThreadsPerBlock,
                  deep_gemm::Kernel::MinBlocksPerMultiprocessor)
__global__ void {10}(typename deep_gemm::Kernel::Params params{19}) {{
  extern __shared__ char smem[];
  deep_gemm::Kernel kernel;{22}
  kernel{20}(params, smem{21});
}}
)",
            info.gemm_type,
            info.block_m, info.block_n, info.block_k,
            info.warp_m, info.warp_n, info.warp_k, info.num_stages,
            info.dense_s2_opt ? "true" : "false",
            is_aligned_n ? "true" : "false",
            info.kernel_name,
            info.overlap_prologue ? "true" : "false",
            std::is_same_v<ElementOutput, float> ? "float" : "cutlass::bfloat16_t",
            use_packed_store ? "true" : "false",
            info.b_cache_policy, info.nonpersistent ? "true" : "false", header, kernel,
            info.layout.nt() ? (WithC ? (info.prefetch_c_in_prologue ? ", true, true" : ", true") : "")
                             : fmt::format(", {}, {}, {}, {}", WithC, WithC && info.prefetch_c_in_prologue,
                                           info.layout.a_m_major, info.layout.b_n_major),
            info.row_bias ? ", const deep_gemm::Kernel::ElementOutput* bias" : "",
            info.add_residual ? ".operator()<true>" : "", info.row_bias ? ", bias" : "",
            info.bias_partial ? R"(
  params.ptr_A += blockIdx.z * params.K;
  params.ptr_B += blockIdx.z * params.K;
  params.ptr_D += int64_t(blockIdx.z) * params.M * params.N;)" : "");
    }

};

// Keep the bias pipeline's include hash and generated kernels separate from
// the dense runtime. Both use the same argument layout and launch ABI.
template <typename Native, bool SingleWave>
struct BF16BiasRuntime final : LaunchRuntime<BF16BiasRuntime<Native, SingleWave>> {
    using Args = typename Native::Args;

    static auto compile_key(const Args& args) {
        return Native::compile_key(args);
    }

    static std::string generate_impl(const Args& args) {
        const auto& info = args.launch_info;
        DG_HOST_ASSERT(info.row_bias && info.overlap_prologue && !info.add_residual && info.warp_k == info.block_k);
        return Native::generate_impl(args, "deep_gemm/impls/bf16_bias_pipeline.cuh",
                                    SingleWave ? "BF16PreloadBias" : "BF16StreamBias");
    }
};

// LaunchRuntime caches a single include hash per Derived runtime. Keep the
// specialized include graph separate from the unchanged legacy BF16 runtime.
// Only N/K/stages are compile-time; M stays runtime so varying prefill sizes
// share one kernel per (N, K, stages).
template <bool RowBias>
class BF16BufferedOutputRuntime final : public LaunchRuntime<BF16BufferedOutputRuntime<RowBias>> {
public:
    using Args = DenseBF16GemmCuteFreeRuntimeT<cutlass::bfloat16_t>::Args;
    struct Params {
        const cutlass::bfloat16_t *a, *b;
        cutlass::bfloat16_t* d;
        int m, n, k, lda, ldb, ldd;
        DenseGemmTileSchedulerArguments scheduler;
    };
    static auto compile_key(const Args& args) {
        return std::make_tuple(cute::get<1>(args.kernel_params.problem_shape),
            cute::get<2>(args.kernel_params.problem_shape), args.launch_info.num_stages);
    }
    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/bf16_buffered_output.cuh>
using Kernel = deep_gemm::BufferedBf16Kernel<{0}, {1}, {2}, {5}>;
static_assert(sizeof(Kernel::Params) == {4}, "buffered BF16 Params ABI mismatch");
extern "C" __launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor)
__global__ void {3}(typename Kernel::Params params{6}) {{
  extern __shared__ char smem[];
  params.N={0}; params.K={1};
  params.lda={1}; params.ldb={1}; params.ldd={0};
  params.scheduler={{uint32_t(params.M),{0},{1},nullptr}};
  Kernel kernel;
  kernel(params, smem{7});
}}
)", cute::get<1>(args.kernel_params.problem_shape), cute::get<2>(args.kernel_params.problem_shape),
            args.launch_info.num_stages, args.launch_info.kernel_name, sizeof(Params), RowBias,
            RowBias ? ", const cutlass::bfloat16_t* bias" : "", RowBias ? ", bias" : "");
    }
};

// Dense GEMV (m == 1 or 2) JIT runtime. Host-side mirror of the device GemvDenseArgs
// in deep_gemm/impls/gemv_dense.cuh -- the two PODs must stay field-for-field
// identical (same convention as GemvRuntime::GemvtArgs vs gemvt.cuh), since the
// kernel receives it by value.
class DenseGemvRuntime final : public LaunchRuntime<DenseGemvRuntime> {
public:
    struct GemvDenseArgs {
        int N;
        int K;
        const void* x_ptr;   // lhs [1, K]
        const void* w_ptr;   // rhs [N, K] row-major
        void* y_ptr;         // out [1, N]
        int64_t stride_wn;   // W row stride (elements, == K for contiguous rhs)
        const void* bias;
    };

    struct LaunchInfo {
        int block_x, block_y, k_per_thread;
        int m;   // 1 or 2
        int npt; // W rows per thread (m == 2 policy: 2 shares the x load pair)
        std::string kernel_name;
        bool output_fp32 = false;
        bool staticK = false;
        bool pairLoad = false;
        bool persistent = false;
        bool add_residual = false;
        // For N == 1, use a zero bias stride so every output row reads bias[0].
        bool scalar_bias = false;
    };

    struct Args {
        LaunchInfo launch_info;
        LaunchArgs launch_args;
        GemvDenseArgs kernel_params;
    };

    static auto compile_key(const Args& args) {
        const auto& info = args.launch_info;
        return std::make_tuple(info.block_x, info.block_y, info.k_per_thread,
                               info.m == 2, info.npt, info.kernel_name, info.output_fp32,
                               info.staticK, info.pairLoad, info.persistent, info.staticK ? args.kernel_params.K : 0,
                               args.kernel_params.bias != nullptr, info.add_residual, info.scalar_bias);
    }

    static std::string generate_impl(const Args& args) {
        const bool is_m2 = args.launch_info.m == 2;
        const char* entry = is_m2 ? "gemv_dense_m2_kernel_impl" : "gemv_dense_kernel_impl";
        const bool row_bias = args.kernel_params.bias != nullptr;
        const bool residual = args.launch_info.add_residual;
        const auto variant_args = is_m2 ? fmt::format("{}, {}, {}", args.launch_info.npt, row_bias, residual) :
                                         fmt::format("{}, {}, {}", row_bias, args.launch_info.scalar_bias, residual);
        return fmt::format(
            R"(
#include <deep_gemm/impls/gemv_dense.cuh>

namespace deep_gemm {{

extern "C" __global__
void {}(const GemvDenseArgs args) {{
    {}
    {}
    {}<__ppu_bfloat16, {}, float,
       {}, {}, {}, {}, {}, {}>({}, blockIndex);
    {}
}}

}}
)",
            args.launch_info.kernel_name,
            args.launch_info.staticK ? fmt::format(
                "GemvDenseArgs fixed_args = args; fixed_args.K = {}; fixed_args.stride_wn = {};",
                args.kernel_params.K, args.kernel_params.K) : "",
            args.launch_info.persistent ? fmt::format(
                "for (int64_t blockIndex = blockIdx.x; blockIndex < (int64_t(args.N) + {0} - 1) / {0}; blockIndex += gridDim.x) {{",
                args.launch_info.block_y * (is_m2 ? args.launch_info.npt : 1)) :
                "const int blockIndex = blockIdx.x;",
            entry,
            args.launch_info.output_fp32 ? "float" : "__ppu_bfloat16",
            args.launch_info.pairLoad ? "int" : "int4",
            args.launch_info.pairLoad ? "int" : "int4",
            args.launch_info.block_x, args.launch_info.block_y, args.launch_info.k_per_thread,
            variant_args, args.launch_info.staticK ? "fixed_args" : "args",
            args.launch_info.persistent ? "__syncthreads(); }" : "");
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.kernel_params));
    }
};

// bf16 dense GEMV fast path (m == 1 or 2). Returns true when launched; false
// means the shape is uncovered and the caller must fall back to the tile path.
static bool gemv_dense_bf16(const torch::Tensor& lhs, const torch::Tensor& rhs,
                            const torch::Tensor& out, const int& m, const int& n, const int& k,
                            bool transposed_n1 = false, const void* row_bias = nullptr, bool add_residual = false) {
    DG_HOST_ASSERT(m == 1 || m == 2);
    TORCH_CHECK(lhs.is_contiguous() && rhs.is_contiguous() && out.is_contiguous(),
                "dense gemv requires contiguous tensors");

    int block_x = 0, block_y = 0, k_per_thread = 0, npt = 1;
    if (!deep_gemm_bf16_common::dense_gemv_select_configs(m, n, k, rhs.data_ptr(), lhs.data_ptr(),
                                                          block_x, block_y, k_per_thread, npt, transposed_n1))
        return false;
    const auto prop = device_runtime->get_prop();
    const bool is810e = std::string(prop->name).find("ZW810E") != std::string::npos;
    const bool pairLoad = m == 1 && dense_gemv_pair_load(n, k, is810e);
    if (pairLoad) {
        block_x = 16;
        block_y = 2;
        k_per_thread = k / 32;
    }

    DenseGemvRuntime::GemvDenseArgs params;
    params.N = n;
    params.K = k;
    params.x_ptr = lhs.data_ptr<at::BFloat16>();
    params.w_ptr = rhs.data_ptr<at::BFloat16>();
    params.y_ptr = out.data_ptr();
    params.stride_wn = k;
    params.bias = row_bias;

    dim3 block(block_x, block_y);
    dim3 grid(ceil_div(n, block_y * npt));
    const int sms = device_runtime->get_num_simt_sms();
    const bool persistent = sms < prop->multiProcessorCount && grid.x > unsigned(sms);
    if (persistent && !is810e && !row_bias && !add_residual) return false;
    if (persistent) grid.x = sms;

    // m == 2 -> dual-accumulator variant; npt == 2 walks two W rows/thread sharing
    // (x0, x1), each block owning block_y * npt rows. Names split so a trace shows npt.
    std::string kernel_name = m == 1 ? "gemv_dense_bf16"
                                     : (npt == 2 ? "gemv_dense_m2r2_bf16" : "gemv_dense_m2_bf16");
    const bool output_fp32 = out.scalar_type() == torch::kFloat;
    if (output_fp32) kernel_name += "_fp32";
    if (row_bias) kernel_name += "_bias";
    if (add_residual) kernel_name += "_residual";
    // Bound code growth to short reductions; constant K removes loop bounds
    // and row-stride arithmetic without specializing M/N or changing the ABI.
    const bool staticK = k <= 1024 && is810e;
    auto args = DenseGemvRuntime::Args{
        .launch_info = {block_x, block_y, k_per_thread, m, npt, kernel_name, output_fp32, staticK, pairLoad, persistent,
                        add_residual, transposed_n1 && row_bias},
        .launch_args = {grid, block, 0},
        .kernel_params = params,
    };
    const auto& runtime = compiler->build_cached<DenseGemvRuntime>(kernel_name, args);
    const auto& kernel = runtime->kernel;

    static constexpr GemmType kGemmType = GemmType::Normal;
    DgProfParam dg_prof_params;
    if (is810e && deep_gemm::profiling_enabled()) {
        dg_prof_params.set_params(kGemmType, false, std::string(out.scalar_type() == torch::kFloat ? "bf16_bf16_fp32" : "bf16"), 1, transposed_n1 ? n : m, transposed_n1 ? 1 : n, k, 0, nullptr,
                                  current_stream());
    }
    {
        auto profiling_guard = is810e ? deep_gemm::show_gemm_ut(dg_prof_params) : HgtxRangeGuard{};
        DenseGemvRuntime::launch(runtime, args);
    }

    char* pEnv_params = std::getenv("show_log");
    if (pEnv_params && isdigit(*pEnv_params)) {
        int numRegs = 0, localSize = 0;
        hgFuncGetAttribute(&numRegs, HG_FUNC_ATTRIBUTE_NUM_REGS, kernel);
        hgFuncGetAttribute(&localSize, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel);

        printf("[DenseGemm_BF16_GemV:]\n");
        printf("group:%d, problem:[%d, %d, %d]\n", 1, m, n, k);
        printf("BlockX:%d, BlockY:%d, k_per_thread:%d, npt:%d\n", block_x, block_y, k_per_thread,
               npt);
        printf("threadblock_count:%d, vreg:%d, stack:%d\n", (int)grid.x, int(numRegs), int(localSize));
    }
    return true;
}

// 8-element public boundary ConfigTuple (matches Python/vLLM stable contract).
using ConfigTuple = std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>;
struct BiasWaveTile {
    int rows, columns, warp_rows, warp_columns, stages;
};

// Estimate work on the last busy CU. Charge each output tile for its
// padded MMA area and one A/B panel per K step. Prefer the original tile
// when the difference fits within one eighth of its projected cost.
static std::optional<BiasWaveTile> bf16_bias_wave_tile(int m, int n, int k, int sms) {
    constexpr int kPanel = 64, kBase = 256, kStages = 4;
    constexpr int kPanelWeight = kPanel / 2;
    constexpr BiasWaveTile candidates[] = {
        {128, 256, 64, 64, kStages}, {160, 256, 80, 32, kStages}, {192, 256, 48, 64, kStages},
        {144, 128, 48, 32, 6}, {160, 128, 80, 32, kStages}, {192, 128, 48, 32, kStages},
    };
    if (k < 2 * kStages * kPanel || k % kPanel || n % kBase || sms <= 0) return std::nullopt;
    const auto count = [&](int rows, int cols) {
        return int64_t(ceil_div(m, rows)) * (n / cols);
    };
    const auto cost = [&](int rows, int cols) {
        const auto waves = ceil_div(count(rows, cols), int64_t(sms));
        return waves * (rows * cols + kPanelWeight * (rows + cols));
    };
    const auto base = cost(kBase, kBase);
    auto best = base;
    std::optional<BiasWaveTile> choice;
    for (const auto& tile : candidates) {
        const auto grid = count(tile.rows, tile.columns);
        // Narrow N reloads A across more column tiles. Only pay for
        // these additional loads when the grid fits a single wave.
        if (grid * 2 < sms || (tile.columns < kBase && grid > sms)) continue;
        const auto work = cost(tile.rows, tile.columns);
        if (work < best && 8 * work <= 7 * base) {
            best = work;
            choice = tile;
        }
    }
    return choice;
}

template <typename ElementOutput, bool WithC = false, bool BiasPartial = false>
static void bf16_gemm_impl(const torch::Tensor& lhs, const torch::Tensor& rhs, const torch::Tensor& out, const int& m,
                           const int& n, const int& k, std::optional<ConfigTuple> configs = std::nullopt,
                           const void* addend = nullptr, bool add_residual = false, int bias_splits = 1, DenseBf16Layout layout = {}) {
    static_assert(!BiasPartial || std::is_same_v<ElementOutput, float>);
    static_assert(!WithC || !BiasPartial);
    const auto* source = WithC ? static_cast<const ElementOutput*>(addend) : nullptr;
    const void* row_bias = WithC ? nullptr : addend;
    if constexpr (WithC)
        TORCH_CHECK(source != nullptr, "BF16 dense with-C requires a non-null C pointer");
    const int num_sms = get_num_tensor_sms_810e();
    const bool ppu1v5 = is_ppu1v5_device();
    const bool limited = ppu1v5 && num_sms < device_runtime->get_prop()->multiProcessorCount;
    if constexpr (!WithC) {
        if (n == 1 && layout.nt() && !configs.has_value() && ppu1v5 &&
            gemv_dense_bf16(rhs, lhs, out, 1, m, k, true, row_bias, add_residual))
            return;
    }
    static constexpr GemmType kGemmType = GemmType::Normal;

    using Config = std::tuple<int, int, int, int, int, int, int, int, std::tuple<int, int, int>>;

    Config cfg;
    bool use_memory_policies = false;
    if (configs.has_value()) {
        // Explicit config path: unpack the 8-element public tuple and force warp_k = block_k;
        // adaptive selection is not re-evaluated here.
        auto [ns, bm, bn, bk, wm, wn, nst, smem] = *configs;
        if (!ppu1v5)
            smem = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
        cfg = std::make_tuple(ns, bm, bn, bk, wm, wn, /*warp_k=*/bk, nst, smem);
    } else if (!layout.nt()) {
        // The dense LUT and GEMV specializations describe packed K-major inputs only.
        auto [ns, bm, bn, bk, wm, wn, wk, stages] = select_transposed_bf16_tile(m, n, k, num_sms, layout, WithC);
        cfg = std::make_tuple(ns, bm, bn, bk, wm, wn, wk, stages,
            deep_gemm_bf16_common::get_smem_config(stages, k, bm, bn, bk));
    } else {
        int selected_warp_k = 0;
        bool from_runtime_lut = false;
        auto best = deep_gemm_bf16_common::get_best_configs(
            m, n, k, 1, num_sms, kGemmType, 256, &from_runtime_lut, &selected_warp_k);
        auto [ns, bm, bn, bk, wm, wn, nst, sc] = best;
        int warp_k = selected_warp_k > 0 ? selected_warp_k : bk;
        if (!from_runtime_lut && selected_warp_k > 0) {
            use_memory_policies = memory_policies_enabled();
        }
        cfg = std::make_tuple(ns, bm, bn, bk, wm, wn, warp_k, nst, sc);
        // Reduce idle CU slots in the final wave. Compare the padded MMA
        // work on the busiest CU and keep the original tile for close costs.
        if (row_bias && !from_runtime_lut && is_ppu1v5_device() && std::is_same_v<ElementOutput, cutlass::bfloat16_t> &&
            num_sms == device_runtime->get_prop()->multiProcessorCount) {
            constexpr int kPanelK = 64, kMmaRows = 16, kShortStages = 2, kLongStages = 4;
            constexpr int kMaxShortPanels = 2 * kShortStages, kNarrowColumns = 128;
            constexpr int kWideColumns = 2 * kNarrowColumns, kNarrowWarpColumns = 32;
            const int panels = k / kPanelK;
            auto assign_panel = [&](int rows, int columns, int warp_rows, int warp_cols, int stages, int panel_k) {
                const auto storage = deep_gemm_bf16_common::get_smem_config(stages, k, rows, columns, panel_k, 2);
                if (std::get<0>(storage) > device_runtime->get_prop()->sharedMemPerMultiprocessor) return;
                const int blocks = std::min<int64_t>(num_sms, int64_t(ceil_div(m, rows)) * ceil_div(n, columns));
                cfg = Config{blocks, rows, columns, panel_k, warp_rows, warp_cols, panel_k, stages, storage};
                use_memory_policies = false;
            };
            auto assign_tile = [&](int rows, int columns, int warp_rows, int warp_cols, int stages) {
                assign_panel(rows, columns, warp_rows, warp_cols, stages, kPanelK);
            };
            constexpr int kSmallRows = 4 * kMmaRows, kSingleTileRows = 6 * kMmaRows;
            const int rows = ceil_div(std::min(m, kSingleTileRows), kMmaRows) * kMmaRows;
            const auto prop = device_runtime->get_prop();
            constexpr int kCachedRows = 32, kCachedColumns = 32, kCachedK = 256;
            constexpr int kSplitIterations = 6, kMaxWaves = 2;
            const int64_t row_tiles = ceil_div(m, kCachedRows);
            const int cached_columns = row_tiles * (n / kCachedColumns) <= kMaxWaves * num_sms
                ? kCachedColumns : 2 * kCachedColumns;
            const int64_t cached_grid = row_tiles * (n / cached_columns);
            const bool split_k = k / kCachedK >= kSplitIterations;
            const int cached_stages = split_k && cached_columns == kCachedColumns ? 3 : 2;
            const bool keeps_lookahead = cached_columns < bn || kCachedK * (cached_stages - 1) >= bk * (nst - 1);
            // For L2-resident operands, fill one wave with square CTAs.
            // Bound edge padding and avoid reloading panels over a second wave.
            const bool fits_l2 = lhs.nbytes() + rhs.nbytes() + out.nbytes() <= prop->l2CacheSize;
            const auto fills_wave = [&](int side) {
                const int64_t blocks = int64_t(ceil_div(m, side)) * ceil_div(n, side);
                return blocks <= num_sms && 2 * blocks >= num_sms && blocks >= 2 * ns &&
                       4 * int64_t(m) * n >= 3 * blocks * side * side;
            };
            constexpr int kCompactSide = 4 * kMmaRows, kSquareSide = 2 * kCompactSide;
            constexpr int kCompactPanel = 2 * kPanelK, kSquareStages = 6;
            const bool square_candidate = fits_l2 && ns <= num_sms / 2 && n % kMmaRows == 0 &&
                                          k % kPanelK == 0 && panels >= 2 * kSquareStages;
            // A 3-by-4 MMA tile reduces padding when the grid of square
            // tiles leaves over half the device idle. Count one partial row
            // of CTAs in the occupancy estimate.
            constexpr int kCompactRows = 3 * kMmaRows;
            const int compact_columns = ceil_div(n, kCompactSide);
            const int64_t compact_grid = int64_t(ceil_div(m, kCompactRows)) * compact_columns;
            const bool compact_fits = compact_grid <= num_sms && 2 * compact_grid + compact_columns >= num_sms &&
                                      2 * compact_grid >= 3 * ns &&
                                      4 * int64_t(m) * n >= 3 * compact_grid * kCompactRows * kCompactSide;
            if (square_candidate && fills_wave(kSquareSide)) {
                assign_tile(kSquareSide, kSquareSide, kCompactSide, kNarrowWarpColumns, kSquareStages);
            } else if (square_candidate && k % kCompactPanel == 0 && fills_wave(kCompactSide)) {
                assign_panel(kCompactSide, kCompactSide, kNarrowWarpColumns, kNarrowWarpColumns,
                             kLongStages, kCompactPanel);
            } else if (square_candidate && k % kCompactPanel == 0 && compact_fits &&
                       2 * int64_t(ceil_div(m, kCompactSide)) * compact_columns < num_sms) {
                assign_panel(kCompactRows, kCompactSide, kMmaRows, kNarrowWarpColumns, kLongStages, kCompactPanel);
            } else if (ns <= num_sms / 2 && m >= kCachedRows && n % cached_columns == 0 &&
                k % kCachedK == 0 && k / kCachedK >= 2 && keeps_lookahead &&
                cached_grid >= ceil_div(num_sms, 2) && cached_grid <= kMaxWaves * num_sms &&
                cached_grid >= 2 * ns && fits_l2) {
                // Split the reduction across warps only when each warp has enough work.
                const auto storage = deep_gemm_bf16_common::get_smem_config(
                    cached_stages, k, kCachedRows, cached_columns, kCachedK, 2);
                if (std::get<0>(storage) <= prop->sharedMemPerMultiprocessor) {
                    cfg = Config{int(std::min<int64_t>(num_sms, cached_grid)), kCachedRows, cached_columns, kCachedK,
                                 kMmaRows, cached_columns / 2, split_k ? kCachedK / 2 : kCachedK, cached_stages, storage};
                    use_memory_policies = false;
                }
            } else if (m > kSmallRows && m <= kSingleTileRows && bm >= m &&
                       n % kMmaRows == 0 && n / (3 * kPanelK) >= 4 * num_sms &&
                       k % kPanelK == 0 && panels >= 2 * kLongStages && rhs.nbytes() > prop->l2CacheSize) {
                constexpr int kDataBits = 16, kAccBits = 32, kMaxLaneRegisters = 256;
                constexpr int kResidentColumns = 3 * kPanelK;
                constexpr int kWarpRows = kSingleTileRows / 3, kWarpColumns = kResidentColumns / 4;
                constexpr int kResidentStages = 3;
                const auto usage = estimate_gemm_occupancy(
                    bm, bn, bk, wm, wn, warp_k, std::get<0>(sc), kDataBits, kDataBits, kAccBits,
                    prop->sharedMemPerMultiprocessor, prop->maxThreadsPerBlock,
                    prop->maxThreadsPerMultiProcessor / prop->warpSize, prop->regsPerMultiprocessor / prop->warpSize);
                if (usage.we_per_cu > 0 && usage.warps_per_cta > 0) {
                    // Keep all M rows together but shrink the output fragment
                    // when the live registers exceed the per-lane allocation.
                    const int budget = usage.vreg_per_we / ceil_div(usage.warps_per_cta, usage.we_per_cu);
                    if (budget < kMaxLaneRegisters && usage.vreg_per_warp > budget)
                        assign_tile(kSingleTileRows, kResidentColumns, kWarpRows, kWarpColumns, kResidentStages);
                }
            } else if (k % kPanelK == 0 && panels >= kShortStages && panels <= kMaxShortPanels &&
                m > kSmallRows && m <= kSingleTileRows && n % kNarrowColumns == 0 &&
                rhs.nbytes() > device_runtime->get_prop()->l2CacheSize &&
                n / kWideColumns >= kLongStages * num_sms) {
                // Stream B once. Smaller CTAs leave space for multiple loads
                // in flight while a single M tile still covers every row.
                if (rows < kSingleTileRows)
                    assign_tile(rows, kWideColumns, rows, kNarrowWarpColumns, kShortStages);
                else
                    assign_tile(rows, kNarrowColumns, rows / 2, kNarrowWarpColumns, kShortStages);
            } else if (k % kPanelK == 0 && panels >= 2 * kLongStages && n % kWideColumns == 0 &&
                       bm == kWideColumns && bn == kWideColumns && bk == kPanelK && nst == kLongStages) {
                if (auto tile = bf16_bias_wave_tile(m, n, k, num_sms)) {
                    const auto [rows, columns, warp_rows, warp_cols, stages] = *tile;
                    assign_tile(rows, columns, warp_rows, warp_cols, stages);
                }
            }
        }
    }
    auto [num_sms_new, block_m, block_n, block_k, warp_m, warp_n, warp_k, num_stages, smem_config] = cfg;
    auto SMSIZE = std::get<0>(smem_config);

    int kNumGroups = 1;

    using StrideA = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using StrideB = cute::Stride<int64_t, cute::Int<1>, int64_t>;

    auto stride_A = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
    auto stride_B = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1));
    auto stride_D = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, n, 1));

    int* grouped_layout = nullptr;
    int* layout_info = grouped_layout;

    cutlass::bfloat16_t* input_b = reinterpret_cast<cutlass::bfloat16_t*>(rhs.data_ptr<at::BFloat16>());
    cutlass::bfloat16_t* input_a = reinterpret_cast<cutlass::bfloat16_t*>(lhs.data_ptr<at::BFloat16>());

    // TODO get hw info from real env
    cutlass::KernelHardwareInfo hw_info;
    hw_info.device_id = 0;
    hw_info.cu_count = num_sms_new;
    dim3 const block = (block_m / warp_m) * (block_n / warp_n) * 32;
    dim3 grid = get_grid_shape(hw_info.cu_count);
    bool enable_sbo_overlap = false;
    auto* output = static_cast<ElementOutput*>(out.data_ptr());
    if (ppu1v5) {
        using CuteRuntime = DenseBF16GemmCuteFreeRuntimeT<ElementOutput, WithC>;
        // Dense GEMV fast path (m == 1 or 2): SIMT avoids the tile path's BM=16
        // padding (15/16 lane waste at m==1, 14/16 at m==2). Explicit configs force tile.
        if constexpr (!WithC) {
            if ((m == 1 || m == 2) && layout.nt() && !configs.has_value() &&
                gemv_dense_bf16(lhs, rhs, out, m, n, k, false, row_bias, add_residual))
                return;
        }

        // Step 1: compute blocks_per_cu purely from the SMEM budget so waves and
        // overlap_on can be decided BEFORE any kernel is compiled -- no probe
        // compile / occupancy query is needed.
        // SMEM-based occupancy heuristic (PPU 890P / ppu1.5: 256 KB shared memory per CU)
        // NOTE: the CuteFree path sets smem_cute_free = SMSIZE, so SMSIZE is equivalent.
        constexpr int kSmemPerCU = 256 * 1024;
        int blocks_per_cu = kSmemPerCU / SMSIZE;
        if (blocks_per_cu < 1) blocks_per_cu = 1;
        if (limited) {
            // A grid with at most num_sms CTAs cannot occupy more than that
            // many CUs, regardless of where the hardware schedules them.
            blocks_per_cu = 1;
            num_sms_new = std::min(num_sms_new, num_sms);
        }

        // Step 2: compute waves and decide overlap. Overlap-prologue gating
        // (acblas parity): wave = ceil(tiles / (num_sms * blocks_per_cu)); enable
        // next-tile prologue overlap only when wave > 3 AND k <= 2048, since the
        // overlap carries overhead. K-sweep A/B (M=2048, N=4096..40960): benefit
        // is +3.8% at K=1024 and +2.8% at K=2048, but drops to ~1% at K=4096 and
        // to noise level (<=0.2%) at K>=8192 -- the larger mainloop amortizes
        // the hidden prologue. acblas uses the same K<=2048 cutoff.
        const int tiles_m = (m + block_m - 1) / block_m;
        const int tiles_n = (n + block_n - 1) / block_n;
        const int num_tiles = tiles_m * tiles_n;
        const int blocks_per_wave = num_sms_new * blocks_per_cu;
        const int waves = blocks_per_wave > 0 ? (num_tiles + blocks_per_wave - 1) / blocks_per_wave : 0;
        bool overlap_on = (waves > 3) && (k <= 2048);
        MemoryExecutionPolicy memory_policy;
        if (use_memory_policies) {
            const auto prop = device_runtime->get_prop();
            memory_policy = get_memory_execution_policy(m, n, block_m, block_n,
                num_sms_new, blocks_per_cu, num_sms, prop->multiProcessorCount);
        }

        bool single_wave = false, use_ring = false;
        // A single output tile can hide a vector bias read under the K loop.
        // Limit the live FP32 accumulator to 128 elements per lane to leave
        // registers for operand fragments and the prefetched column pairs.
        constexpr int kMaxPreloadAccumulators = 128;
        if (row_bias && !add_residual && !BiasPartial && !heuristics_runtime->get_deterministic_algorithms() &&
            block_k == warp_k && num_stages >= 2 && k >= num_stages * block_k) {
            single_wave = waves == 1 && warp_m * warp_n <= 32 * kMaxPreloadAccumulators &&
                          n % 2 == 0 && std::is_same_v<ElementOutput, cutlass::bfloat16_t> &&
                          reinterpret_cast<uintptr_t>(row_bias) % 4 == 0;
            overlap_on = waves > 1 || single_wave;
            use_ring = waves > 1;
            if (overlap_on) memory_policy.nonpersistent = false;
        }

        bool prefetch_c_in_prologue = false;
        if constexpr (WithC) {
            // C staging reuses retired A/B slots. The original overlap prologue
            // occupies those slots with the next tile and forces direct C reads.
            // Prefer the staged-C pipeline when its storage and DMA requirements
            // are met; that pipeline starts the next tile after consuming C.
            // These storage requirements match GemmKernel::kUseCPrefetchPipeline.
            const int ab_stage_bytes = (block_m + block_n) * block_k * sizeof(cutlass::bfloat16_t);
            const int c_strip_elements = 128 / sizeof(ElementOutput);
            const int c_storage_cols = ceil_div(block_n, c_strip_elements) * c_strip_elements;
            const bool stage_c = block_k == warp_k &&
                block_m * c_storage_cols * sizeof(ElementOutput) <= num_stages * ab_stage_bytes &&
                ab_stage_bytes % (block_m * 128) == 0;
            const bool aligned_c = reinterpret_cast<uintptr_t>(source) % 16 == 0 &&
                n % (16 / sizeof(ElementOutput)) == 0;
            if (stage_c && aligned_c) {
                // A short K leaves a prefix of the rotated A/B stages unused.
                // Prefetch C there without changing the tile or MMA schedule.
                const int k_tiles = ceil_div(k, block_k);
                prefetch_c_in_prologue = k_tiles > 0 && k_tiles < num_stages;
                if (num_stages >= 3 || prefetch_c_in_prologue)
                    overlap_on = false;
            }
        }

        // --- CuteFree path (default) ---
        // warp_k comes from the adaptive tile selector (std::get<6> of
        // adaptive_cfg); WarpOnK (block_k / warp_k) is gated inside
        // get_warp_k (memory-bound region only + env/guard checks).
        const int warps_k = block_k / warp_k;
        dim3 const block_cute_free = (block_m / warp_m) * (block_n / warp_n) * warps_k * 32;
        int smem_cute_free = SMSIZE;

        // generate_impl only reads problem_shape (for IsAlignedN) + launch_info.
        const auto gemm_args = typename CuteRuntime::GemmArguments{
            .mode = cutlass::gemm::GemmUniversalMode::kGemm,
            .problem_shape = {m, n, k, 1},
            .mainloopargs = {input_a, stride_A, input_b, stride_B},
            .epilogueargs =
                {
                    {1.0f, 0.0f},
                    output,
                    stride_D,
                    output,
                    stride_D,
                },
            .hw_info = hw_info,
            .scheduler = {(uint32_t)m, (uint32_t)n, (uint32_t)k, nullptr},
        };

        typename CuteRuntime::GemmKernelParams params =
            CuteRuntime::to_underlying_arguments_rtc(gemm_args, nullptr);

        const bool nonpersistent = memory_policy.nonpersistent;
        DG_HOST_ASSERT(!nonpersistent || !overlap_on);
        dim3 grid_cute_free(nonpersistent ? num_tiles : std::min(num_tiles, blocks_per_wave));

        // Step 3: build the kernel name for the matching variant (explicit '='
        // assignment avoids _ovlp_ovlp on re-entry) and compile ONLY that one
        // kernel. Single compilation, single launch.
        std::string cute_free_kernel_name =
            overlap_on ? "bf16_deep_gemm_cute_free_ovlp" : "bf16_deep_gemm_cute_free";
        if constexpr (WithC) cute_free_kernel_name += "_with_c";
        if constexpr (BiasPartial) {
            grid_cute_free.z = bias_splits;
            cute_free_kernel_name += "_bias_partial";
        }
        if (row_bias) cute_free_kernel_name += "_bias";
        if (single_wave) cute_free_kernel_name += "_preload";
        if (use_ring) cute_free_kernel_name += "_ring";
        if (add_residual) cute_free_kernel_name += "_residual";
        auto args = typename CuteRuntime::Args{
            .launch_info = {block_m, block_n, block_k, warp_m, warp_n, warp_k, /*dense_s2_opt=*/true, num_stages,
                            "Normal", "Default", cute_free_kernel_name, enable_sbo_overlap, overlap_on,
                            nonpersistent, memory_policy.b_cache_policy, prefetch_c_in_prologue, layout,
                            row_bias != nullptr, add_residual, BiasPartial},
            .launch_args = {grid, block_cute_free, smem_cute_free},
            .kernel_params = params,
        };

        auto runtime = [&] {
            if constexpr (!WithC && !BiasPartial) {
                if (single_wave)
                    return compiler->build_cached<BF16BiasRuntime<CuteRuntime, true>>(cute_free_kernel_name, args);
                if (use_ring)
                    return compiler->build_cached<BF16BiasRuntime<CuteRuntime, false>>(cute_free_kernel_name, args);
            }
            return compiler->build_cached<CuteRuntime>(cute_free_kernel_name, args);
        }();
        if (is_compile_only())
            return;
        auto kernel = runtime->kernel;

        using CommonParams = deep_gemm::kernel::DenseGemmParams<cutlass::bfloat16_t, ElementOutput>;
        // Split-K offsets the base pointer, while each input row still spans the full K.
        const int input_stride = BiasPartial ? k * bias_splits : k;
        const CommonParams common{input_a, input_b, output, m, n, k, layout.a_m_major ? m : input_stride,
                                  layout.b_n_major ? n : input_stride, n, gemm_args.scheduler};
        auto hparams = [&] {
            if constexpr (WithC)
                return deep_gemm::kernel::DenseGemmParams<cutlass::bfloat16_t, ElementOutput, true>{common, source};
            else
                return common;
        }();

        const auto& stream = current_stream();
        auto config = construct_launch_config(kernel, stream, smem_cute_free, grid_cute_free, block_cute_free);

        if (row_bias) {
            DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, hparams, row_bias));
        } else {
            DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, hparams));
        }

        char* pEnv_params = std::getenv("show_log");
        if (pEnv_params && isdigit(*pEnv_params)) {
            int numRegs = 0, localSize = 0;
            hgFuncGetAttribute(&numRegs, HG_FUNC_ATTRIBUTE_NUM_REGS, kernel);
            hgFuncGetAttribute(&localSize, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel);

            printf("[DenseGemm_BF16_CuteFree:]\n");
            if (!layout.nt()) printf("layout:%s\n", layout.name());
            printf("group:%d, problem:[%d, %d, %d]\n", kNumGroups, m, n, k);
            printf("num_sms:%d, max_active_tb_num:%d, threadblock_count:%d\n", num_sms_new, blocks_per_cu,
                   grid_cute_free.x);
            printf("ThreadblockShape[%d, %d, %d], WarpShape[%d, %d, %d], num_stages:%d\n", block_m, block_n,
                   block_k, warp_m, warp_n, warp_k, num_stages);
            printf("SMSIZE:%d, vreg:%d, stack:%d\n", smem_cute_free, int(numRegs), int(localSize));
            printf("waves:%d, overlap_on:%d\n", waves, int(overlap_on));
            printf("b_cache_policy:%d, nonpersistent:%d, tiles_m:%d, tiles_n:%d\n",
                   memory_policy.b_cache_policy, int(nonpersistent), tiles_m, tiles_n);
        }
    } else {
        // Keep input/mainloop configuration unchanged and specialize only the epilogue.
        auto launch = [&](auto* output) {
            using OutputType = std::remove_pointer_t<decltype(output)>;
            using Runtime = BF16GemmCutlass3RuntimeT<OutputType>;
            // Standard and custom kernels retain the same shared-memory launch budget.
            const int smem_size = get_smem_size_bf16_810e(block_m, block_n, block_k, warp_m, num_stages);
            const auto gemm_args = typename Runtime::GemmArguments{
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

            auto params = Runtime::to_underlying_arguments_rtc(gemm_args, nullptr);

            auto args = typename Runtime::Args{.launch_info = {block_m, block_n, block_k, warp_m, warp_n, kNumGroups,
                                                               num_stages, "Normal", "Default", "bf16_deep_gemm",
                                                               enable_sbo_overlap},
                                               .launch_args = {grid, block, smem_size},
                                               .kernel_params = params};

            // Opt in only this dense PPU 1.0 caller; grouped runtimes keep
            // the default mainloop, including their separate overlap policies.
            args.launch_info.denseS2Opt =
                std::string(device_runtime->get_prop()->name).find("ZW810E") != std::string::npos;
            auto code = Runtime::generate(args);
            code += fmt::format("\nstatic_assert(deep_gemm::GemmKernel::SharedStorageSize <= {}, "
                                "\"BF16 dense launch storage is too small\");\n", smem_size);
            const auto& runtime = compiler->build("bf16_deep_gemm", code);
            const auto& kernel = runtime->kernel;
            int blocks_per_cu = 0;
            HGresult result = hgOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu, kernel, block.x, smem_size);
            args.launch_args.grid_dim.x *= blocks_per_cu;
            if (args.launch_info.denseS2Opt && num_sms_new < get_tensor_cu_count_810e())
                args.launch_args.grid_dim.x = num_sms_new;
            DgProfParam dg_prof_params;
            if (deep_gemm::profiling_enabled()) {
                dg_prof_params.set_params(kGemmType, false, std::string("bf16"), kNumGroups, m, n, k, 0, grouped_layout,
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

                printf("[DenseGemm_BF16:]\n");
                printf("group:%d, problem:[%d, %d, %d]\n", kNumGroups, m, n, k);
                printf("num_sms:%d, max_active_tb_num:%d, threadblock_count:%d\n", num_sms_new, blocks_per_cu,
                       args.launch_args.grid_dim.x);
                printf("ThreadblockShape[%d, %d, %d], WarpShape[%d, %d, %d], num_stages:%d\n", block_m, block_n, block_k,
                       warp_m, warp_n, block_k, num_stages);
                printf("SMSIZE:%d, vreg:%d, stack:%d\n",smem_size, int(numRegs), int(localSize));
            }
        };
        if (out.scalar_type() == torch::kFloat) {
            launch(out.data_ptr<float>());
        } else {
            launch(reinterpret_cast<cutlass::bfloat16_t*>(out.data_ptr<at::BFloat16>()));
        }
    }
}
// Public launcher: the input type remains BF16; only the output is dispatched.
// Follow the existing show_log convention without changing the shared JIT API.
template <typename Args>
static void show_bf16_gemm_launch_810e(const Args& args, int m, int n, int k, int numSms) {
    const char* show_log = std::getenv("show_log");
    if (!show_log || !isdigit(*show_log)) return;
    const auto& tile = args.launch_info;
    const auto& launch = args.launch_args;
    printf("[DenseGemm_BF16:]\n");
    printf("group:1, problem:[%d, %d, %d], kernel:%s\n", m, n, k, tile.kernel_name.c_str());
    printf("ThreadblockShape[%d, %d, %d], WarpShape[%d, %d], num_stages:%d\n",
           tile.block_m, tile.block_n, tile.block_k, tile.warp_m, tile.warp_n, tile.num_stages);
    printf("num_sms:%d, grid:[%u, %u, %u], block:[%u, %u, %u], SMSIZE:%d\n",
           numSms, launch.grid_dim.x, launch.grid_dim.y, launch.grid_dim.z,
           launch.block_dim.x, launch.block_dim.y, launch.block_dim.z, launch.smem_size);
}

// N=1 is the transpose of a one-row GEMV, and the output has the same physical
// order. Swapping pointers is sufficient; no input/output transpose is launched.
static bool gemv_dense_bf16_810e(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d) {
    if (is_ppu1v5_device() || b.size(0) != 1) return false;
    const int m = a.size(0), k = a.size(1);
    TORCH_CHECK(k % 8 == 0 && (reinterpret_cast<uintptr_t>(a.data_ptr()) & 15) == 0 &&
                (reinterpret_cast<uintptr_t>(b.data_ptr()) & 15) == 0,
                "810E N=1 BF16 GEMV requires K divisible by 8 and 16-byte-aligned inputs");
    const bool is810e = std::string(device_runtime->get_prop()->name).find("ZW810E") != std::string::npos;
    int bx, by, unroll;
    bool pairLoad;
    dense_gemv_select_configs_810e(m, k, is810e, bx, by, unroll, pairLoad);
    const bool fp32 = d.scalar_type() == torch::kFloat;
    const std::string name = fp32 ? "gemv_dense_bf16_fp32_810e" : "gemv_dense_bf16_810e";
    DenseGemvRuntime::Args args{
        {bx, by, unroll, 1, 1, name, fp32, is810e && k <= 1024, pairLoad},
        {dim3(ceil_div(m, by)), dim3(bx, by), 0},
        {m, k, b.data_ptr(), a.data_ptr(), d.data_ptr(), k}};
    if (is810e && device_runtime->get_num_simt_sms() < device_runtime->get_prop()->multiProcessorCount &&
        args.launch_args.grid_dim.x > unsigned(device_runtime->get_num_simt_sms())) {
        args.launch_info.persistent = true;
        args.launch_args.grid_dim.x = device_runtime->get_num_simt_sms();
    }
    auto code = DenseGemvRuntime::generate(args);
    auto runtime = compiler->build(name, code);
    DgProfParam params;
    if (profiling_enabled())
        params.set_params(GemmType::Normal, false, fp32 ? "bf16_bf16_fp32" : "bf16",
                          1, m, 1, k, 0, nullptr, current_stream());
    auto profilingGuard = show_gemm_ut(params);
    DenseGemvRuntime::launch(runtime, args);
    const char* show_log = std::getenv("show_log");
    if (show_log && isdigit(*show_log)) {
        printf("[DenseGemm_BF16_GemV:]\n");
        printf("group:1, problem:[%d, 1, %d], kernel:%s\n", m, k, name.c_str());
        printf("BlockX:%d, BlockY:%d, k_per_thread:%d, num_sms:%d, threadblock_count:%u\n",
               bx, by, unroll, device_runtime->get_num_simt_sms(), args.launch_args.grid_dim.x);
    }
    return true;
}

// Share source substitutions across the dense Direct and TSM runtimes.
static void replace_bf16_gemm_source(std::string& code, const std::string& before, const std::string& after) {
    const auto pos = code.find(before);
    TORCH_CHECK(pos != std::string::npos, "810E JIT template is incompatible with BF16 runtime");
    code.replace(pos, before.size(), after);
}

template <typename Output>
class BF16GemmDirectRuntime810ET final : public LaunchRuntime<BF16GemmDirectRuntime810ET<Output>> {
public:
    using Base = BF16GemmCutlass3RuntimeT<Output>;
    using Args = typename Base::Args;
    static std::string generate_impl(const Args& args) {
        // Direct stores its own output. The unused standard scheduler has fixed N/K for JIT reuse.
        const auto& params = args.kernel_params.with_tsm;
        auto code = Base::generate_source(args.launch_info, 128, 128, sizeof(params), "CollectiveEpilogue_withTsm");
        const int splits = cute::get<3>(params.problem_shape);
        replace_bf16_gemm_source(code, "GemmKernel::SharedStorageSize,",
            "sizeof(typename CollectiveMainloop::SharedStorage),");
        replace_bf16_gemm_source(code, "GemmKernel op;\n  op(params, smem);",
            fmt::format("BF16GemmDirectKernel810E<BF16GemmMainloop810E<CollectiveMainloop>, ElementC, {}, {}> op;\n  op(params, smem);",
                splits, args.kernel_params.with_tsm.hw_info.cu_count < get_tensor_cu_count_810e() ? "true" : "false"));
        return code;
    }
    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.kernel_params));
    }
};

template <typename Output>
class BF16GemmSplitKReduceRuntime810ET final : public LaunchRuntime<BF16GemmSplitKReduceRuntime810ET<Output>> {
public:
    struct Params { const float* partial; void* d; int64_t count; };
    struct Args { LaunchArgs launch_args; Params params; int splits; };
    static LaunchArgs launch_args(int64_t count) {
        const int sms = device_runtime->get_num_simt_sms();
        TORCH_CHECK(sms > 0, "810E split-K reduction requires a positive CU budget");
        const auto prop = device_runtime->get_prop();
        const bool bounded = sms < prop->multiProcessorCount;
        const int threads = bounded ? std::min(1024, prop->maxThreadsPerBlock) : 256;
        int64_t blocks = ceil_div(count, int64_t(threads));
        if (bounded)
            blocks = std::min<int64_t>(blocks, sms);
        TORCH_CHECK(blocks > 0 && blocks <= prop->maxGridSize[0],
                    "810E split-K reduction exceeds grid.x limit");
        return {dim3(static_cast<unsigned int>(blocks)), dim3(threads), 0};
    }
    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/bf16_gemm_cutlass3.cuh>
extern "C" __global__ void bf16_gemm_split_k_reduce_810e(deep_gemm::BF16GemmSplitKReduceParams810E p) {{
    deep_gemm::bf16_gemm_split_k_reduce_impl_810e<{}, {}>(p);
}}
)", std::is_same_v<Output, float> ? "float" : "__ppu_bfloat16", args.splits);
    }
    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.params));
    }
};

template <typename Output>
static void bf16_gemm_direct_810e(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d,
                                  int bm, int bn, int bk, int wm, int wn, int stages, int splits) {
    const int m = a.size(0), n = b.size(0), k = a.size(1);
    const auto pow2 = [](int x) { return x > 0 && (x & (x - 1)) == 0; };
    TORCH_CHECK(bm >= 16 && bn >= 16 && bk >= 32 && pow2(bm) && pow2(bn) && pow2(bk) &&
                wm >= 16 && wn >= 16 && bm % wm == 0 && bn % wn == 0 &&
                stages >= 2 && stages <= 8, "invalid 810E BF16 tile (requires BK>=32)");
    TORCH_CHECK(splits >= 1 && splits <= 64 && k % bk == 0 && (k / bk) / splits >= stages,
                "810E BF16 requires 1<=splits<=64, K%BK=0, and at least stages BK tiles per split");
    const int threads = (bm / wm) * (bn / wn) * 32;
    const int smem = (bm + bn) * bk * 2 * stages;
    TORCH_CHECK(threads <= device_runtime->get_prop()->maxThreadsPerBlock &&
                smem <= device_runtime->get_prop()->sharedMemPerMultiprocessor,
                "810E BF16 tile exceeds device resources");
    using Runtime = BF16GemmDirectRuntime810ET<Output>;
    using Base = typename Runtime::Base;
    using Stride = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    const Stride sa{k, cute::Int<1>{}, int64_t(m) * k};
    const Stride sb{k, cute::Int<1>{}, int64_t(n) * k};
    const Stride sd{n, cute::Int<1>{}, int64_t(m) * n};
    auto* output = static_cast<Output*>(d.data_ptr());
    torch::Tensor workspace;
    if (splits > 1)
        workspace = torch::empty({int64_t(splits) * m * n}, a.options().dtype(torch::kFloat));
    cutlass::KernelHardwareInfo hw{};
    hw.device_id = a.get_device(); hw.cu_count = get_num_tensor_sms_810e();
    typename Base::GemmArguments gemmArgs{
        .mode = cutlass::gemm::GemmUniversalMode::kGemm,
        .problem_shape = {m, n, k, splits},
        .mainloopargs = {reinterpret_cast<const cutlass::bfloat16_t*>(a.data_ptr<at::BFloat16>()), sa,
                         reinterpret_cast<const cutlass::bfloat16_t*>(b.data_ptr<at::BFloat16>()), sb},
        .epilogueargs = {{1, 0}, output, sd, output, sd},
        .hw_info = hw, .scheduler = {(uint32_t)m, nullptr}, .signal = nullptr};
    typename Runtime::Args args{
        .launch_info = {bm, bn, bk, wm, wn, 1, stages, "Normal", "Default", "bf16_gemm_direct_810e", false},
        .launch_args = {dim3(ceil_div(n, bn), ceil_div(m, bm), splits), dim3(threads), smem},
        .kernel_params = Base::to_underlying_arguments_rtc(gemmArgs, splits > 1 ? workspace.data_ptr<float>() : nullptr)};
    if (get_num_tensor_sms_810e() < get_tensor_cu_count_810e()) {
        TORCH_CHECK(get_num_tensor_sms_810e() > 0, "810E dense GEMM requires a positive CU budget");
        const int64_t tiles = int64_t(ceil_div(m, bm)) * ceil_div(n, bn) * splits;
        args.launch_args.grid_dim = dim3(std::min<int64_t>(get_num_tensor_sms_810e(), tiles));
    }
    auto code = Runtime::generate(args);
    auto runtime = compiler->build("bf16_gemm_direct_810e", code);
    Runtime::launch(runtime, args);
    show_bf16_gemm_launch_810e(args, m, n, k, get_num_tensor_sms_810e());
    if (splits > 1) {
        using Reduce = BF16GemmSplitKReduceRuntime810ET<Output>;
        const int64_t count = int64_t(m) * n;
        typename Reduce::Args reduceArgs{
            Reduce::launch_args(count),
            {workspace.data_ptr<float>(), output, count}, splits};
        auto reduceCode = Reduce::generate(reduceArgs);
        auto reduceRuntime = compiler->build("bf16_gemm_split_k_reduce_810e", reduceCode);
        Reduce::launch(reduceRuntime, reduceArgs);
    }
}

// Validate the resolved grid, including reduced-budget persistent launches,
// before generating or compiling a kernel.
static void check_bf16_gemm_grid_810e(const dim3& grid) {
    const auto prop = device_runtime->get_prop();
    TORCH_CHECK(grid.x > 0 && grid.y > 0 && grid.z > 0 &&
                grid.x <= uint64_t(prop->maxGridSize[0]) &&
                grid.y <= uint64_t(prop->maxGridSize[1]) &&
                grid.z <= uint64_t(prop->maxGridSize[2]),
                "810E GEMM grid exceeds device limits: (", grid.x, ", ", grid.y, ", ", grid.z, ")");
}

template <typename Output, bool SplitK>
class BF16GemmTsmRuntime810ET final : public LaunchRuntime<BF16GemmTsmRuntime810ET<Output, SplitK>> {
public:
    using Base = BF16GemmCutlass3RuntimeT<Output>;
    // Host-only scheduling options stay outside device Params. Code generation
    // and launch dimensions consume the same values selected by the dispatch heuristic.
    struct Args : Base::Args {
        int tileOrder = 0;
        bool peelFirstK = false;
        bool unrollK = false;
        bool narrowNTail = false;
    };
    static std::string generate_impl(const Args& args) {
        const auto& params = args.kernel_params.with_tsm;
        const int k = cute::get<2>(params.problem_shape), bk = args.launch_info.block_k;
        const int splits = SplitK ? cute::get<3>(params.problem_shape) : 1;
        const int min_k = SplitK ? (k / bk / splits) * bk : k;
        const auto grid = args.launch_args.grid_dim;
        const bool grid_covers_tensor_cus = !SplitK && uint64_t(grid.x) * grid.y * grid.z >= get_tensor_cu_count_810e();
        // Only the unused standard scheduler gets fixed N/K. The epilogue sees the real shape.
        auto code = Base::generate_source(args.launch_info, 128, 128, sizeof(params),
                                          Base::get_evt_epilogue_type(args, min_k, grid_covers_tensor_cus));
        auto kernelType = fmt::format("BF16GemmTsmKernel810E<{}, CollectiveEpilogue, {}, {}, {}, {}, {}>",
                                      fmt::format("deep_gemm::BF16GemmMainloop810E<CollectiveMainloop, {}, {}>",
                                                  args.peelFirstK ? "true" : "false",
                                                  args.unrollK ? k / bk : 0),
                                      SplitK ? "true" : "false", splits,
                                      args.tileOrder,
                                      args.unrollK ? k : 0,
                                      params.hw_info.cu_count < get_tensor_cu_count_810e() ? "true" : "false");
        if (args.narrowNTail) {
            // Both alternatives use 256 threads. The smaller mainloop reuses
            // the primary allocation and writes only valid scalar outputs.
            replace_bf16_gemm_source(code, "extern \"C\"", R"(
using TailTile = Shape<_128, _16, _64>;
using TailMma = TiledMMA<MMA_Atom<MmaInst>, Layout<Shape<_8, _1, _1>>,
                        Tile<_128, _16, _16>>;
using TailOperandB = cutlass::gemm::config::DefaultGemm_AIU_Operand<
    ArchTag, ElementB, false, _16, _64, true, 16 * 64>;
using TailCollective = cutlass::gemm::collective::CollectiveMma<
    ArchTag, DispatchPolicy, TailTile,
    ElementA, cutlass::detail::TagToStrideA_t<LayoutA>,
    ElementB, cutlass::detail::TagToStrideB_t<LayoutB>, TailMma,
    GmemTiledCopyA, SmemLayoutAtomA, SmemCopyAtomA, cute::identity,
    typename TailOperandB::GmemTiledCopy, typename TailOperandB::SmemLayoutAtom,
    typename TailOperandB::SmemCopyAtom, cute::identity>;
static_assert(sizeof(typename TailCollective::SharedStorage) <= GemmKernel::SharedStorageSize);
extern "C")");
            kernelType = fmt::format("BF16GemmNarrowNTailKernel810E<{}, {}, {}>", kernelType,
                fmt::format("deep_gemm::BF16GemmMainloop810E<TailCollective, {}>",
                            args.peelFirstK ? "true" : "false"),
                args.tileOrder);
        }
        replace_bf16_gemm_source(code, "GemmKernel op;\n  op(params, smem);",
            fmt::format("static_assert(GemmKernel::SharedStorageSize <= {}, \"810E TSM launch storage is too small\");\n"
                        "  {} op;\n  op(params, smem);", args.launch_args.smem_size, kernelType));
        return code;
    }
    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.kernel_params));
    }
};

// Singleton input views share the dense/split-K parameter layout. The output
// has one plane per FP32 split-K partial. This helper performs no input copies.
template <typename Output, bool SplitK>
static void bf16_gemm_tsm_impl_810e(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d,
                                    int bm, int bn, int bk, int wm, int wn, int stages, int splits, int sms,
                                    int tileOrder = 0,
                                    bool peelFirstK = false,
                                    bool unrollK = false,
                                    bool narrowNTail = false) {
    const int m = a.size(1), n = b.size(1), k = a.size(2);
    TORCH_CHECK(a.size(0) == 1 && b.size(0) == 1, "810E TSM expects singleton dense input views");
    const int groups = SplitK ? splits : 1;
    TORCH_CHECK(!unrollK || (!SplitK && peelFirstK && k <= 512 && k % bk == 0 &&
                             k / bk >= stages && k / bk <= 16 && !is_ppu1v5_device() &&
                             std::string(device_runtime->get_prop()->name).find("ZW810E") != std::string::npos),
                "Invalid dense K-loop count");
    const auto pow2 = [](int x) { return x > 0 && (x & (x - 1)) == 0; };
    // This mainloop advances its pipeline at K_BLOCK_MAX-2. BK16 has only
    // one register K block on 810E and cannot advance that state machine.
    // Non-power-of-two M tiles keep one or two M warps and four N warps.
    // The vector epilogue requires this power-of-two warp grid, not power-of-two BM.
    const bool compactM = bn == 128 && wn == 32 &&
        (stages == 2 || stages == 3) &&
        ((bk == 64 && ((bm == 80 && wm == 80) || (bm == 96 && wm == 48) ||
                       (bm == 112 && wm == 112) || (bm == 160 && wm == 80) ||
                       (bm == 192 && wm == 96) || (bm == 224 && wm == 112))) ||
         (bk == 128 && ((bm == 160 && wm == 80) || (bm == 192 && wm == 96))));
    TORCH_CHECK(bm >= 16 && bn >= 16 && bk >= 32 && (pow2(bm) || compactM) && pow2(bn) && pow2(bk) &&
                wm >= 16 && wn >= 16 && bm % wm == 0 && bn % wn == 0 &&
                stages >= 2 && stages <= 8, "invalid 810E TSM tile (requires BK>=32)");
    // A complete K product may use AIU padding for its last tile only when
    // the descriptor width is the logical K. Padded input rows and split-K
    // partitions retain the complete-tile requirement.
    const bool fullKTail = !SplitK && k % 32 == 0 && a.stride(1) == k && b.stride(1) == k;
    TORCH_CHECK(splits >= 1 && splits <= 64 && (k % bk == 0 || fullKTail) &&
                (k / bk) / splits >= stages,
                "810E TSM requires complete prologue tiles and aligned split-K or contiguous full-K inputs");
    const int threads = (bm / wm) * (bn / wn) * 32;
    TORCH_CHECK(!narrowNTail || (!SplitK && groups == 1 && splits == 1 &&
                                 sms >= get_tensor_cu_count_810e() && bm == 128 && bn == 128 && bk == 64 &&
                                 threads == 256 && (tileOrder == 0 || tileOrder == 1) &&
                                 n % 128 > 0 && n % 128 <= 16 && !unrollK),
                "Invalid 810E narrow N-tail launch");
    const int64_t smem = get_smem_size_bf16_810e(bm, bn, bk, wm, stages);
    TORCH_CHECK(threads <= device_runtime->get_prop()->maxThreadsPerBlock &&
                smem <= device_runtime->get_prop()->sharedMemPerMultiprocessor,
                "810E TSM tile exceeds device resources");
    using Runtime = BF16GemmTsmRuntime810ET<Output, SplitK>;
    using Base = typename Runtime::Base;
    using Stride = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    const Stride sa{a.stride(1), cute::Int<1>{}, a.stride(0)};
    const Stride sb{b.stride(1), cute::Int<1>{}, b.stride(0)};
    const Stride sd{d.stride(1), cute::Int<1>{}, d.stride(0)};
    auto* output = static_cast<Output*>(d.data_ptr());
    cutlass::KernelHardwareInfo hw{};
    hw.device_id = a.get_device(); hw.cu_count = sms;
    typename Base::GemmArguments gemmArgs{
        .mode = cutlass::gemm::GemmUniversalMode::kGemm,
        .problem_shape = {m, n, k, groups},
        .mainloopargs = {reinterpret_cast<const cutlass::bfloat16_t*>(a.data_ptr<at::BFloat16>()), sa,
                         reinterpret_cast<const cutlass::bfloat16_t*>(b.data_ptr<at::BFloat16>()), sb},
        .epilogueargs = {{1, 0}, output, sd, output, sd},
        .hw_info = hw, .scheduler = {(uint32_t)m, nullptr}, .signal = nullptr};
    const std::string name = SplitK ? "bf16_gemm_tsm_split_k_810e" : "bf16_gemm_tsm_810e";
    typename Base::Args baseArgs{
        .launch_info = {bm, bn, bk, wm, wn, 1, stages, "Normal", "Default", name, false},
        .launch_args = {tileOrder == 1 ? dim3(ceil_div(m, bm), ceil_div(n, bn), groups) :
                                      dim3(ceil_div(n, bn), ceil_div(m, bm), groups), dim3(threads), int(smem)},
        .kernel_params = Base::to_underlying_arguments_rtc(gemmArgs, nullptr)};
    typename Runtime::Args args{baseArgs, tileOrder, peelFirstK,
                               unrollK, narrowNTail};
    if (sms < get_tensor_cu_count_810e()) {
        TORCH_CHECK(sms > 0, "810E TSM requires a positive CU budget");
        const int64_t tiles = int64_t(ceil_div(m, bm)) * ceil_div(n, bn) * groups;
        args.launch_args.grid_dim = dim3(std::min<int64_t>(sms, tiles));
    }
    check_bf16_gemm_grid_810e(args.launch_args.grid_dim);
    auto code = Runtime::generate(args);
    auto runtime = compiler->build(name, code);
    Runtime::launch(runtime, args);
    show_bf16_gemm_launch_810e(args, m, n, k, sms);
}

template <typename Output>
static void bf16_gemm_tsm_810e(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d,
                               int bm, int bn, int bk, int wm, int wn, int stages, int splits,
                               int tileOrder = 0,
                               bool peelFirstK = false,
                               bool unrollK = false,
                               bool narrowNTail = false) {
    TORCH_CHECK(!unrollK || splits == 1, "Dense K unrolling requires a complete K product");
    const int m = a.size(0), n = b.size(0), k = a.size(1);
    const int alignment = 16 / sizeof(Output);
    // Standard EVT predicates only the vector's first element. Keep narrow or
    // unaligned output rows on the audited per-element path, including N=4.
    if (n < 8 || n % alignment != 0 || (reinterpret_cast<uintptr_t>(d.data_ptr()) & 15) != 0) {
        bf16_gemm_direct_810e<Output>(a, b, d, bm, bn, bk, wm, wn, stages, splits);
        return;
    }
    TORCH_CHECK(splits >= 1 && splits <= 64, "810E TSM requires 1<=splits<=64");
    const auto av = a.unsqueeze(0), bv = b.unsqueeze(0);
    if (splits == 1) {
        // Complete BK tiles let the deep, large-M pipeline eliminate K-tail
        // bookkeeping. A single partition still writes the final output once.
        // Other tiles retain the complete-K path, including padded K tails.
        if (bm >= 256 && stages >= 4 && k % bk == 0 && !unrollK)
            bf16_gemm_tsm_impl_810e<Output, true>(av, bv, d.unsqueeze(0), bm, bn, bk, wm, wn, stages, 1,
                                                  get_num_tensor_sms_810e(), tileOrder, peelFirstK);
        else
            bf16_gemm_tsm_impl_810e<Output, false>(av, bv, d.unsqueeze(0), bm, bn, bk, wm, wn, stages, 1,
                                                   get_num_tensor_sms_810e(), tileOrder, peelFirstK, unrollK, narrowNTail);
        return;
    }
    auto partial = torch::empty({int64_t(splits), int64_t(m), int64_t(n)}, a.options().dtype(torch::kFloat));
    bf16_gemm_tsm_impl_810e<float, true>(av, bv, partial, bm, bn, bk, wm, wn, stages, splits, get_num_tensor_sms_810e(),
                                         tileOrder, peelFirstK);
    using Reduce = BF16GemmSplitKReduceRuntime810ET<Output>;
    const int64_t count = int64_t(m) * n;
    typename Reduce::Args args{Reduce::launch_args(count),
                              {partial.data_ptr<float>(), d.data_ptr(), count}, splits};
    auto code = Reduce::generate(args);
    auto runtime = compiler->build("bf16_gemm_split_k_reduce_810e", code);
    Reduce::launch(runtime, args);
}

template <typename Output>
static void bf16_gemm_impl_810e(const ConfigResult810E& entry,
                                const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d) {
    const auto& t = entry.tile;
    if (entry.kind == BF16GemmKernelType810E::Standard) {
        bf16_gemm_impl<Output>(a, b, d, int(entry.m), int(entry.n), int(entry.k), get_best_configs_810e(t));
        return;
    }
    DgProfParam params;
    if (profiling_enabled())
        params.set_params(GemmType::Normal, false, d.scalar_type() == torch::kFloat ? "bf16_bf16_fp32" : "bf16",
                          1, int(entry.m), int(entry.n), int(entry.k), 0, nullptr, current_stream());
    auto profilingGuard = show_gemm_ut(params);
    switch (entry.kind) {
        case BF16GemmKernelType810E::Direct:
            bf16_gemm_direct_810e<Output>(a, b, d, t.bm, t.bn, t.bk, t.wm, t.wn, t.stages, t.splits);
            return;
        case BF16GemmKernelType810E::TSM:
            bf16_gemm_tsm_810e<Output>(a, b, d, t.bm, t.bn, t.bk, t.wm, t.wn, t.stages, t.splits,
                                       t.tileOrder, t.peelFirstK != 0,
                                       t.unrollK != 0, t.narrowNTail);
            return;
        case BF16GemmKernelType810E::Hybrid: {
            const auto& tail = entry.tailTile;
            DG_HOST_ASSERT(entry.splitM > 0 && entry.splitM < entry.m);
            DG_HOST_ASSERT(t.splits == 1 && tail.splits == 1);
            bf16_gemm_tsm_810e<Output>(a.narrow(0, 0, entry.splitM), b,
                d.narrow(0, 0, entry.splitM), t.bm, t.bn, t.bk, t.wm, t.wn, t.stages, 1,
                t.tileOrder, t.peelFirstK != 0,
                t.unrollK != 0);
            bf16_gemm_tsm_810e<Output>(a.narrow(0, entry.splitM, entry.m - entry.splitM), b,
                d.narrow(0, entry.splitM, entry.m - entry.splitM),
                tail.bm, tail.bn, tail.bk, tail.wm, tail.wn, tail.stages, 1,
                tail.tileOrder, tail.peelFirstK != 0,
                tail.unrollK != 0);
            return;
        }
        case BF16GemmKernelType810E::Standard:
            DG_HOST_UNREACHABLE("Standard configuration is handled before custom dispatch");
    }
}

static bool bf16_gemm_dispatch_810e(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d) {
    if (!is_810e_device()) return false;
    // Compare the Tensor budget against the Tensor pool, not general CUs. Keep ordinary
    // low-budget products on the standard persistent launcher. Its vector
    // epilogue cannot cover partial vectors, so those use persistent Direct.
    const int outputAlignment = d.scalar_type() == torch::kFloat ? 4 : 8;
    const bool perElementOutput = b.size(0) % outputAlignment != 0 ||
                                   (reinterpret_cast<uintptr_t>(d.data_ptr()) & 15) != 0;
    const bool lowBudget = get_num_tensor_sms_810e() < get_tensor_cu_count_810e();
    if (a.size(0) <= 2 && gemv_dense_bf16(a, b, d, int(a.size(0)), int(b.size(0)), int(a.size(1))))
        return true;
    if (lowBudget && !perElementOutput) return false;
    // Custom AIU mainloops require complete BK32 tiles and two prologue tiles.
    const bool supportedInputs = a.size(1) >= 64 && a.size(1) % 32 == 0 &&
        (reinterpret_cast<uintptr_t>(a.data_ptr()) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(b.data_ptr()) & 15) == 0;
    TORCH_CHECK(!perElementOutput || supportedInputs,
                "810E partial-vector outputs outside the GEMV path require K>=64, K%32=0 and aligned inputs");
    if (!supportedInputs || b.size(0) < 2) return false;
    const auto output = d.scalar_type() == torch::kFloat ? torch::kFloat : torch::kBFloat16;
    auto plan = get_adaptive_configs_bf16_810e(a.size(0), b.size(0), a.size(1), output,
                                               perElementOutput, lowBudget);
    const auto gridFits = [&](const BF16GemmConfig810E& t, int64_t rows) {
        if (lowBudget) return true;  // A one-dimensional grid of at most sms CTAs.
        const int64_t mt = ceil_div(rows, int64_t(t.bm)), nt = ceil_div(b.size(0), int64_t(t.bn));
        const auto prop = device_runtime->get_prop();
        return (t.tileOrder == 1 ? mt : nt) <= prop->maxGridSize[0] &&
               (t.tileOrder == 1 ? nt : mt) <= prop->maxGridSize[1] &&
               t.splits <= prop->maxGridSize[2];
    };
    // The existing persistent launcher also covers outputs whose tile grid
    // exceeds a physical grid dimension.
    if (plan.kind != BF16GemmKernelType810E::Standard &&
        (!gridFits(plan.tile, plan.splitM ? plan.splitM : a.size(0)) ||
         (plan.splitM && !gridFits(plan.tailTile, a.size(0) - plan.splitM)))) {
        TORCH_CHECK(b.size(0) >= 8 && b.size(0) % outputAlignment == 0 &&
                    (reinterpret_cast<uintptr_t>(d.data_ptr()) & 15) == 0,
                    "810E unaligned output exceeds the direct kernel grid limits");
        return false;
    }
    if (output == torch::kFloat)
        bf16_gemm_impl_810e<float>(plan, a, b, d);
    else
        bf16_gemm_impl_810e<cutlass::bfloat16_t>(plan, a, b, d);
    return true;
}


static void bf16_gemm_810e(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d,
                           int m, int n, int k, std::optional<ConfigTuple> configs) {
    if (n == 1 && !configs.has_value() && gemv_dense_bf16_810e(a, b, d)) return;
    if (!configs.has_value() && bf16_gemm_dispatch_810e(a, b, d)) return;
    TORCH_CHECK(is_ppu1v5_device() || n % 2 == 0, "BF16 dense GEMM on PPU1.0 requires even N, got ", n);
    if (!is_ppu1v5_device()) {
        TORCH_CHECK(k >= 64 && k % 32 == 0 &&
                    (reinterpret_cast<uintptr_t>(a.data_ptr()) & 15) == 0 &&
                    (reinterpret_cast<uintptr_t>(b.data_ptr()) & 15) == 0,
                    "BF16 tiled GEMM requires K>=64, K%32=0 and 16-byte-aligned inputs");
        TORCH_CHECK(n % (16 / d.element_size()) == 0 && (reinterpret_cast<uintptr_t>(d.data_ptr()) & 15) == 0,
                    "BF16 tiled GEMM requires vector-aligned output");
        if (!configs) configs = get_best_configs_810e(m, n, k, get_num_tensor_sms_810e());
        check_configs_810e(configs, k);
    }
    if (d.scalar_type() == torch::kFloat)
        bf16_gemm_impl<float>(a, b, d, m, n, k, configs);
    else
        bf16_gemm_impl<cutlass::bfloat16_t>(a, b, d, m, n, k, configs);
}

class BF16GemmEpilogueRuntime final : public LaunchRuntime<BF16GemmEpilogueRuntime> {
public:
    struct Params {
        const float* product;
        const void* c;
        void* d;
        int64_t count, n, cStride;
    };
    struct Args { LaunchArgs launch_args; Params params; bool fp32; int bias_splits = 1; };
    static std::string generate_impl(const Args& args) {
        if (args.bias_splits > 1) {
            return fmt::format(R"(
#include <deep_gemm/impls/bf16_gemm_cutlass3.cuh>
static_assert(sizeof(deep_gemm::BF16GemmEpilogueParams) == {});
extern "C" __global__ void bf16_bias_merge(deep_gemm::BF16GemmEpilogueParams p) {{
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= p.count) return;
    float value = p.product[index];
    #pragma unroll
    for (int part = 1; part < {}; ++part)
        value += p.product[part * p.count + index];
    value += float(static_cast<const __ppu_bfloat16*>(p.c)[index % p.n]);
    static_cast<__ppu_bfloat16*>(p.d)[index] = __ppu_bfloat16(value);
}}
)", sizeof(Params), args.bias_splits);
        }
        return fmt::format(R"(
#include <deep_gemm/impls/bf16_gemm_cutlass3.cuh>
static_assert(sizeof(deep_gemm::BF16GemmEpilogueParams) == {});
extern "C" __global__ void bf16_gemm_epilogue(deep_gemm::BF16GemmEpilogueParams p) {{
    deep_gemm::bf16_gemm_epilogue_impl<{}, {}, {}>(p);
}}
)", sizeof(Params), args.fp32 ? "float" : "__ppu_bfloat16",
            args.params.product != nullptr, args.params.c != nullptr);
    }
    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.params));
    }
};

// Raw device stores bypass ATen's in-place version update. Graph replay only runs device work.
static void record_bf16_output_write(const torch::Tensor& d) {
    if (!is_compile_only() && !d.is_inference())
        d.unsafeGetTensorImpl()->bump_version();
}

// Raw stores bypass ATen's autograd and tensor subclass dispatch.
static bool needs_aten_epilogue(const torch::Tensor& d, const std::optional<torch::Tensor>& c) {
    const auto needs_aten = [](const torch::Tensor& t) {
        return at::isTensorSubclassLike(t) || t.requires_grad() || t._fw_grad(0).defined();
    };
    return needs_aten(d) || (c && needs_aten(*c));
}

// Returns whether the validated addend `c` supplies one bias row for `d`. A
// single row or a zero row stride broadcasts across M. Matching data pointers
// select accumulation into the existing output.
static bool is_bf16_row_bias(const torch::Tensor& c, const torch::Tensor& d) {
    return (c.size(0) == 1 || c.stride(0) == 0) && (c.size(1) == 1 || c.stride(1) == 1) &&
           c.data_ptr() != d.data_ptr();
}

static bool bf16_gemm_bounded_epilogue(const float* product, const std::optional<torch::Tensor>& c,
                                       const torch::Tensor& d) {
    const int sms = device_runtime->get_num_simt_sms();
    const auto prop = device_runtime->get_prop();
    const bool limited = sms < prop->multiProcessorCount;
    // Fuse small 810E outputs to avoid separate add/cast launches at full budget.
    // Large unrestricted outputs retain ATen's vectorized memory path.
    const int64_t fusionLimit = d.scalar_type() == torch::kBFloat16 ? 1 << 20 : 1 << 16;
    const bool fuseSmallOutput = product && is_810e_device() && d.numel() <= fusionLimit;
    const bool row_bias = c && is_bf16_row_bias(*c, d);
    if (!row_bias && !limited && !fuseSmallOutput) return false;
    const int threads = std::min(256, prop->maxThreadsPerBlock);
    const int blocks = int(std::min<int64_t>(limited ? sms : prop->maxGridSize[0],
                                            ceil_div(d.numel(), int64_t(threads))));
    TORCH_CHECK(blocks > 0 && blocks <= prop->maxGridSize[0], "Invalid BF16 epilogue grid");
    BF16GemmEpilogueRuntime::Args args{
        {dim3(blocks), dim3(threads), 0},
        {product, c ? c->data_ptr() : nullptr, d.data_ptr(), d.numel(), d.size(1), c && !row_bias ? c->stride(0) : 0},
        d.scalar_type() == torch::kFloat};
    const auto code = BF16GemmEpilogueRuntime::generate(args);
    const auto runtime = compiler->build("bf16_gemm_epilogue", code);
    BF16GemmEpilogueRuntime::launch(runtime, args);
    record_bf16_output_write(d);
    if (get_env<int>("show_log"))
        printf("[DenseGemm_BF16_Epilogue:] num_sms:%d, threadblock_count:%d\n", sms, blocks);
    return true;
}

static void bf16_gemm_empty(const torch::Tensor& d, const std::optional<torch::Tensor>& c) {
    if (c && c->data_ptr() == d.data_ptr()) return;
    if ((needs_aten_epilogue(d, c) || !bf16_gemm_bounded_epilogue(nullptr, c, d)) && !is_compile_only())
        c ? d.copy_(*c) : d.zero_();
}

// Keep the retained strategy out of the legacy dispatcher's stack frame and
// shortcut cache. The caller checks output dtype and handles C accumulation.
template <bool RowBias = false>
[[gnu::noinline]] static bool bf16_gemm_buffered(const torch::Tensor& a, const torch::Tensor& b,
        const torch::Tensor& d, int m, int n, int k, const std::optional<ConfigTuple>& configs,
        const cutlass::bfloat16_t* row_bias = nullptr) {
    if (configs.has_value() || (RowBias && reinterpret_cast<uintptr_t>(row_bias) % sizeof(uint32_t)) ||
        (reinterpret_cast<uintptr_t>(a.data_ptr()) | reinterpret_cast<uintptr_t>(b.data_ptr()) |
         reinterpret_cast<uintptr_t>(d.data_ptr())) % 16 != 0 ||
        !deep_gemm_adaptive::bf16_adaptive_enabled(m, n, k))
        return false;
    const auto prop = device_runtime->get_prop();
    const int stages = buffered_output_stages(m, n, k, get_num_tensor_sms_810e(),
        prop->multiProcessorCount, std::string(prop->name) == "ZW-M890P", true);
    if (!stages || deep_gemm_lut::get_runtime_config(m, n, k, 1, GemmType::Normal,
                                                   deep_gemm_lut::RuntimeLutKind::BF16)) return false;
    using Runtime = BF16BufferedOutputRuntime<RowBias>;
    typename Runtime::Args args{};
    args.launch_info = {256, 256, 64, 64, 64, 64, true, stages, "Normal", "Default",
        RowBias ? "bf16_deep_gemm_cute_free_ovlp_buffered_output_bias"
                : "bf16_deep_gemm_cute_free_ovlp_buffered_output", false, true};
    args.kernel_params.problem_shape = {m, n, k, 1};
    auto runtime = compiler->build_cached<Runtime>(args.launch_info.kernel_name, args);
    if (is_compile_only()) return true;
    const auto stream = current_stream();
    const int smem = stages * 512 * 64 * sizeof(cutlass::bfloat16_t);
    auto config = construct_launch_config(runtime->kernel, stream, smem, dim3(39), dim3(512));
    typename Runtime::Params params{reinterpret_cast<const cutlass::bfloat16_t*>(a.data_ptr()),
        reinterpret_cast<const cutlass::bfloat16_t*>(b.data_ptr()),
        reinterpret_cast<cutlass::bfloat16_t*>(d.data_ptr()),m,n,k,k,k,n,
        {uint32_t(m),uint32_t(n),uint32_t(k),nullptr}};
    if constexpr (RowBias) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(runtime->kernel, config, params, row_bias));
    } else {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(runtime->kernel, config, params));
    }
    if (const auto log = std::getenv("show_log"); log && isdigit(*log)) {
        int regs = 0, stack = 0;
        hgFuncGetAttribute(&regs, HG_FUNC_ATTRIBUTE_NUM_REGS, runtime->kernel);
        hgFuncGetAttribute(&stack, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, runtime->kernel);
        printf("[DenseGemm_BF16_Buffered:] problem:[%d,%d,%d], grid:39, threads:512\n",m,n,k);
        printf("ThreadblockShape[256,256,64], WarpShape[64,64,64], stages:%d, SMSIZE:%d, vreg:%d, stack:%d\n",
               stages,smem,regs,stack);
    }
    return true;
}

// bf16_gemm_nt already checks that matching C/D shapes and dtypes are legal
// and rejects any partial overlap, including distinct storage sharing memory.
// Exact aliasing is safe: each tile consumes its C values before storing D;
// the direct epilogue likewise loads each owned pair before overwriting it.
static bool can_fuse_c(const torch::Tensor& a, const torch::Tensor& b,
                       const torch::Tensor& c, const torch::Tensor& d) {
    if (device_runtime->get_num_simt_sms() != device_runtime->get_prop()->multiProcessorCount)
        return false;
    // Keep GEMV dispatch and the general strided/misaligned epilogue intact.
    const auto pair_bytes = 2 * d.element_size();
    if (d.size(0) <= 2 || d.size(1) <= 1 || d.size(1) % 2 ||
        !c.is_contiguous() ||
        reinterpret_cast<uintptr_t>(c.data_ptr()) % pair_bytes ||
        reinterpret_cast<uintptr_t>(d.data_ptr()) % pair_bytes)
        return false;
    return !at::areAnyTensorSubclassLike({a, b}) && !d.is_view() &&
           (!d.is_inference() || c10::InferenceMode::is_enabled());
}

// Trade row padding for one fewer output wave. A long K reduction
// can use idle CUs without requiring an extra wave of partial products.
static bool bf16_bias_one_wave(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d,
                               const void* bias, int m, int n, int k) {
    constexpr int kWarpM = 48, kWarpN = 32, kBlockM = 3 * kWarpM, kBlockN = 4 * kWarpN;
    constexpr int kBlockK = 64, kDirectStages = 4, kStages = 6, kMinRings = 8;
    constexpr int kMinSplits = 2, kMaxSplits = 4, kThreads = 256, kMmaColumns = 16;
    const auto prop = device_runtime->get_prop();
    const int sms = get_num_tensor_sms_810e();
    if (sms != prop->multiProcessorCount || device_runtime->get_num_simt_sms() < sms ||
        k < kMinRings * kDirectStages * kBlockK || k % kBlockK || n % kMmaColumns ||
        !a.is_contiguous() || !b.is_contiguous() || !d.is_contiguous() ||
        heuristics_runtime->get_deterministic_algorithms())
        return false;
    const int columns = ceil_div(n, kBlockN);
    const int64_t tiles = int64_t(ceil_div(m, kBlockM)) * columns;
    if (tiles > sms || tiles == 0 || 4 * int64_t(m) * n < 3 * tiles * kBlockM * kBlockN)
        return false;
    const bool fp32 = d.scalar_type() == torch::kFloat;
    if (tiles * kMinSplits > sms) {
        // The 128-row square tile may spill into another wave. FP32
        // output and ragged columns also lack the buffered BF16 store.
        const int64_t square_tiles = int64_t(ceil_div(m, kBlockN)) * columns;
        if (square_tiles <= sms && n % kBlockN == 0 && (!fp32 || columns == 1)) return false;
        const auto smem = deep_gemm_bf16_common::get_smem_config(kDirectStages, k, kBlockM, kBlockN, kBlockK, 2);
        if (std::get<0>(smem) > prop->sharedMemPerMultiprocessor) return false;
        const ConfigTuple tile{int(tiles), kBlockM, kBlockN, kBlockK, kWarpM, kWarpN, kDirectStages, smem};
        if (fp32)
            bf16_gemm_impl<float>(a, b, d, m, n, k, tile, bias);
        else
            bf16_gemm_impl<cutlass::bfloat16_t>(a, b, d, m, n, k, tile, bias);
        return true;
    }
    const int splits = tiles * kMaxSplits <= sms ? kMaxSplits : kMinSplits;
    if (fp32 || k % (splits * kBlockK) || k / splits < kMinRings * kStages * kBlockK) return false;
    const int64_t scratch_bytes = int64_t(splits) * m * n * sizeof(float);
    const int64_t input_bytes = int64_t(k) * (int64_t(m) + n) * sizeof(at::BFloat16);
    if (2 * scratch_bytes > prop->l2CacheSize || 8 * scratch_bytes > input_bytes) return false;
    const int panel = k / splits;
    const auto smem = deep_gemm_bf16_common::get_smem_config(kStages, panel, kBlockM, kBlockN, kBlockK, 2);
    if (std::get<0>(smem) > prop->sharedMemPerMultiprocessor) return false;
    ConfigTuple tile{int(tiles), kBlockM, kBlockN, kBlockK, kWarpM, kWarpN, kStages, smem};
    auto partial = torch::empty({splits, m, n}, d.options().dtype(torch::kFloat));
    bf16_gemm_impl<float, false, true>(a, b, partial, m, n, panel, tile, nullptr, false, splits);
    using Merge = BF16GemmEpilogueRuntime;
    Merge::Args args{{dim3(ceil_div(d.numel(), int64_t(kThreads))), dim3(kThreads), 0},
                     {partial.data_ptr<float>(), bias, d.data_ptr(), d.numel(), n, 0}, false, splits};
    const auto runtime = compiler->build("bf16_bias_merge", Merge::generate(args));
    if (!is_compile_only()) Merge::launch(runtime, args);
    return true;
}

static void bf16_gemm(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d,
                      const int& m, const int& n, const int& k,
                      std::optional<ConfigTuple> configs = std::nullopt,
                      const std::optional<torch::Tensor>& c = std::nullopt, DenseBf16Layout layout = {}) {
    const bool ppu1v5 = is_ppu1v5_device();
    // Validate explicit M890 tiles before emitting a replay record.
    if (ppu1v5 && configs) {
        auto& [ns, bm, bn, bk, wm, wn, nst, smem] = *configs;
        TORCH_CHECK(ns > 0 && bm > 0 && bn > 0 && bk > 0 && wm > 0 && wn > 0 && nst > 0,
                    "BF16 dense explicit configs must be positive");
        if (!layout.nt()) {
            TORCH_CHECK(ns <= get_num_tensor_sms_810e() && bm <= 512 && bn <= 512 && bk <= 512 &&
                        (bk == 32 || bk % 64 == 0) && wm % 16 == 0 && wn % 16 == 0 &&
                        bm % wm == 0 && bn % wn == 0 && nst >= 2 && nst <= 8 && layout.supports_tile(bm, bn),
                        "Invalid BF16 tile for layout ", layout.name());
        }
        smem = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
        if (!layout.nt()) {
            const auto prop = device_runtime->get_prop();
            TORCH_CHECK((bm / wm) * (bn / wn) * 32 <= prop->maxThreadsPerBlock &&
                        static_cast<size_t>(std::get<0>(smem)) <= prop->sharedMemPerBlockOptin,
                        "BF16 tile exceeds device resources");
        }
    }
    // Record the original output and C even when accumulation needs an FP32 temporary.
    auto guard = [&] {
        if (!ppu1v5 || !profiling_enabled() || is_compile_only()) return HgtxRangeGuard{};
        DgProfParam params;
        if (layout.nt() && c && is_bf16_row_bias(*c, d)) {
            params.set_dense_fused_params("dense_bf16_bias", m, n, k, current_stream());
            params.add_params("fp32_out", int(d.scalar_type() == torch::kFloat));
            if (configs || c->size(0) != 1)
                params.add_params("replayable", 0);
            return show_gemm_ut(params);
        }
        params.set_params(GemmType::Normal, false, d.scalar_type() == torch::kFloat ? "bf16_bf16_fp32" : "bf16",
                          1, m, n, k, 0, nullptr, current_stream());
        if (!layout.nt()) params.add_params("layout", layout.name());
        if (c) params.add_params("accumulate", c->data_ptr() == d.data_ptr() ? "alias" : "separate");
        return show_gemm_ut(params);
    }();
    if (!ppu1v5) {
        configs = get_runtime_configs_bf16_810e(m, n, k, configs);
        check_configs_810e(configs, k);
        if (configs && !c)
            TORCH_CHECK(n % (16 / d.element_size()) == 0 &&
                        (reinterpret_cast<uintptr_t>(d.data_ptr()) & 15) == 0,
                        "BF16 dense explicit/LUT configs require vector-aligned output");
    }
    const void* row_bias = nullptr;
    if (c && ppu1v5 && layout.nt() && is_bf16_row_bias(*c, d) && !needs_aten_epilogue(d, c)) {
        row_bias = c->data_ptr();
    } else if (c) {
        const bool use_aten = needs_aten_epilogue(d, c);
        if (ppu1v5 && !use_aten && (!layout.nt() || !configs) && can_fuse_c(a, b, *c, d)) {
            if (d.scalar_type() == torch::kFloat)
                bf16_gemm_impl<float, true>(a, b, d, m, n, k, configs, c->data_ptr<float>(), false, 1, layout);
            else
                bf16_gemm_impl<cutlass::bfloat16_t, true>(
                    a, b, d, m, n, k, configs, static_cast<const cutlass::bfloat16_t*>(c->data_ptr()), false, 1, layout);
            record_bf16_output_write(d);
            return;
        }
        // Preserve C until the FP32 product is complete, including C == D.
        // The only BF16 conversion follows addition; compile-only preserves C/D.
        auto accum = torch::empty({m, n}, d.options().dtype(torch::kFloat));
        if (ppu1v5)
            bf16_gemm_impl<float>(a, b, accum, m, n, k, configs, nullptr, false, 1, layout);
        else
            bf16_gemm(a, b, accum, m, n, k, configs);
        if ((use_aten || !bf16_gemm_bounded_epilogue(accum.data_ptr<float>(), c, d)) && !is_compile_only()) {
            if (!use_aten && is_810e_device()) {
                // TensorIterator adds in FP32 and casts directly to D, avoiding
                // a separate copy while retaining vectorized full-budget stores.
                auto output = d;
                at::add_out(output, accum, *c);
            } else {
                accum.add_(*c);
                d.copy_(accum);
            }
        }
        return;
    }
    // Keep a single wave of independent output blocks when the input panels
    // fit in L2. The smallest tile spends its shared memory on K lookahead.
    if (row_bias && !configs && !heuristics_runtime->get_deterministic_algorithms() &&
        is_ppu1v5_device() && a.is_contiguous() && b.is_contiguous() && d.is_contiguous()) {
        constexpr int kAtom = 16, kSquare = 2 * kAtom, kWideK = 8 * kSquare;
        constexpr int kRows = 3 * kAtom, kCols = 4 * kAtom, kPanel = kWideK / 2;
        constexpr int kSquareStages = 3, kRectStages = 4;
        const auto props = device_runtime->get_prop();
        const int sms = get_num_tensor_sms_810e();
        const auto count = [&](int rows, int cols) {
            return int64_t(ceil_div(m, rows)) * ceil_div(n, cols);
        };
        const auto square = count(kSquare, kSquare), rect = count(kRows, kCols);
        const bool compact = m > kSquare && n >= kCols && n % kSquare == 0 && k % kPanel == 0 &&
                             k >= kPanel * kRectStages &&
                             a.nbytes() + b.nbytes() <= size_t(props->l2CacheSize);
        constexpr int kReduction = 4 * kAtom, kWide = 4 * kReduction;
        constexpr int kFullStages = 4, kDeepStages = 6;
        const auto use_panel = [&](const BiasWaveTile& t, int depth) {
            const auto smem = deep_gemm_bf16_common::get_smem_config(
                t.stages, k, t.rows, t.columns, depth, 2);
            if (std::get<0>(smem) <= props->sharedMemPerMultiprocessor)
                configs = ConfigTuple{int(std::min<int64_t>(sms, count(t.rows, t.columns))),
                    t.rows, t.columns, depth, t.warp_rows, t.warp_columns, t.stages, smem};
        };
        const auto use_tile = [&](const BiasWaveTile& t) { use_panel(t, kReduction); };
        const bool full_device = sms == props->multiProcessorCount;
        if (full_device && k % kReduction == 0 && k >= kReduction * kDeepStages &&
            n >= kPanel && m > 2 * kPanel && count(kPanel, kPanel) * 2 >= sms) {
            // Fit a ragged column grid into one wave. Charge for both
            // accumulator area and the two operand panels per K step.
            constexpr BiasWaveTile tiles[] = {
                {64, 96, 32, 48, 5}, {96, 64, 48, 32, 5}, {64, 128, 32, 32, 6},
                {128, 64, 32, 32, 6}, {96, 96, 48, 48, 6}, {96, 128, 48, 32, 4}, {128, 96, 32, 48, 5},
                {128, 128, 64, 32, 4}, {144, 128, 48, 32, 6}, {160, 128, 80, 32, 4},
                {128, 160, 32, 80, 4}, {192, 128, 48, 64, 5}, {128, 192, 64, 48, 5},
                {96, 192, 48, 48, 5}, {192, 192, 48, 48, 4}, {256, 128, 64, 32, 4},
                {256, 192, 64, 48, 4}, {192, 256, 48, 64, 4}, {160, 256, 80, 32, 4},
                {128, 256, 64, 64, 4}, {160, 192, 80, 48, 4}, {192, 160, 48, 80, 4}
            };
            const BiasWaveTile* best = nullptr;
            int cost = INT_MAX;
            for (const auto& t : tiles) {
                // Include a partial N tile when avoiding a second wave.
                if ((n % t.columns && (n % kReduction || count(kPanel, kPanel) <= sms)) ||
                    count(t.rows, t.columns) > sms) continue;
                const int work = t.rows * t.columns + kReduction * (t.rows + t.columns);
                if (work < cost) {
                    cost = work;
                    best = &t;
                }
            }
            if (best && (m > 3 * kPanel || count(kPanel, kPanel) > sms) &&
                (n % kWide || best->rows * best->columns < kPanel * kPanel || count(kPanel, kPanel) > sms))
                use_tile(*best);
        }
        // A short K has no steady-state iterations. Favor a narrow N
        // footprint when there are already two waves of independent CTAs.
        constexpr int kPair = 2, kThreePanels = 3 * kReduction;
        if (full_device && m >= kWide && n % kReduction == 0 && k >= kPair * kReduction && k < kThreePanels && k % kSquare == 0 &&
            count(kThreePanels, kReduction) >= kPair * sms)
            use_tile({kThreePanels, kReduction, kRows, kSquare, kPair});
        // When a square grid spills into a partial final wave, compare
        // complete MMA waves including the cost of loading both TSM panels.
        if (full_device && !configs && m >= kWide && n >= kWide &&
            n % kWide <= kPanel &&
            (n % kWide || (count(kWide, kWide) > sms && n >= kWide * kFullStages &&
                           count(kWide, kWide) % sms <= sms / kPair)) &&
            count(kWide, kWide) > sms / kPair && count(kWide, kWide) <= kFullStages * sms &&
            n % kReduction == 0 && k >= kReduction * kDeepStages && k % kReduction == 0) {
            constexpr BiasWaveTile shapes[] = {
                {256, 256, 64, 64, 3}, {192, 256, 48, 64, 4}, {256, 192, 64, 48, 4},
                {192, 192, 48, 48, 4}, {160, 256, 80, 32, 4}, {256, 128, 64, 32, 4},
                {256, 160, 64, 80, 4}, {128, 256, 64, 64, 4},
            };
            const BiasWaveTile* best = nullptr;
            int64_t cost = INT64_MAX;
            for (const auto& t : shapes) {
                const auto blocks = count(t.rows, t.columns);
                if (blocks < sms / kPair) continue;
                const auto wave_cost = t.rows * t.columns + kReduction * (t.rows + t.columns);
                const auto time = ceil_div(blocks, int64_t(sms)) * wave_cost;
                if (time < cost) {
                    best = &t;
                    cost = time;
                }
            }
            if (best) use_tile(*best);
        }
        // A partial ninth MMA row fits a three-warp stripe. Keep one B
        // read and halve N only when a wider strip leaves idle CUs.
        constexpr int kStripe = 9 * kAtom;
        if (full_device && m > kPanel && m <= kStripe && n % kReduction == 0 &&
            k % kReduction == 0 && k >= kFullStages * kReduction && k <= kWide * kFullStages &&
            n / kReduction >= sms && n / kPanel < kFullStages * sms) {
            if (n / kPanel >= sms && n % kPanel == 0)
                use_tile({kStripe, kPanel, kRows, kSquare, kSquareStages});
            else
                use_tile({kStripe, kReduction, kRows, kSquare, kFullStages});
        }
        // With more K panels, spend the remaining TSM on lookahead or on
        // widening the N tile enough to avoid an additional wave.
        if (full_device && m > kPanel && m <= kStripe && n % kReduction == 0 &&
            k % kReduction == 0 && k >= kReduction * kDeepStages) {
            if (n > kSquare * sms && n <= kReduction * sms && k % kPanel == 0 && k >= kPanel * kFullStages) {
                use_panel({kStripe, kReduction, kRows, kSquare, kFullStages}, kPanel);
            } else if (n > kPanel * sms && n <= kThreePanels * sms)
                use_tile({kStripe, kThreePanels, kRows, kRows, kDeepStages - 1});
            else if (n > kThreePanels * sms && n <= kWide * sms)
                use_tile({kStripe, kWide, kRows, kReduction, kFullStages});
        }
        if (full_device && m > kStripe && n % kReduction == 0 && k >= kPanel * kDeepStages &&
            k % kPanel == 0 && count(kWide, kWide) <= sms && count(kPanel, kReduction) * 2 >= sms) {
            // Choose the smallest CTA that fills one wave. Account for both the padded
            // accumulator and the time to transfer the operand panels.
            constexpr BiasWaveTile candidates[] = {
                {96, 64, 32, 32, 6}, {128, 64, 32, 32, 5}, {64, 128, 32, 32, 5}, {144, 64, 48, 32, 4},
                {128, 96, 32, 48, 6}, {192, 64, 48, 32, 4}, {96, 128, 48, 32, 6}, {144, 96, 48, 48, 6},
                {128, 128, 64, 32, 6}, {256, 64, 64, 32, 6}, {192, 96, 48, 48, 6}, {144, 128, 48, 32, 6},
                {160, 128, 80, 32, 6}, {128, 160, 32, 80, 6}, {192, 128, 48, 64, 6}, {256, 96, 64, 48, 5},
                {128, 192, 64, 48, 6}, {224, 128, 112, 32, 5}, {128, 224, 32, 112, 5}, {192, 160, 48, 80, 5},
                {256, 128, 64, 64, 5}, {128, 256, 64, 64, 5}, {192, 192, 48, 48, 5},
                {192, 256, 48, 64, 4}, {256, 192, 64, 48, 4}
            };
            const BiasWaveTile* chosen = nullptr;
            int best = INT_MAX;
            for (const auto& t : candidates) {
                const int rows = t.rows, cols = t.columns;
                if (count(rows, cols) > sms) continue;
                const int cost = rows * cols + kSquare * (rows + cols) +
                                 (n % cols ? kSquare * cols : 0);
                if (cost < best) {
                    best = cost;
                    chosen = &t;
                }
            }
            if (chosen) {
                const auto& t = *chosen;
                // The narrower stripes fit twice as many K elements per stage.
                const bool narrow = (t.columns == kReduction && t.rows <= kThreePanels) ||
                                    (t.rows == kReduction && t.columns == kPanel);
                use_panel(t, narrow ? kPanel : kReduction);
            }
        }
        if (compact && sms == props->multiProcessorCount && rect <= sms) {
            const bool use_square = square <= sms && k % kWideK == 0 && k >= kWideK * kSquareStages;
            const int bm = use_square ? kSquare : kRows, bn = use_square ? kSquare : kCols;
            const int bk = use_square ? kWideK : kPanel, stages = use_square ? kSquareStages : kRectStages;
            const auto smem = deep_gemm_bf16_common::get_smem_config(stages, k, bm, bn, bk, 2);
            if (std::get<0>(smem) <= props->sharedMemPerMultiprocessor)
                configs = ConfigTuple{int(count(bm, bn)), bm, bn, bk, kAtom, bn / 2, stages, smem};
        }
    }
    if (row_bias && !configs && bf16_bias_one_wave(a, b, d, row_bias, m, n, k)) {
        record_bf16_output_write(d);
        return;
    }
    if (!ppu1v5)
        bf16_gemm_810e(a, b, d, m, n, k, configs);
    else if (d.scalar_type() == torch::kFloat)
        bf16_gemm_impl<float>(a, b, d, m, n, k, configs, row_bias, false, 1, layout);
    else {
        if (layout.nt() && buffered_output_shape_stages(m, n, k) && buffered_output_automatic(m, n, k)) {
            const bool smaller_wave = row_bias && !configs &&
                bf16_bias_wave_tile(m, n, k, get_num_tensor_sms_810e()).has_value();
            if (row_bias
                    ? !smaller_wave && bf16_gemm_buffered<true>(a, b, d, m, n, k, configs,
                                              static_cast<const cutlass::bfloat16_t*>(row_bias))
                    : bf16_gemm_buffered(a, b, d, m, n, k, configs)) {
                if (row_bias) record_bf16_output_write(d);
                return;
            }
        }
        if (row_bias && !configs && get_num_tensor_sms_810e() == device_runtime->get_prop()->multiProcessorCount) {
            constexpr int kTileRows = 96;
            constexpr int kWarpRows = kTileRows / 2;
            constexpr int kTileK = 64;
            constexpr int kStreamColumns = 256;
            constexpr int kShortColumns = 128;
            constexpr int kStreamStages = 4;
            constexpr int kShortStages = 2;
            constexpr int kPipelineRings = 2;
            const int sms = get_num_tensor_sms_810e();
            // The wider tile avoids repeated weight loads when a single
            // row tile covers M. Require enough full N tiles for both
            // pipeline rings and aligned K loads before changing tiles.
            const bool wide_stream = m > kTileK && m <= kTileRows &&
                n % kStreamColumns == 0 && n / kStreamColumns >= kPipelineRings * kStreamStages * sms &&
                k % kTileK == 0 && k / kTileK >= kPipelineRings * kStreamStages;
            const int k_tiles = k / kTileK;
            // With short K, two 96-row tiles permit more resident CTAs than
            // one large tile, while most of both row tiles still write D.
            const bool short_projection = m > 2 * kTileK && m <= 2 * kTileRows && k % kTileK == 0 &&
                k_tiles >= kShortStages && k_tiles <= kPipelineRings * kShortStages &&
                n % kShortColumns == 0 && n / kShortColumns >= kPipelineRings * kStreamStages * sms;
            if (wide_stream || short_projection) {
                const int columns = wide_stream ? kStreamColumns : kShortColumns;
                const int stages = wide_stream ? kStreamStages : kShortStages;
                const auto smem = deep_gemm_bf16_common::get_smem_config(stages, k, kTileRows, columns, kTileK, 2);
                if (std::get<0>(smem) <= device_runtime->get_prop()->sharedMemPerMultiprocessor)
                    configs = ConfigTuple{sms, kTileRows, columns, kTileK, kWarpRows, columns / 4, stages, smem};
            }
        }
        bf16_gemm_impl<cutlass::bfloat16_t>(a, b, d, m, n, k, configs, row_bias, false, 1, layout);
    }
    if (row_bias) record_bf16_output_write(d);
}

} // namespace deep_gemm
