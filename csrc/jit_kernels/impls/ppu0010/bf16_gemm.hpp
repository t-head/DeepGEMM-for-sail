#pragma once

#include <torch/python.h>
#include <ATen/TensorSubclassLikeUtils.h>
#include <c10/core/GradMode.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <hggc_fp8.h>
#include "cute/tensor.hpp"
#include "../../../jit/compiler.hpp"
#include "../../../jit/device_runtime.hpp"
#include "../../../jit/kernel_runtime.hpp"
#include "../../../utils/exception.hpp"
#include "../../../utils/format.hpp"
#include "../../../utils/math.hpp"
#include "../../../utils/utils.hpp"
#include "../../../utils/layout_type_name.hpp"
#include "cute/arch/mma.hpp"
#include "../../heuristics/ppu0010/common_bf16.hpp"
#include "../../heuristics/ppu0010/bf16_memory_policy.hpp"
#include "../../heuristics/ppu0015/bf16_buffered_output.hpp"
// #include "../heuristics/ppu0010/gemm_search_space.hpp"
#include <deep_gemm/scheduler/scheduler_cutlass3.cuh>
#include <deep_gemm/cute_free/kernel/dense_gemm_params.cuh>
#include <deep_gemm/common/gemm_occ_model.cuh>
#include <deep_gemm/common/profiling_interface.cuh>
#include "cutlass/gemm/gemm.h"
#include "util/include/cutlass/util/packed_stride.hpp"
#include "../ppu0015/bf16_gemm_bias.hpp"

using namespace deep_gemm_bf16_common;
namespace deep_gemm {

static bool is_810e_device() {
    return std::string(device_runtime->get_prop()->name).find("ZW810E") != std::string::npos;
}

// Output type and B layout are part of the generated source (and JIT cache key).
// Keep the host stride type in sync with the generated device LayoutB.
// Existing callers retain packed K-major B through the default specialization.
template <typename ElementOutput, bool BIsMNMajor = false, bool ScalarNoC = false>
class PPU0010_BF16GemmCutlass3RuntimeT final : public LaunchRuntime<PPU0010_BF16GemmCutlass3RuntimeT<ElementOutput, BIsMNMajor, ScalarNoC>> {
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
                                     const char* header = "deep_gemm/impls/ppu0010_bf16_gemm_cutlass3.cuh",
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
                                       const char* header = "deep_gemm/impls/ppu0010_bf16_gemm_cutlass3.cuh",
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

using BF16GemmCutlass3Runtime = PPU0010_BF16GemmCutlass3RuntimeT<cutlass::bfloat16_t>;

template <typename ElementOutput, Bf16GemmVariant Variant = Bf16GemmVariant::kDefault>
class PPU0015_DenseBF16GemmCuteFreeRuntimeT final
    : public LaunchRuntime<PPU0015_DenseBF16GemmCuteFreeRuntimeT<ElementOutput, Variant>> {
public:
    static constexpr bool WithC = Variant == Bf16GemmVariant::kWithC;
    static constexpr bool kRowBias = Variant == Bf16GemmVariant::kRowBias;
    static constexpr bool kSplitKPartial = Variant == Bf16GemmVariant::kSplitKPartial;
    static_assert(!kSplitKPartial || std::is_same_v<ElementOutput, float>);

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
        bool warp_column_store = false;
        bool two_atom_tail = false;
        int extra_tail_atoms = 0;  // 1 retains the legacy three-atom key, 2 selects four.
        bool last_warp_single_atom = false;
        bool half_row = false;
        bool pack_columns = false;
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
                               info.warp_column_store, info.two_atom_tail, info.extra_tail_atoms, info.last_warp_single_atom, info.half_row, info.pack_columns);
        if constexpr (WithC)
            return std::tuple_cat(key, std::make_tuple(info.prefetch_c_in_prologue));
        else
            return key;
    }

    // LaunchRuntime caches the include hash per specialization. Both row
    // heights must use the same header regardless of the first launch.
    static std::string generate_impl(const Args& args,
                                     const char* header = kRowBias ? "deep_gemm/impls/bf16_bias_pipeline.cuh" :
                                         Variant == Bf16GemmVariant::kDefault && !WithC && std::is_same_v<ElementOutput, cutlass::bfloat16_t>
                                             ? "deep_gemm/impls/bf16_half_row.cuh"
                                             : "deep_gemm/impls/ppu0015_bf16_gemm_cute_free.cuh",
                                     const char* kernel = kRowBias ? "BF16RowBias" : "BF16GemmCuteFreeKernel") {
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

using Kernel = {22}{17}<{1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}, {11}, {9}, {13}, GemmTypeTag, {12}, {14}, {15}{18}>{23};

}} // namespace deep_gemm

extern "C"
__launch_bounds__(deep_gemm::Kernel::MaxThreadsPerBlock,
                  deep_gemm::Kernel::MinBlocksPerMultiprocessor)
__global__ void {10}(typename deep_gemm::Kernel::Params params{19}) {{
  extern __shared__ char smem[];
  deep_gemm::Kernel kernel;{21}
  kernel(params, smem{20});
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
            info.last_warp_single_atom ? ", false, false, false, false, false, false, false, true" :
            info.extra_tail_atoms == 2 ? ", false, false, false, false, false, false, 2" :
            info.extra_tail_atoms == 1 ? ", false, false, false, false, false, false, true" :
            info.two_atom_tail ? ", false, false, false, false, false, true" :
            info.warp_column_store ? ", false, false, false, false, true" :
            info.layout.nt() ? (WithC ? (info.prefetch_c_in_prologue ? ", true, true" : ", true") : "")
                             : kRowBias ? fmt::format(", {}, {}", info.layout.a_m_major, info.layout.b_n_major)
                             : fmt::format(", {}, {}, {}, {}", WithC, WithC && info.prefetch_c_in_prologue,
                                           info.layout.a_m_major, info.layout.b_n_major),
            kRowBias ? ", const deep_gemm::Kernel::ElementOutput* bias" : "",
            kRowBias ? ", bias" : "",
            kSplitKPartial ? bf16_bias::kPartialOffsets : "",
            info.pack_columns ? "Bf16PackColumns<" : info.half_row ? "Bf16HalfRow<" : "",
            (info.half_row || info.pack_columns) ? ">" : "");
    }

};

// LaunchRuntime caches a single include hash per Derived runtime. Keep the
// specialized include graph separate from the unchanged legacy BF16 runtime.
// M stays dynamic within each layout and pipeline.
template <bool RowBias>
class BF16BufferedOutputRuntime final : public LaunchRuntime<BF16BufferedOutputRuntime<RowBias>> {
public:
    enum class Tail { Generic, SplitPair, TallPartial, PairColumns };
    struct Args : PPU0015_DenseBF16GemmCuteFreeRuntimeT<cutlass::bfloat16_t>::Args {
        bool wide = false;
        Tail tail = Tail::Generic;
        bool carry_ready = false;
    };
    struct Params {
        const cutlass::bfloat16_t *a, *b;
        cutlass::bfloat16_t* d;
        int m, n, k, lda, ldb, ldd;
        DenseGemmTileSchedulerArguments scheduler;
    };
    static auto compile_key(const Args& args) {
        return std::make_tuple(cute::get<1>(args.kernel_params.problem_shape),
            cute::get<2>(args.kernel_params.problem_shape), args.launch_info.num_stages,
            args.launch_info.layout.a_m_major, args.launch_info.layout.b_n_major, args.wide, static_cast<int>(args.tail), args.carry_ready);
    }
    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/{5}.cuh>
{11}using Kernel = deep_gemm::{8}<{0}, {1}, {2}{12}>;
static_assert(sizeof(Kernel::Params) == {4}, "buffered BF16 Params ABI mismatch");
extern "C" __launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor)
__global__ void {3}(typename Kernel::Params params{6}) {{
  extern __shared__ char smem[];
  params.N={0}; params.K={1};
  params.lda={9} ? params.M : {1}; params.ldb={10} ? {0} : {1}; params.ldd={0};
  params.scheduler={{uint32_t(params.M),{0},{1},nullptr}};
  Kernel kernel;
  kernel(params, smem{7});
}}
)", cute::get<1>(args.kernel_params.problem_shape), cute::get<2>(args.kernel_params.problem_shape),
            args.launch_info.num_stages, args.launch_info.kernel_name, sizeof(Params),
            RowBias ? "bf16_bias_buffered" : "bf16_buffered_output",
            RowBias ? ", const cutlass::bfloat16_t* bias" : "", RowBias ? ", bias" : "",
            RowBias ? "BufferedBf16BiasKernel" :
                args.launch_info.layout.a_m_major && args.launch_info.layout.b_n_major ? "BufferedBf16TnKernel" :
                args.wide ? "Bf16WideNtKernel" : args.carry_ready ? "ReadyBufferedBf16Kernel" : "BufferedBf16Kernel",
            args.launch_info.layout.a_m_major, args.launch_info.layout.b_n_major,
            RowBias ? "" : "#include <deep_gemm/impls/bf16_wide_nt.cuh>\n",
            args.tail == Tail::PairColumns ? ", deep_gemm::BufferedBf16Epilogue, false, false, false, true" :
            args.tail == Tail::SplitPair ? ", deep_gemm::BufferedBf16Epilogue, false, true" :
            args.tail == Tail::TallPartial ? ", deep_gemm::BufferedBf16Epilogue, false, false, true" : "");
    }
};

// Dense GEMV (m == 1) JIT runtime. Host-side mirror of the device GemvDenseArgs
// in deep_gemm/impls/ppu0010_gemv_dense.cuh -- the two PODs must stay field-for-field
// identical (same convention as GemvRuntime::GemvtArgs vs gemvt.cuh), since the
// kernel receives it by value.
class PPU0010_DenseGemvRuntime final : public LaunchRuntime<PPU0010_DenseGemvRuntime> {
public:
    struct GemvDenseArgs {
        int N;
        int K;
        const void* x_ptr;   // lhs [1, K]
        const void* w_ptr;   // rhs [N, K] row-major
        void* y_ptr;         // out [1, N]
        int64_t stride_wn;   // W row stride (elements, == K for contiguous rhs)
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
                               info.staticK, info.pairLoad, info.persistent, info.staticK ? args.kernel_params.K : 0);
    }

    static std::string generate_impl(const Args& args, const char* extra_params = "",
                                     const char* extra_flags = "", const char* extra_args = "",
                                     const char* header = "ppu0010_gemv_dense", const char* custom_entry = nullptr) {
        const bool is_m2 = args.launch_info.m == 2;
        const char* entry = is_m2 ? "gemv_dense_m2_kernel_impl" : "gemv_dense_kernel_impl";
        // m2 entry carries a trailing NPT template arg (1 or 2 W rows/thread); m1 has none.
        const std::string npt_arg = is_m2 ? fmt::format(", {}", args.launch_info.npt) : "";
        return fmt::format(
            R"(
#include <deep_gemm/impls/{}.cuh>

namespace deep_gemm {{

extern "C" __global__
void {}(const GemvDenseArgs args{}) {{
    {}
    {}
    {}<__ppu_bfloat16, {}, float,
       {}, {}, {}, {}, {}{}{}>({}, blockIndex{});
    {}
}}

}}
)",
            header, args.launch_info.kernel_name, extra_params,
            args.launch_info.staticK ? fmt::format(
                "GemvDenseArgs fixed_args = args; fixed_args.K = {}; fixed_args.stride_wn = {};",
                args.kernel_params.K, args.kernel_params.K) : "",
            args.launch_info.persistent ? fmt::format(
                "for (int64_t blockIndex = blockIdx.x; blockIndex < (int64_t(args.N) + {0} - 1) / {0}; blockIndex += gridDim.x) {{",
                args.launch_info.block_y * (is_m2 ? args.launch_info.npt : 1)) :
                "const int blockIndex = blockIdx.x;",
            custom_entry ? custom_entry : entry,
            args.launch_info.output_fp32 ? "float" : "__ppu_bfloat16",
            args.launch_info.pairLoad ? "int" : "int4",
            args.launch_info.pairLoad ? "int" : "int4",
            args.launch_info.block_x, args.launch_info.block_y, args.launch_info.k_per_thread,
            npt_arg, extra_flags, args.launch_info.staticK ? "fixed_args" : "args", extra_args,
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
                            bool transposed_n1 = false, const void* row_bias = nullptr) {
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

    PPU0010_DenseGemvRuntime::GemvDenseArgs params;
    params.N = n;
    params.K = k;
    params.x_ptr = lhs.data_ptr<at::BFloat16>();
    params.w_ptr = rhs.data_ptr<at::BFloat16>();
    params.y_ptr = out.data_ptr();
    params.stride_wn = k;

    dim3 block(block_x, block_y);
    dim3 grid(ceil_div(n, block_y * npt));
    const int sms = device_runtime->get_num_simt_sms();
    const bool persistent = sms < prop->multiProcessorCount && grid.x > unsigned(sms);
    if (persistent && !is810e && !row_bias) return false;
    if (persistent) grid.x = sms;

    // m == 2 -> dual-accumulator variant; npt == 2 walks two W rows/thread sharing
    // (x0, x1), each block owning block_y * npt rows. Names split so a trace shows npt.
    std::string kernel_name = m == 1 ? "ppu0010_gemv_dense_bf16"
                                     : (npt == 2 ? "ppu0010_gemv_dense_m2r2_bf16" : "ppu0010_gemv_dense_m2_bf16");
    const bool output_fp32 = out.scalar_type() == torch::kFloat;
    if (output_fp32) kernel_name += "_fp32";
    if (row_bias) kernel_name += "_bias";
    // Bound code growth to short reductions; constant K removes loop bounds
    // and row-stride arithmetic without specializing M/N or changing the ABI.
    const bool staticK = k <= 1024 && is810e;
    auto args = PPU0010_DenseGemvRuntime::Args{
        .launch_info = {block_x, block_y, k_per_thread, m, npt, kernel_name, output_fp32, staticK, pairLoad, persistent},
        .launch_args = {grid, block, 0},
        .kernel_params = params,
    };
    using BiasRuntime = bf16_bias::GemvRuntime<PPU0010_DenseGemvRuntime>;
    const auto runtime = row_bias
        ? compiler->build_cached<BiasRuntime>(kernel_name, BiasRuntime::Args{args, row_bias, transposed_n1})
        : compiler->build_cached<PPU0010_DenseGemvRuntime>(kernel_name, args);
    const auto& kernel = runtime->kernel;

    static constexpr GemmType kGemmType = GemmType::Normal;
    DgProfParam dg_prof_params;
    if (is810e && deep_gemm::profiling_enabled()) {
        dg_prof_params.set_params(kGemmType, false, std::string(out.scalar_type() == torch::kFloat ? "bf16_bf16_fp32" : "bf16"), 1, transposed_n1 ? n : m, transposed_n1 ? 1 : n, k, 0, nullptr,
                                  current_stream());
    }
    {
        auto profiling_guard = is810e ? deep_gemm::show_gemm_ut(dg_prof_params) : HgtxRangeGuard{};
        if (row_bias)
            BiasRuntime::launch(runtime, BiasRuntime::Args{args, row_bias, transposed_n1});
        else
            PPU0010_DenseGemvRuntime::launch(runtime, args);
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

// Once a square grid needs three waves, use the vacant slots in
// its last wave to remove an eighth of the per-CTA output work.
static bool bf16_three_wave_columns(int m, int n, int sms) {
    const auto rows = ceil_div<int64_t>(m, 256);
    return rows * ceil_div<int64_t>(n, 256) > 2LL * sms &&
           rows * ceil_div<int64_t>(n, 224) <= 3LL * sms;
}

// Trim the rows of a short square grid only if the last wave can
// absorb the extra row tiles but cannot absorb a column split.
static bool bf16_short_grid_rows(int m, int n, int sms) {
    const auto rows = ceil_div<int64_t>(m, 256);
    const auto cols = ceil_div<int64_t>(n, 256);
    const auto waves = ceil_div<int64_t>(rows * cols, sms);
    return waves <= 3 && ceil_div<int64_t>(m, 224) * cols <= waves * sms &&
           rows * ceil_div<int64_t>(n, 224) > waves * sms;
}

// For ordinary multi-wave squares, use the vacant slots in the last
// wave to reduce both axes without extending the wave budget.
static bool bf16_compact_square(int m, int n, int sms) {
    const auto blocks = [&](int side) {
        return ceil_div<int64_t>(m, side) * ceil_div<int64_t>(n, side);
    };
    const auto waves = ceil_div<int64_t>(blocks(256), sms);
    return waves > 1 && blocks(240) <= waves * sms;
}

static bool bf16_overlap_rectangle(int m, int n, int k, int block_n, int64_t waves, int blocks_per_wave, int row_wave_limit = 2) {
    return k > m && k > 2048 && k <= 8192 && k % 64 == 0 && waves > 3 &&
           n % block_n == 0 && n / block_n <= row_wave_limit * blocks_per_wave;
}

// 8-element public boundary ConfigTuple (matches Python/vLLM stable contract).
using ConfigTuple = std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>;

// The wide-N NT tile override is measured on pure NT GEMM only: WithC
// accumulation and row-bias epilogues keep the general selector.
template <typename CuteRuntime>
constexpr bool wide_n_nt_allowed() {
    return !CuteRuntime::WithC && !CuteRuntime::kRowBias;
}

template <typename ElementOutput, Bf16GemmVariant Variant = Bf16GemmVariant::kDefault>
static void bf16_gemm_impl(const torch::Tensor& lhs, const torch::Tensor& rhs, const torch::Tensor& out, const int& m,
                           const int& n, const int& k, std::optional<ConfigTuple> configs = std::nullopt,
                           const ElementOutput* source = nullptr, DenseBf16Layout layout = {}) {
    using CuteRuntime = PPU0015_DenseBF16GemmCuteFreeRuntimeT<ElementOutput, Variant>;
    constexpr bool WithC = CuteRuntime::WithC;
    constexpr bool kAllowGemv = Variant == Bf16GemmVariant::kDefault || CuteRuntime::kRowBias;
    if constexpr (WithC) {
        TORCH_CHECK(source != nullptr, "BF16 dense with-C requires a non-null C pointer");
    } else {
        bf16_bias::check_source<Variant>(source);
    }
    const int num_sms = get_num_tensor_sms_810e();
    const bool ppu1v5 = is_ppu1v5_device();
    const bool limited = ppu1v5 && num_sms < device_runtime->get_prop()->multiProcessorCount;
    if constexpr (kAllowGemv) {
        if (n == 1 && layout.nt() && !configs.has_value() && ppu1v5 &&
            gemv_dense_bf16(rhs, lhs, out, 1, m, k, true, source))
            return;
    }
    static constexpr GemmType kGemmType = GemmType::Normal;

    using Config = std::tuple<int, int, int, int, int, int, int, int, std::tuple<int, int, int>>;

    Config cfg;
    bool use_memory_policies = false;
    const bool allow_wave = Variant == Bf16GemmVariant::kDefault && !WithC &&
        std::is_same_v<ElementOutput, cutlass::bfloat16_t> && ppu1v5 && !limited && is_full_m890p(num_sms);
    if (configs.has_value()) {
        // Explicit config path: unpack the 8-element public tuple and force warp_k = block_k;
        // adaptive selection is not re-evaluated here.
        auto [ns, bm, bn, bk, wm, wn, nst, smem] = *configs;
        if (!ppu1v5)
            smem = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
        cfg = std::make_tuple(ns, bm, bn, bk, wm, wn, /*warp_k=*/bk, nst, smem);
    } else if (!layout.nt()) {
        // The dense LUT and GEMV specializations describe packed K-major inputs only.
        auto [ns, bm, bn, bk, wm, wn, wk, stages] = select_transposed_bf16_tile(m, n, k, num_sms, layout, WithC, limited, allow_wave);
        cfg = std::make_tuple(ns, bm, bn, bk, wm, wn, wk, stages,
            deep_gemm_bf16_common::get_smem_config(stages, k, bm, bn, bk));
    } else {
        int selected_warp_k = 0;
        bool from_runtime_lut = false;
        auto best = deep_gemm_bf16_common::get_best_configs(
            m, n, k, 1, num_sms, kGemmType, 256, &from_runtime_lut, &selected_warp_k,
            deep_gemm_bf16_common::DenseBf16Policy{allow_wave, wide_n_nt_allowed<CuteRuntime>()});
        auto [ns, bm, bn, bk, wm, wn, nst, sc] = best;
        int warp_k = selected_warp_k > 0 ? selected_warp_k : bk;
        if (!from_runtime_lut && selected_warp_k > 0) {
            use_memory_policies = memory_policies_enabled();
            if constexpr (Variant == Bf16GemmVariant::kDefault &&
                          std::is_same_v<ElementOutput, cutlass::bfloat16_t>) {
                // One column of eight-warp CTAs cannot hide memory latency
                // behind a second wave. Split the three stages into six
                // at constant input footprint and keep the warp layout.
                if (!limited && bk == 128 && warp_k == bk && nst == 3 &&
                    bm == 4 * wm && bn == 2 * wn && n <= bn && n % 8 == 0 &&
                    m > (num_sms / 2) * bm && m <= num_sms * bm &&
                    k >= 2048 && k % 128 == 0) {
                    bk = warp_k = 64;
                    nst = 6;
                    sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                }
                // A tall single column already fills most of a wave.
                // Partition the output into five warp columns instead of
                // splitting the reduction, and overlap six smaller loads.
                if (!limited && (bm == 64 || bm == 96) && bn == 160 && bk == 256 && warp_k == 128 &&
                    wm == 32 && wn == 80 && nst == 2 && n <= bn && n % 8 == 0 &&
                    m > (num_sms / 2) * bm && m <= num_sms * bm && k >= 2048 && k % 256 == 0) {
                    // When both half-width columns fit in one wave,
                    // grow M just enough to spread the work across CUs.
                    const auto blocks = ceil_div<int64_t>(m, 96) * ceil_div<int64_t>(n, 80);
                    if (blocks <= num_sms) {
                        bm = 96;
                        bn = 80;
                        wm = 48;
                        wn = 16;
                        bk = warp_k;
                        nst = 4;
                        ns = blocks;
                    } else {
                        wn = 32;
                        bk = warp_k = 64;
                        nst = 6;
                    }
                    sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                }
                // Use four stages instead of splitting K between warps
                // for a single wave of narrow CTAs. Above 96 rows, align
                // to two 64-row warp groups to limit per-warp output work.
                if (!limited && m > 64 && m <= bm && bm <= 128 && bn == 96 &&
                    bk == 256 && warp_k == 128 && nst == 2 &&
                    ((bm == wm && wn == 16) || (bm == 2 * wm && wn == 32)) &&
                    k >= 2048 && k % 256 == 0 && n % 8 == 0 &&
                    n > (num_sms / 2) * bn && n <= num_sms * bn) {
                    if (bm > 96) {
                        bm = 128;
                        wm = 64;
                        wn = 32;
                    }
                    bk = warp_k;
                    nst = 4;
                    sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                }
                // Trade wide two-stage loads for four stages and two
                // warp rows only when the narrower grid has no extra tail wave.
                if (!limited && bm == 112 && bn == 672 && wm == bm && wn == 48 &&
                    bk == 64 && warp_k == bk && nst == 2 && m > 96 && m <= bm &&
                    k >= 2048 && k % 64 == 0 && n % 8 == 0 &&
                    ceil_div<int64_t>(n, 320LL * num_sms) == 2 * ceil_div<int64_t>(n, bn * num_sms)) {
                    bm = 128;
                    bn = 320;
                    wm = 64;
                    wn = 32;
                    nst = 4;
                    ns = num_sms;
                    sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                }
                // In wide single-row grids, expose four shorter K stages
                // at the same shared-memory footprint. Give each warp 32
                // columns to keep the number of consumer warps bounded.
                if (!limited && m > 64 && m <= bm && (bm <= 128 || bm == 2 * wm) && bn >= 256 && (bm + bn) * 64 * 4 <= 128 * 1024 &&
                    bn % 32 == 0 && bk == 128 && warp_k == bk && nst == 2 &&
                    ((bm == wm && wn == 16) || (bm == 2 * wm && wn == 32)) &&
                    k >= 2048 && k % 128 == 0 && n % 8 == 0 && n <= 2LL * num_sms * bn) {
                    wn = 32;
                    bk = warp_k = 64;
                    nst = 4;
                    sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                }
                // A nearly full single wave cannot hide load latency behind
                // another wave. Keep seven short stages and use only the
                // warp rows needed to cover the output.
                if (!limited && bm == 160 && bn == 96 && bk == 256 && warp_k == 128 &&
                    wm == 80 && wn == 32 && nst == 2 && m > 128 && m <= bm &&
                    n > (num_sms / 2) * bn && n <= num_sms * bn && n % 8 == 0 &&
                    k >= 2048 && k % 256 == 0) {
                    wm = wn = 48;
                    bm = ceil_div(m, wm) * wm;
                    bk = warp_k = 64;
                    nst = 7;
                    ns = ceil_div<int64_t>(n, bn);
                    sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                }
                // Double the stages by halving K at fixed input depth
                // for a single wave of narrow CTAs. Above 96 rows, align
                // to two 64-row warp groups to limit per-warp output work.
                if (!limited && m > 64 && m <= bm && bm <= 128 && bn == 192 &&
                    bk == 128 && warp_k == bk && nst == 3 &&
                    ((bm == wm && wn == 16) || (bm == 2 * wm && wn == 32)) &&
                    k >= 2048 && k % 128 == 0 && n % 8 == 0 &&
                    n > (num_sms / 2) * bn && n <= num_sms * bn) {
                    if (bm > 96) {
                        bm = 128;
                        wm = 64;
                        wn = 32;
                    }
                    bk = warp_k = 64;
                    nst = 6;
                    sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                }
                // Small split-K grids can spread the reduction warps over
                // independent output tiles when all four-warp CTAs fit one wave.
                if (!limited && m > 64 && m <= bm && bm <= 128 && n >= 128 &&
                    n % 8 == 0 && k >= 2048 && k % 256 == 0 && warp_k == 128 &&
                    ((bn == 16 && bk == 512 && wm == bm && wn == 16 && nst == 2) ||
                     (bm == 128 && bn == 32 && bk == 256 && wm == 64 && wn == 32 && nst == 3))) {
                    const auto blocks = ceil_div<int64_t>(m, 32) * ceil_div<int64_t>(n, 32);
                    if (blocks <= num_sms) {
                        bm = bn = 32;
                        wm = wn = 16;
                        bk = warp_k;
                        nst = 6;
                        ns = blocks;
                        sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                    }
                }
                // For a single narrow output column, distribute spatial
                // work over idle CUs before splitting K. Keep four warps
                // per CTA and choose the smallest tile that fits one wave.
                if (!limited && bm == 32 && bn == 160 && bk == 256 && warp_k == 128 &&
                    wm == 32 && wn == 80 && nst == 2 && m > 128 && n <= bn &&
                    n % 8 == 0 && k >= 2048 && k % 256 == 0) {
                    for (auto [h, w] : {std::pair{32, 32}, {32, 64}, {32, 96}, {64, 64}, {64, 96}}) {
                        const auto blocks = ceil_div<int64_t>(m, h) * ceil_div<int64_t>(n, w);
                        if (blocks > num_sms)
                            continue;
                        bm = h;
                        bn = w;
                        wm = h / 2;
                        // For the largest tile use three warp columns to
                        // reduce per-warp accumulators and overlap six loads.
                        const bool wide = h == 64 && w == 96;
                        wn = wide ? 32 : w / 2;
                        bk = warp_k;
                        // The smallest square halves the work per warp.
                        // Use the input space it frees for two more stages.
                        nst = wide || w == 32 ? 6 : 4;
                        ns = blocks;
                        sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                        break;
                    }
                }
                // Replace split-K warps with two column warps and four
                // shorter stages. Fill idle slots with the smallest M tile
                // that keeps all 32-column blocks in a single wave.
                if (!limited && bm == 160 && bn == 32 && bk == 256 && warp_k == 128 &&
                    wm == 80 && wn == 32 && nst == 2 && m > 128 && m <= bm &&
                    n >= 5 * bn && n <= num_sms * bn && n % 8 == 0 && k >= 2048 && k % 256 == 0) {
                    const auto cols = ceil_div<int64_t>(n, bn);
                    bm = 3 * cols <= num_sms ? 64 : (2 * cols <= num_sms ? 96 : bm);
                    wm = bm / 2;
                    wn = 16;
                    bk = warp_k;
                    nst = 4;
                    ns = cols * ceil_div<int64_t>(m, bm);
                    sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                }
                // Replace split-K warps with spatial warps and four
                // shorter stages. Fill idle slots with the smallest M tile
                // that keeps all 32-column blocks in a single wave.
                if (!limited && bm == 128 && bn == 32 && bk == 256 && warp_k == 128 &&
                    wm == 64 && wn == 32 && nst == 3 && m > 96 && m <= bm &&
                    n >= 5 * bn && n <= num_sms * bn && n % 8 == 0 && k >= 2048 && k % 256 == 0) {
                    const auto cols = ceil_div<int64_t>(n, bn);
                    bm = 2 * cols <= num_sms ? 64 : bm;
                    wm = 32;
                    wn = bm / 4;
                    bk = warp_k;
                    nst = 4;
                    ns = cols * ceil_div<int64_t>(m, bm);
                    sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                }
                // A single CTA row with at least half a wave of work cannot
                // hide read latency behind a later wave. Use five shorter
                // stages and keep the new grid within the same wave.
                if (!limited && 128 < m && m <= bm && (bm == 160 || bm == 192 || bm == 256) &&
                    (bn == 64 || bn == 128 || bn == 160 || bn == 192) &&
                    bk == 128 && warp_k == bk && k >= 2048 && k % 128 == 0 && n % 8 == 0 &&
                    n > (num_sms / 2) * bn && n <= num_sms * bn) {
                    const int width = bn > 128 ? 192 : bn;
                    if ((bm + width) * 64 * 5 <= 128 * 1024) {
                        bn = width;
                        wm = bm == 160 ? 80 : bm / 4;
                        wn = bn == 192 ? 48 : 32;
                        bk = warp_k = 64;
                        nst = 5;
                        ns = ceil_div<int64_t>(n, bn);
                        sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                    }
                }
                // In a single wave, trade unused CTA slots for smaller M
                // tiles and keep five K stages to overlap input reads.
                if (!limited && bm == 192 && bn == 64 && bk == 128 && warp_k == bk &&
                    wm == 48 && wn == 32 && nst == 4 && m > 128 && m <= 384 &&
                    n >= 192 && n % 8 == 0 && k >= 2048 && k % 128 == 0) {
                    const auto blocks = ceil_div<int64_t>(m, 128) * ceil_div<int64_t>(n, bn);
                    if (blocks <= num_sms) {
                        // Split once more if 64x64 still fits the first wave.
                        const auto small = ceil_div<int64_t>(m, 64) * ceil_div<int64_t>(n, 64);
                        bm = small <= num_sms ? 64 : 128;
                        wm = 32;
                        bk = warp_k = 64;
                        nst = 5;
                        ns = small <= num_sms ? small : blocks;
                        sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                    } else if (m > 256) {
                        // When three 64-column rows spill into another wave,
                        // keep the CTA area but widen N to recover one wave.
                        const auto wider = ceil_div<int64_t>(m, 128) * ceil_div<int64_t>(n, 96);
                        if (wider <= num_sms) {
                            bm = 128;
                            bn = 96;
                            wm = 32;
                            wn = 48;
                            ns = wider;
                            sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                        }
                    }
                }
                // With only one CTA row, drop the last pair of warps if
                // both cover padding. Keep the grid and K pipeline intact.
                if (!limited && bm == 256 && bn == 96 && wm == 32 && wn == 48 &&
                    bk == 64 && warp_k == bk && nst == 4 && m > 6 * wm && m <= 7 * wm &&
                    n > (num_sms / 2) * bn && n <= num_sms * bn && n % 8 == 0 &&
                    k >= 2048 && k % 128 == 0) {
                    bm = 7 * wm;
                    sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                }
                // Split each K stage in two without increasing the input
                // footprint for a single CTA row with no reuse across M.
                if (!limited && bm == 192 && bn == 96 && bk == 128 && warp_k == bk &&
                    wm == 48 && wn == 48 && nst == 3 && m > 128 && m <= bm &&
                    n > (num_sms / 2) * bn && n % 8 == 0 && k >= 2048 && k % 128 == 0 &&
                    n <= num_sms * bn) {
                    bk = warp_k = 64;
                    nst = 6;
                    sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                }
                // In a single wave, trade unused CTA slots for smaller N
                // tiles and keep five K stages to overlap input reads.
                if (!limited && bm == 64 && bn == 192 && bk == 128 && warp_k == bk &&
                    wm == 32 && wn == 48 && nst == 4 && m > 128 &&
                    n >= 192 && n % 8 == 0 && k >= 2048 && k % 128 == 0) {
                    const auto blocks = ceil_div<int64_t>(m, bm) * ceil_div<int64_t>(n, 128);
                    if (blocks <= num_sms) {
                        // Split once more if 64x64 still fits the first wave.
                        const auto small = ceil_div<int64_t>(m, 64) * ceil_div<int64_t>(n, 64);
                        bn = small <= num_sms ? 64 : 128;
                        wn = 32;
                        bk = warp_k = 64;
                        nst = 5;
                        ns = small <= num_sms ? small : blocks;
                        sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                    }
                }
                // Reduce M and K together when all 96-column tiles
                // still fit a single wave without widening N.
                if (!limited && bm == 192 && wm == 48 && bk == 128 && warp_k == bk &&
                    bn == 96 && wn == 48 && nst == 3 &&
                    m > bm && n >= 512 && n % 8 == 0 && k >= 2048 && k % 128 == 0) {
                    const auto tiles = ceil_div<int64_t>(m, 128) * ceil_div<int64_t>(n, bn);
                    if (tiles <= num_sms) {
                        bm = 128;
                        wm = 32;
                        bk = warp_k = 64;
                        nst = 5;
                        ns = tiles;
                        sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                    }
                }
                // For tall grids, double the warp rows and halve BK to
                // cut a third of the waves without expanding the N tile.
                if (!limited && bm == 128 && bn == 192 && bk == 128 && warp_k == bk &&
                    wm == 64 && wn == 48 && nst == 3 && m > n && n > 512 &&
                    n % 8 == 0 && k >= 2048 && k % 128 == 0) {
                    const auto cols = ceil_div<int64_t>(n, bn);
                    const auto before = ceil_div<int64_t>(m, bm) * cols;
                    const auto after = ceil_div<int64_t>(m, 192) * cols;
                    if (3 * ceil_div<int64_t>(after, num_sms) <= 2 * ceil_div<int64_t>(before, num_sms)) {
                        bm = 192;
                        wm = 48;
                        bk = warp_k = 64;
                        nst = 5;
                        ns = std::min<int64_t>(num_sms, after);
                        sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                    }
                }
                // Exchange K depth for a wider tile and deeper pipeline at
                // equal shared memory cost when a third of waves disappear.
                if (!limited && bm == 192 && bn == 128 && bk == 128 && wm == 48 &&
                    wn == 64 && warp_k == bk && nst == 3 && m > 512 && n > 512 &&
                    n % 8 == 0 && k >= 1024 && k % 128 == 0) {
                    const auto rows = ceil_div<int64_t>(m, bm);
                    const auto before = rows * ceil_div<int64_t>(n, bn);
                    const auto after = rows * ceil_div<int64_t>(n, 192);
                    if (3 * ceil_div<int64_t>(after, num_sms) <= 2 * ceil_div<int64_t>(before, num_sms)) {
                        bn = 192;
                        wn = 48;
                        bk = warp_k = 64;
                        nst = 5;
                        // Reuse B across more rows when both B loads and waves
                        // fall by a third. The taller tile needs one fewer stage.
                        const auto tall_rows = ceil_div<int64_t>(m, 320);
                        const auto tall = tall_rows * ceil_div<int64_t>(n, bn);
                        if (k >= 2048 && 3 * tall_rows <= 2 * rows &&
                            3 * ceil_div<int64_t>(tall, num_sms) <= 2 * ceil_div<int64_t>(after, num_sms)) {
                            bm = 320;
                            wm = 80;
                            nst = 4;
                        }
                        ns = std::min<int64_t>(num_sms, bm == 320 ? tall : after);
                        sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                    } else if (rows == 3 && k >= 2048) {
                        // When 192 columns cannot save a third of the waves,
                        // reuse B across two taller rows and double the N tile.
                        // The CTA has three times as many warps, so require
                        // at least 60% fewer waves to cap scheduled work at 1.2x.
                        const auto wide = 2LL * ceil_div<int64_t>(n, 256);
                        if (5 * ceil_div<int64_t>(wide, num_sms) <= 2 * ceil_div<int64_t>(before, num_sms)) {
                            bm = 288;
                            bn = 256;
                            bk = warp_k = 64;
                            ns = std::min<int64_t>(num_sms, wide);
                            sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                        }
                    }
                }
                // For one warp row and at most two waves, halve the column
                // footprint per warp to fit a third stage without losing warps.
                if (!limited && m <= bm && bm == wm && wn == 64 && bk == 64 &&
                    warp_k == bk && nst == 2 && k >= 512 && k % 64 == 0 && n % 8 == 0 &&
                    n <= 2LL * num_sms * bn && (bm + bn / 2) * bk * 3 <= 128 * 1024) {
                    bn /= 2;
                    wn /= 2;
                    nst = 3;
                    ns = std::min<int64_t>(num_sms, ceil_div<int64_t>(n, bn));
                    sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                }
                // For short reductions where a square tile needs another
                // wave, trade columns for rows to fit a smaller tile in one.
                if (!limited && bm == 192 && bn == 256 && wm == 48 && wn == 64 &&
                    bk == 64 && warp_k == bk && nst == 4 && m > 512 && n > 512 &&
                    k >= 512 && k < 2048 && k % 64 == 0 && n % 8 == 0) {
                    const auto tiles = ceil_div<int64_t>(m, 320) * ceil_div<int64_t>(n, 128);
                    if (tiles <= num_sms && ceil_div<int64_t>(m, 192) * ceil_div<int64_t>(n, 192) > num_sms) {
                        bm = 320;
                        bn = 128;
                        wm = 80;
                        wn = 32;
                        ns = tiles;
                        sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                    }
                }
                // Use idle slots in a single wave to reduce N work per CTA.
                // The smaller input tile also makes room for a fifth stage.
                if (!limited && bm == 192 && bn == 256 && wm == 48 && wn == 64 &&
                    bk == 64 && warp_k == bk && nst == 4 && m > 512 && n > 512 &&
                    k >= 2048 && k % 64 == 0 && n % 8 == 0) {
                    const auto tiles = ceil_div<int64_t>(m, bm) * ceil_div<int64_t>(n, 192);
                    if (tiles <= num_sms) {
                        bn = 192;
                        wn = 48;
                        nst = 5;
                        ns = tiles;
                        sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                    } else {
                        // In multi-wave grids, reuse A across 25% more columns
                        // only if the wave count drops by at least 20%.
                        const auto rows = ceil_div<int64_t>(m, bm);
                        const auto before = rows * ceil_div<int64_t>(n, bn);
                        const auto after = rows * ceil_div<int64_t>(n, 320);
                        if (5 * ceil_div<int64_t>(after, num_sms) <= 4 * ceil_div<int64_t>(before, num_sms)) {
                            bn = 320;
                            wn = 80;
                            ns = std::min<int64_t>(num_sms, after);
                            sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                        }
                    }
                }
                // With a single CTA row, narrowing 320 columns to 192
                // allows a fourth stage. Limit wave growth to 50% so that
                // the padded work on the critical path drops by at least 10%.
                if (!limited && bm == 256 && bn == 320 && wm == 64 && wn == 80 &&
                    bk == 64 && warp_k == bk && nst == 3 && m > 128 && m <= bm &&
                    n > num_sms * bn && n % 8 == 0 && k >= 2048 && k % 64 == 0) {
                    const auto waves = [&](int width) {
                        return ceil_div<int64_t>(ceil_div<int64_t>(n, width), num_sms);
                    };
                    if (2 * waves(192) <= 3 * waves(bn)) {
                        bn = 192;
                        wn = 48;
                        nst = 4;
                        ns = num_sms;
                        sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                    }
                }
                // Expand the two-warp axis to four warps for more operand reuse.
                // Require half as many waves with at most 10% more padding work.
                if (!limited && ((bm == 128 && bn == 256) || (bm == 256 && bn == 128)) &&
                    wm == 64 && wn == 64 && bk == 64 && warp_k == bk && nst == 4 &&
                    m > 512 && n > 512 && k >= 1024 && k % 64 == 0 && n % 8 == 0) {
                    const bool grow_m = bm == 128;
                    const int extent = grow_m ? m : n;
                    const auto other = ceil_div<int64_t>(grow_m ? n : m, 256);
                    const auto before = ceil_div<int64_t>(extent, 128);
                    const auto after = ceil_div<int64_t>(extent, 320);
                    if (320 * after * 10 <= 128 * before * 11 &&
                        2 * ceil_div<int64_t>(after * other, num_sms) <= ceil_div<int64_t>(before * other, num_sms)) {
                        (grow_m ? bm : bn) = 320;
                        (grow_m ? wm : wn) = 80;
                        const auto blocks = after * other;
                        const auto narrow = after * ceil_div<int64_t>(n, 192);
                        // Keep the wave count after growing M. Narrowing N
                        // then saves a quarter of the output work per CTA
                        // and leaves room for a fourth input stage.
                        if (grow_m && ceil_div<int64_t>(narrow, num_sms) <= ceil_div<int64_t>(blocks, num_sms)) {
                            bn = 192;
                            wn = 48;
                            nst = 4;
                            ns = std::min<int64_t>(num_sms, narrow);
                        } else {
                            nst = 3;
                            ns = std::min<int64_t>(num_sms, blocks);
                        }
                        sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                    } else if (k >= 2048) {
                        // Let longer reductions amortize the work of a wider
                        // CTA. With too few waves saved by growing only the short
                        // side, spread a four-stage tile across both axes.
                        const auto tiles = ceil_div<int64_t>(extent, 192) *
                                           ceil_div<int64_t>(grow_m ? n : m, 320);
                        if (3 * ceil_div<int64_t>(tiles, num_sms) <= 2 * ceil_div<int64_t>(before * other, num_sms)) {
                            bm = grow_m ? 192 : 320;
                            bn = grow_m ? 320 : 192;
                            wm = bm / 4;
                            wn = bn / 4;
                            ns = std::min<int64_t>(num_sms, tiles);
                            sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                        }
                    }
                } else if (!limited && bm == 256 && bn == 256 && wm == 64 && wn == 64 &&
                    bk == 64 && warp_k == bk && nst == 4 && m > 512 && n > 512 &&
                    k >= 2 * bk && k < 2048 && k % 64 == 0 && n % 8 == 0) {
                    // Use spare CTA slots for the smallest tile within
                    // the wave budget. Smaller inputs allow a fifth stage.
                    const auto tiles = [&](int h, int w) {
                        return ceil_div<int64_t>(m, h) * ceil_div<int64_t>(n, w);
                    };
                    const auto budget = ceil_div<int64_t>(tiles(bm, bn), num_sms) * num_sms;
                    for (auto [h, w] : {std::pair{128, 128}, {192, 128}, {128, 192}, {128, 256},
                                        {256, 128}, {192, 192}, {192, 256}, {256, 192}}) {
                        // With only two or three K tiles, retain the full N
                        // span and 16 warps while trimming one quarter of M.
                        if (k < 4 * bk && (h != 192 || w != 256))
                            continue;
                        const auto blocks = tiles(h, w);
                        if (blocks > budget)
                            continue;
                        bm = h;
                        bn = w;
                        wm = h / 4;
                        wn = w / 4;
                        // A fifth stage needs at least five K tiles.
                        nst = std::min(k / bk, h + w <= 384 ? 5 : 4);
                        ns = std::min<int64_t>(num_sms, blocks);
                        sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                        break;
                    }
                } else if (!limited && bm == 256 && bn == 256 && wm == 64 && wn == 64 &&
                    bk == 64 && warp_k == bk && nst == 4 && m > 512 && n > 512 &&
                    k >= 2048 && k % 64 == 0 && n % 8 == 0) {
                    std::tie(bm, bn) = select_bf16_wave_tile(m, n, num_sms);
                    // A larger tile pays for its extra work if the entire
                    // two-wave grid can run in a single wave.
                    if (bm == 256 && bn == 192 &&
                        ceil_div<int64_t>(m, bm) * ceil_div<int64_t>(n, 256) > num_sms &&
                        ceil_div<int64_t>(m, bm) * ceil_div<int64_t>(n, bn) <= 2 * num_sms &&
                        ceil_div<int64_t>(m, 320) * ceil_div<int64_t>(n, 256) <= num_sms) {
                        bm = 320;
                        bn = 256;
                    }
                    // Reuse B over 50% more rows only when the extra work
                    // per CTA is offset by cutting at least a third of the waves.
                    if (bm == 256 && bn == 192 && k > m) {
                        const auto cols = ceil_div<int64_t>(n, bn);
                        const auto waves = [&](int h) {
                            return ceil_div<int64_t>(ceil_div<int64_t>(m, h) * cols, num_sms);
                        };
                        if (waves(bm) > ceil_div<int64_t>(ceil_div<int64_t>(m, bm) * ceil_div<int64_t>(n, 256), num_sms) &&
                            3 * waves(384) <= 2 * waves(bm))
                            bm = 384;
                    }
                    // For long grids reuse each B panel over 25% more rows.
                    // Keep the four-stage pipeline and bound both total and
                    // wave-padded MMA work at the cost of the narrow tile.
                    if (bm == 256 && bn == 192 && k > 2048 && k <= m &&
                        std::strcmp(device_runtime->get_prop()->name, "ZW-M890P2") == 0) {
                        const auto cols = ceil_div<int64_t>(n, bn);
                        const auto rows = ceil_div<int64_t>(m, bm);
                        const auto tall = ceil_div<int64_t>(m, 320);
                        if (5 * tall <= 4 * rows &&
                            5 * ceil_div<int64_t>(tall * cols, num_sms) <=
                            4 * ceil_div<int64_t>(rows * cols, num_sms))
                            bm = 320;
                    }
                    // Three narrow waves and two 2:1 waves cost the same
                    // scheduled MMA work. Prefer the smaller padded grid.
                    if (bm == 256 && bn == 192 && k > m) {
                        const auto blocks = [&](int h, int w) {
                            return ceil_div<int64_t>(m, h) * ceil_div<int64_t>(n, w);
                        };
                        if (blocks(256, 256) > 2LL * num_sms &&
                            blocks(256, 192) <= 3LL * num_sms) {
                            const auto tall = blocks(384, 192), wide = blocks(192, 384);
                            if (std::min(tall, wide) <= 2LL * num_sms) {
                                bm = tall <= wide ? 384 : 192;
                                bn = tall <= wide ? 192 : 384;
                            }
                        }
                    }
                    // In long reductions a 320x192 tile keeps the four-stage
                    // input footprint but removes 1/16 of the MMA work per wave.
                    if (bm == 256 && bn == 256 && k > m) {
                        const auto waves = [&](int h, int w) {
                            return ceil_div<int64_t>(ceil_div<int64_t>(m, h) * ceil_div<int64_t>(n, w), num_sms);
                        };
                        const auto budget = waves(bm, bn);
                        if (waves(320, 192) <= budget) {
                            bm = 320;
                            bn = 192;
                        } else if (waves(192, 320) <= budget) {
                            bm = 192;
                            bn = 320;
                        } else if (5 * waves(320, 256) <= 4 * budget) {
                            // Amortize B loads over 25% more rows without
                            // increasing the per-wave work times wave count.
                            bm = 320;
                        } else if (5 * waves(256, 320) <= 4 * budget) {
                            // Apply the same wave budget to A reuse along N.
                            bn = 320;
                        }
                    }
                    // Keep the three-stage input footprint and 4x4 warp grid.
                    // A 2:1 tile does 10% less MMA work per CTA. With a non-overlapping
                    // prologue, allow a little more scheduling work if both total and
                    // wave-padded MMA drop by at least 1/40. Bound each operand's
                    // panel reads separately so a cheap grid cannot hide poor reuse.
                    if (k > m && std::min(bm, bn) == 256 && std::max(bm, bn) == 320) {
                        const auto blocks = [&](int h, int w) {
                            return ceil_div<int64_t>(m, h) * ceil_div<int64_t>(n, w);
                        };
                        const auto tall = blocks(384, 192);
                        const auto wide = blocks(192, 384);
                        const auto new_m = tall <= wide ? 384 : 192;
                        const auto new_n = tall <= wide ? 192 : 384;
                        const auto before = blocks(bm, bn), after = std::min(tall, wide);
                        const auto waves = ceil_div<int64_t>(before, num_sms);
                        const auto next = ceil_div<int64_t>(after, num_sms);
                        const auto keeps_reuse = [](int64_t dim, int old_size, int new_size) {
                            return 3 * ceil_div<int64_t>(dim, new_size) <= 4 * ceil_div<int64_t>(dim, old_size);
                        };
                        if (next <= waves ||
                            (k > 2048 && 12 * next <= 13 * waves && 12 * after <= 13 * before &&
                             keeps_reuse(m, bm, new_m) && keeps_reuse(n, bn, new_n))) {
                            bm = new_m;
                            bn = new_n;
                        }
                    }
                    if (bm == 256 && bn == 256 && k > m && bf16_three_wave_columns(m, n, num_sms)) {
                        // Eight warp rows and two columns keep 16 warps and four stages.
                        bn = 224;
                        wm = 32;
                        wn = 112;
                    } else if (bm == 256 && bn == 256 && k > m && bf16_short_grid_rows(m, n, num_sms)) {
                        bm = 224;
                        wm = 112;
                        wn = 32;
                    } else if (bm == 256 && bn == 256 && k > m && bf16_compact_square(m, n, num_sms)) {
                        bm = bn = 240;
                        wm = 80;
                        wn = 48;
                    } else {
                        wm = bm / 4;
                        wn = bn / 4;
                    }
                    nst = bm + bn > 512 ? 3 : (bm + bn <= 384 ? 5 : 4);
                    ns = std::min<int64_t>(num_sms, ceil_div<int64_t>(m, bm) * ceil_div<int64_t>(n, bn));
                    sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                }
            }
        }
        if constexpr (Variant == Bf16GemmVariant::kDefault && std::is_same_v<ElementOutput, cutlass::bfloat16_t>) {
            // In one-row grids keep the wave count and trade 28 narrow
            // warps for 18 wider ones. Keep the packed 16-element tail.
            if (ppu1v5 && !limited && !from_runtime_lut && use_memory_policies &&
                num_sms == 39 && device_runtime->get_prop()->multiProcessorCount == num_sms &&
                bm == 128 && bn == 448 && wm == 64 && wn == 32 && nst == 3 &&
                bk == 64 && warp_k == bk && m > 96 && m <= bm &&
                k >= 2048 && k % bk == 0 && n % 16 == 0 &&
                ceil_div<int64_t>(n, 432LL * num_sms) == ceil_div<int64_t>(n, bn * num_sms) &&
                std::strcmp(device_runtime->get_prop()->name, "ZW-M890P2") == 0) {
                bn = 432;
                wn = 48;
                ns = std::min<int64_t>(num_sms, ceil_div<int64_t>(n, bn));
                sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
            }
            const bool multi_row = nst == 3 && m > bm && wm == bm / 4 && wn == bn / 4 &&
                                   ((bm == 256 && bn == 320) ||
                                    (bm == 320 && bn == 256 && n > bn && k > m));
            const bool partial_column = nst == 4 && k > m && std::min(bm, bn) == 192 &&
                                        std::max(bm, bn) == 320 && wm == bm / 4 && wn == bn / 4 && n % bn != 0;
            const bool align_columns = nst == 4 && bm == 320 && bn == 192 && wm == 80 && wn == 48 &&
                                       n % bn != 0 && n % 256 == 0;
            if ((multi_row || partial_column || align_columns) && ppu1v5 && !limited && !from_runtime_lut &&
                bk == 64 && warp_k == bk && k > 2048 && k % bk == 0 && n % 8 == 0 &&
                std::strcmp(device_runtime->get_prop()->name, "ZW-M890P2") == 0) {
                const auto blocks = [&](int h, int w) {
                    return ceil_div<int64_t>(m, h) * ceil_div<int64_t>(n, w);
                };
                const auto waves = [&](int h, int w) {
                    return ceil_div<int64_t>(blocks(h, w), num_sms);
                };
                const auto panels = [&](int h, int w) {
                    return m * ceil_div<int64_t>(n, w) + n * ceil_div<int64_t>(m, h);
                };
                // These three-stage tiles have one resident CTA per CU.
                const bool keep_overlap = multi_row && use_memory_policies &&
                    bf16_overlap_rectangle(m, n, k, bn, waves(bm, bn), num_sms);
                // CTA area falls to 7/10. Require at least 5% less wave-padded
                // MMA work and at most 25% more input elements across CTAs.
                // Keep the taller tile for single-column grids and short
                // reductions. For long K with unchanged width, require that
                // the extra CTA rows do not increase total padded height.
                if (multi_row && !keep_overlap &&
                    (bn != 256 || 7 * ceil_div<int64_t>(m, 224) <= 10 * ceil_div<int64_t>(m, bm)) &&
                    14 * waves(224, 256) <= 19 * waves(bm, bn) &&
                    4 * panels(224, 256) <= 5 * panels(bm, bn)) {
                    bm = 224;
                    bn = 256;
                    wm = 112;
                    wn = 32;
                    nst = 4;
                    ns = std::min<int64_t>(num_sms, blocks(bm, bn));
                    sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                } else if (multi_row && bm == 256 && n % bn != 0 && use_memory_policies &&
                           bf16_overlap_rectangle(m, n, k, 256, waves(320, 256), num_sms) &&
                           blocks(320, 256) < blocks(bm, bn) &&
                           panels(320, 256) <= panels(bm, bn)) {
                    // Rotate the three-stage rectangle to enable store/load overlap
                    // while reducing CTA count without extra panel traffic.
                    bm = 320;
                    bn = 256;
                    wm = 80;
                    wn = 64;
                    ns = std::min<int64_t>(num_sms, blocks(bm, bn));
                    sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                } else if (partial_column && waves(240, 240) <= waves(bm, bn) &&
                           15 * blocks(240, 240) <= 16 * blocks(bm, bn) &&
                           10 * panels(240, 240) <= 11 * panels(bm, bn)) {
                    // Each CTA does 15/16 of the work. Keep four stages and
                    // avoid extra waves or an increase in total padded work.
                    // Leave fully aligned columns on their existing store path.
                    bm = bn = 240;
                    wm = 80;
                    wn = 48;
                    ns = std::min<int64_t>(num_sms, blocks(bm, bn));
                    sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                } else if (align_columns && waves(224, 256) <= waves(bm, bn) &&
                           14 * blocks(224, 256) <= 15 * blocks(bm, bn) &&
                           4 * panels(224, 256) <= 5 * panels(bm, bn)) {
                    // Cover full columns at 14/15 of the original per-wave work.
                    bm = 224;
                    bn = 256;
                    wm = 112;
                    wn = 32;
                    ns = std::min<int64_t>(num_sms, blocks(bm, bn));
                    sc = deep_gemm_bf16_common::get_smem_config(nst, k, bm, bn, bk);
                }
            }
        }
        cfg = std::make_tuple(ns, bm, bn, bk, wm, wn, warp_k, nst, sc);
        if constexpr (CuteRuntime::kRowBias && std::is_same_v<ElementOutput, cutlass::bfloat16_t>) {
            if (!from_runtime_lut && ppu1v5)
                bf16_bias::refine_tile(lhs, rhs, out, m, n, k, num_sms, cfg, use_memory_policies);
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
        // Dense GEMV fast path (m == 1 or 2): SIMT avoids the tile path's BM=16
        // padding (15/16 lane waste at m==1, 14/16 at m==2). Explicit configs force tile.
        if constexpr (kAllowGemv) {
            if ((m == 1 || m == 2) && layout.nt() && !configs.has_value() &&
                gemv_dense_bf16(lhs, rhs, out, m, n, k, false, source))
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
        // Three-stage full rows on P2 may span four waves. Keep the
        // two-wave limit for explicit configurations and other paths.
        const int row_wave_limit = num_stages == 3 && !configs.has_value() && layout.nt() &&
            num_sms_new == 39 && device_runtime->get_prop()->multiProcessorCount == num_sms_new &&
            std::strcmp(device_runtime->get_prop()->name, "ZW-M890P2") == 0 ? 4 : 2;
        if constexpr (Variant == Bf16GemmVariant::kDefault &&
                      std::is_same_v<ElementOutput, cutlass::bfloat16_t>) {
            if (use_memory_policies && !limited &&
                block_k == 64 && warp_k == block_k &&
                ((num_stages == 3 && block_m == 4 * warp_m && block_n == 4 * warp_n &&
                  std::min(block_m, block_n) == 256 && std::max(block_m, block_n) == 320) ||
                 (num_stages == 4 && block_m == 224 && block_n == 256 &&
                  warp_m == 112 && warp_n == 32 && layout.nt() && !WithC &&
                  std::strcmp(device_runtime->get_prop()->name, "ZW-M890P2") == 0)) &&
                bf16_overlap_rectangle(m, n, k, block_n, waves, blocks_per_wave, row_wave_limit))
                overlap_on = true;
        }
        MemoryExecutionPolicy memory_policy;
        if (use_memory_policies) {
            const auto prop = device_runtime->get_prop();
            memory_policy = get_memory_execution_policy(m, n, block_m, block_n,
                num_sms_new, blocks_per_cu, num_sms, prop->multiProcessorCount);
        }

        auto pipeline = bf16_bias::Pipeline::kDefault;
        if constexpr (CuteRuntime::kRowBias)
            pipeline = bf16_bias::configure_pipeline(waves, n, k, cfg, source, overlap_on, memory_policy);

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

        // A partial CTA can still consist entirely of full and empty warps.
        // Keep this distinct from CTA alignment in both codegen and the JIT key.
        const bool warp_column_store = Variant == Bf16GemmVariant::kDefault &&
            std::is_same_v<ElementOutput, cutlass::bfloat16_t> && use_memory_policies &&
            !limited && !overlap_on && !nonpersistent && layout.nt() &&
            block_k == 64 && warp_k == block_k && k > 2048 &&
            ((num_stages == 4 && warp_n <= 64) ||
             (num_stages == 3 && warp_m == 80 && warp_n == 64)) &&
            block_m == 4 * warp_m && block_n == 4 * warp_n &&
            n % block_n != 0 && n % warp_n == 0 && n % 2 == 0 &&
            reinterpret_cast<uintptr_t>(output) % (2 * sizeof(ElementOutput)) == 0 &&
            std::strcmp(device_runtime->get_prop()->name, "ZW-M890P2") == 0;
        // Only full warps write beyond the first two 16-column atoms.
        const bool two_atom_tail = Variant == Bf16GemmVariant::kDefault &&
            std::is_same_v<ElementOutput, cutlass::bfloat16_t> && use_memory_policies &&
            !limited && !overlap_on && !nonpersistent && layout.nt() &&
            block_k == 64 && warp_k == block_k && k > 2048 &&
            ((num_stages == 4 && warp_n == 48) ||
             (num_stages == 3 && warp_m == 64 && warp_n == 80) ||
             (num_stages == 3 && warp_m == 96 && warp_n == 48)) &&
            block_m == 4 * warp_m && block_n == 4 * warp_n &&
            n % warp_n == 32 &&
            reinterpret_cast<uintptr_t>(output) % (2 * sizeof(ElementOutput)) == 0 &&
            std::strcmp(device_runtime->get_prop()->name, "ZW-M890P2") == 0;
        // For a nonempty partial warp, the valid prefix is two atoms plus one or two more.
        const bool wide_tail = Variant == Bf16GemmVariant::kDefault && !WithC && !CuteRuntime::kRowBias &&
            std::is_same_v<ElementOutput, cutlass::bfloat16_t> && use_memory_policies &&
            !limited && !overlap_on && !nonpersistent && layout.nt() &&
            block_k == 64 && warp_k == block_k && k > 2048 && num_stages == 3 &&
            block_m == 4 * warp_m && block_n == 4 * warp_n && warp_m == 64 && warp_n == 80 &&
            (n % warp_n == 48 || n % warp_n == 64) &&
            reinterpret_cast<uintptr_t>(output) % (2 * sizeof(ElementOutput)) == 0 &&
            std::strcmp(device_runtime->get_prop()->name, "ZW-M890P2") == 0;
        const int extra_tail_atoms = wide_tail ? (n % warp_n == 48 ? 1 : 2) : 0;
        // No empty warp columns. Only the last warp can be short, with one valid atom.
        const bool last_warp_single_atom = Variant == Bf16GemmVariant::kDefault && !WithC && !CuteRuntime::kRowBias &&
            std::is_same_v<ElementOutput, cutlass::bfloat16_t> && use_memory_policies &&
            !limited && !overlap_on && !nonpersistent && layout.nt() &&
            block_k == 64 && warp_k == block_k && k > 2048 &&
            block_m == 4 * warp_m && block_n == 4 * warp_n && warp_n == 80 &&
            ((num_stages == 3 && warp_m == 64) || (num_stages == 4 && warp_m == 48)) &&
            n % block_n == block_n - warp_n + 16 &&
            reinterpret_cast<uintptr_t>(output) % (2 * sizeof(ElementOutput)) == 0 &&
            std::strcmp(device_runtime->get_prop()->name, "ZW-M890P2") == 0;
        // Keep the selected packed tail store when preloading the next tile.
        // Count the partial CTA in the two-wave panel reuse budget.
        if (wide_tail && ppu1v5 &&
            num_sms == device_runtime->get_prop()->multiProcessorCount &&
            // The two-row swizzle revisits B within four waves regardless of M.
            k <= 8192 && k % 64 == 0 && waves > 3 &&
            tiles_n <= 2 * blocks_per_wave)
            overlap_on = true;

        // A final unpaired tile row can use half the MMA height if it
        // determines the wave count. Keep the preceding swizzle unchanged.
        const bool half_row = Variant == Bf16GemmVariant::kDefault && !WithC && !CuteRuntime::kRowBias &&
            std::is_same_v<ElementOutput, cutlass::bfloat16_t> && use_memory_policies &&
            !limited && !overlap_on && !nonpersistent && layout.nt() && ppu1v5 &&
            block_m == 256 && block_n == 256 && block_k == 64 && num_stages == 4 &&
            warp_m == 64 && warp_n == 64 && warp_k == block_k &&
            k > 8192 && k % 256 == 0 && m >= 4096 && m % 512 > 0 && m % 512 <= 128 &&
            blocks_per_wave > 0 && n % 256 == 0 && tiles_n <= blocks_per_wave && blocks_per_wave == num_sms &&
            (num_tiles - 1) % blocks_per_wave < tiles_n && memory_policy.b_cache_policy == 1 &&
            reinterpret_cast<uintptr_t>(output) % (2 * sizeof(ElementOutput)) == 0 &&
            std::strcmp(device_runtime->get_prop()->name, "ZW-M890P2") == 0;

        // Replace one least common multiple of 256 and 192 columns.
        // The prefix must finish before the last wave, and one extra column must fit.
        const bool pack_columns = Variant == Bf16GemmVariant::kDefault && !WithC && !CuteRuntime::kRowBias &&
            std::is_same_v<ElementOutput, cutlass::bfloat16_t> && use_memory_policies &&
            !configs.has_value() && !limited && !overlap_on && !nonpersistent && !half_row && layout.nt() && ppu1v5 &&
            block_m == 256 && block_n == 256 && block_k == 64 && num_stages == 4 &&
            warp_m == 64 && warp_n == 64 && warp_k == block_k && k >= block_k * num_stages && k % block_k == 0 &&
            n % block_n == 0 && tiles_n > 3 && num_sms == 39 && blocks_per_wave == num_sms &&
            num_tiles > blocks_per_wave && (num_tiles - 1) % blocks_per_wave < 3LL * tiles_m &&
            (num_tiles - 1) % blocks_per_wave + 1LL + tiles_m <= blocks_per_wave &&
            memory_policy.b_cache_policy == 1 && !warp_column_store && !two_atom_tail &&
            !extra_tail_atoms && !last_warp_single_atom &&
            reinterpret_cast<uintptr_t>(output) % (2 * sizeof(ElementOutput)) == 0 &&
            std::strcmp(device_runtime->get_prop()->name, "ZW-M890P2") == 0;

        // Step 3: build the kernel name for the matching variant (explicit '='
        // assignment avoids _ovlp_ovlp on re-entry) and compile ONLY that one
        // kernel. Single compilation, single launch.
        std::string cute_free_kernel_name =
            overlap_on ? "ppu0015_bf16_deep_gemm_cute_free_ovlp" : "ppu0015_bf16_deep_gemm_cute_free";
        if constexpr (WithC) cute_free_kernel_name += "_with_c";
        auto args = typename CuteRuntime::Args{
            .launch_info = {block_m, block_n, block_k, warp_m, warp_n, warp_k, /*dense_s2_opt=*/true, num_stages,
                            "Normal", "Default", cute_free_kernel_name, enable_sbo_overlap, overlap_on,
                            nonpersistent, memory_policy.b_cache_policy, prefetch_c_in_prologue, layout, warp_column_store, two_atom_tail, extra_tail_atoms, last_warp_single_atom, half_row, pack_columns},
            .launch_args = {grid, block_cute_free, smem_cute_free},
            .kernel_params = params,
        };

        auto runtime = bf16_bias::build<CuteRuntime>(pipeline, args);
        if (is_compile_only())
            return;
        auto kernel = runtime->kernel;

        using CommonParams = deep_gemm::kernel::DenseGemmParams<cutlass::bfloat16_t, ElementOutput>;
        const CommonParams common{input_a, input_b, output, m, n, k, layout.a_m_major ? m : k,
                                  layout.b_n_major ? n : k, n, gemm_args.scheduler};
        auto hparams = [&] {
            if constexpr (WithC)
                return deep_gemm::kernel::DenseGemmParams<cutlass::bfloat16_t, ElementOutput, true>{common, source};
            else
                return common;
        }();

        if constexpr (CuteRuntime::kSplitKPartial)
            bf16_bias::configure_partial(out, grid_cute_free, hparams);
        const auto& stream = current_stream();
        auto config = construct_launch_config(kernel, stream, smem_cute_free, grid_cute_free, block_cute_free);

        bf16_bias::launch_dense<CuteRuntime::kRowBias>(kernel, config, hparams, source);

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
            using Runtime = PPU0010_BF16GemmCutlass3RuntimeT<OutputType>;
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
                                                               num_stages, "Normal", "Default", "ppu0010_bf16_deep_gemm",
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
            const auto& runtime = compiler->build("ppu0010_bf16_deep_gemm", code);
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
    const std::string name = fp32 ? "ppu0010_gemv_dense_bf16_fp32_810e" : "ppu0010_gemv_dense_bf16_810e";
    PPU0010_DenseGemvRuntime::Args args{
        {bx, by, unroll, 1, 1, name, fp32, is810e && k <= 1024, pairLoad},
        {dim3(ceil_div(m, by)), dim3(bx, by), 0},
        {m, k, b.data_ptr(), a.data_ptr(), d.data_ptr(), k}};
    if (is810e && device_runtime->get_num_simt_sms() < device_runtime->get_prop()->multiProcessorCount &&
        args.launch_args.grid_dim.x > unsigned(device_runtime->get_num_simt_sms())) {
        args.launch_info.persistent = true;
        args.launch_args.grid_dim.x = device_runtime->get_num_simt_sms();
    }
    auto code = PPU0010_DenseGemvRuntime::generate(args);
    auto runtime = compiler->build(name, code);
    DgProfParam params;
    if (profiling_enabled())
        params.set_params(GemmType::Normal, false, fp32 ? "bf16_bf16_fp32" : "bf16",
                          1, m, 1, k, 0, nullptr, current_stream());
    auto profilingGuard = show_gemm_ut(params);
    PPU0010_DenseGemvRuntime::launch(runtime, args);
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
    using Base = PPU0010_BF16GemmCutlass3RuntimeT<Output>;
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
#include <deep_gemm/impls/ppu0010_bf16_gemm_cutlass3.cuh>
extern "C" __global__ void ppu0010_bf16_gemm_split_k_reduce_810e(deep_gemm::BF16GemmSplitKReduceParams810E p) {{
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
        .launch_info = {bm, bn, bk, wm, wn, 1, stages, "Normal", "Default", "ppu0010_bf16_gemm_direct_810e", false},
        .launch_args = {dim3(ceil_div(n, bn), ceil_div(m, bm), splits), dim3(threads), smem},
        .kernel_params = Base::to_underlying_arguments_rtc(gemmArgs, splits > 1 ? workspace.data_ptr<float>() : nullptr)};
    if (get_num_tensor_sms_810e() < get_tensor_cu_count_810e()) {
        TORCH_CHECK(get_num_tensor_sms_810e() > 0, "810E dense GEMM requires a positive CU budget");
        const int64_t tiles = int64_t(ceil_div(m, bm)) * ceil_div(n, bn) * splits;
        args.launch_args.grid_dim = dim3(std::min<int64_t>(get_num_tensor_sms_810e(), tiles));
    }
    auto code = Runtime::generate(args);
    auto runtime = compiler->build("ppu0010_bf16_gemm_direct_810e", code);
    Runtime::launch(runtime, args);
    show_bf16_gemm_launch_810e(args, m, n, k, get_num_tensor_sms_810e());
    if (splits > 1) {
        using Reduce = BF16GemmSplitKReduceRuntime810ET<Output>;
        const int64_t count = int64_t(m) * n;
        typename Reduce::Args reduceArgs{
            Reduce::launch_args(count),
            {workspace.data_ptr<float>(), output, count}, splits};
        auto reduceCode = Reduce::generate(reduceArgs);
        auto reduceRuntime = compiler->build("ppu0010_bf16_gemm_split_k_reduce_810e", reduceCode);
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
    using Base = PPU0010_BF16GemmCutlass3RuntimeT<Output>;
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
    const std::string name = SplitK ? "ppu0010_bf16_gemm_tsm_split_k_810e" : "ppu0010_bf16_gemm_tsm_810e";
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
    auto runtime = compiler->build("ppu0010_bf16_gemm_split_k_reduce_810e", code);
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
    struct Args { LaunchArgs launch_args; Params params; bool fp32; };
    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/ppu0010_bf16_gemm_cutlass3.cuh>
static_assert(sizeof(deep_gemm::BF16GemmEpilogueParams) == {});
extern "C" __global__ void ppu0010_bf16_gemm_epilogue(deep_gemm::BF16GemmEpilogueParams p) {{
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
static bool needs_aten_epilogue(const torch::Tensor& d, const std::optional<torch::Tensor>& c, bool row_bias) {
    const auto needs_aten = [](const torch::Tensor& t, bool check_reverse_grad = true) {
        return at::isTensorSubclassLike(t) || (check_reverse_grad && t.requires_grad()) || t._fw_grad(0).defined();
    };
    return needs_aten(d) || (c && needs_aten(*c, !row_bias || c10::GradMode::is_enabled()));
}

static bool bf16_gemm_bounded_epilogue(const float* product, const std::optional<torch::Tensor>& c,
                                       const torch::Tensor& d, bool row_bias) {
    const int sms = device_runtime->get_num_simt_sms();
    const auto prop = device_runtime->get_prop();
    const bool limited = sms < prop->multiProcessorCount;
    // Fuse small 810E outputs to avoid separate add/cast launches at full budget.
    // Large unrestricted outputs retain ATen's vectorized memory path.
    const int64_t fusionLimit = d.scalar_type() == torch::kBFloat16 ? 1 << 20 : 1 << 16;
    const bool fuseSmallOutput = product && is_810e_device() && d.numel() <= fusionLimit;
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
    const auto runtime = compiler->build("ppu0010_bf16_gemm_epilogue", code);
    BF16GemmEpilogueRuntime::launch(runtime, args);
    record_bf16_output_write(d);
    if (get_env<int>("show_log"))
        printf("[DenseGemm_BF16_Epilogue:] num_sms:%d, threadblock_count:%d\n", sms, blocks);
    return true;
}

static void bf16_gemm_empty(const torch::Tensor& d, const std::optional<torch::Tensor>& c) {
    const bool row_bias = c && is_ppu1v5_device() && bf16_bias::is_row_bias(*c, d);
    if ((needs_aten_epilogue(d, c, row_bias) || !bf16_gemm_bounded_epilogue(nullptr, c, d, row_bias)) && !is_compile_only())
        c ? d.copy_(*c) : d.zero_();
}

// The S3 prefix consumes exactly two whole BK64 panels.
static inline bool bf16_prefix_only_grid(int m, int n, int k) {
    return k == 2 * 64 && m >= 4096 && n % 256 == 0 && buffered_output_grid(m, n);
}

// Keep the retained strategy out of the legacy dispatcher's stack frame and
// shortcut cache. The caller checks output dtype and handles C accumulation.
template <bool RowBias = false, bool TN = false>
[[gnu::noinline]] static bool bf16_gemm_buffered(const torch::Tensor& a, const torch::Tensor& b,
        const torch::Tensor& d, int m, int n, int k, const std::optional<ConfigTuple>& configs,
        const cutlass::bfloat16_t* row_bias = nullptr) {
    if (configs.has_value() ||
        (reinterpret_cast<uintptr_t>(a.data_ptr()) | reinterpret_cast<uintptr_t>(b.data_ptr()) |
         reinterpret_cast<uintptr_t>(d.data_ptr())) % 16 != 0 ||
        !deep_gemm_adaptive::bf16_adaptive_enabled(m, n, k))
        return false;
    const auto prop = device_runtime->get_prop();
    const int sms = get_num_tensor_sms_810e();
    const bool p2 = !RowBias && !TN && std::strcmp(prop->name, "ZW-M890P2") == 0;
    const bool prefix_only = p2 && sms == buffered_ctas && prop->multiProcessorCount == buffered_ctas &&
                             bf16_prefix_only_grid(m, n, k);
    const int ring_stages = prefix_only ? 3 : buffered_output_stages(m, n, k, sms,
        prop->multiProcessorCount, p2 || std::strcmp(prop->name, "ZW-M890P") == 0, true, TN);
    if (p2) {
        // Preserve the adaptive tile when changing the grid would add padding
        // or waves. For short reductions output traffic still dominates
        // the cost of draining a partial ring between tiles.
        if (!ring_stages || k > 8192 || (k > 1536 && (k / 64) % ring_stages != 0))
            return false;
        // Preserve the adaptive grid if it can trim either axis by
        // one quarter without adding a wave. All smaller tiles need at least as many CTAs.
        if (k > m) {
            const auto tiles = [&](int h, int w) {
                return ceil_div<int64_t>(m, h) * ceil_div<int64_t>(n, w);
            };
            const auto waves = [&](int h, int w) {
                return ceil_div<int64_t>(tiles(h, w), sms);
            };
            const auto budget = waves(256, 256);
            if (k < 2048) {
                if (waves(192, 256) <= budget || waves(256, 192) <= budget)
                    return false;
            } else {
                // Keep the adaptive tile when it reduces the total MMA
                // work across waves relative to the buffered square.
                if (bf16_three_wave_columns(m, n, sms) || bf16_short_grid_rows(m, n, sms) ||
                    std::min(waves(320, 192), waves(192, 320)) <= budget ||
                    5 * std::min(waves(320, 256), waves(256, 320)) < 4 * budget)
                    return false;
            }
        }
        const auto tile = select_dense_bf16_tile(m, n, k, sms);
        if (std::get<1>(tile) != 256 || std::get<2>(tile) != 256)
            return false;
        if (k >= 2048) {
            const auto wave = select_bf16_wave_tile(m, n, sms);
            if (wave != std::pair{256, 256}) {
                // Only compete with full-column rectangles, or short reductions
                // before the wide-column store and adaptive row overrides.
                if (m < 4096 || k > m || n < 2048 || n % 256 || k % 256 ||
                    (wave != std::pair{320, 256} && !(k <= 2048 && wave == std::pair{256, 320})))
                    return false;
                // Quarter tiles on the busiest CTA. The compact row is linear
                // and all full tiles precede it, including split-pair grids.
                const int64_t cols = n / 256;
                const int64_t full = (m / 256) * cols;
                const auto first = ceil_div<int64_t>(full, sms);
                const auto last = ceil_div<int64_t>(full + (m % 256 ? cols : 0), sms);
                const auto square = 4 * first + (m % 256 <= 192 ? 3 : 4) * (last - first);
                const auto rect = 5 * ceil_div<int64_t>(
                    ceil_div<int64_t>(m, wave.first) * ceil_div<int64_t>(n, wave.second), sms);
                // Allow at most two BK64 steps of extra work per square tile.
                if ((square - rect) * (k / 64) > 2 * square)
                    return false;
            }
        }
    }
    if (!ring_stages || (!TN && deep_gemm_lut::get_runtime_config(m, n, k, 1, GemmType::Normal,
                                                           deep_gemm_lut::RuntimeLutKind::BF16))) return false;
    using Runtime = BF16BufferedOutputRuntime<RowBias>;
    typename Runtime::Args args{};
    args.wide = !p2 && !RowBias && !TN && wide_nt_pipeline(m, n, k);
    const int stages = args.wide ? 4 : ring_stages;
    args.launch_info = {256,256,64,64,64,64,true,stages,"Normal","Default",
        "ppu0015_bf16_deep_gemm_cute_free_ovlp_buffered_output",false,true};
    if constexpr (TN) {
        args.launch_info.layout = {true, true};
        args.launch_info.kernel_name += "_tn";
    }
    args.kernel_params.problem_shape = {m,n,k,1};
    if (args.wide) args.launch_info.kernel_name += "_wide";
    // A compact final row shares a swizzle group with a full row when
    // the grid has an even number of rows. Use the linear tail loop only
    // when the input pipeline can carry a prefix between output tiles.
    const int pair_rows = m % (2 * 256);
    if (p2 && m >= 1024 && pair_rows > 256 && pair_rows <= 256 + 192 && (k / 64) % stages == 0) {
        args.tail = Runtime::Tail::SplitPair;
        args.launch_info.kernel_name += "_split_pair";
    } else if (p2 && m >= 1024 && pair_rows > 0 && pair_rows <= 192 &&
               n % 256 == 0 && n <= 39 * 256 && k > 4 * stages * 64 &&
               k % (stages * 64) == 0 && (stages == 4 || (stages == 3 && memory_policies_enabled()))) {
        // Both pipelines can carry the next column across a complete ring.
        // Keep at least four full rings to amortize the second store.
        // Only pair compact columns when they would otherwise spill into an
        // extra wave, and the final full wave has room for every pair.
        const int cols = n / 256;
        const int full = (m / 256) * cols;
        const int free_slots = (39 - full % 39) % 39;
        if (full > 3 * 39 && (cols + 1) / 2 <= free_slots && free_slots < cols) {
            args.tail = Runtime::Tail::PairColumns;
            args.launch_info.kernel_name += "_pair_columns";
        }
    } else if (p2 && m % 256 > 192) {
        // All full and partial rows use the same 256-row loop.
        args.tail = Runtime::Tail::TallPartial;
        args.launch_info.kernel_name += "_tall_partial";
    }
    // With no tail tag, a carried prefix certifies that every row tile is full.
    // The ready bit separates these launches from partial rows in the JIT key.
    // Peel the first and last rings. Require at least two steady-loop
    // backedges to avoid the short, folded producer paths.
    const bool steady_rows = m % 256 == 0 && k > 4 * stages * 64;
    args.carry_ready = p2 && stages == 4 && (args.tail != Runtime::Tail::Generic || steady_rows) &&
                       k % (stages * 64) == 0 && memory_policies_enabled();
    if (args.carry_ready) args.launch_info.kernel_name += "_ready";
    if constexpr (RowBias) args.launch_info.kernel_name += "_bias";
    auto runtime = compiler->build_cached<Runtime>(args.launch_info.kernel_name, args);
    if (is_compile_only()) return true;
    const auto stream = current_stream();
    const int smem = stages * 512 * 64 * sizeof(cutlass::bfloat16_t);
    auto config = construct_launch_config(runtime->kernel, stream, smem, dim3(39), dim3(512));
    typename Runtime::Params params{reinterpret_cast<const cutlass::bfloat16_t*>(a.data_ptr()),
        reinterpret_cast<const cutlass::bfloat16_t*>(b.data_ptr()),
        reinterpret_cast<cutlass::bfloat16_t*>(d.data_ptr()),m,n,k,k,k,n,
        {uint32_t(m),uint32_t(n),uint32_t(k),nullptr}};
    bf16_bias::launch_dense<RowBias>(runtime->kernel, config, params, row_bias);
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
    return !at::areAnyTensorSubclassLike({a, b}) && !d.is_view();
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
    const bool has_row_bias = ppu1v5 && c && bf16_bias::is_row_bias(*c, d);
    // Record the original output and C even when accumulation needs an FP32 temporary.
    auto guard = [&] {
        if (!ppu1v5 || !profiling_enabled() || is_compile_only()) return HgtxRangeGuard{};
        if (has_row_bias) return bf16_bias::profile(d, m, n, k, configs.has_value(), layout);
        DgProfParam params;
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
    if (c) {
        const bool use_aten = needs_aten_epilogue(d, c, has_row_bias);
        if (has_row_bias && !use_aten) {
            bf16_bias::launch<BF16GemmEpilogueRuntime,
                              bf16_gemm_impl<float, Bf16GemmVariant::kSplitKPartial>,
                              bf16_gemm_impl<float, Bf16GemmVariant::kRowBias>,
                              bf16_gemm_impl<cutlass::bfloat16_t, Bf16GemmVariant::kRowBias>,
                              bf16_gemm_buffered<true>>(a, b, d, *c, m, n, k, configs, layout);
            record_bf16_output_write(d);
            return;
        }
        if (ppu1v5 && !use_aten && (!layout.nt() || !configs) && can_fuse_c(a, b, *c, d)) {
            if (d.scalar_type() == torch::kFloat)
                bf16_gemm_impl<float, Bf16GemmVariant::kWithC>(a, b, d, m, n, k, configs, c->data_ptr<float>(), layout);
            else
                bf16_gemm_impl<cutlass::bfloat16_t, Bf16GemmVariant::kWithC>(
                    a, b, d, m, n, k, configs, static_cast<const cutlass::bfloat16_t*>(c->data_ptr()), layout);
            record_bf16_output_write(d);
            return;
        }
        // Preserve C until the FP32 product is complete, including C == D.
        // The only BF16 conversion follows addition; compile-only preserves C/D.
        auto accum = torch::empty({m, n}, d.options().dtype(torch::kFloat));
        if (ppu1v5)
            bf16_gemm_impl<float>(a, b, accum, m, n, k, configs, nullptr, layout);
        else
            bf16_gemm(a, b, accum, m, n, k, configs);
        if ((use_aten || !bf16_gemm_bounded_epilogue(accum.data_ptr<float>(), c, d, has_row_bias)) && !is_compile_only()) {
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
    if (!ppu1v5)
        bf16_gemm_810e(a, b, d, m, n, k, configs);
    else if (d.scalar_type() == torch::kFloat)
        bf16_gemm_impl<float>(a, b, d, m, n, k, configs, nullptr, layout);
    else {
        if (layout.a_m_major && layout.b_n_major && buffered_output_shape_stages(m, n, k, true) &&
            buffered_output_automatic(m, n, k, true) &&
            bf16_gemm_buffered<false, true>(a, b, d, m, n, k, configs)) return;
        // Below four full tile rows, amortize startup over two full waves
        // and require a partially filled last row above 75% and a complete prefetch ring.
        const bool partial_short_ring = m > 512 && m < 1024 && m % 256 > 192 &&
            k < 2048 && (k % (3 * 64) == 0 || k % (4 * 64) == 0) &&
            1LL * (m / 256) * (n / 256) >= 2 * 39;
        if (layout.nt() && (buffered_output_shape_stages(m, n, k) ||
                            bf16_prefix_only_grid(m, n, k)) &&
            // A complete ring can prefetch across output tiles even
            // when the reduction extends past the row count on P2.
            (buffered_output_automatic(m, n, k) ||
             (k > m &&
              (partial_short_ring || (buffered_output_grid(m, n) &&
               (k < 2048 ? k % (3 * 64) == 0 : k <= 8192 && k % 256 == 0 && n >= k))) &&
              std::strcmp(device_runtime->get_prop()->name, "ZW-M890P2") == 0)) &&
            bf16_gemm_buffered(a, b, d, m, n, k, configs)) return;
        bf16_gemm_impl<cutlass::bfloat16_t>(a, b, d, m, n, k, configs, nullptr, layout);
    }
}

} // namespace deep_gemm
