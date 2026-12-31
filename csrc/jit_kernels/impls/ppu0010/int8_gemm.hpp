#pragma once

#include <torch/python.h>
#include <cstddef>
#include <cstdint>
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
#include "../../heuristics/ppu0010/common_int8.hpp"
#include <deep_gemm/scheduler/scheduler_cutlass3.cuh>
#include <deep_gemm/scheduler/densegemm_scheduler_cutlass3.cuh>
#include <deep_gemm/common/gemm_occ_model.cuh>
#include "cutlass/gemm/gemm.h"
#include "util/include/cutlass/util/packed_stride.hpp"
#include "cutlass/detail/blockwise_scale_layout.hpp"
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/common/batch_gemm_args.cuh>
#include <deep_gemm/common/profiling_interface.cuh>
#include "../ppu0015/fp8_dense_cute_free_runtime.hpp"

using namespace deep_gemm_int8;
namespace deep_gemm {

class PPU0015_DenseINT8GemmCutlass3Runtime final : public LaunchRuntime<PPU0015_DenseINT8GemmCutlass3Runtime> {
public:
    using GemmUniversalMode = cutlass::gemm::GemmUniversalMode;
    using GemmProblemSize = cute::tuple<int32_t, int32_t, int32_t, int32_t>;

    struct MainLoopArguments {
        const void* ptr_A;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_A;
        const void* ptr_B;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_B;
        float const* ptr_scale_A;
        float const* ptr_scale_B;
    };

    struct LinearCombinationArgs {
        float alpha = 1.0f;
        float beta = 0.0f;
        float const* alpha_ptr = nullptr;
        float const* beta_ptr = nullptr;
        float const* const* alpha_ptr_array = nullptr;
        float const* const* beta_ptr_array = nullptr;
        float scale_a = float(1);
        float scale_b = float(1);
        float scale_c = float(1);
        float scale_d = float(1);
        float const* scale_a_ptr = nullptr;
        float const* scale_b_ptr = nullptr;
        float const* scale_c_ptr = nullptr;
        float const* scale_d_ptr = nullptr;
    };

    struct EpilogueArgs {
        LinearCombinationArgs callback;
        cutlass::bfloat16_t* ptr_C;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_C;

        cutlass::bfloat16_t* ptr_D;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_D;
    };

    struct LaunchInfo {
        int block_m, block_n, block_k, warp_m, warp_n;
        int warp_k;           // WARP_K tile size for K-dim split (= block_k / WarpOnK). Used in WarpShape as Int<WARP_K>.
        bool dense_s2_opt;
        int num_stages;
        std::string gemm_type, kernel_name;
        bool enable_sbo_overlap;
    };

    struct GemmArguments {
        GemmUniversalMode mode;
        GemmProblemSize problem_shape;
        MainLoopArguments mainloopargs;
        EpilogueArgs epilogueargs;
        cutlass::KernelHardwareInfo hw_info;
        DenseGemmTileSchedulerArguments scheduler{};
        // Carried for API uniformity with bf16/fp8 GemmArguments and the grouped INT8 paths.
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
        std::string type_info;
        bool prefetch_next = false;
        bool vector_store = false;
        int group_m_tiles = 0;
        bool scalar_store = false;
        int tail_factor = 0;  // 2/4 split the last wave along M, 0 keeps full tiles.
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

    static bool needs_fp8_promotion(const Args& args) {
        return args.type_info == "cutlass::float_e4m3_t" &&
               use_dense_fp8_promotion(cute::get<2>(args.kernel_params.problem_shape));
    }

    static bool full_panel_store(const Args& args) {
        const auto& info = args.launch_info;
        const auto& shape = args.kernel_params.problem_shape;
        const int m = cute::get<0>(shape), n = cute::get<1>(shape), k = cute::get<2>(shape);
        const int sms = args.kernel_params.hw_info.cu_count;
        if (!args.vector_store || info.block_k != deep_gemm_adaptive::BASE_BLOCK_K ||
            info.warp_n != 32 || !fp8_short_panels(m, n, k, sms) ||
            m % info.block_m || n % info.block_n)
            return false;
        const int occ = fp8_panel_occupancy(info.block_m, info.block_n, info.block_k,
                                            info.warp_m, info.warp_n, args.launch_args.smem_size);
        return int64_t(m / info.block_m) * (n / info.block_n) <= int64_t(kShortPanelWaves) * sms * occ;
    }

    // Key shape-dependent specializations without adding the full runtime shape.
    static auto compile_key(const Args& args) {
        const auto& info = args.launch_info;
        const bool is_aligned_n = cute::get<1>(args.kernel_params.problem_shape) % info.block_n == 0;
        return std::make_tuple(args.type_info, info.block_m, info.block_n, info.block_k,
                               info.warp_m, info.warp_n, info.warp_k, info.num_stages,
                               info.dense_s2_opt, is_aligned_n, info.kernel_name, needs_fp8_promotion(args),
                               args.tail_factor, args.prefetch_next, args.vector_store, args.group_m_tiles,
                               full_panel_store(args), args.scalar_store);
    }

    struct Components {
        static constexpr const char* extra_header = "";
        static constexpr const char* epilogue = "CollectiveEpilogue";
        static constexpr const char* mainloop = "CollectiveMainloop";
    };

    struct ScalarComponents : Components {
        static constexpr const char* extra_header = "#include <deep_gemm/epilogue/bf16_scalar.cuh>\n";
        static constexpr const char* epilogue = "Bf16ScalarEpilogueNoTsm<CollectiveEpilogue>";
    };

    // Native defaults; communication policies are supplied by derived runtimes.
    struct SourceConfig {
        std::string header = "deep_gemm/impls/ppu0015_int8_densegemm_cutlass3.cuh";
        std::string kernel = "cutlass::gemm::kernel::DenseGemmKernel", kernel_arguments, declarations;
        std::string dispatch = "cutlass::gemm::MainloopPPUAiuA8W8", dispatch_arguments;
        std::string min_blocks = "GemmOcc::kMinBlocksPerMultiprocessor";
    };

    template <class Kernel = Components>
    static std::string generate_base_impl(const Args& args, const SourceConfig& source) {
        // Query device hardware constants from the driver and inject into generated kernel (see gemm_occ_model.cuh).
        const PpuHwParams& hw = PpuHwParams::instance();
        // IsAlignedN is derived from the runtime problem N and block_n (n % block_n == 0),
        // aligned with DenseBF16GemmCutlass3Runtime::generate_impl. The int8 dense epilogue
        // (DefaultEpilogueNoTsm, ElementD = bfloat16_t) predicates the N boundary on block_n,
        // so the same expression applies with correct int8 semantics.
        const int shape_n = cute::get<1>(args.kernel_params.problem_shape);
        const bool is_aligned_n = (shape_n % args.launch_info.block_n == 0);
        return fmt::format(R"(
#include <{15}>
{22}#include <deep_gemm/common/gemm_occ_model.cuh>
namespace deep_gemm {{
using namespace cute;
using cutlass::KernelHardwareInfo;
{16}

// Injected device hardware constants (host-side hggcDeviceGetAttribute query).
constexpr int kHwTsmPerCu         = {11};
constexpr int kHwMaxThreadsPerCta = {12};
constexpr int kHwMaxWarpsPerCu    = {13};
constexpr int kHwTotalVregPerCu   = {14};

using ElementAB = {0};
using ElementAccumulator = cute::conditional_t<
    cute::is_same_v<ElementAB, int8_t>,
    int32_t,
    float
>;
constexpr int BLOCK_M = {1};
constexpr int BLOCK_N = {2};
constexpr int BLOCK_K = {3};
constexpr int WARP_M = {4};
constexpr int WARP_N = {5};
constexpr int WARP_K = {6};
constexpr int STAGES = {7};
constexpr bool kDenseS2Opt = {8};

using ArchTag = cutlass::arch::PPU0015;
using ElementA = ElementAB;
using ElementB = ElementAB;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using ElementD = cutlass::bfloat16_t;
using LayoutD = cutlass::layout::RowMajor;
using ElementC = ElementD;
using LayoutC = LayoutD;
using ElementCompute = float;

using TileShape = Shape<Int<BLOCK_M>, Int<BLOCK_N>, Int<BLOCK_K>>;
using WarpShape = Shape<Int<WARP_M>, Int<WARP_N>, Int<WARP_K>>;
static constexpr int WarpOnM = BLOCK_M / WARP_M;
static constexpr int WarpOnN = BLOCK_N / WARP_N;
static constexpr int WarpOnK = BLOCK_K / WARP_K;

using MmaInst = typename cutlass::gemm::config::GetAiuMmaInst<ArchTag, ElementA, ElementB, ElementAccumulator>::type;
using TiledMma = TiledMMA<
    MMA_Atom<MmaInst>,
    Layout<Shape<Int<WarpOnM>, Int<WarpOnN>, Int<WarpOnK>>>,
    Tile<Int<WarpOnM * 16>, Int<WarpOnN * 16>, Int<WarpOnK * 32>>>;

using KernelSchedule = cutlass::gemm::KernelAiuMultistage;
using DispatchPolicy = {19}<STAGES, KernelSchedule, kDenseS2Opt{20}>;

static constexpr bool TransA = false;
static constexpr bool TransB = false;
static constexpr int SmemLayoutStageStrideA = BLOCK_M * BLOCK_K;
static constexpr int SmemLayoutStageStrideB = BLOCK_N * BLOCK_K;
using DefaultOperandA = cutlass::gemm::config::DefaultGemm_AIU_Operand<ArchTag, ElementA, TransA, Int<BLOCK_M>, Int<BLOCK_K>, false, SmemLayoutStageStrideA>;
using DefaultOperandB = cutlass::gemm::config::DefaultGemm_AIU_Operand<ArchTag, ElementB, TransB, Int<BLOCK_N>, Int<BLOCK_K>, true, SmemLayoutStageStrideB>;

using SmemLayoutAtomA = typename DefaultOperandA::SmemLayoutAtom;
using SmemCopyAtomA = typename DefaultOperandA::SmemCopyAtom;
using GmemTiledCopyA = typename DefaultOperandA::GmemTiledCopy;
using SmemLayoutAtomB = typename DefaultOperandB::SmemLayoutAtom;
using SmemCopyAtomB = typename DefaultOperandB::SmemCopyAtom;
using GmemTiledCopyB = typename DefaultOperandB::GmemTiledCopy;

using CollectiveMainloop = cutlass::gemm::collective::CollectiveMma<
    ArchTag, DispatchPolicy, TileShape,
    ElementA, cutlass::detail::TagToStrideA_t<LayoutA>,
    ElementB, cutlass::detail::TagToStrideB_t<LayoutB>,
    TiledMma,
    GmemTiledCopyA, SmemLayoutAtomA, SmemCopyAtomA, cute::identity,
    GmemTiledCopyB, SmemLayoutAtomB, SmemCopyAtomB, cute::identity>;

static constexpr bool IsAlignedN = {9};
using CollectiveEpilogue = cutlass::epilogue::collective::DefaultEpilogueNoTsm<
    cutlass::detail::TagToStrideA_t<LayoutC>,
    cutlass::detail::TagToStrideA_t<LayoutC>,
    cutlass::epilogue::thread::LinearCombination<ElementC, 2, float, float, cutlass::epilogue::thread::ScaleType::Nothing>,
    cutlass::gemm::EpilogueDefault,
    IsAlignedN>;
static_assert(sizeof(typename CollectiveEpilogue::Params) == {25}, "Dense A8W8 epilogue ABI differs from host");

using TileScheduler = DenseGemmScheduler<BLOCK_M, BLOCK_N{27}>;
using GemmKernel = {17}<{18}
    Shape<int,int,int,int>,
    {23},
    {24},
    TileScheduler{26}>;

// scale-A/B cp.async addresses: each stream keeps a 64-bit global address and a
// 32-bit shared address, for 2 * 3 = 6 VREGs; A/B use the AIU load path.
constexpr int kVregOverhead = {28};
using GemmOcc = GemmOccModel<BLOCK_M, BLOCK_N, BLOCK_K, WARP_M, WARP_N, WARP_K, GemmKernel::SharedStorageSize,
                            cute::sizeof_bits_v<ElementA>, cute::sizeof_bits_v<ElementB>,
                            cute::sizeof_bits_v<ElementCompute>,
                            kHwTsmPerCu, kHwMaxThreadsPerCta, kHwMaxWarpsPerCu, kHwTotalVregPerCu,
                            false, kVregOverhead>;

extern "C"
__launch_bounds__(GemmKernel::MaxThreadsPerBlock, {21})
__global__ void {10}(
  typename GemmKernel::Params params
) {{
  extern __shared__ char smem[];
  GemmKernel op;
  op(params, smem);
}}
}}
)",
                           args.type_info, args.launch_info.block_m, args.launch_info.block_n, args.launch_info.block_k,
                           args.launch_info.warp_m, args.launch_info.warp_n, args.launch_info.warp_k,
                           args.launch_info.num_stages, args.launch_info.dense_s2_opt, is_aligned_n ? "true" : "false",
                           args.launch_info.kernel_name, hw.tsm_per_cu, hw.max_threads_per_cta, hw.max_warps_per_cu,
                           hw.total_vreg_per_cu, source.header, source.declarations, source.kernel,
                           source.kernel_arguments, source.dispatch, source.dispatch_arguments, source.min_blocks,
                           Kernel::extra_header, Kernel::mainloop, Kernel::epilogue, sizeof(EpilogueArgs),
                           full_panel_store(args) ? ", true, true, true" :
                           args.vector_store ? ", true, true" : args.prefetch_next ? ", true" : "",
                           args.group_m_tiles ? fmt::format(", {}", args.group_m_tiles) : "", kChannelScaleRegs);
    }

    template <class Kernel = Components>
    static std::string generate_impl(const Args& args) {
        SourceConfig source;
        // Standalone long-dot accuracy correction, independent of communication.
        if constexpr (std::is_same_v<Kernel, Components>) {
            if (needs_fp8_promotion(args)) {
                source.header = "deep_gemm/impls/ppu0015_fp8_channelwise_mainloop.cuh";
                source.dispatch = "cutlass::gemm::Fp8ChannelwiseMainloop";
            } else if (args.tail_factor) {
                source.kernel = fmt::format("cutlass::gemm::kernel::DenseTailKernel{}", args.tail_factor);
            }
            if (args.scalar_store) return generate_base_impl<ScalarComponents>(args, source);
        }
        return generate_base_impl<Kernel>(args, source);
    }

    // Standalone promoted FP8 binds a different mainloop header. The default
    // LaunchRuntime hash is process-stable only for a fixed include list.
    static std::string generate(const Args& args) {
        auto code = generate_impl(args);
        IncludeParser parser;
        auto source = fmt::format("// Includes' hash value: {}\n{}", parser.get_hash_value(code), code);
        if (get_env<int>("DG_JIT_DEBUG"))
            printf("Generated kernel code:\n%s\n", source.c_str());
        return source;
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& configs, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, configs, args.kernel_params));
    }
};

// MoE grouped-path runtime restored to baseline 753f28f form (no warp_k / dense_s2_opt).
// Used by m_grouped_int8_gemm.hpp; generates DeepGemmUniversal + DeepGemmScheduler kernels.
template <bool kIsBatchGemm>
class INT8GemmCutlass3RuntimeT final : public LaunchRuntime<INT8GemmCutlass3RuntimeT<kIsBatchGemm>> {
public:
    using GemmUniversalMode = cutlass::gemm::GemmUniversalMode;
    using GemmProblemSize = cute::tuple<int32_t, int32_t, int32_t, int32_t>;

    struct MainLoopArguments {
        const void* ptr_A;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_A;
        const void* ptr_B;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_B;
        float const* ptr_scale_A;
        float const* ptr_scale_B;
    };

    using SelectedMainLoopArguments = std::conditional_t<kIsBatchGemm,
        BatchGemmMainloopArguments<MainLoopArguments>, MainLoopArguments>;

    struct LinearCombinationArgs {
        float alpha = 1.0f;
        float beta = 0.0f;
        float const* alpha_ptr = nullptr;
        float const* beta_ptr = nullptr;
        float const* const* alpha_ptr_array = nullptr;
        float const* const* beta_ptr_array = nullptr;
        float scale_a = float(1);
        float scale_b = float(1);
        float scale_c = float(1);
        float scale_d = float(1);
        float const* scale_a_ptr = nullptr;
        float const* scale_b_ptr = nullptr;
        float const* scale_c_ptr = nullptr;
        float const* scale_d_ptr = nullptr;
    };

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
        // Select the PPU0010 A8W4 INT8 mainloop.
        bool a8w4_int8 = false;
    };

    struct GemmArguments {
        GemmUniversalMode mode;
        GemmProblemSize problem_shape;
        SelectedMainLoopArguments mainloopargs;
        EpilogueArgs epilogueargs;
        cutlass::KernelHardwareInfo hw_info;
        TileSchedulerArguments scheduler{};
        int32_t* signal{nullptr};
    };

    using CollectiveMainloopParams = SelectedMainLoopArguments;

    // One epilogue-params layout per device generation (must match the device Params bytes).
    using EpilogueParamNoTsm = EpilogueArgs;  // PPU1.5: the args are the params, as-is
    struct EpilogueParamWithTsm {
        struct {} thread{};
        cutlass::bfloat16_t* ptr_C{};
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_C{};
        cutlass::bfloat16_t* ptr_D{};
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_D{};
    };

    template <typename EpilogueParamsT, typename SchedulerParamsT = TileSchedulerArguments>
    struct GemmKernelParamsT {
        GemmUniversalMode mode;
        GemmProblemSize problem_shape;
        CollectiveMainloopParams collective_mainloop_params;
        EpilogueParamsT collective_epilogue_params;
        cutlass::KernelHardwareInfo hw_info;
        SchedulerParamsT scheduler;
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
        std::string type_info;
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

        // Both epilogues only convert the accumulator; enforce the {alpha=1, beta=0} contract.
        DG_HOST_ASSERT(args.epilogueargs.callback.alpha == 1.0f && args.epilogueargs.callback.alpha_ptr == nullptr &&
                       args.epilogueargs.callback.beta == 0.0f && args.epilogueargs.callback.beta_ptr == nullptr);

        // Same decision source as the injected kWithTsmEpilogue; must match the device compile.
        // Initialize the selected union member directly to start its lifetime.
        if (is_ppu1v5_device()) {
            return KernelParams{.no_tsm = GemmKernelParamsT<EpilogueParamNoTsm>{
                args.mode, problem_shape, args.mainloopargs, args.epilogueargs,
                hw_info, args.scheduler, workspace, args.signal}};
        } else {
            // Map the flat inputs on the host (once per launch); the device converts nothing.
            return KernelParams{.with_tsm = GemmKernelParamsT<EpilogueParamWithTsm>{
                args.mode, problem_shape, args.mainloopargs, {
                    {},
                    args.epilogueargs.ptr_C, args.epilogueargs.stride_C,
                    args.epilogueargs.ptr_D, args.epilogueargs.stride_D
                },
                hw_info, args.scheduler, workspace, args.signal}};
        }
    }

    static std::string generate_impl(const Args& args) {
        DG_HOST_ASSERT((args.launch_info.gemm_type == "Batched") == kIsBatchGemm);
        // Query device hardware constants from the driver and inject into generated kernel (see gemm_occ_model.cuh).
        const PpuHwParams& hw = PpuHwParams::instance();
        // One snapshot drives both the union member read and the injected epilogue flag.
        const bool is_ppu1v5 = is_ppu1v5_device();
        // Read the common head (mode/problem_shape/mainloop) through the matching member.
        const GemmProblemSize problem_shape = is_ppu1v5 ? args.kernel_params.no_tsm.problem_shape
                                                        : args.kernel_params.with_tsm.problem_shape;
        // Injected into the generated source; same source as to_underlying_arguments_rtc.
        const bool with_tsm_epilogue = not is_ppu1v5;
        // sizeof of what the driver copies; the device asserts it equals its own Params size.
        const auto host_params_size = with_tsm_epilogue ? sizeof(args.kernel_params.with_tsm)
                                                        : sizeof(args.kernel_params.no_tsm);
        return fmt::format(R"(
#include <deep_gemm/impls/ppu0010_int8_gemm_cutlass3.cuh>
#include <deep_gemm/impls/ppu0010_a8w4_int8_gemm_cutlass3.cuh>
#include <deep_gemm/common/gemm_occ_model.cuh>
namespace deep_gemm {{
using namespace cute;
using cutlass::KernelHardwareInfo;

// Injected device hardware constants (host-side hggcDeviceGetAttribute query).
constexpr int kHwTsmPerCu         = {14};
constexpr int kHwMaxThreadsPerCta = {15};
constexpr int kHwMaxWarpsPerCu    = {16};
constexpr int kHwTotalVregPerCu   = {17};

constexpr int SHAPE_N = {0};
constexpr int SHAPE_K = {1};
constexpr int BLOCK_M = {2};
constexpr int BLOCK_N = {3};
constexpr int BLOCK_K = {4};
constexpr int NUM_GROUPS = {5};
constexpr int WARP_M = {6};
constexpr int WARP_N = {7};
constexpr int STAGES = {8};
#define DG_A8W4_INT8 {20}
constexpr bool kA8W4Int8 = DG_A8W4_INT8;

#if __HGGC_ARCH__ == 100
using ArchTag = cutlass::arch::PPU0010;
#else
using ArchTag = cutlass::arch::PPU0015;
#endif

using         ElementA    = {9};
using         LayoutA     = cutlass::layout::RowMajor;

using         ElementB    = cute::conditional_t<kA8W4Int8, cutlass::int4b_t, ElementA>;
using         LayoutB     = cutlass::layout::ColumnMajor;

using         ElementD    = cutlass::bfloat16_t;
using         LayoutD     = cutlass::layout::RowMajor;

using         ElementC    = ElementD;
using         LayoutC     = LayoutD;

using ElementAccumulator  = cute::conditional_t<
    cute::is_same_v<ElementA, int8_t>,
    int32_t,
    float
>;
using ElementCompute      = float;
using ElementScalar    = ElementCompute;

using TileShape = Shape<Int<BLOCK_M>, Int<BLOCK_N>, Int<BLOCK_K>>;
using WarpShape = Shape<Int<WARP_M>, Int<WARP_N>, Int<BLOCK_K>>;
static constexpr int WarpOnM = BLOCK_M / WARP_M;
static constexpr int WarpOnN = BLOCK_N / WARP_N;

constexpr bool kEnableSboOverlap = {10};
constexpr KernelStrategy kKernelStrategy = KernelStrategy::{11};

using MmaInst = typename cutlass::gemm::config::GetAiuMmaInst<ArchTag, ElementA,ElementA,ElementAccumulator>::type;
using TiledMma = TiledMMA<
    MMA_Atom<MmaInst>,
    Layout<Shape<Int<WarpOnM>, Int<WarpOnN>, _1>>,  // 1x4x1 thread group
    Tile<Int<WarpOnM * 16>, Int<WarpOnN * 16>, _32>>;       // 1x1x1 value group
constexpr int EnableMultistageOnN = kKernelStrategy == KernelStrategy::MultistageOnN
                                    && (SHAPE_N % (BLOCK_N) == 0)
                                    && (SHAPE_K > (BLOCK_K * STAGES));
static constexpr int N_EXPAND = EnableMultistageOnN ? KernelAiuMultistageOnN::N_EXPAND : 1;
constexpr int EnableOverlapPrologue = kKernelStrategy == KernelStrategy::OverlapPrologue;
                                          // && (BLOCK_M + BLOCK_N) * BLOCK_K * sizeof(int8_t) >= WarpOnM * 16 * BLOCK_N * sizeof(int32_t); // to impl

using KernelSchedule = cute::conditional_t<
    EnableOverlapPrologue,
    KernelAiuMultistageOverlapPrologue,
    cute::conditional_t<
      EnableMultistageOnN,
      KernelAiuMultistageOnN,
      cutlass::gemm::KernelAiuMultistage>>;
using DispatchPolicy = cute::conditional_t<
    EnableOverlapPrologue,
    cutlass::gemm::MainloopPPUAiuA8W8OverlapPrologue<STAGES, KernelSchedule>,
    cutlass::gemm::MainloopPPUAiuA8W8<STAGES, KernelSchedule>>;
static constexpr bool TransA = cutlass::platform::is_same<LayoutA, cutlass::layout::RowMajor>::value ? false : true;
static constexpr bool TransB = cutlass::platform::is_same<LayoutB, cutlass::layout::ColumnMajor>::value ? false : true;
static constexpr int TSM_LD_NUM = BLOCK_M == 8 ? 2 : 4;
static constexpr int SmemLayoutStageStrideA = EnableOverlapPrologue ? (BLOCK_M + BLOCK_N) * BLOCK_K : BLOCK_M * BLOCK_K;
static constexpr int SmemLayoutStageStrideB = EnableOverlapPrologue ? (BLOCK_M + BLOCK_N) * BLOCK_K : BLOCK_N * BLOCK_K;
using DefaultOperandA = cutlass::gemm::config::DefaultGemm_AIU_Operand<ArchTag, ElementA, TransA, Int<BLOCK_M>, Int<BLOCK_K>, false, SmemLayoutStageStrideA>;
using DefaultOperandB = cutlass::gemm::config::DefaultGemm_AIU_Operand<ArchTag, ElementA, TransB, Int<BLOCK_N>, Int<BLOCK_K>, true, SmemLayoutStageStrideB>;

// A
using SmemLayoutAtomA = typename DefaultOperandA::SmemLayoutAtom; // M, K
using SmemCopyAtomA = typename DefaultOperandA::SmemCopyAtom;
using GmemTiledCopyA = typename DefaultOperandA::GmemTiledCopy;
// B
using SmemLayoutAtomB = typename DefaultOperandB::SmemLayoutAtom; // N, K
using SmemCopyAtomB = typename DefaultOperandB::SmemCopyAtom;
using GmemTiledCopyB = typename DefaultOperandB::GmemTiledCopy;

// Mainloop
// Select the mainloop with #if, not a runtime conditional_t: conditional_t instantiates both
// branches, so A8W4's static_asserts (BlockK % 64, Stages >= 2) would also constrain every A8W8
// kernel sharing this template. The #else keeps the upstream A8W8 definition verbatim, so A8W4 is
// a purely additive overlay and neither path instantiates the other's types.
#if __HGGC_ARCH__ == 100 && DG_A8W4_INT8
static_assert(cute::is_same_v<ElementA, int8_t>, "PPU0010 INT8 runtime requires INT8 operands");
// A8W4 reuses the A8W8 MMA atom and A operand; only the value tile expands from K32 to K64,
// while B uses the packed-INT4 copy/layout definitions.
using A8W4TiledMma = TiledMMA<
    MMA_Atom<MmaInst>,
    Layout<Shape<Int<WarpOnM>, Int<WarpOnN>, _1>>,
    Tile<Int<WarpOnM * 16>, Int<WarpOnN * 16>, _64>>;
using A8W4DefaultOperandB = deep_gemm::A8W4PackedOperandB<ArchTag, BLOCK_N, BLOCK_K>;
using A8W4DispatchPolicy = cutlass::gemm::MainloopPPUAiuA8W4<
    STAGES, cutlass::gemm::KernelAiuMultistage>;
using A8W4CollectiveMainloop = cutlass::gemm::collective::CollectiveMma<
    ArchTag,
    A8W4DispatchPolicy, TileShape,
    int8_t, cutlass::detail::TagToStrideA_t<cutlass::layout::RowMajor>,
    cutlass::int4b_t, cutlass::detail::TagToStrideB_t<cutlass::layout::ColumnMajor>,
    A8W4TiledMma,
    GmemTiledCopyA,
    SmemLayoutAtomA,
    SmemCopyAtomA,
    cute::identity,
    typename A8W4DefaultOperandB::GmemTiledCopy,
    typename A8W4DefaultOperandB::SmemLayoutAtom,
    typename A8W4DefaultOperandB::SmemCopyAtom,
    cute::identity>;
using CollectiveMainloop = A8W4CollectiveMainloop;
#else
using CollectiveMainloop = cutlass::gemm::collective::CollectiveMma<
    ArchTag,
    DispatchPolicy, TileShape,
    ElementA, cutlass::detail::TagToStrideA_t<LayoutA>,
    ElementB, cutlass::detail::TagToStrideB_t<LayoutB>,
    TiledMma,
    GmemTiledCopyA, SmemLayoutAtomA, SmemCopyAtomA, cute::identity,  // A
    GmemTiledCopyB, SmemLayoutAtomB, SmemCopyAtomB, cute::identity   // B
>;
#endif
// Epilogue
static constexpr bool IsAlignedN = SHAPE_N % BLOCK_N == 0 ? true : false;
// reduce vreg to use ScaleType::Nothing for alpha=1 & beta=0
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


// Injected epilogue choice (is_ppu1v5_device()); matches to_underlying_arguments_rtc.
static constexpr bool kWithTsmEpilogue = {18};
using CollectiveEpilogue = typename cutlass::platform::conditional<
    kWithTsmEpilogue,
    CollectiveEpilogue_withTsm,
    CollectiveEpilogue_noTsm
>::type;

static constexpr GemmType kGemmType = GemmType::{12};

using TileScheduler = DeepGemmScheduler<kGemmType, SHAPE_N, SHAPE_K, BLOCK_M, BLOCK_N * N_EXPAND, NUM_GROUPS,
                                        ceil_div((uint32_t)SHAPE_N, (uint32_t)(BLOCK_N * N_EXPAND)), 2,
                                        EpilogueType::Default>;
using GemmKernel = cutlass::gemm::kernel::DeepGemmUniversal<
    Shape<int,int,int,int>,
    CollectiveMainloop,
    CollectiveEpilogue,
    TileScheduler,
    kEnableSboOverlap>;

// Host/device Params ABI check (the driver copies sizeof(device Params) bytes from the host struct).
static_assert(sizeof(GemmKernel::Params) == {19}, "host/device kernel Params size mismatch");

// scale-A/B cp.async addresses: each stream keeps a 64-bit global address and a
// 32-bit shared address, for 2 * 3 = 6 VREGs; A/B use the AIU load path.
constexpr int kVregOverhead = 6;

// A8W4 extra per-warp VREG beyond GemmOccModel. GemmOccModel already estimates the A/B operands
// with a 2x upper bound (WARP_M/2 and WARP_N/2), so the expanded INT8 B operand is already covered.
// But A8W4 converts INT4->INT8 in-register, where the packed INT4 B and the expanded INT8 B are
// live at the same time, so add the packed B fragment (WARP_N/4). The remaining terms: BlockM<64
// preloads all scale and keeps it resident across the mainloop; BLOCK_K>=128 software-pipelines a
// 2nd k-block; +20 reserves converter temps / cp.async addresses / scheduler / epilogue.
constexpr int kA8W4ExtraVreg = kA8W4Int8
    ? (WARP_N / 4                                                     // packed INT4 B, live beside the expanded INT8 B
       + (BLOCK_M < 64 ? 2 * (WARP_M / 16) + 4 * (WARP_N / 16) : 0)   // preloaded scale resident across the mainloop
       + (BLOCK_K >= 128 ? 6 : 0)                                     // 2nd software-pipelined k-block
       + 20)                                                          // converter temps + addresses + scheduler/epilogue reserve
    : 0;
constexpr int kTotalVregOverhead = kA8W4Int8 ? kA8W4ExtraVreg : kVregOverhead;
using GemmOcc = GemmOccModel<BLOCK_M, BLOCK_N, BLOCK_K, WARP_M, WARP_N, BLOCK_K, GemmKernel::SharedStorageSize,
                            cute::sizeof_bits_v<ElementA>, cute::sizeof_bits_v<ElementB>,
                            cute::sizeof_bits_v<ElementCompute>,
                            kHwTsmPerCu, kHwMaxThreadsPerCta, kHwMaxWarpsPerCu, kHwTotalVregPerCu,
                            false, kTotalVregOverhead>;

extern "C"
__launch_bounds__(GemmKernel::MaxThreadsPerBlock, GemmOcc::kMinBlocksPerMultiprocessor)
__global__ void {13}(
  typename GemmKernel::Params params
) {{
  extern __shared__ char smem[];
  GemmKernel op;
  op(params, smem);
}}
}}
)",
                           cute::get<1>(problem_shape),
                           cute::get<2>(problem_shape), args.launch_info.block_m,
                           args.launch_info.block_n, args.launch_info.block_k, args.launch_info.num_groups,
                           args.launch_info.warp_m, args.launch_info.warp_n, args.launch_info.num_stages,
                           args.type_info, args.launch_info.enable_sbo_overlap, args.launch_info.kernel_strategy,
                           args.launch_info.gemm_type, args.launch_info.kernel_name,
                           hw.tsm_per_cu, hw.max_threads_per_cta, hw.max_warps_per_cu, hw.total_vreg_per_cu,
                           with_tsm_epilogue, host_params_size, static_cast<int>(args.launch_info.a8w4_int8));
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& configs, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, configs, args.kernel_params));
    }
};

using INT8GemmCutlass3Runtime = INT8GemmCutlass3RuntimeT<false>;
using INT8BatchGemmCutlass3Runtime = INT8GemmCutlass3RuntimeT<true>;

// 8-element public boundary ConfigTuple (matches Python/vLLM stable contract).
using ConfigTuple = deep_gemm_int8::DenseTile;

static WorkConfigTuple a8w8_config(const torch::Tensor& lhs, int m, int n, int k, int num_sms,
                                    const std::optional<ConfigTuple>& configs, bool plain_dense = false) {
    WorkConfigTuple selected_config;
    if (configs.has_value()) {
        // Explicit config path: unpack the 8-element public tuple; force warp_k = block_k and
        // dense_s2_opt = false without re-evaluating adaptive selection.
        auto [ns, bm, bn, bk, wm, wn, nst, _sc] = *configs;
        selected_config = std::make_tuple(ns, bm, bn, bk, wm, wn, /*warp_k=*/bk, nst, /*dense_s2_opt=*/false,
            deep_gemm_int8::get_smem_config(nst, k, bm, bn, bk, 1));
    } else {
        // Heuristic path: get_best_configs returns the baseline 8-tuple; dense-only adaptive
        // warp_k/dense_s2_opt selection is applied here.
        const auto lut_kind = deep_gemm_int8::get_a8w8_lut_kind(lhs.scalar_type());
        bool from_runtime_lut = false;
        const auto base_config = deep_gemm_int8::get_best_configs(
            m, n, k, 1, num_sms, GemmType::Normal, 256, lut_kind, &from_runtime_lut);
        auto config = base_config;
        int warp_k = 0;
        bool dense_s2_opt = false;
        if (!from_runtime_lut && is_ppu1v5_device()) {
            dense_s2_opt = deep_gemm_adaptive::int8_adaptive_enabled(m, n, k);
            if (plain_dense && lut_kind == deep_gemm_lut::RuntimeLutKind::FP8Channelwise &&
                num_sms == device_runtime->get_prop()->multiProcessorCount) {
                if (deep_gemm_int8::refine_fp8_dense_panel(m, n, k, num_sms, dense_s2_opt, config, warp_k))
                    dense_s2_opt = true;
            }
            if (lhs.scalar_type() == at::ScalarType::Float8_e4m3fn && dense_fp8_promotion_enabled()) {
                // The CTA thread limit applies even below the promotion threshold.
                const auto adjusted = constrain_fp8_promotion_config(config, k, m, n);
                const bool promote = fp8_dense_needs_promotion(k);
                const bool split_k = warp_k && warp_k != std::get<3>(config);
                if (adjusted != config || (promote && split_k)) {
                    config = config == base_config ? adjusted : constrain_fp8_promotion_config(base_config, k, m, n);
                    dense_s2_opt = false;
                    warp_k = 0;
                }
                // Reducing WM alone can leave a wide N warp on an adaptive base tile.
                if (promote && std::get<4>(config) * std::get<5>(config) > kFp8PromotionMaxWarpArea) {
                    config = constrain_fp8_promotion_config(
                        deep_gemm_int8::get_best_configs_dense_ppu1v5(m, n, k, 1, num_sms), k, m, n);
                    dense_s2_opt = false;
                    warp_k = 0;
                }
            }
        }
        const auto& [ns, bm, bn, bk, wm, wn, nst, sc] = config;
        selected_config = std::make_tuple(ns, bm, bn, bk, wm, wn, warp_k ? warp_k : bk, nst, dense_s2_opt, sc);
    }

    return selected_config;
}

// Custom PPU 1.5 launches reuse the dense arguments and own their profiling range.
template <typename Launch = std::nullptr_t>
static void launch_a8w8_per_channel_nt(const torch::Tensor& lhs, const torch::Tensor& lhs_scales,
                                       const torch::Tensor& rhs, const torch::Tensor& rhs_scales,
                                       const torch::Tensor& out, int m, int n, int k,
                                       const WorkConfigTuple& selected_config, Launch launch = nullptr,
                                       bool allow_dense_opt = false, bool allow_prefetch = false) {
    auto [num_sms_new, block_m, block_n, block_k, warp_m, warp_n, warp_k, num_stages, dense_s2_opt, smem_config] = selected_config;
    if (allow_dense_opt && dense_s2_opt && num_stages == 2 && block_k == 128 && warp_k == block_k &&
        apply_fp8_s2_two_rows(m, n, k, num_sms_new, block_m, block_n, warp_m, warp_n)) {
        smem_config = deep_gemm_int8::get_smem_config(num_stages, k, block_m, block_n, block_k, 1);
    }
    const bool wide_tile = allow_dense_opt && !dense_s2_opt && block_m == 128 && block_n == 256 &&
        block_k == 128 && warp_m == 32 && warp_n == 64 && warp_k == block_k && num_stages == 4;
    const bool rotate = wide_tile && prefer_tall_fp8_tile(m, n, k, num_sms_new);
    const bool three_panels = rotate && prefer_fp8_three_panels(m, n, k, num_sms_new);
    const bool tall_tile = rotate && !three_panels;
    if (tall_tile) {
        std::swap(block_m, block_n);
        std::swap(warp_m, warp_n);
    }
    int compact_m = wide_tile ? compact_fp8_block_m(m, n, k, num_sms_new, block_m, block_n) : 0;
    const auto [trim_m, trim_n] = tall_tile && !compact_m ?
        trim_tall_fp8_tile(m, n, num_sms_new) : std::pair{0, 0};
    // The two 48 x 48 warp rewrites exceed the promoted accumulator budget.
    const bool promoted = wide_tile && use_dense_fp8_promotion(k);
    const bool two_row_fit = wide_tile && !promoted && !compact_m && !trim_m &&
        prefer_fp8_two_row_fit(m, n, k, num_sms_new, block_m, block_n);
    const bool compact_three_rows = wide_tile && !tall_tile && !two_row_fit &&
        prefer_fp8_compact_three_rows(m, n, k, num_sms_new);
    if (compact_three_rows)
        compact_m = 160;
    if (two_row_fit) {
        // BM + BN stays at 384, preserving the 192 KiB shared memory allocation.
        block_m = 240;
        block_n = 144;
        warp_m = warp_n = 48;
    } else if (compact_m) {
        block_m = compact_m;
        block_n = block_m == 96 ? 320 : (block_m == 160 ? 192 : 160);
        warp_m = block_m == 192 ? 64 : 32;
        warp_n = block_m == 192 ? 32 : 64;
    } else if (trim_m) {
        block_m = trim_m;
        block_n = trim_n;
        warp_m = 32;
        warp_n = trim_n == 128 ? 64 : 48;
    }
    if (compact_m || trim_m) {
        if (!promoted && prefer_two_row_fp8_square(m, n, num_sms_new, block_m, block_n)) {
            block_n = block_m;
            warp_m = warp_n = 48;
        }
        smem_config = deep_gemm_int8::get_smem_config(num_stages, k, block_m, block_n, block_k, 1);
    }
    auto SMSIZE = std::get<0>(smem_config);
    // std::cout << "num_sms_new is " << num_sms_new << " block_m is " << block_m << " block_n is " << block_n << "
    // block_k is " << block_k << std::endl; std::cout << " warp_m is " << warp_m << " warp_n is " << warp_n << "
    // num_stages is " << num_stages << " SMSIZE is " << SMSIZE << std::endl;
    constexpr int kNumGroups = 1;
    using StrideA = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using StrideB = cute::Stride<int64_t, cute::Int<1>, int64_t>;

    static constexpr bool kEnableMultistageOnN = false;
    auto stride_A = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
    auto stride_B = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1));
    auto stride_D = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, n, 1));

    int* grouped_layout = nullptr;
    int* block_m_info = nullptr;
    int* layout_info = grouped_layout;

    static constexpr GemmType kGemmType = GemmType::Normal;

    float* scales_a_ptr = lhs_scales.data_ptr<float>();
    float* scales_b_ptr = rhs_scales.data_ptr<float>();
    cutlass::KernelHardwareInfo hw_info;
    hw_info.device_id = 0;
    hw_info.cu_count = num_sms_new;
    dim3 const block = (block_m / warp_m) * (block_n / warp_n) * (block_k / warp_k) * 32;
    dim3 grid = get_grid_shape(hw_info.cu_count);
    torch::Dtype dtype = lhs.dtype().toScalarType();

    const void* converted_input_a = nullptr;
    const void* converted_input_b = nullptr;
    cutlass::bfloat16_t* converted_output = reinterpret_cast<cutlass::bfloat16_t*>(out.data_ptr<at::BFloat16>());
    std::string type_info;
    std::string kernel_name;
    std::string profile_type;

    if (dtype == torch::kInt8) {
        converted_input_a = lhs.data_ptr<int8_t>();
        converted_input_b = rhs.data_ptr<int8_t>();
        type_info = "int8_t";
        kernel_name = "ppu0010_int8_deep_gemm";
        profile_type = "int8";
    } else {
        converted_input_a = reinterpret_cast<const void*>(lhs.data_ptr<at::Float8_e4m3fn>());
        converted_input_b = reinterpret_cast<const void*>(rhs.data_ptr<at::Float8_e4m3fn>());
        type_info = "cutlass::float_e4m3_t";
        kernel_name = "ppu0015_fp8_deep_gemm";
        profile_type = "fp8";
    }

    if (is_ppu1v5_device()) {
        // Dense-specific JIT cache key (distinct from MoE grouped kernels) to avoid cache collision.
        std::string dense_kernel_name = (dtype == torch::kInt8) ? "ppu0015_int8_dense_gemm" : "ppu0015_fp8_dense_gemm";
        const auto gemm_args = PPU0015_DenseINT8GemmCutlass3Runtime::GemmArguments{
            .mode = cutlass::gemm::GemmUniversalMode::kGemm,
            .problem_shape = {m, n, k, 1},
            .mainloopargs = {converted_input_a, stride_A, converted_input_b, stride_B, scales_a_ptr, scales_b_ptr},
            .epilogueargs =
                {
                    {1, 0},
                    nullptr,
                    stride_D,
                    converted_output,
                    stride_D,
                },
            .hw_info = hw_info,
            .scheduler = {(uint32_t)m, (uint32_t)n, (uint32_t)k, nullptr},
        };

        PPU0015_DenseINT8GemmCutlass3Runtime::GemmKernelParams params =
            PPU0015_DenseINT8GemmCutlass3Runtime::to_underlying_arguments_rtc(gemm_args, nullptr);

        auto args = PPU0015_DenseINT8GemmCutlass3Runtime::Args{
            .launch_info = {block_m, block_n, block_k, warp_m, warp_n, warp_k, dense_s2_opt, num_stages,
                            "Normal", dense_kernel_name, false},
            .launch_args = {grid, block, SMSIZE},
            .kernel_params = params,
            .type_info = type_info,
        };
        if constexpr (!std::is_same_v<Launch, std::nullptr_t>)
            return launch(args);

        // A fully resident grid has no subsequent wave to reuse B.
        const int64_t tiles = int64_t(ceil_div(m, block_m)) * ceil_div(n, block_n);
        args.group_m_tiles = wide_tile && !tall_tile &&
            ((tiles > num_sms_new && prefer_fp8_b_reuse(m, n, k)) || compact_m == 96 ||
             (!compact_m && prefer_fp8_three_rows(m, n, k, num_sms_new, block_m, block_n))) ? 16 : 0;
        if (three_panels)
            args.group_m_tiles = num_sms_new / 3;
        const bool prefetch_decode = dense_s2_opt && m <= 128 && m <= block_m && tiles > num_sms_new &&
            ((num_stages == 2 && prefer_fp8_s2_prefetch(n, k, block_n, warp_m, warp_n)) ||
             (num_stages == 3 && prefer_fp8_s3_prefetch(n, k, num_sms_new, block_m, block_n, warp_n)));
        const bool vector_panel = allow_dense_opt && dense_s2_opt &&
            prefer_fp8_panel_store(m, n, k, num_sms_new, block_m, block_n, num_stages);
        const bool prefetch_large = (num_stages == 3 || num_stages == 4) &&
            block_m >= 192 && block_n >= 192 && tiles > 2 * num_sms_new;
        args.prefetch_next = allow_dense_opt && warp_k == block_k && k % block_k == 0 &&
            k >= num_stages * block_k && n % 16 == 0 &&
            (vector_panel || (block_k == 128 && (prefetch_decode || prefetch_large)));
        if (args.group_m_tiles && tiles > 2LL * num_sms_new)
            args.prefetch_next = three_panels || prefer_fp8_panel_prefetch(m, k, num_sms_new, tiles, num_stages);
        if (args.group_m_tiles == 16 && args.prefetch_next) {
            if (prefer_fp8_streamed_groups(k, num_sms_new))
                args.group_m_tiles = num_sms_new / 3;
        } else if (wide_tile && !rotate && prefer_fp8_single_m_group(m, n, k, num_sms_new, tiles, num_stages)) {
            args.group_m_tiles = 16;
            args.prefetch_next = true;
        }
        if (compact_three_rows)
            args.prefetch_next = fp8_has_prefetch_waves(tiles, num_stages, num_sms_new);
        // Only the native mainloop accepts next-tile inputs.
        if (args.prefetch_next && PPU0015_DenseINT8GemmCutlass3Runtime::needs_fp8_promotion(args))
            args.prefetch_next = false;
        // Keep the two-stage vector epilogue to one warp row and at most
        // 64 accumulators per thread. Taller fragments spill on wide grids.
        // Three-stage prefetch benefits from wider stores on predicated N tails.
        const bool vector_decode = prefetch_decode && tiles <= 2LL * num_sms_new && warp_n == 32 &&
            ((num_stages == 2 && block_m == warp_m && warp_m <= 64) ||
             (num_stages == 3 && warp_m <= 112 && n % block_n != 0));
        const bool vector_square = block_m == 256 && block_n == 256 &&
            warp_m == 64 && warp_n == 64 && num_stages == 4;
        // DefaultEpilogueNoTsm also writes BF16 pairs. A one-element view offset
        // or an odd row stride requires scalar stores even on complete tiles.
        args.scalar_store = dtype == torch::kFloat8_e4m3fn &&
            ((reinterpret_cast<uintptr_t>(converted_output) & 3u) || (n & 1));
        args.vector_store = !args.scalar_store && args.prefetch_next && (vector_decode || vector_square || vector_panel) &&
            out.is_contiguous() && reinterpret_cast<uintptr_t>(converted_output) % 8 == 0;
        // Traverse N first if B fits, or if two waves of full B tiles and
        // the two A tiles they can span fit the same LLC reuse budget.
        constexpr int64_t reuse_budget = 32LL << 20;
        if (args.vector_store && !vector_panel && tiles > 8 * num_sms_new && n % block_n == 0 &&
            (int64_t(n) * k <= reuse_budget || 2LL * (num_sms_new * block_n + block_m) * k <= reuse_budget))
            args.group_m_tiles = 1;
        // Preserve automatic tile selection. Only split an underfilled last
        // wave, or prefetch when a full CTA has another tile to consume.
        if (allow_prefetch && vector_square && block_k == 128 && warp_k == block_k &&
            m >= 192 && k >= 512 && n % block_n == 0 && num_sms_new > 0 &&
            !PPU0015_DenseINT8GemmCutlass3Runtime::needs_fp8_promotion(args)) {
            const auto rem = tiles % num_sms_new;
            if (rem > 0 && rem * 2 <= num_sms_new)
                args.tail_factor = rem * 4 <= num_sms_new ? 4 : 2;
            // DenseTailKernel defaults to prefetch. Use one key and source for both entry paths.
            if (args.tail_factor || tiles > num_sms_new)
                args.prefetch_next = true;
        }

        const auto& runtime = compiler->build_cached<PPU0015_DenseINT8GemmCutlass3Runtime>(dense_kernel_name, args);
        const auto& kernel = runtime->kernel;
        int blocks_per_cu = 0;
        HGresult result = hgOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu, kernel, block.x, SMSIZE);
        args.launch_args.grid_dim.x *= blocks_per_cu;
        // Skip CTAs that would exhaust the dense scheduler on their first fetch.
        if (allow_dense_opt && m <= 16 && (num_stages == 2 || block_k == 4 * warp_k))
            args.launch_args.grid_dim.x = static_cast<unsigned>(std::min<int64_t>(args.launch_args.grid_dim.x, tiles));

        DgProfParam dg_prof_params;
        if (deep_gemm::profiling_enabled()) {
            dg_prof_params.set_params(kGemmType, false, profile_type, kNumGroups, m, n, k, 0, grouped_layout, current_stream());
        }
        {
            auto profiling_guard = deep_gemm::show_gemm_ut(dg_prof_params);
            PPU0015_DenseINT8GemmCutlass3Runtime::launch(runtime, args);
        }

        char* pEnv_params = std::getenv("show_log");
        if (pEnv_params && isdigit(*pEnv_params)) {
            int numRegs = 0, localSize = 0;
            hgFuncGetAttribute(&numRegs, HG_FUNC_ATTRIBUTE_NUM_REGS, kernel);
            hgFuncGetAttribute(&localSize, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel);

            printf("[DenseGemm_INT8:]\n");
            printf("group:%d, problem:[%d, %d, %d]\n", kNumGroups, m, n, k);
            printf("num_sms:%d, max_active_tb_num:%d, threadblock_count:%d\n", num_sms_new, blocks_per_cu,
                   args.launch_args.grid_dim.x);
            printf("ThreadblockShape[%d, %d, %d], WarpShape[%d, %d, %d], num_stages:%d\n", block_m, block_n, block_k,
                   warp_m, warp_n, warp_k, num_stages);
            printf("SMSIZE:%d, vreg:%d, stack:%d\n",int(SMSIZE), int(numRegs), int(localSize));
        }

    } else {
        const auto gemm_args = INT8GemmCutlass3Runtime::GemmArguments{
            .mode = cutlass::gemm::GemmUniversalMode::kGemm,
            .problem_shape = {m, n, k, 1},
            .mainloopargs = {converted_input_a, stride_A, converted_input_b, stride_B, scales_a_ptr, scales_b_ptr},
            .epilogueargs =
                {
                    {1, 0},
                    nullptr,
                    stride_D,
                    converted_output,
                    stride_D,
                },
            .hw_info = hw_info,
            .scheduler = {(uint32_t)m, grouped_layout},
            .signal = nullptr};

        INT8GemmCutlass3Runtime::GemmKernelParams params =
            INT8GemmCutlass3Runtime::to_underlying_arguments_rtc(gemm_args, nullptr);

        auto args = INT8GemmCutlass3Runtime::Args{
            .launch_info = {block_m, block_n, block_k, warp_m, warp_n, kNumGroups, num_stages, "Normal", "Default",
                            kernel_name, false},
            .launch_args = {grid, block, SMSIZE},
            .kernel_params = params,
            .type_info = type_info,
        };
        const auto& code = INT8GemmCutlass3Runtime::generate(args);
        const auto& runtime = compiler->build(kernel_name, code);
        const auto& kernel = runtime->kernel;
        int blocks_per_cu = 0;
        HGresult result = hgOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu, kernel, block.x, SMSIZE);
        args.launch_args.grid_dim.x *= blocks_per_cu;

        DgProfParam dg_prof_params;
        if (deep_gemm::profiling_enabled()) {
            dg_prof_params.set_params(kGemmType, false, profile_type, kNumGroups, m, n, k, 0, grouped_layout, current_stream());
        }
        {
            auto profiling_guard = deep_gemm::show_gemm_ut(dg_prof_params);
            INT8GemmCutlass3Runtime::launch(runtime, args);
        }

        char* pEnv_params = std::getenv("show_log");
        if (pEnv_params && isdigit(*pEnv_params)) {
            int numRegs = 0, localSize = 0;
            hgFuncGetAttribute(&numRegs, HG_FUNC_ATTRIBUTE_NUM_REGS, kernel);
            hgFuncGetAttribute(&localSize, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel);

            printf("[DenseGemm_INT8:]\n");
            printf("group:%d, problem:[%d, %d, %d]\n", kNumGroups, m, n, k);
            printf("num_sms:%d, max_active_tb_num:%d, threadblock_count:%d\n", num_sms_new, blocks_per_cu,
                   args.launch_args.grid_dim.x);
            printf("ThreadblockShape[%d, %d, %d], WarpShape[%d, %d, %d], num_stages:%d\n", block_m, block_n, block_k,
                   warp_m, warp_n, block_k, num_stages);
            printf("SMSIZE:%d, vreg:%d, stack:%d\n",int(SMSIZE), int(numRegs), int(localSize));
        }

    }
}

static void gemm_a8w8_per_channel_nt(const torch::Tensor& lhs, const torch::Tensor& lhs_scales,
                                     const torch::Tensor& rhs, const torch::Tensor& rhs_scales,
                                     const torch::Tensor& out, const int& m, const int& n, const int& k,
                                     std::optional<ConfigTuple> configs = std::nullopt,
                                     bool has_c = false) {
    TORCH_CHECK(rhs_scales.is_contiguous(), "rhs_scales must be contiguous");
    if (m == 0) {
        return;
    }
    int num_sms = get_num_sms();

    // Explicit configs take precedence over the runtime LUT. A matching
    // runtime LUT retains the original launch, even for the same tile.
    const bool allow_prefetch = is_ppu1v5_device() && !has_c &&
        lhs.scalar_type() == torch::kFloat8_e4m3fn &&
        (configs.has_value() || !deep_gemm_lut::get_runtime_config(
            m, n, k, 1, GemmType::Normal, deep_gemm_lut::RuntimeLutKind::FP8Channelwise).has_value());
    const bool plain_fp8 = allow_prefetch && !configs.has_value();
    const bool default_dense = plain_fp8 && num_sms == device_runtime->get_prop()->multiProcessorCount &&
        !deep_gemm_adaptive::int8_adaptive_override().has_value();
    // The narrow grid uses four K groups on both backends.
    if (default_dense && m <= 16 && !use_dense_fp8_promotion(k)) {
        int warp_k = 0;
        const auto split = deep_gemm_int8::fp8_dense_narrow_k(m, n, k, num_sms, warp_k);
        // CUTLASS3 uses packed scales and a pairwise BF16 store.
        if (split && lhs_scales.stride(0) == 1 && rhs_scales.stride(0) == 1 &&
            lhs.stride(0) == k && rhs.stride(0) == k && out.stride(0) == n &&
            ((reinterpret_cast<uintptr_t>(lhs.data_ptr()) | reinterpret_cast<uintptr_t>(rhs.data_ptr())) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(out.data_ptr()) & 3u) == 0) {
            const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = *split;
            auto cfg = deep_gemm_fp8_cf::make_fp8_cute_free_config(
                bm, bn, bk, wm, wn, stages, m, n, k, 1, num_sms, num_sms, true, bk / warp_k);
            if (cfg && try_launch_fp8_cute_free<false>(
                    lhs, lhs_scales, rhs, rhs_scales, out, m, n, k, 1, num_sms, "", cfg))
                return;
            return launch_a8w8_per_channel_nt(lhs, lhs_scales, rhs, rhs_scales, out, m, n, k,
                WorkConfigTuple{sms, bm, bn, bk, wm, wn, warp_k, stages, true, smem}, nullptr, bn == 16);
        }
    }
    // Only restricted grids and explicit adaptive overrides use this selector above M128.
    if (plain_fp8 && m <= (default_dense ? 128 : 512) &&
        try_launch_fp8_cute_free<false>(lhs, lhs_scales, rhs, rhs_scales, out, m, n, k, 1, num_sms))
        return;

    const bool allow_dense_opt = default_dense && !deep_gemm_int8_lut::get_best_configs_from_lut(m, n, k, GemmType::Normal);
    const bool medium = default_dense && m > 128;
    auto launch_panel = [&](const auto& cfg) {
        return cfg && try_launch_fp8_cute_free<false>(
            lhs, lhs_scales, rhs, rhs_scales, out, m, n, k, 1, num_sms, "", cfg);
    };
    // Short K grids do not depend on the dense tile.
    if (medium && allow_dense_opt) {
        auto cfg = deep_gemm_fp8_cf::select_fp8_short_decode(m, n, k, num_sms);
        if (!cfg) cfg = deep_gemm_fp8_cf::select_fp8_short_grid(m, n, k, num_sms);
        if (launch_panel(cfg)) return;
    }
    const auto config = a8w8_config(lhs, m, n, k, num_sms, configs, !has_c);
    if (medium) {
        const auto cfg = deep_gemm_fp8_cf::select_fp8_dense_medium_config(
            m, n, k, num_sms, config, allow_dense_opt,
            (reinterpret_cast<uintptr_t>(out.data_ptr()) & 3u) || (out.stride(0) & 1));
        if (launch_panel(cfg)) return;
    }
    // Unlike CuTe-Free, the dense CUTLASS3 mainloop indexes scales with unit stride.
    const bool pack_scales = !lhs_scales.is_contiguous() && !is_compile_only();
    launch_a8w8_per_channel_nt(lhs, pack_scales ? lhs_scales.contiguous() : lhs_scales,
                               rhs, rhs_scales, out, m, n, k, config, nullptr, allow_dense_opt, allow_prefetch);
}

static void int8_gemm(const torch::Tensor& lhs, const torch::Tensor& lhs_scales, const torch::Tensor& rhs,
                      const torch::Tensor& rhs_scales, const torch::Tensor& out, const int& m, const int& n,
                      const int& k, std::optional<ConfigTuple> configs = std::nullopt,
                      bool has_c = false) {
    gemm_a8w8_per_channel_nt(lhs, lhs_scales, rhs, rhs_scales, out, m, n, k, configs, has_c);
}
} // namespace deep_gemm
