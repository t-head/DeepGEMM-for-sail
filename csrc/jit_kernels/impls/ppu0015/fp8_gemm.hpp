#pragma once

#include <torch/python.h>
#include <cstdint>
#include <hggc_fp8.h>
#include "cute/tensor.hpp"
#include "../../../jit/compiler.hpp"
#include "../../../jit/device_runtime.hpp"
#include "../../../jit/kernel_runtime.hpp"
#include "../../../utils/exception.hpp"
#include "../../../utils/format.hpp"
#include "../../../utils/math.hpp"
#include "../../../utils/utils.hpp"
#include "../../../utils/layout.hpp"
#include "../ppuxx_layout.hpp"
#include "../../../utils/layout_type_name.hpp"
#include "cute/arch/mma.hpp"
#include "../../heuristics/ppu0015/common_fp8.hpp"
#include <deep_gemm/scheduler/scheduler_cutlass3.cuh>
#include <deep_gemm/common/gemm_occ_model.cuh>
#include "cutlass/gemm/gemm.h"
#include "util/include/cutlass/util/packed_stride.hpp"
#include "cutlass/detail/blockwise_scale_layout.hpp"
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/common/profiling_interface.cuh>
#include "../ppu0010/int8_gemm.hpp"

using namespace deep_gemm_fp8_common;
namespace deep_gemm {

struct Fp8KernelComponents {
    const char* extra_header = "";
    const char* scheduler = "DenseScheduler";
    const char* op = "GemmKernel";
    bool allow_n_stage = true;
    const char* mainloop = "CollectiveMainloop";
    const char* epilogue = "DefaultEpilogueNoTsm";
};

template <bool ScaleAKMajor>
class PPU0015_FP8GemmRuntimeT final : public LaunchRuntime<PPU0015_FP8GemmRuntimeT<ScaleAKMajor>> {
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
                               info.kernel_name, args.launch_args.smem_size, ScaleAKMajor);
    }

    // Native defaults; derived runtimes supply their own kernel and mainloop.
    struct SourceConfig {
        std::string header = "deep_gemm/impls/ppu0015_fp8_gemm.cuh";
        std::string kernel = "DeepGemmUniversal", kernel_arguments, declarations;
        std::string mainloop = "NativeCollectiveMainloop";
        std::string min_blocks = "GemmOcc::kMinBlocksPerMultiprocessor";
        std::string n_expand = "KernelAiuMultistageOnN::N_EXPAND";
        std::string scale_n = "cute::Int<128>";
        bool enable_n_stage = true;
    };

    static std::string generate_impl(const Args& args, const SourceConfig& source,
                                     const Fp8KernelComponents& components = {}) {
        // Query device hardware constants from the driver and inject into generated kernel (see gemm_occ_model.cuh).
        const PpuHwParams& hw = PpuHwParams::instance();
        return fmt::format(
            R"(
#include <{18}>
{27}#include <deep_gemm/common/gemm_occ_model.cuh>
namespace deep_gemm {{
using namespace cute;
using cutlass::KernelHardwareInfo;
{19}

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

using ScaleGranularityShape = cute::Shape<cute::_1,{24},cute::_128>;
using ScaleConfig         = decltype(cutlass::detail::ppu_trivial_blockwise_scale_config<ScaleGranularityShape, {28}, true>(ScaleGranularityShape{{}}));
using LayoutSFA           = decltype(ScaleConfig::deduce_layoutSFA());                     // Layout type for SFA matrix operand
using LayoutSFB           = decltype(ScaleConfig::deduce_layoutSFB());
static constexpr bool kUseNStageKernel = {25} && SHAPE_K <= 512 && (SHAPE_N % (BLOCK_N * {26}) == 0)
                                          && (BLOCK_K == 128) && (SHAPE_K % BLOCK_K == 0) && STAGES == 2;
constexpr int N_EXPAND = kUseNStageKernel ? {26} : 1;

using DenseScheduler = DeepGemmScheduler<
  kGemmType,
  SHAPE_N,
  SHAPE_K,
  BLOCK_M,
  BLOCK_N * N_EXPAND,
  NUM_GROUPS,
  ceil_div((uint32_t)SHAPE_N, (uint32_t)(BLOCK_N * N_EXPAND)),
  2,
  EpilogueType::Default
>;
using TileScheduler = {32};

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
using NativeCollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
  ArchTag, cutlass::arch::OpClassTensorOp,
  ElementA, cute::tuple<LayoutA, LayoutSFA>, AlignmentA,
  ElementB, cute::tuple<LayoutB, LayoutSFB>, AlignmentB,
  ElementAccumulator,  // ElementAccumulator
  Shape<Int<BLOCK_M>, Int<BLOCK_N>, Int<BLOCK_K>>,
  Shape<Int<WARP_M>, Int<WARP_N>, Int<BLOCK_K>>,
  Int<STAGES>,
  cutlass::gemm::KernelAiuMultistageWithBlockWiseScale
>::CollectiveOp;
using CollectiveMainloop = {22};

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
using CollectiveEpilogueNoTsm = {30};
static constexpr bool EpilogueWithTsm = false;
using CollectiveEpilogue = typename cutlass::platform::conditional<
    EpilogueWithTsm,
    CollectiveEpilogueWithTsm,
    CollectiveEpilogueNoTsm
>::type;

using GemmKernel = {20}<{21}
  Shape<int,int,int,int>,
  {29},
  CollectiveEpilogue,
  TileScheduler,
  kEnableSboOverlap,
  kUseNStageKernel
>;
static_assert(GemmKernel::SharedStorageSize == {17}, "FP8 shared storage size differs from host");
static_assert(sizeof(typename CollectiveEpilogue::Params) == {31}, "FP8 epilogue ABI differs from host");

// scale-A cp.async address keeps a 64-bit global address and a 32-bit shared
// address, for 3 VREGs; A/B use the AIU load path.
constexpr int kVregOverhead = 3;
using GemmOcc = GemmOccModel<BLOCK_M, BLOCK_N, BLOCK_K, WARP_M, WARP_N, BLOCK_K, GemmKernel::SharedStorageSize,
                            cute::sizeof_bits_v<ElementA>, cute::sizeof_bits_v<ElementB>,
                            cute::sizeof_bits_v<ElementCompute>,
                            kHwTsmPerCu, kHwMaxThreadsPerCta, kHwMaxWarpsPerCu, kHwTotalVregPerCu,
                            true, kVregOverhead>;

extern "C"
__launch_bounds__(GemmKernel::MaxThreadsPerBlock, {23})
__global__ void {12}(
  typename GemmKernel::Params params
) {{
  extern __shared__ char smem[];
  {33} op;
  op(params, smem);
}}
}}
)",
            cute::get<1>(args.kernel_params.problem_shape), cute::get<2>(args.kernel_params.problem_shape),
            args.launch_info.block_m, args.launch_info.block_n, args.launch_info.block_k, args.launch_info.num_groups,
            args.launch_info.warp_m, args.launch_info.warp_n, args.launch_info.num_stages, args.launch_info.gemm_type,
            args.launch_info.kernel_strategy, args.launch_info.enable_sbo_overlap, args.launch_info.kernel_name,
            hw.tsm_per_cu, hw.max_threads_per_cta, hw.max_warps_per_cu, hw.total_vreg_per_cu,
            args.launch_args.smem_size, source.header, source.declarations, source.kernel, source.kernel_arguments,
            source.mainloop, source.min_blocks, source.scale_n, source.enable_n_stage && components.allow_n_stage, source.n_expand,
            components.extra_header, ScaleAKMajor, components.mainloop, components.epilogue, sizeof(EpilogueArgs),
            components.scheduler, components.op);
    }

    static std::string generate_impl(const Args& args, const char* header,
                                     const char* kernel, const char* scale_n = "cute::_128",
                                     const Fp8KernelComponents& components = {}) {
        SourceConfig source;
        source.header = header;
        source.kernel = kernel;
        source.scale_n = scale_n;
        return generate_impl(args, source, components);
    }

    static std::string generate_impl(const Args& args) {
        SourceConfig source;
        // Standalone scale-layout correction, independent of communication.
        if (args.launch_info.gemm_type == "Normal" && args.launch_info.block_k == 512) {
            source.header = "deep_gemm/impls/ppu0015_fp8_blockwise_mainloop.cuh";
            source.mainloop = "typename cutlass::gemm::collective::RebindFp8SlabMma<NativeCollectiveMainloop>::type";
        }
        return generate_impl(args, source);
    }

    // BK512 binds a different header; its dependencies must enter this source's
    // cache key even when a native BK128/BK256 kernel was generated first.
    static std::string generate(const Args& args) {
        auto code = generate_impl(args);
        IncludeParser parser;
        auto source = fmt::format("// Includes' hash value: {}\n{}", parser.get_hash_value(code), code);
        if (get_env<int>("DG_JIT_DEBUG"))
            printf("Generated kernel code:\n%s\n", source.c_str());
        return source;
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.kernel_params));
    }
};

using ConfigTuple = std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>;

using PPU0015_FP8GemmRuntime = PPU0015_FP8GemmRuntimeT<false>;

template <typename Runtime = PPU0015_FP8GemmRuntime>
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

static ConfigTuple fp8_config(int m, int n, int k, int num_sms, const std::optional<ConfigTuple>& configs) {
    if (!configs) return deep_gemm_fp8_common::get_best_configs(m, n, k, 1, num_sms);
    auto [ns, bm, bn, bk, wm, wn, nst, _sc] = *configs;
    return std::make_tuple(ns, bm, bn, bk, wm, wn, nst, deep_gemm_fp8_common::get_smem_config(nst, k, bm, bn, bk));
}

template <bool ScaleAKMajor>
static torch::Tensor fp8_scale_a(const torch::Tensor& scales) {
    if constexpr (ScaleAKMajor) return scales;
    return get_mn_major_tma_aligned_tensor(scales);
}

// Distinct component sets need separate JIT include hashes but share the dense launch ABI.
template <class Components>
struct Fp8ChannelwiseRuntime final : LaunchRuntime<Fp8ChannelwiseRuntime<Components>> {
    using Native = PPU0015_DenseINT8GemmCutlass3Runtime;
    using Args = Native::Args;

    static auto compile_key(const Args& args) {
        return Native::compile_key(args);
    }

    static std::string generate_impl(const Args& args) {
        return Native::generate_impl<Components>(args);
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        Native::launch_impl(kernel, config, args);
    }
};

// Set dynamic shared-memory capacity before querying occupancy so >48 KiB
// kernels report valid residency on their first query.
static int query_max_active_blocks(const KernelHandle& kernel, unsigned block_threads, int smem_size) {
    int active = 0;
#if HGGCRT_VERSION >= 12080 and defined(DG_JIT_USE_RUNTIME_API)
    if (smem_size > 0)
        DG_HGGC_RUNTIME_CHECK(
            hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    const auto status = hggcOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, block_threads, smem_size);
#else
    if (smem_size > 0)
        DG_HGGC_DRIVER_CHECK(
            lazy_hgFuncSetAttribute(kernel, HG_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_size));
    const auto status = hgOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, block_threads, smem_size);
#endif
    return status == 0 ? active : 0;
}

template <typename Runtime>
static void launch_fp8(const typename Runtime::Args& args) {
    const auto& name = args.launch_info.kernel_name;
    const auto& runtime = compiler->build_cached<Runtime>(name, args);
    if (is_compile_only())
        return;
    const auto& launch = args.launch_args;
    const int active = query_max_active_blocks(runtime->kernel, launch.block_dim.x, launch.smem_size);
    TORCH_CHECK(active > 0, "Cannot size the FP8 GEMM grid");
    auto grid_args = args;
    grid_args.launch_args.grid_dim.x *= active;
    Runtime::launch(runtime, grid_args);
}

static void fp8_gemm(const torch::Tensor& lhs, const torch::Tensor& lhs_scales, const torch::Tensor& rhs,
                     const torch::Tensor& rhs_scales, const torch::Tensor& out, const int& m, const int& n,
                     const int& k, std::optional<ConfigTuple> configs = std::nullopt) {
    auto lhs_scales_aligned = get_mn_major_tma_aligned_tensor(lhs_scales);
    int num_sms = get_num_sms();

    const auto selected_config = fp8_config(m, n, k, num_sms, configs);
    auto [num_sms_new, block_m, block_n, block_k, warp_m, warp_n, num_stages, smem_config] = selected_config;
    auto SMSIZE = std::get<0>(smem_config);
    uint32_t kNumGroups = 1;

    dim3 const block = (block_m / warp_m) * (block_n / warp_n) * 32;
    dim3 grid = get_grid_shape(num_sms_new);
    const auto gemm_args = make_fp8_dense_gemm_args(lhs, lhs_scales_aligned, rhs, rhs_scales, out, m, n, k, num_sms_new);

    PPU0015_FP8GemmRuntime::GemmKernelParams params = PPU0015_FP8GemmRuntime::to_underlying_arguments_rtc(gemm_args, nullptr);

    auto args = PPU0015_FP8GemmRuntime::Args{.launch_info = {block_m, block_n, block_k, warp_m, warp_n, kNumGroups, num_stages,
                                                     "Normal", "Default", "ppu0015_fp8_deep_gemm", false},
                                     .launch_args = {grid, block, SMSIZE},
                                     .kernel_params = params};

    const auto& runtime = compiler->build_cached<PPU0015_FP8GemmRuntime>("ppu0015_fp8_deep_gemm", args);
    const auto& kernel = runtime->kernel;
    int blocks_per_cu = 0;
    HGresult result = hgOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu, kernel, block.x, SMSIZE);
    args.launch_args.grid_dim.x *= blocks_per_cu;
    DgProfParam dg_prof_params;
    if (deep_gemm::profiling_enabled()) {
        dg_prof_params.set_params(GemmType::Normal, false, std::string("fp8"), kNumGroups, m, n, k, 0, nullptr,
                                  current_stream());
    }
    {
        auto profiling_guard = deep_gemm::show_gemm_ut(dg_prof_params);
        PPU0015_FP8GemmRuntime::launch(runtime, args);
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
}
} // namespace deep_gemm
