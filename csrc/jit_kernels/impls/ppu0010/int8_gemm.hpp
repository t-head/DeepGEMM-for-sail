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

template <bool kIsBatched = false>
class PPU0015_DenseINT8GemmCutlass3RuntimeT final : public LaunchRuntime<PPU0015_DenseINT8GemmCutlass3RuntimeT<kIsBatched>> {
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

    using SelectedMainLoopArguments = std::conditional_t<kIsBatched,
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
        int block_m, block_n, block_k, warp_m, warp_n;
        int warp_k;           // WARP_K tile size for K-dim split (= block_k / WarpOnK). Used in WarpShape as Int<WARP_K>.
        bool dense_s2_opt;
        int num_stages;
        std::string gemm_type, kernel_strategy, kernel_name;
        bool enable_sbo_overlap;
        bool overlap_prologue = false;
        bool stream_k = false;
        bool scalar_epilogue = false;
    };

    struct GemmArguments {
        GemmUniversalMode mode;
        GemmProblemSize problem_shape;
        SelectedMainLoopArguments mainloopargs;
        EpilogueArgs epilogueargs;
        cutlass::KernelHardwareInfo hw_info;
        DenseGemmTileSchedulerArguments scheduler{};
        // Carried for API uniformity with bf16/fp8 GemmArguments and the grouped INT8 paths.
        // The dense path leaves it null; to_underlying_arguments_rtc ignores it (GemmKernelParams has no signal field).
        int32_t* signal{nullptr};
    };

    using CollectiveMainloopParams = SelectedMainLoopArguments;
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
        return !kIsBatched && dense_fp8_promotion_enabled() && args.type_info == "cutlass::float_e4m3_t" &&
               fp8_dense_needs_promotion(cute::get<2>(args.kernel_params.problem_shape));
    }

    // Keep this key in sync with the arguments formatted by generate_impl below.
    // N affects tile alignment; K selects long-dot FP8 promotion. M and pointers
    // remain runtime arguments. Hardware constants and include hashes are immutable.
    static auto compile_key(const Args& args) {
        const auto& info = args.launch_info;
        const bool is_aligned_n = cute::get<1>(args.kernel_params.problem_shape) % info.block_n == 0;
        return std::make_tuple(args.type_info, info.block_m, info.block_n, info.block_k,
                               info.warp_m, info.warp_n, info.warp_k, info.num_stages,
                               info.dense_s2_opt, info.overlap_prologue, info.stream_k,
                               info.scalar_epilogue, is_aligned_n, info.kernel_name, needs_fp8_promotion(args));
    }

    struct Components {
        static constexpr const char* extra_header = "";
        static constexpr const char* epilogue = "CollectiveEpilogue";
        static constexpr const char* mainloop = "CollectiveMainloop";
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
        const bool is_native_kernel = source.kernel == "cutlass::gemm::kernel::DenseGemmKernel";
        DG_HOST_ASSERT(is_native_kernel ||
                       (!args.launch_info.overlap_prologue && !args.launch_info.stream_k &&
                        !args.launch_info.scalar_epilogue));
        DG_HOST_ASSERT(!args.launch_info.stream_k || args.launch_info.overlap_prologue);
        const std::string kernel_flags_arg = is_native_kernel
            ? fmt::format(",\n    {},\n    {}",
                          args.launch_info.overlap_prologue ? "true" : "false",
                          args.launch_info.stream_k ? "true" : "false")
            : std::string();
        const std::string params_size_assert = (is_native_kernel && std::is_same_v<Kernel, Components>)
            ? fmt::format("\nstatic_assert(sizeof(GemmKernel::Params) == {}, \"host/device DenseGemmKernel Params size mismatch\");",
                          sizeof(GemmKernelParams))
            : std::string();
        const char* epilogue_alias = args.launch_info.scalar_epilogue
            ? "using CollectiveEpilogue = Bf16ScalarEpilogueNoTsm<CollectiveEpilogueBase>;"
            : "using CollectiveEpilogue = CollectiveEpilogueBase;";
        return fmt::format(R"(
#include <{15}>
{22}#include <deep_gemm/common/gemm_occ_model.cuh>
#include <deep_gemm/epilogue/bf16_scalar.cuh>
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
using CollectiveEpilogueBase = cutlass::epilogue::collective::DefaultEpilogueNoTsm<
    cutlass::detail::TagToStrideA_t<LayoutC>,
    cutlass::detail::TagToStrideA_t<LayoutC>,
    cutlass::epilogue::thread::LinearCombination<ElementC, 2, float, float, cutlass::epilogue::thread::ScaleType::Nothing>,
    cutlass::gemm::EpilogueDefault,
    IsAlignedN>;
{26}
static_assert(sizeof(typename CollectiveEpilogue::Params) == {25}, "Dense A8W8 epilogue ABI differs from host");

using TileScheduler = DenseGemmScheduler<BLOCK_M, BLOCK_N, 2, 0, {27}>;
using GemmKernel = {17}<{18}
    Shape<int,int,int,int>,
    {23},
    {24},
    TileScheduler{28}>;{29}

// scale-A/B cp.async addresses: each stream keeps a 64-bit global address and a
// 32-bit shared address, for 2 * 3 = 6 VREGs; A/B use the AIU load path.
constexpr int kVregOverhead = 6;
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
                           epilogue_alias, kIsBatched ? "true" : "false", kernel_flags_arg, params_size_assert);
    }

    template <class Kernel = Components>
    static std::string generate_impl(const Args& args) {
        SourceConfig source;
        // Standalone long-dot accuracy correction, independent of communication.
        if (std::is_same_v<Kernel, Components> && needs_fp8_promotion(args)) {
            DG_HOST_ASSERT(!args.launch_info.overlap_prologue && !args.launch_info.stream_k);
            source.header = "deep_gemm/impls/ppu0015_fp8_channelwise_mainloop.cuh";
            source.dispatch = "cutlass::gemm::Fp8ChannelwiseMainloop";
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

using PPU0015_DenseINT8GemmCutlass3Runtime = PPU0015_DenseINT8GemmCutlass3RuntimeT<false>;

class PPU0015_StreamKFixupRuntime final : public LaunchRuntime<PPU0015_StreamKFixupRuntime> {
public:
    struct Args {
        int block_m, block_n;
        bool is_batched;
        bool grid_stride;
        LaunchArgs launch_args;
        const float* partials;
        const float* scale_a;
        const float* scale_b;
        cutlass::bfloat16_t* out_d;
        uint32_t m, n, num_groups, num_ctas, split_k;
        int64_t stride_d_m, stride_d_b;
        int64_t stride_sa_m, stride_sa_b;
        int64_t stride_sb_n, stride_sb_b;
    };

    static auto compile_key(const Args& args) {
        return std::make_tuple(args.block_m, args.block_n, args.is_batched, args.grid_stride);
    }

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/ppu0015_int8_densegemm_cutlass3.cuh>
extern "C" __global__ __launch_bounds__(128)
void ppu0015_fp8_dense_streamk_fixup(
    const float* partials,
    const float* scale_a,
    const float* scale_b,
    cutlass::bfloat16_t* out_d,
    uint32_t M, uint32_t N,
    uint32_t num_groups, uint32_t num_ctas, uint32_t split_k,
    int64_t stride_d_m, int64_t stride_d_b,
    int64_t stride_sa_m, int64_t stride_sa_b,
    int64_t stride_sb_n, int64_t stride_sb_b) {{
    deep_gemm::streamk_fixup_device<{}, {}, {}, {}, 2u>(
        partials, scale_a, scale_b, out_d,
        M, N, num_groups, num_ctas, split_k,
        stride_d_m, stride_d_b, stride_sa_m, stride_sa_b, stride_sb_n, stride_sb_b);
}}
)", args.block_m, args.block_n, args.is_batched ? "true" : "false",
                           args.grid_stride ? "true" : "false");
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& configs, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(
            kernel, configs,
            args.partials, args.scale_a, args.scale_b, args.out_d,
            args.m, args.n, args.num_groups, args.num_ctas, args.split_k,
            args.stride_d_m, args.stride_d_b,
            args.stride_sa_m, args.stride_sa_b,
            args.stride_sb_n, args.stride_sb_b));
    }
};

// Enable cross-tile prologue/epilogue overlap only when at least one CTA executes multiple
// waves (bounded by hardware threads/SMEM capacity before JIT). Single-wave shapes stay on
// the zero-overhead baseline schedule so they pay no prologue-split or __ldg-scale latency.
inline bool should_enable_dense_overlap_prologue(
    int m, int n, int groups, int bm, int bn, int bk, int wk,
    int block_threads, int smem_size, int num_sms) {
    if (wk != bk || num_sms <= 0 || block_threads <= 0) return false;
    const auto& hw = PpuHwParams::instance();
    int max_ctas_per_cu = (hw.max_warps_per_cu * 32) / block_threads;
    if (smem_size > 0) {
        max_ctas_per_cu = std::min(max_ctas_per_cu, hw.tsm_per_cu / smem_size);
    }
    if (max_ctas_per_cu <= 0) return false;
    const int64_t total_tiles = int64_t(groups) * ceil_div(m, bm) * ceil_div(n, bn);
    return total_tiles > int64_t(num_sms) * max_ctas_per_cu;
}

// Returns (tail_tiles, split_k) if Tail-Only Split-K should run, else (0, 1).
inline std::pair<uint32_t, uint32_t> get_dense_tail_splitk(
    torch::Dtype dtype, int m, int n, int k, int groups,
    int bm, int bn, int bk, int wk, int num_stages, int smem_size, int num_sms) {
    if (!is_ppu1v5_device() || dtype != torch::kFloat8_e4m3fn || m < 192) return {0u, 1u};
    const int half_tsm = PpuHwParams::instance().tsm_per_cu / 2;
    if (wk != bk || smem_size <= half_tsm) return {0u, 1u};  // guarantees 1 CTA/CU and WarpOnK == 1
    if ((bm % 8) != 0 || (bn % 8) != 0 || k <= 0 || (k % bk) != 0 || num_sms <= 1) return {0u, 1u};
    const int k_tiles = k / bk;
    const int64_t total_tiles = int64_t(groups) * ceil_div(m, bm) * ceil_div(n, bn);
    if (total_tiles > INT32_MAX) return {0u, 1u};
    const int64_t full_waves = total_tiles / num_sms;
    const int64_t tail_tiles = total_tiles % num_sms;
    if (full_waves < 1 || tail_tiles < 1) return {0u, 1u};
    const uint32_t split_k = deep_gemm::tail_splitk_factor(
        uint32_t(tail_tiles), uint32_t(num_sms), uint32_t(k_tiles), uint32_t(num_stages));
    if (split_k < 2u) return {0u, 1u};
    const int saved_k_tiles = k_tiles - ceil_div(k_tiles, int(split_k));
    const int min_saved_k_tiles = (split_k == 2u) ? 32 : 20;
    if (saved_k_tiles < min_saved_k_tiles) return {0u, 1u};
    return {uint32_t(tail_tiles), split_k};
}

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

inline const HGCCCompiler& dense_fp8_wi_hgcc() {
    // Scope PPU 1.5 warp-interleaving scheduling flags and cache signature to multi-wave FP8 dense/Split-K.
    static const auto configured = [] {
        HGCCCompiler c;
        c.flags +=
            " -Xllvm -ppu-blksync-nb-schedule-boundary=true"
            " -Xllvm -ppu-adjust-tsm-valu-war=13"
            " -Xllvm -ppu-reassign-subregs=true"
            " -Xllvm -ppu-pref-fma-reuse=true"
            " -Xllvm -ppu-pref-mma-reuse=true";
        return c;
    }();
    return configured;
}

// Shared PPU 1.5 Cutlass3 dense/batched launcher (overlap prologue, Tail-Only Split-K, and fixup).
template <bool kIsBatched>
static void launch_dense_cutlass3_ppu1v5(
    const torch::Tensor& a, const torch::Tensor& sfa,
    const torch::Tensor& b, const torch::Tensor& sfb,
    const torch::Tensor& d,
    int groups, int m, int n, int k,
    int num_sms_new, int block_m, int block_n, int block_k,
    int warp_m, int warp_n, int warp_k, int num_stages,
    bool dense_s2_opt, int smem_size,
    bool has_explicit_configs, const std::string& expr = "",
    std::optional<std::pair<uint32_t, uint32_t>> precomputed_splitk = std::nullopt) {
    using Runtime = PPU0015_DenseINT8GemmCutlass3RuntimeT<kIsBatched>;
    using StrideA = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using StrideB = cute::Stride<int64_t, cute::Int<1>, int64_t>;

    const torch::Dtype dtype = a.dtype().toScalarType();
    const bool is_fp8 = (dtype == torch::kFloat8_e4m3fn);
    const void* ptr_a = is_fp8 ? reinterpret_cast<const void*>(a.data_ptr<at::Float8_e4m3fn>())
                               : reinterpret_cast<const void*>(a.data_ptr<int8_t>());
    const void* ptr_b = is_fp8 ? reinterpret_cast<const void*>(b.data_ptr<at::Float8_e4m3fn>())
                               : reinterpret_cast<const void*>(b.data_ptr<int8_t>());
    auto* ptr_d = reinterpret_cast<cutlass::bfloat16_t*>(d.data_ptr<at::BFloat16>());
    float* ptr_sa = sfa.data_ptr<float>();
    float* ptr_sb = sfb.data_ptr<float>();

    StrideA stride_A, stride_D;
    StrideB stride_B;
    if constexpr (kIsBatched) {
        stride_A = StrideA{a.stride(1), cute::Int<1>{}, a.stride(0)};
        stride_B = StrideB{b.stride(1), cute::Int<1>{}, b.stride(0)};
        stride_D = StrideA{d.stride(1), cute::Int<1>{}, d.stride(0)};
    } else {
        stride_A = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
        stride_B = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1));
        stride_D = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, n, 1));
    }

    cutlass::KernelHardwareInfo hw_info{0, num_sms_new};
    dim3 const block = (block_m / warp_m) * (block_n / warp_n) * (block_k / warp_k) * 32;
    dim3 grid = get_grid_shape(hw_info.cu_count);

    // Unified large-M gate: strictly isolate small/medium-M (M < 192), INT8, explicit configs,
    // and explicit DG_FP8_CHANNELWISE_PROMOTION=1 long-K promotion (Fp8ChannelwiseMainloop).
    const bool use_fp8_promotion =
        !kIsBatched && is_fp8 && dense_fp8_promotion_enabled() && fp8_dense_needs_promotion(k);
    const bool enable_large_m_opt = is_fp8 && !has_explicit_configs && (m >= 192) && !use_fp8_promotion;
    const auto [tail_tiles, split_k] = precomputed_splitk.has_value()
        ? *precomputed_splitk
        : (enable_large_m_opt
            ? get_dense_tail_splitk(dtype, m, n, k, groups, block_m, block_n, block_k, warp_k, num_stages, smem_size, num_sms_new)
            : std::pair<uint32_t, uint32_t>{0u, 1u});
    const bool use_stream_k = enable_large_m_opt && (split_k >= 2u);
    const bool use_overlap = enable_large_m_opt && (use_stream_k ||
        should_enable_dense_overlap_prologue(
            m, n, groups, block_m, block_n, block_k, warp_k, int(block.x), smem_size, num_sms_new));
    // Enable PPU 1.5 warp-interleaving flags only on multi-wave overlap / Tail-Only Split-K FP8
    // kernels (all single-wave ov:0 shapes stay on default compiler flags for 0-diff ISA).
    const bool use_wi = !kIsBatched && use_overlap &&
                        (block_m >= 128) && (block_n >= 128) && (block_k == 128) &&
                        (m >= 256) && (n >= 2048);
    // DefaultEpilogueNoTsm writes bf16x2 with first-element predication; fall back to per-element
    // scalar epilogue on odd N or non-4B-aligned output pointers/strides to prevent OOB writes.
    const int64_t stride_d_m = kIsBatched ? d.stride(1) : int64_t(n);
    const int64_t stride_d_g = kIsBatched ? d.stride(0) : int64_t(0);
    const bool use_scalar_epilogue =
        ((n & 1) != 0) ||
        ((reinterpret_cast<uintptr_t>(ptr_d) & 3u) != 0u) ||
        ((stride_d_m & 1) != 0) ||
        (kIsBatched && ((stride_d_g & 1) != 0));
    std::string kernel_name;
    if constexpr (kIsBatched) {
        DG_HOST_ASSERT(use_stream_k);
        kernel_name = "ppu0015_batch_fp8_dense_gemm_streamk";
    } else {
        kernel_name = !is_fp8 ? "ppu0015_int8_dense_gemm"
                              : (use_stream_k ? "ppu0015_fp8_dense_gemm_streamk" : "ppu0015_fp8_dense_gemm");
    }

    torch::Tensor streamk_partials;
    void* workspace_ptr = nullptr;
    if (use_stream_k) {
        const int64_t partial_elems = int64_t(tail_tiles * split_k) * int64_t(block_m) * int64_t(block_n);
        streamk_partials = torch::empty({partial_elems}, d.options().dtype(torch::kFloat32));
        workspace_ptr = streamk_partials.data_ptr();
    }

    typename Runtime::SelectedMainLoopArguments mainloop_args;
    if constexpr (kIsBatched) {
        mainloop_args = {{ptr_a, stride_A, ptr_b, stride_B, ptr_sa, ptr_sb},
                         {sfa.stride(1), sfa.stride(0)}, {sfb.stride(1), sfb.stride(0)}};
    } else {
        mainloop_args = {ptr_a, stride_A, ptr_b, stride_B, ptr_sa, ptr_sb};
    }

    const typename Runtime::GemmArguments gemm_args{
        .mode = cutlass::gemm::GemmUniversalMode::kGemm,
        .problem_shape = {m, n, k, groups},
        .mainloopargs = mainloop_args,
        .epilogueargs = {{1, 0}, nullptr, stride_D, ptr_d, stride_D},
        .hw_info = hw_info,
        .scheduler = {uint32_t(m), uint32_t(n), uint32_t(k), nullptr, uint32_t(groups)},
    };
    typename Runtime::Args args{
        .launch_info = {block_m, block_n, block_k, warp_m, warp_n, warp_k, dense_s2_opt, num_stages,
                        kIsBatched ? "Batched" : "Normal", "Default", kernel_name, false,
                        use_overlap, use_stream_k, use_scalar_epilogue},
        .launch_args = {grid, block, smem_size},
        .kernel_params = Runtime::to_underlying_arguments_rtc(gemm_args, workspace_ptr),
        .type_info = is_fp8 ? "cutlass::float_e4m3_t" : "int8_t",
    };

    const auto& runtime = ((use_wi || use_stream_k) && !get_env<int>("DG_JIT_USE_HGRTC", 0))
        ? dense_fp8_wi_hgcc().build_cached<Runtime>(kernel_name, args)
        : compiler->build_cached<Runtime>(kernel_name, args);
    const auto& kernel = runtime->kernel;
    if (smem_size > 0) {
#if HGGCRT_VERSION >= 12080 and defined(DG_JIT_USE_RUNTIME_API)
        DG_HGGC_RUNTIME_CHECK(hggcFuncSetAttribute(
            kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size));
#else
        DG_HGGC_DRIVER_CHECK(lazy_hgFuncSetAttribute(
            kernel, HG_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_size));
#endif
    }
    int blocks_per_cu = 0;
#if HGGCRT_VERSION >= 12080 and defined(DG_JIT_USE_RUNTIME_API)
    DG_HGGC_RUNTIME_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_cu, kernel, block.x, smem_size));
#else
    DG_HGGC_DRIVER_CHECK(hgOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_cu, kernel, block.x, smem_size));
#endif
    DG_HOST_ASSERT(blocks_per_cu >= 1);
    std::optional<PPU0015_StreamKFixupRuntime::Args> fix_args;
    std::shared_ptr<KernelRuntime> fix_rt;
    uint32_t fixup_grid = 0u;
    if (use_stream_k) {
        const uint32_t total_fixup_chunks = tail_tiles * uint32_t(block_m / 8);
        const int phys_sms = device_runtime->get_prop()->multiProcessorCount;
        const bool fixup_grid_stride =
            (num_sms_new < phys_sms) && (total_fixup_chunks > static_cast<uint32_t>(num_sms_new));
        fixup_grid = fixup_grid_stride ? static_cast<uint32_t>(num_sms_new) : total_fixup_chunks;
        fix_args.emplace(PPU0015_StreamKFixupRuntime::Args{
            block_m, block_n, kIsBatched, fixup_grid_stride,
            {dim3(fixup_grid), dim3(128), 0},
            streamk_partials.data_ptr<float>(), ptr_sa, ptr_sb, ptr_d,
            uint32_t(m), uint32_t(n), uint32_t(groups), uint32_t(num_sms_new), split_k,
            stride_d_m, stride_d_g,
            kIsBatched ? sfa.stride(1) : int64_t(1), kIsBatched ? sfa.stride(0) : int64_t(0),
            kIsBatched ? sfb.stride(1) : int64_t(1), kIsBatched ? sfb.stride(0) : int64_t(0)});
        fix_rt = compiler->build_cached<PPU0015_StreamKFixupRuntime>("ppu0015_fp8_dense_streamk_fixup", *fix_args);
    } else {
        args.launch_args.grid_dim.x *= blocks_per_cu;
    }

    DgProfParam dg_prof_params;
    if (deep_gemm::profiling_enabled()) {
        dg_prof_params.set_params(kIsBatched ? GemmType::Batched : GemmType::Normal, false,
                                  is_fp8 ? "fp8" : "int8", uint32_t(groups), m, n, k, 0, nullptr, current_stream());
        if (is_fp8) dg_prof_params.add_params("quant_type", "channel");
        if constexpr (kIsBatched) dg_prof_params.add_params("expr", expr);
    }
    {
        auto profiling_guard = deep_gemm::show_gemm_ut(dg_prof_params);
        Runtime::launch(runtime, args);
        if (use_stream_k) PPU0015_StreamKFixupRuntime::launch(fix_rt, *fix_args);
    }

    char* pEnv_params = std::getenv("show_log");
    if (pEnv_params && isdigit(*pEnv_params)) {
        int numRegs = 0, localSize = 0;
        hgFuncGetAttribute(&numRegs, HG_FUNC_ATTRIBUTE_NUM_REGS, kernel);
        hgFuncGetAttribute(&localSize, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel);
        printf(kIsBatched ? "[BatchDenseGemm_INT8:]\n" : "[DenseGemm_INT8:]\n");
        printf("group:%d, problem:[%d, %d, %d]\n", groups, m, n, k);
        printf("num_sms:%d, max_active_tb_num:%d, threadblock_count:%d\n",
               num_sms_new, blocks_per_cu, args.launch_args.grid_dim.x);
        printf("ThreadblockShape[%d, %d, %d], WarpShape[%d, %d, %d], num_stages:%d, s2:%d, ov:%d, streamk:%d\n",
               block_m, block_n, block_k, warp_m, warp_n, warp_k, num_stages,
               int(dense_s2_opt), int(use_overlap), int(use_stream_k));
        printf("SMSIZE:%d, vreg:%d, stack:%d, fixup_grid:%u\n", smem_size, numRegs, localSize, fixup_grid);
    }
}

// 8-element public boundary ConfigTuple (matches Python/vLLM stable contract).
using ConfigTuple = std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>;
// 10-element internal working config: adds warp_k and dense_s2_opt (never exposed via pybind).
using WorkConfigTuple = std::tuple<int, int, int, int, int, int, int, int, bool, std::tuple<int, int, int>>;

static WorkConfigTuple a8w8_config(const torch::Tensor& lhs, int m, int n, int k, int num_sms,
                                    const std::optional<ConfigTuple>& configs) {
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
        auto base_config = deep_gemm_int8::get_best_configs(
            m, n, k, 1, num_sms, GemmType::Normal, 256, lut_kind, &from_runtime_lut);
        bool promotion_tile_adjusted = false;
        if (dense_fp8_promotion_enabled() && lhs.scalar_type() == at::ScalarType::Float8_e4m3fn &&
            is_ppu1v5_device() && !from_runtime_lut) {
            const auto adjusted = constrain_fp8_promotion_config(base_config, k, m, n);
            promotion_tile_adjusted = adjusted != base_config;
            base_config = adjusted;
        }
        auto [ns, bm, bn, bk, wm, wn, nst, sc] = base_config;
        int warp_k = bk;  // default: WarpOnK=1
        bool dense_s2_opt = false;
        if (!from_runtime_lut && !promotion_tile_adjusted && is_ppu1v5_device() &&
            deep_gemm_adaptive::int8_adaptive_enabled(m, n, k)) {
            dense_s2_opt = true;
            // warp_k remains = block_k (WarpOnK=1 for INT8; adaptive warp_k TODO)
        }
        selected_config = std::make_tuple(ns, bm, bn, bk, wm, wn, warp_k, nst, dense_s2_opt, sc);
    }

    return selected_config;
}

// Custom PPU 1.5 launches reuse the dense arguments and own their profiling range.
template <typename Launch = std::nullptr_t>
static void launch_a8w8_per_channel_nt(const torch::Tensor& lhs, const torch::Tensor& lhs_scales,
                                       const torch::Tensor& rhs, const torch::Tensor& rhs_scales,
                                       const torch::Tensor& out, int m, int n, int k,
                                       const WorkConfigTuple& selected_config, Launch launch = nullptr) {
    auto [num_sms_new, block_m, block_n, block_k, warp_m, warp_n, warp_k, num_stages, dense_s2_opt, smem_config] = selected_config;
    auto SMSIZE = std::get<0>(smem_config);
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
    dim3 const block = (block_m / warp_m) * (block_n / warp_n) * 32;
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
            .launch_info = {block_m, block_n, block_k, warp_m, warp_n, warp_k, dense_s2_opt, num_stages, "Normal", "Default",
                            dense_kernel_name, false},
            .launch_args = {grid, block, SMSIZE},
            .kernel_params = params,
            .type_info = type_info,
        };
        if constexpr (!std::is_same_v<Launch, std::nullptr_t>)
            return launch(args);

        const auto& runtime = compiler->build_cached<PPU0015_DenseINT8GemmCutlass3Runtime>(dense_kernel_name, args);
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
                   warp_m, warp_n, block_k, num_stages);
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

    if (is_ppu1v5_device() && !configs.has_value() && !has_c &&
        lhs.scalar_type() == torch::kFloat8_e4m3fn &&
        !deep_gemm_lut::get_runtime_config(
            m, n, k, 1, GemmType::Normal, deep_gemm_lut::RuntimeLutKind::FP8Channelwise).has_value() &&
        try_launch_fp8_cute_free<false>(lhs, lhs_scales, rhs, rhs_scales, out, m, n, k, 1, num_sms)) {
        return;
    }

    // Cutlass3 dense kernels index lhs_scales contiguously along M (stride 1).
    TORCH_CHECK(lhs_scales.is_contiguous(), "lhs_scales must be contiguous");

    if (is_ppu1v5_device()) {
        WorkConfigTuple selected_config;
        std::optional<std::pair<uint32_t, uint32_t>> promoted_splitk;
        if (configs.has_value()) {
            selected_config = a8w8_config(lhs, m, n, k, num_sms, configs);
        } else {
            const auto lut_kind = deep_gemm_int8::get_a8w8_lut_kind(lhs.scalar_type());
            bool from_runtime_lut = false;
            auto base_config = deep_gemm_int8::get_best_configs(
                m, n, k, 1, num_sms, GemmType::Normal, 256, lut_kind, &from_runtime_lut);
            const bool use_fp8_promotion =
                dense_fp8_promotion_enabled() && lhs.scalar_type() == at::ScalarType::Float8_e4m3fn &&
                fp8_dense_needs_promotion(k);
            bool promotion_tile_adjusted = false;
            if (use_fp8_promotion && !from_runtime_lut) {
                const auto adjusted = constrain_fp8_promotion_config(base_config, k, m, n);
                promotion_tile_adjusted = adjusted != base_config;
                base_config = adjusted;
            }
            auto [ns, bm, bn, bk, wm, wn, nst, sc] = base_config;
            int warp_k = bk;
            bool dense_s2_opt = false;
            bool from_fp8_ext_lut = false;
            if (!from_runtime_lut && !use_fp8_promotion) {
                if (lhs.scalar_type() == torch::kFloat8_e4m3fn && num_sms == 39) {
                    if (auto ext = deep_gemm_int8_lut::get_best_fp8_dense_ext_from_lut(m, n, k)) {
                        std::tie(bm, bn, bk, wm, wn, nst, dense_s2_opt) = *ext;
                        warp_k = bk;
                        ns = num_sms;
                        sc = deep_gemm_int8::get_smem_config(nst, k, bm, bn, bk, 1);
                        from_fp8_ext_lut = true;
                    }
                }
                if (!from_fp8_ext_lut && deep_gemm_adaptive::int8_adaptive_enabled(m, n, k)) {
                    dense_s2_opt = true;
                }
                // Analytical Tail-Split-K promotion for compute-bound FP8 shapes: promote BM < 256
                // to 256x256x128 S=4 + Tail-Split-K when its effective M-row makespan stays within
                // 256x256's ~15% Tensor Core efficiency advantage over smaller-BM tiles (avoiding
                // heavily padded low-split promotions).
                if (!from_fp8_ext_lut && lhs.scalar_type() == torch::kFloat8_e4m3fn &&
                    m >= 512 && n >= 2048 && k >= 4096 && (k % 128) == 0 &&
                    bn == 256 && bm < 256 && ns > 1) {
                    const auto sc_256 = deep_gemm_int8::get_smem_config(4, k, 256, 256, 128, 1);
                    const int smem_256 = std::get<0>(sc_256);
                    if (smem_256 <= PpuHwParams::instance().tsm_per_cu) {
                        const auto splitk_256 = get_dense_tail_splitk(
                            torch::kFloat8_e4m3fn, m, n, k, 1, 256, 256, 128, 128, 4, smem_256, ns);
                        const uint32_t split_256 = splitk_256.second;
                        if (split_256 >= 3u) {
                            const int waves_cur = ceil_div(ceil_div(m, bm) * ceil_div(n, bn), ns);
                            const int full_256 = (ceil_div(m, 256) * ceil_div(n, 256)) / ns;
                            const int eff_m_cur = waves_cur * bm;
                            const int eff_m_256 = full_256 * 256 + ceil_div(256, int(split_256));
                            if (eff_m_256 * 20 <= eff_m_cur * 23) {
                                bm = 256; bn = 256; bk = 128; wm = 64; wn = 64; warp_k = 128;
                                nst = 4; dense_s2_opt = false; sc = sc_256;
                                promoted_splitk = splitk_256;
                            }
                        }
                    }
                }
            } else if (!from_runtime_lut && !promotion_tile_adjusted &&
                       deep_gemm_adaptive::int8_adaptive_enabled(m, n, k)) {
                dense_s2_opt = true;
            }
            selected_config = std::make_tuple(ns, bm, bn, bk, wm, wn, warp_k, nst, dense_s2_opt, sc);
        }
        auto [num_sms_new, block_m, block_n, block_k, warp_m, warp_n, warp_k, num_stages, dense_s2_opt, smem_config] = selected_config;
        launch_dense_cutlass3_ppu1v5<false>(
            lhs, lhs_scales, rhs, rhs_scales, out, 1, m, n, k,
            num_sms_new, block_m, block_n, block_k, warp_m, warp_n, warp_k,
            num_stages, dense_s2_opt, int(std::get<0>(smem_config)), configs.has_value(), "", promoted_splitk);
        return;
    }

    const auto config = a8w8_config(lhs, m, n, k, num_sms, configs);
    launch_a8w8_per_channel_nt(lhs, lhs_scales, rhs, rhs_scales, out, m, n, k, config);
}

static void int8_gemm(const torch::Tensor& lhs, const torch::Tensor& lhs_scales, const torch::Tensor& rhs,
                      const torch::Tensor& rhs_scales, const torch::Tensor& out, const int& m, const int& n,
                      const int& k, std::optional<ConfigTuple> configs = std::nullopt,
                      bool has_c = false) {
    gemm_a8w8_per_channel_nt(lhs, lhs_scales, rhs, rhs_scales, out, m, n, k, configs, has_c);
}
} // namespace deep_gemm
