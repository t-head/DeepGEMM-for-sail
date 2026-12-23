#pragma once

#include <torch/python.h>
#include <cstdint>
#include <cstring>
#include <new>
#include <cstddef>
#include <string>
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
#include "../../heuristics/ppu0015/common_fp4.hpp"
#include <deep_gemm/scheduler/scheduler_cutlass3.cuh>
#include "cutlass/gemm/gemm.h"
#include "util/include/cutlass/util/packed_stride.hpp"
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/common/profiling_interface.cuh>

using namespace deep_gemm_fp4_common;
namespace deep_gemm {

class PPU0015_FP4GemmRuntime final : public LaunchRuntime<PPU0015_FP4GemmRuntime> {
public:
    using GemmUniversalMode = cutlass::gemm::GemmUniversalMode;
    using GemmProblemSize = cute::tuple<int32_t, int32_t, int32_t, int32_t>;

    struct LaunchInfo {
        int block_m, block_n, block_k, warp_m, warp_n, num_groups, num_stages;
        int n, k;
        std::string gemm_type, kernel_strategy, kernel_name;
        bool hasBias;
        int n_expand;
        bool enable_sbo_overlap;
        // Epilogue selection: "Default" or an activation + post-quant variant;
        // apply_swiglu_limit only matters for fused activation epilogues.
        std::string epilogue_type = "Default";
        bool apply_swiglu_limit = false;
        bool swizzle_b = false;
    };

    struct MainLoopArguments {
        cute::Shape<int, int, int> problem_shape;
        uint8_t* ptr_A;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_A;
        uint8_t* ptr_B;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_B;
        uint16_t* ptr_scale_A;
        cute::Stride<cute::Int<1>, int64_t, int64_t> stride_SFA;
        uint16_t* ptr_scale_B;
        cute::Stride<cute::Int<1>, int64_t, int64_t> stride_SFB;
    };

    // One host parameter layout per device-side CollectiveEpilogue selected by generate_impl.
    //
    //   device type                             condition                    Epilogue::Params
    //   CollectiveEpilogueWithTsm               hasBias || SHAPE_N % 2 != 0         96 B
    //   CollectiveEpilogueNoTsm                 fast path                          136 B
    //   CollectiveEpilogueSiluAndMulPostQuant   fused, derives from NoTsm          152 B

    // hasBias || SHAPE_N % 2 != 0 -> CollectiveEpilogueWithTsm
    struct EpilogueArgsWithTsm {
        struct {
            float alpha = 1.0f;
            float beta = 0.0f;
            float const* alpha_ptr = nullptr;
            float const* beta_ptr = nullptr;
            char _pad[8] = {};  // EmptyArguments(1B) + 7B padding = 32B total
        } thread;
        float const* ptr_C = nullptr;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_C;
        cutlass::bfloat16_t* ptr_D = nullptr;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_D;
        float const* ptr_Bias = nullptr;  // null when hasBias == false
        cute::Stride<cute::Int<0>, cute::Int<1>, int64_t> stride_Bias;
    };

    // fast path -> CollectiveEpilogueNoTsm
    struct EpilogueArgsNoTsm {
        struct {
            float alpha = 1.0f;
            float beta = 0.0f;
            float const* alpha_ptr = nullptr;
            float const* beta_ptr = nullptr;
            float const* const* alpha_ptr_array = nullptr;
            float const* const* beta_ptr_array = nullptr;
            // SUPPORT_FP8_SCALING fields (48B)
            float scale_a = 1.0f;
            float scale_b = 1.0f;
            float scale_c = 1.0f;
            float scale_d = 1.0f;
            float const* scale_a_ptr = nullptr;
            float const* scale_b_ptr = nullptr;
            float const* scale_c_ptr = nullptr;
            float const* scale_d_ptr = nullptr;
        } thread;  // 88 bytes
        float const* ptr_C = nullptr;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_C;
        cutlass::bfloat16_t* ptr_D = nullptr;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_D;
    };

    // fused -> CollectiveEpilogueSiluAndMulPostQuant, whose Arguments derives from the NoTsm ones
    // and appends ptr_SFD / shape_m / swiglu_limit.
    struct EpilogueArgsSiluAndMulPostQuant {
        struct {
            float alpha = 1.0f;
            float beta = 0.0f;
            float const* alpha_ptr = nullptr;
            float const* beta_ptr = nullptr;
            float const* const* alpha_ptr_array = nullptr;
            float const* const* beta_ptr_array = nullptr;
            // SUPPORT_FP8_SCALING fields (48B)
            float scale_a = 1.0f;
            float scale_b = 1.0f;
            float scale_c = 1.0f;
            float scale_d = 1.0f;
            float const* scale_a_ptr = nullptr;
            float const* scale_b_ptr = nullptr;
            float const* scale_c_ptr = nullptr;
            float const* scale_d_ptr = nullptr;
        } thread;  // 88 bytes
        float const* ptr_C = nullptr;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_C;
        uint8_t* ptr_D = nullptr;  // EpilogueTraits<SiluAndMulPostQuantFp4>::ElementD
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_D;
        uint16_t* ptr_SFD = nullptr;
        uint32_t shape_m = 0;
        float swiglu_limit = 0.0f;
    };

    // Pin the three layouts above. The device-side sizes were read back from hgcc on the generated
    // kernel; the fused one is expressed relative to NoTsm because its Arguments literally derives
    // from them and appends three fields.
    static_assert(sizeof(EpilogueArgsWithTsm) == 96, "WithTsm epilogue params layout changed");
    static_assert(sizeof(EpilogueArgsNoTsm) == 136, "NoTsm epilogue params layout changed");
    static_assert(sizeof(EpilogueArgsSiluAndMulPostQuant) ==
                      sizeof(EpilogueArgsNoTsm) + sizeof(uint16_t*) + sizeof(uint32_t) + sizeof(float),
                  "fused epilogue params must be the NoTsm layout plus ptr_SFD/shape_m/swiglu_limit");

    template <typename EpilogueArgsT, typename MainloopArgsT = MainLoopArguments,
              typename SchedulerArgsT = TileSchedulerArguments>
    struct GemmKernelParamsT {
        GemmUniversalMode mode;
        GemmProblemSize problem_shape;
        MainloopArgsT collective_mainloop_params;
        EpilogueArgsT collective_epilogue_params;
        cutlass::KernelHardwareInfo hw_info;
        SchedulerArgsT scheduler;
        void* workspace{nullptr};
        int32_t* signal{nullptr};
        // actlize_v1.0.0 sets SAIL_SYNC_IN_CE=1 (accutlass.hpp), which appends this field to the
        // N_EXPAND == 1 specialization of DeepGemmUniversal::Params. Never read here, but must stay:
        // the driver copies sizeof(device Params) bytes out of this struct.
        int32_t* ptr_sync_ce{nullptr};
    };

    using WithTsmParams = GemmKernelParamsT<EpilogueArgsWithTsm>;
    using NoTsmParams = GemmKernelParamsT<EpilogueArgsNoTsm>;
    using FusedParams = GemmKernelParamsT<EpilogueArgsSiluAndMulPostQuant>;
    static_assert(sizeof(WithTsmParams) == 280 && sizeof(NoTsmParams) == 320 && sizeof(FusedParams) == 336);
    static_assert(offsetof(WithTsmParams, collective_epilogue_params) == 136 &&
                  offsetof(NoTsmParams, collective_epilogue_params) == 136 &&
                  offsetof(FusedParams, collective_epilogue_params) == 136);
    static_assert(offsetof(WithTsmParams, scheduler) == 240 && offsetof(NoTsmParams, scheduler) == 280 &&
                  offsetof(FusedParams, scheduler) == 296);

    // Assignment cannot start a non-trivially default-constructed union member's lifetime.
    // Construct in-place and use the pointer returned by placement new.
    union KernelParams {
        GemmKernelParamsT<EpilogueArgsWithTsm> with_tsm;
        GemmKernelParamsT<EpilogueArgsNoTsm> no_tsm;
        GemmKernelParamsT<EpilogueArgsSiluAndMulPostQuant> silu_and_mul_post_quant;

        auto& init_with_tsm() {
            return *::new (static_cast<void*>(&with_tsm)) decltype(with_tsm){};
        }
        auto& init_no_tsm() {
            return *::new (static_cast<void*>(&no_tsm)) decltype(no_tsm){};
        }
        auto& init_silu_and_mul_post_quant() {
            return *::new (static_cast<void*>(&silu_and_mul_post_quant)) decltype(silu_and_mul_post_quant){};
        }
    };

    // fused -> CollectiveEpilogueSiluAndMulPostQuant, whose Arguments derives from the NoTsm ones
    // and appends ptr_SFD / shape_m / swiglu_limit.
    template <typename EpilogueArgsT>
    struct DynamicTileParamsT {
        uint8_t* ptr_A = nullptr;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_A;
        uint8_t* ptr_B = nullptr;
        cute::Stride<int64_t, cute::Int<1>, int64_t> stride_B;
        uint16_t* ptr_scale_A = nullptr;
        cute::Stride<cute::Int<1>, int64_t, int64_t> stride_SFA;
        uint16_t* ptr_scale_B = nullptr;
        cute::Stride<cute::Int<1>, int64_t, int64_t> stride_SFB;
        EpilogueArgsT epi_params;
        uint32_t shape_m = 0;
        int32_t* grouped_layout = nullptr;
    };

    union DynamicTileKernelParams {
        DynamicTileParamsT<EpilogueArgsNoTsm> dynamic_tile_no_tsm;
        DynamicTileParamsT<EpilogueArgsSiluAndMulPostQuant> dynamic_tile_silu_and_mul_post_quant;

        auto& init_dynamic_tile_no_tsm() {
            return *::new (static_cast<void*>(&dynamic_tile_no_tsm)) decltype(dynamic_tile_no_tsm){};
        }
        auto& init_dynamic_tile_silu_and_mul_post_quant() {
            return *::new (static_cast<void*>(&dynamic_tile_silu_and_mul_post_quant)) decltype(dynamic_tile_silu_and_mul_post_quant){};
        }
    };

    static_assert(sizeof(KernelParams) == 336 && sizeof(DynamicTileKernelParams) == 264);
    static_assert(offsetof(KernelParams, with_tsm) == 0 && offsetof(KernelParams, no_tsm) == 0 &&
                  offsetof(KernelParams, silu_and_mul_post_quant) == 0);
    static_assert(offsetof(DynamicTileKernelParams, dynamic_tile_no_tsm) == 0 &&
                  offsetof(DynamicTileKernelParams, dynamic_tile_silu_and_mul_post_quant) == 0);
    static_assert(sizeof(DynamicTileParamsT<EpilogueArgsNoTsm>) == 248
        && sizeof(DynamicTileParamsT<EpilogueArgsSiluAndMulPostQuant>) == 264, "DynamicTile params layout changed");
    static_assert(offsetof(DynamicTileParamsT<EpilogueArgsNoTsm>, epi_params) == 96
        && offsetof(DynamicTileParamsT<EpilogueArgsSiluAndMulPostQuant>, epi_params) == 96, "DynamicTile params layout changed");
    static_assert(offsetof(DynamicTileParamsT<EpilogueArgsNoTsm>, shape_m) == 232
        && offsetof(DynamicTileParamsT<EpilogueArgsSiluAndMulPostQuant>, shape_m) == 248, "DynamicTile shape_m moved");
    static_assert(offsetof(DynamicTileParamsT<EpilogueArgsNoTsm>, grouped_layout) == 240
        && offsetof(DynamicTileParamsT<EpilogueArgsSiluAndMulPostQuant>, grouped_layout) == 256, "DynamicTile grouped_layout moved");

    struct Args {
        LaunchInfo launch_info;
        LaunchArgs launch_args;
        KernelParams kernel_params;
    };

    // Keep this key in sync with generate_impl -> generate_code's default arguments.
    // Shared memory is part of the generated static_assert; bias and epilogue
    // select distinct device parameter layouts. Tensor addresses remain per-call.
    static auto compile_key(const Args& args) {
        const auto& info = args.launch_info;
        return std::make_tuple(info.n, info.k, info.block_m, info.block_n, info.block_k,
                               info.num_groups, info.warp_m, info.warp_n, info.num_stages,
                               info.gemm_type, info.enable_sbo_overlap, info.hasBias, info.n_expand,
                               info.epilogue_type, info.apply_swiglu_limit, info.kernel_strategy,
                               info.swizzle_b, info.kernel_name, args.launch_args.smem_size);
    }

    static std::string generate_impl(const Args& args) {
        // The fused epilogue reuses the mainloop's shared storage,
        // so its activation tile must fit in what the kernel already reserves.
        // Emitted only for the fused variant instead of using `if constexpr` in the generated kernel:
        // everything there is concrete, so naming ::get_shared_storage_size() in a discarded branch
        // would still instantiate the DefaultEpilogueNoTsm base and trip `kOutputAlignment == 2`
        // whenever AlignmentD is 1 (the bias / odd-N configurations).
        const std::string fused_smem_guard =
            args.launch_info.epilogue_type != "Default"
                ? "static_assert(BLOCK_N == 64 || (BLOCK_N > 0 && BLOCK_N % 128 == 0),\n"
                  "              \"invalid fused FP4 scale-slot width\");\n"
                  "static_assert(CollectiveEpilogueSiluAndMulPostQuant::get_shared_storage_size(BLOCK_M, BLOCK_N)\n"
                  "                  <= GemmKernel::SharedStorageSize,\n"
                  "              \"fused epilogue act tile exceeds the kernel shared storage\");\n"
                : "";
        return fmt::format(
            R"(
#include <deep_gemm/impls/ppu0015_fp4_gemm_cutlass3.cuh>
namespace deep_gemm {{
using namespace cute;
using cutlass::KernelHardwareInfo; 

constexpr int SHAPE_N = {};
constexpr int SHAPE_K = {};
constexpr int BLOCK_M = {};
constexpr int BLOCK_N = {};
constexpr int BLOCK_K = {};
constexpr int NUM_GROUPS = {};
constexpr int WARP_M = {};
constexpr int WARP_N = {};
constexpr int STAGES = {};

static constexpr GemmType kGemmType = GemmType::{};
static constexpr bool kEnableSboOverlap = {};
static constexpr bool hasBias = {};
constexpr int N_EXPAND = {};
static constexpr EpilogueType kEpilogueType = EpilogueType::{};
static constexpr bool kApplySwigluLimit = {};
static constexpr KernelStrategy kKernelStrategy = KernelStrategy::{};
static constexpr bool kSwizzleB = {};

// A matrix configuration
using         ElementA    = cutlass::float4_t;
using         LayoutA     = cutlass::layout::RowMajor;
constexpr int AlignmentA  = 1;

// B matrix configuration
using         ElementB    = cutlass::float4_t;
using         LayoutB     = cutlass::layout::ColumnMajor;
constexpr int AlignmentB  = 1;

// C matrix configuration
using         ElementC    = float;
using         LayoutC     = cutlass::layout::RowMajor;
constexpr int AlignmentC  = 1;

// D matrix configuration
using         ElementD    = typename EpilogueTraits<kEpilogueType>::ElementD;
using         LayoutD     = LayoutC;
constexpr int AlignmentD  = AlignmentC;

// Core kernel configurations
using ElementAccumulator  = float;
using ElementCompute      = float;
using ElementBias         = float;
using ElementScalar       = ElementCompute;

using WarpOnM = Int<BLOCK_M / WARP_M>;
using WarpOnN = Int<BLOCK_N / WARP_N>;
static constexpr int ThreadNum = WarpOnM() * WarpOnN() * 32;
static constexpr bool TransA = false;
static constexpr bool TransB = false;
using ArchTag = cutlass::arch::PPU0015;

using DispatchPolicy = cute::conditional_t<
    kKernelStrategy == KernelStrategy::OverlapPrologue,
    cutlass::gemm::MainloopWithScalePPU0015AiuOverlapPrologue<STAGES>,
    cutlass::gemm::MainloopWithScalePPU0015Aiu<STAGES>>;
using GemmOperandA = cutlass::gemm::config::DefaultGemm_AIU_Operand<ArchTag, ElementA, TransA, Int<BLOCK_M>, Int<BLOCK_K>, false>;
using GemmOperandB = cutlass::gemm::config::DefaultGemm_AIU_Operand<ArchTag, ElementB, TransB, Int<BLOCK_N>, Int<BLOCK_K>, true>;

using TransformA = cute::identity;
using TransformB = cute::identity;

// Use Aiu for SFA
using ElementSFA = uint16_t;
using LayoutSFA = cutlass::layout::ColumnMajor;
constexpr bool TransSFA = true;
constexpr int MinAiuContElemSize = 32 / (sizeof_bits<ElementSFA>::value / 8);

constexpr int ScaleGranularityK = 32;
constexpr int ScaleMsPerTile = BLOCK_M;
constexpr int ScaleKsPerTile = BLOCK_K / ScaleGranularityK;

constexpr int SFATileM = TransSFA ? cute::max(ScaleMsPerTile, MinAiuContElemSize) : ScaleMsPerTile;
constexpr int SFATileK = TransSFA ? ScaleKsPerTile : cute::max(ScaleKsPerTile, MinAiuContElemSize);

constexpr bool swap = true;
constexpr int StageStride = 0;
constexpr bool swzl = false;
using GemmOperandSFA = cutlass::gemm::config::DefaultGemm_AIU_Operand<ArchTag, ElementSFA, TransSFA, Int<SFATileM>, Int<SFATileK>, swap, StageStride, swzl>;

// Use Aiu for SFB
using ElementSFB = uint16_t;
using LayoutSFB = cutlass::layout::RowMajor;
constexpr bool TransSFB = true;
constexpr int MinAiuContElemSizeSFB = 32 / (sizeof_bits<ElementSFB>::value / 8);

constexpr int ScaleNsPerTile = BLOCK_N;
constexpr int ScaleKsPerTileSFB = ScaleKsPerTile;

constexpr int SFBTileN = TransSFB ? cute::max(ScaleNsPerTile, MinAiuContElemSizeSFB) : ScaleNsPerTile;
constexpr int SFBTileK = TransSFB ? ScaleKsPerTileSFB : cute::max(ScaleKsPerTileSFB, MinAiuContElemSizeSFB);

using GemmOperandSFB = cutlass::gemm::config::DefaultGemm_AIU_Operand<ArchTag, ElementSFB, TransSFB, Int<SFBTileN>, Int<SFBTileK>, swap, StageStride, swzl>;

using MmaInst = PPU0015_16x16x64_F32F4F4F32_TN;

using TiledMma = cute::TiledMMA<
    cute::MMA_Atom<MmaInst>,
    cute::Layout<Shape<WarpOnM, WarpOnN, _1>>>;

using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveMmaScaleFp4<
    DispatchPolicy, Shape<Int<BLOCK_M>, Int<BLOCK_N>, Int<BLOCK_K>>,
    ElementA, cutlass::detail::TagToStrideA_t<LayoutA>,
    ElementB, cutlass::detail::TagToStrideB_t<LayoutB>,
    TiledMma,
    typename GemmOperandA::GmemTiledCopy, typename GemmOperandA::SmemLayoutAtom, typename GemmOperandA::SmemCopyAtom, TransformA,
    typename GemmOperandB::GmemTiledCopy, typename GemmOperandB::SmemLayoutAtom, typename GemmOperandB::SmemCopyAtom, TransformB,
    ElementSFA, cutlass::detail::TagToStrideA_t<LayoutSFA>, typename GemmOperandSFA::GmemTiledCopy, typename GemmOperandSFA::SmemLayoutAtom,
    ElementSFB, cutlass::detail::TagToStrideB_t<LayoutSFB>, typename GemmOperandSFB::GmemTiledCopy, typename GemmOperandSFB::SmemLayoutAtom>;

using EpilogueOutputOp = typename cutlass::platform::conditional<
    hasBias || (SHAPE_N % 2 != 0),
    cutlass::epilogue::thread::LinearCombinationBiasElementwise<ElementD, ElementAccumulator, ElementCompute, ElementD, ElementD, AlignmentD, cutlass::epilogue::thread::Identity<float>, cutlass::plus<ElementCompute>, false, ElementBias>,
    cutlass::epilogue::thread::LinearCombination<ElementD, 2, ElementAccumulator, ElementCompute, cutlass::epilogue::thread::ScaleType::Nothing, cutlass::FloatRoundStyle::round_to_nearest, ElementC>
  >::type;

using EpilogueCopyInst = AutoVectorizingCopyWithAssumedAlignment<AlignmentC * sizeof(ElementC) * 8>;
using GemmEpilogueConfiguration = cutlass::gemm::config::DefaultGemm_Epilogue_Configuration<EpilogueCopyInst, float, AlignmentC, Int<BLOCK_M>, Int<BLOCK_N>, WarpOnM, ThreadNum>;
static constexpr bool IsAligedN = SHAPE_N % BLOCK_N == 0 ? true : false;

using CollectiveEpilogueWithTsm = typename cutlass::epilogue::collective::Epilogue<
    cutlass::detail::TagToStrideC_t<cutlass::layout::RowMajor>,
    cutlass::detail::TagToStrideC_t<cutlass::layout::RowMajor>,
    EpilogueOutputOp,
    typename GemmEpilogueConfiguration::SmemLayoutO,
    Copy_Atom<EpilogueCopyInst,float>,
    typename GemmEpilogueConfiguration::GmemTiledCopyO,
    Copy_Atom<EpilogueCopyInst,ElementC>
>;

using CollectiveEpilogueNoTsm = typename cutlass::epilogue::collective::DefaultEpilogueNoTsm<
    cutlass::detail::TagToStrideC_t<cutlass::layout::RowMajor>,
    cutlass::detail::TagToStrideC_t<cutlass::layout::RowMajor>,
    EpilogueOutputOp,
    cutlass::gemm::EpilogueDefault,
    IsAligedN
>;

using CollectiveEpilogueSiluAndMulPostQuant = typename cutlass::epilogue::collective::EpilogueSiluAndMulPostQuant<
    cutlass::detail::TagToStrideC_t<cutlass::layout::RowMajor>,
    cutlass::detail::TagToStrideC_t<cutlass::layout::RowMajor>,
    EpilogueOutputOp,
    cutlass::gemm::EpilogueDefault,
    IsAligedN,
    kApplySwigluLimit,
    kEpilogueType
>;

// Bias or odd N requires TSM; otherwise select fused post-quantization or the plain epilogue.
using CollectiveEpilogueDefault = typename cutlass::platform::conditional<
    hasBias || (SHAPE_N % 2 != 0),
    CollectiveEpilogueWithTsm,
    typename cutlass::platform::conditional<
        is_act_and_quant_fused(kEpilogueType),
        CollectiveEpilogueSiluAndMulPostQuant,
        CollectiveEpilogueNoTsm
    >::type
>::type;

// B-swizzled epilogue: atom-local permuted b64 stores for offline-swizzled weights.
// Host guarantees kSwizzleB is only set with Default epilogue, no bias, even N.
using CollectiveEpilogue = typename cutlass::platform::conditional<
    kSwizzleB,
    cutlass::epilogue::collective::CollectiveEpilogueNoTsmBSwizzled<CollectiveEpilogueNoTsm>,
    CollectiveEpilogueDefault
>::type;

// NOTE: kEpilogueType must be passed explicitly -- the scheduler derives SHAPE_N_OUT and
// curr_offset_c_scales() from it, so leaving it at the default would silently break the
// fused epilogue's SFD addressing.
using TileScheduler = DeepGemmScheduler<
    kGemmType, SHAPE_N, SHAPE_K, BLOCK_M, BLOCK_N * N_EXPAND, NUM_GROUPS,
    1 + (SHAPE_N - 1) / (BLOCK_N * N_EXPAND), 2, kEpilogueType>;

// Both the collective and the kernel are chosen on the device from DispatchPolicy::Schedule
// (same contract as the INT8/BF16 overlap-prologue kernels); the host only picks the policy.
using GemmKernel = deep_gemm::Fp4GemmKernelSelector<
    Shape<int,int,int,int>, CollectiveMainloop, CollectiveEpilogue, TileScheduler,
    hasBias, N_EXPAND, kEnableSboOverlap, kEpilogueType>::type;

// This kernel declares `extern __shared__`, so its dynamic smem size comes from the launch, and the
// host can only supply an estimate (get_smem_config_fp4) -- it cannot see SharedStorageSize.
// Match the allocation to the kernel layout without reserving extra space that lowers occupancy.
static_assert(GemmKernel::SharedStorageSize == {},
              "host get_smem_config_fp4() disagrees with the kernel's SharedStorageSize -- "
              "update csrc/jit_kernels/heuristics/ppu0015/common_fp4.hpp");

// Fused-epilogue guard, emitted below only when kEpilogueType is SiluAndMulPostQuantFp4: that
// epilogue reuses the mainloop's shared storage, so its activation tile has to fit inside
// GemmKernel::SharedStorageSize. Nothing is emitted for the other epilogues -- naming
// CollectiveEpilogueSiluAndMulPostQuant here would instantiate it for every variant (see
// `fused_smem_guard` in generate_impl for why `if constexpr` cannot be used instead).
{}
extern "C"
__launch_bounds__(GemmKernel::MaxThreadsPerBlock, GemmKernel::MinBlocksPerMultiprocessor)
__global__ void {}(
    typename GemmKernel::Params params
) {{
    extern __shared__ char smem[];
    GemmKernel op;
    op(params, smem);
}}
}}
)",
            args.launch_info.n, args.launch_info.k,
            args.launch_info.block_m, args.launch_info.block_n, args.launch_info.block_k, args.launch_info.num_groups,
            args.launch_info.warp_m, args.launch_info.warp_n, args.launch_info.num_stages, args.launch_info.gemm_type,
            args.launch_info.enable_sbo_overlap, args.launch_info.hasBias, args.launch_info.n_expand,
            args.launch_info.epilogue_type, args.launch_info.apply_swiglu_limit,
            args.launch_info.kernel_strategy, args.launch_info.swizzle_b,
            args.launch_args.smem_size,
            fused_smem_guard,
            args.launch_info.kernel_name);
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& configs, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, configs, args.kernel_params));
    }
};

// ============================================================================
// MoE dynamic-tile kernel
// ============================================================================
// Kept as a separate runtime rather than a branch inside PPU0015_FP4GemmRuntime: Fp4DeepGemmDynamicTile
// shares no template parameters with DeepGemmUniversal and builds its collectives and tile
// scheduler internally, so the generated code needs none of the CollectiveMainloop /
// CollectiveEpilogue / TileScheduler aliases. Emitting one combined template would instantiate
// types the dynamic-tile kernel never uses and make the placeholder list far harder to keep in sync.
//
// DynamicTile supports both the Default epilogue and fused activation + post-quant variants,
// so its host params union
// carries both the NoTsm and fused layouts.
class FP4DynamicTileRuntime final : public LaunchRuntime<FP4DynamicTileRuntime> {
public:
    struct LaunchInfo {
        int n, k, num_groups;
        // FP4DynamicTileId enumerator name: "LargeEM", "LargeK", "LargeK_G2" or "SmallEM".
        std::string dynamic_tile_id;
        std::string gemm_type, kernel_name;
        // Epilogue selection: "Default" or an activation + post-quant variant;
        // apply_swiglu_limit only matters for fused activation epilogues.
        std::string epilogue_type = "Default";
        bool apply_swiglu_limit = false;
        bool swizzle_b = false;
    };

    using DynamicTileKernelParams = PPU0015_FP4GemmRuntime::DynamicTileKernelParams;

    struct Args {
        LaunchInfo launch_info;
        LaunchArgs launch_args;
        DynamicTileKernelParams kernel_params;
    };

    static auto compile_key(const Args& args) {
        const auto& info = args.launch_info;
        return std::make_tuple(info.n, info.k, info.num_groups, info.dynamic_tile_id,
                               info.gemm_type, info.kernel_name, info.epilogue_type,
                               info.apply_swiglu_limit, info.swizzle_b,
                               args.launch_args.smem_size, args.launch_args.block_dim.x);
    }

    static std::string generate_impl(const Args& args) {
        return fmt::format(
            R"(
#include <deep_gemm/impls/ppu0015_fp4_gemm_cutlass3_dynamic.cuh>
namespace deep_gemm {{
using namespace cute;

constexpr int SHAPE_N = {};
constexpr int SHAPE_K = {};
constexpr int NUM_GROUPS = {};
static constexpr auto kDynamicTileId = FP4DynamicTileId::{};
static constexpr GemmType kGemmType = GemmType::{};
static constexpr EpilogueType kEpilogueType = EpilogueType::{};
static constexpr bool kApplySwigluLimit = {};
static constexpr bool kSwizzleB = {};

using ElementD = typename EpilogueTraits<kEpilogueType>::ElementD;
// The dynamic-tile kernel picks its own tile shape from kDynamicTileId, so no block/warp constants
// are needed here. Element types must still match what the host filled into DynamicTileKernelParams.
using GemmKernel = cutlass::gemm::kernel::Fp4DeepGemmDynamicTile<
    kGemmType,
    cutlass::float4_t,      // ElementA
    cutlass::float4_t,      // ElementB
    float,                  // ElementC
    ElementD,               // ElementD
    float,                  // ElementAccumulator
    float,                  // ElementCompute
    SHAPE_N, SHAPE_K, NUM_GROUPS,
    kDynamicTileId,
    kEpilogueType,
    kApplySwigluLimit,
    kSwizzleB
>;

// Keep both host launch constants in sync with the selected family.
static_assert(GemmKernel::MaxThreadsPerBlock == {},
              "update dynamic_tile_launch_const block_threads in common_fp4.hpp");
static_assert(GemmKernel::SharedStorageSize == {},
              "host dynamic_tile_shared_storage_size disagrees with the kernel's SharedStorageSize "
              "-- update the table in csrc/jit_kernels/heuristics/ppu0015/common_fp4.hpp");

extern "C"
__launch_bounds__(GemmKernel::MaxThreadsPerBlock, GemmKernel::MinBlocksPerMultiprocessor)
__global__ void {}(
    typename GemmKernel::Params params
) {{
    extern __shared__ char smem[];
    GemmKernel op;
    op(params, smem);
}}
}}
)",
            args.launch_info.n, args.launch_info.k, args.launch_info.num_groups,
            args.launch_info.dynamic_tile_id, args.launch_info.gemm_type,
            args.launch_info.epilogue_type, args.launch_info.apply_swiglu_limit,
            args.launch_info.swizzle_b,
            args.launch_args.block_dim.x, args.launch_args.smem_size,
            args.launch_info.kernel_name);
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& configs, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, configs, args.kernel_params));
    }
};

using ConfigTuple = std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>;
static void fp4_gemm(const torch::Tensor& lhs, const torch::Tensor& lhs_scales,
                     const torch::Tensor& rhs, const torch::Tensor& rhs_scales,
                     const torch::Tensor& bias, const torch::Tensor& out,
                     const int& m, const int& n, const int& k,
                     std::optional<ConfigTuple> configs = std::nullopt) {
    int num_sms = get_num_sms();
    deep_gemm_fp4_common::check_fp4_scale_pitches(m, n);
    // Determine bias
    bool hasBias = bias.numel() > 0;

    ConfigTuple selected_config;
    if (configs.has_value()) {
        auto [ns, bm, bn, bk, wm, wn, nst, _sc] = *configs;
        TORCH_CHECK(ns > 0 && ns <= num_sms &&
                    deep_gemm_fp4_common::valid_fp4_tile(bm, bn, bk, wm, wn, nst, false,
                                                         hasBias || n % 2 != 0),
                    "invalid Dense FP4 tile configuration");
        selected_config = std::make_tuple(ns, bm, bn, bk, wm, wn, nst,
            deep_gemm_fp4_common::get_smem_config_fp4(nst, bm, bn, wm, wn, bk, n, hasBias, false /*enable_act_and_quant_fusing*/));
    } else {
        selected_config = deep_gemm_fp4_common::get_best_configs(m, m, n, k, 1, num_sms, hasBias, false /*enable_act_and_quant_fusing*/);
    }

    auto [num_sms_new, block_m, block_n, block_k, warp_m, warp_n, num_stages, smem_config] = selected_config;
    auto SMSIZE = std::get<0>(smem_config);
    uint32_t kNumGroups = 1;

    using StrideA = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using StrideB = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using StrideSFA = cute::Stride<cute::Int<1>, int64_t, int64_t>;
    using StrideSFB = cute::Stride<cute::Int<1>, int64_t, int64_t>;
    using StrideC = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    using StrideD = cute::Stride<int64_t, cute::Int<1>, int64_t>;

    static constexpr GemmType kGemmType = GemmType::Normal;

    // A/B data strides: float4_t packed as uint8, M/N-major
    auto stride_A = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
    auto stride_B = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1));

    // SFA is M-major (ColumnMajor), shape (m, ceil_div(k, 32))
    auto stride_SFA = cutlass::make_cute_packed_stride(StrideSFA{}, cute::make_shape(m, ceil_div(k, 32), 1));
    // SFB is N-major (transposed), shape (n, ceil_div(k, 32))
    auto stride_SFB = cutlass::make_cute_packed_stride(StrideSFB{}, cute::make_shape(n, ceil_div(k, 32), 1));

    auto stride_C = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(m, 0, 1));
    auto stride_D = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(m, n, 1));

    // Get data pointers
    uint8_t* ptr_A = lhs.data_ptr<uint8_t>();
    uint16_t* ptr_scale_A = lhs_scales.data_ptr<uint16_t>();
    uint8_t* ptr_B = rhs.data_ptr<uint8_t>();
    uint16_t* ptr_scale_B = rhs_scales.data_ptr<uint16_t>();
    cutlass::bfloat16_t* ptr_D = reinterpret_cast<cutlass::bfloat16_t*>(out.data_ptr<at::BFloat16>());
    float* ptr_C = nullptr; // C is not used for in-place output

    cutlass::KernelHardwareInfo hw_info;
    hw_info.device_id = 0;
    hw_info.cu_count = num_sms_new;

    dim3 const block = (block_m / warp_m) * (block_n / warp_n) * 32;
    dim3 grid = get_grid_shape(hw_info.cu_count);

    int* grouped_layout = nullptr;

    // N_EXPAND is always 1 for Dense GEMM
    int n_expand = 1;

    PPU0015_FP4GemmRuntime::Args args{};
    args.launch_info = {block_m, block_n, block_k, warp_m, warp_n, kNumGroups, num_stages,
                        n, k, "Normal", "Default", "ppu0015_fp4_deep_gemm", hasBias, n_expand, false,
                        "Default", false};
    args.launch_args = {grid, block, SMSIZE};

    PPU0015_FP4GemmRuntime::MainLoopArguments mainloop_params{
        cute::make_shape(m, n, k), ptr_A, stride_A, ptr_B, stride_B,
        ptr_scale_A, stride_SFA, ptr_scale_B, stride_SFB};

    // Branch exactly like the device-side CollectiveEpilogue conditional in generate_impl:
    // the TSM fallback claims `hasBias || SHAPE_N % 2 != 0` first, everything else is the fast path.
    if (hasBias || n % 2 != 0) {
        auto& params = args.kernel_params.init_with_tsm();
        params.mode = cutlass::gemm::GemmUniversalMode::kGemm;
        params.problem_shape = {m, n, k, 1};
        params.collective_mainloop_params = mainloop_params;
        params.collective_epilogue_params = {
            .thread = {1.0f, 0.0f, nullptr, nullptr, {}},
            .ptr_C = ptr_C,
            .stride_C = stride_C,
            .ptr_D = ptr_D,
            .stride_D = stride_D,
            .ptr_Bias = hasBias ? reinterpret_cast<float const*>(bias.data_ptr<float>()) : nullptr,
            .stride_Bias = {},
        };
        params.hw_info = hw_info;
        params.scheduler = TileSchedulerArguments((uint32_t)m, grouped_layout);
        params.workspace = nullptr;
        params.signal = nullptr;
    } else {
        auto& params = args.kernel_params.init_no_tsm();
        params.mode = cutlass::gemm::GemmUniversalMode::kGemm;
        params.problem_shape = {m, n, k, 1};
        params.collective_mainloop_params = mainloop_params;
        params.collective_epilogue_params = {
            .thread = {1.0f, 0.0f, nullptr, nullptr, nullptr, nullptr,
                       1.0f, 1.0f, 1.0f, 1.0f, nullptr, nullptr, nullptr, nullptr},
            .ptr_C = ptr_C,
            .stride_C = stride_C,
            .ptr_D = ptr_D,
            .stride_D = stride_D,
        };
        params.hw_info = hw_info;
        params.scheduler = TileSchedulerArguments((uint32_t)m, grouped_layout);
        params.workspace = nullptr;
        params.signal = nullptr;
    }

    const auto& runtime = compiler->build_cached<PPU0015_FP4GemmRuntime>("ppu0015_fp4_deep_gemm", args);
    const auto& kernel = runtime->kernel;

    int blocks_per_cu = 0;
    HGresult result = hgOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu, kernel, block.x, SMSIZE);
    args.launch_args.grid_dim.x *= blocks_per_cu;

    DgProfParam dg_prof_params;
    if (deep_gemm::profiling_enabled()) {
        dg_prof_params.set_params(kGemmType, false, std::string("fp4"), kNumGroups, m, n, k, 0, grouped_layout,
                                  current_stream());
    }
    {
        auto profiling_guard = deep_gemm::show_gemm_ut(dg_prof_params);
        PPU0015_FP4GemmRuntime::launch(runtime, args);
    }

    char* pEnv_params = std::getenv("show_log");
    if (pEnv_params && isdigit(*pEnv_params)) {
        int numRegs = 0, localSize = 0;
        hgFuncGetAttribute(&numRegs, HG_FUNC_ATTRIBUTE_NUM_REGS, kernel);
        hgFuncGetAttribute(&localSize, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel);

        printf("[DenseGemm_FP4:]\n");
        printf("group:%d, problem:[%d, %d, %d]\n", kNumGroups, m, n, k);
        printf("num_sms:%d, max_active_tb_num:%d, threadblock_count:%d\n", num_sms_new, blocks_per_cu,
               args.launch_args.grid_dim.x);
        printf("ThreadblockShape[%d, %d, %d], WarpShape[%d, %d, %d], num_stages:%d, hasBias:%d\n", block_m, block_n, block_k,
               warp_m, warp_n, block_k, num_stages, hasBias);
        printf("SMSIZE:%d, vreg:%d, stack:%d\n", int(SMSIZE), int(numRegs), int(localSize));
    }
}

} // namespace deep_gemm
