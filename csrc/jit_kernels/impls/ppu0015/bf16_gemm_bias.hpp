#pragma once

#include <torch/python.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <type_traits>

#include <deep_gemm/common/profiling_interface.cuh>
#include "cutlass/bfloat16.h"
#include "../../../jit/compiler.hpp"
#include "../../../jit/kernel_runtime.hpp"
#include "../../heuristics/ppu0010/common_bf16.hpp"
#include "../../heuristics/ppu0010/bf16_memory_policy.hpp"
#include "../../heuristics/ppu0015/bf16_buffered_output.hpp"
#include "../../heuristics/runtime.hpp"

namespace deep_gemm {

// Split-K writes FP32 partials. Only the merge adds the row bias.
enum class Bf16GemmVariant {
    kDefault,
    kWithC,
    kRowBias,
    kSplitKPartial,
};

namespace bf16_bias {

using deep_gemm_bf16_common::ConfigResult;
using deep_gemm_bf16_common::DenseBf16Layout;
using deep_gemm_bf16_common::get_num_tensor_sms_810e;

constexpr char kPartialOffsets[] = R"(
  params.ptr_A += blockIdx.z * params.K;
  params.ptr_B += blockIdx.z * params.K;
  params.ptr_D += int64_t(blockIdx.z) * params.M * params.N;)";

// Keep the bias pipeline's include hash and generated kernels separate from
// the dense runtime. Both use the same argument layout and launch ABI.
template <typename Native, bool SingleWave>
struct PipelineRuntime final : LaunchRuntime<PipelineRuntime<Native, SingleWave>> {
    static_assert(Native::kRowBias);
    using Args = typename Native::Args;

    static auto compile_key(const Args& args) {
        return Native::compile_key(args);
    }

    static std::string generate_impl(const Args& args) {
        const auto& info = args.launch_info;
        DG_HOST_ASSERT(info.overlap_prologue && info.warp_k == info.block_k);
        return Native::generate_impl(args, "deep_gemm/impls/bf16_bias_pipeline.cuh",
                                    SingleWave ? "BF16PreloadBias" : "BF16StreamBias");
    }
};

// Keep the legacy GEMV parameter block unchanged. Only the fused entry
// takes a second kernel argument, with a broadcast stride for swapped N=1.
template <typename Native>
struct GemvRuntime final : LaunchRuntime<GemvRuntime<Native>> {
    struct Args : Native::Args {
        const void* bias;
        bool scalar_bias;
    };

    static auto compile_key(const Args& args) {
        return std::tuple_cat(Native::compile_key(args), std::make_tuple(args.scalar_bias));
    }

    static std::string generate_impl(const Args& args) {
        const char* flags = args.launch_info.m == 2 ? ", false" :
                            args.scalar_bias ? ", 0, true" : ", 0, false";
        return Native::generate_impl(args, ", const void* bias", flags, ", bias",
                                     "bf16_bias_gemv", "gemv_bias");
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.kernel_params, args.bias));
    }
};

// Returns whether the validated addend `c` supplies one bias row for `d`. A
// single row or a zero row stride broadcasts across M. Matching data pointers
// select accumulation into the existing output.
static bool is_row_bias(const torch::Tensor& c, const torch::Tensor& d) {
    return (c.size(0) == 1 || c.stride(0) == 0) && (c.size(1) == 1 || c.stride(1) == 1) &&
           c.data_ptr() != d.data_ptr();
}

static HgtxRangeGuard profile(const torch::Tensor& d, int m, int n, int k, bool explicit_tile, DenseBf16Layout layout) {
    DgProfParam params;
    params.set_dense_fused_params("dense_bf16_bias", m, n, k, current_stream());
    params.add_params("fp32_out", int(d.scalar_type() == torch::kFloat));
    if (!layout.nt()) params.add_params("layout", layout.name());
    if (explicit_tile)
        params.add_params("replayable", 0);
    return show_gemm_ut(params);
}

template <Bf16GemmVariant Variant>
static void check_source(const void* source) {
    if constexpr (Variant == Bf16GemmVariant::kRowBias) {
        TORCH_CHECK(source != nullptr, "BF16 dense row bias requires a non-null bias pointer");
    } else {
        DG_HOST_ASSERT(source == nullptr);
    }
}

// Each grid slice writes one [M, N] plane. The input rows span all K slices.
template <typename Params>
static void configure_partial(const torch::Tensor& partial, dim3& grid, Params& params) {
    const int splits = static_cast<int>(partial.size(0));
    grid.z = splits;
    params.lda = params.ldb = params.K * splits;
}

template <bool RowBias, typename Params, typename Output>
static void launch_dense(const KernelHandle& kernel, const LaunchConfigHandle& config,
                         Params& params, const Output* bias) {
    if constexpr (RowBias) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, params, bias));
    } else {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, params));
    }
}

struct BiasWaveTile {
    int rows, columns, warp_rows, warp_columns, stages;
};

// Estimate work on the last busy CU. Charge each output tile for its
// padded MMA area and one A/B panel per K step. Prefer the original tile
// when the difference fits within one eighth of its projected cost.
static std::optional<BiasWaveTile> find_wave_tile(int m, int n, int k, int sms) {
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

// Refine the adaptive tile only after explicit configs and the runtime LUT
// have been ruled out. A replacement tile carries its own memory policy.
template <typename Config>
static void refine_tile(const torch::Tensor& lhs, const torch::Tensor& rhs, const torch::Tensor& out,
                        int m, int n, int k, int num_sms, Config& cfg, bool& use_memory_policies) {
    if (num_sms != device_runtime->get_prop()->multiProcessorCount) return;
    const auto [ns, bm, bn, bk, wm, wn, warp_k, nst, sc] = cfg;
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
    const auto fills_wave = [=, min_blocks = 2 * ns](int side) {
        const int64_t blocks = int64_t(ceil_div(m, side)) * ceil_div(n, side);
        return blocks <= num_sms && 2 * blocks >= num_sms && blocks >= min_blocks &&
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
        if (auto tile = find_wave_tile(m, n, k, num_sms)) {
            const auto [rows, columns, warp_rows, warp_cols, stages] = *tile;
            assign_tile(rows, columns, warp_rows, warp_cols, stages);
        }
    }
}

enum class Pipeline {
    kDefault,
    kPreload,
    kRing,
};

template <typename Config, typename Output>
static Pipeline configure_pipeline(int waves, int n, int k, const Config& cfg, const Output* bias,
                                   bool& overlap, deep_gemm_bf16_common::MemoryExecutionPolicy& policy) {
    const auto& [sms, bm, bn, bk, wm, wn, wk, stages, smem] = cfg;
    if (heuristics_runtime->get_deterministic_algorithms() || bk != wk || stages < 2 || k < stages * bk)
        return Pipeline::kDefault;

    // Reserve registers for operand fragments and the prefetched bias pairs.
    constexpr int kWarpSize = 32;
    constexpr int kMaxPreloadAccumulators = 128;
    constexpr int kMaxPreloadWarps = 16;
    const int total_warps = (bm / wm) * (bn / wn);
    // Narrow warps need fewer live bias pairs even in a larger CTA.
    const bool preload = waves == 1 && (total_warps <= kMaxPreloadWarps || wn <= kWarpSize) &&
                         wm * wn <= kWarpSize * kMaxPreloadAccumulators &&
                         n % 2 == 0 && std::is_same_v<Output, cutlass::bfloat16_t> &&
                         reinterpret_cast<uintptr_t>(bias) % sizeof(uint32_t) == 0;
    if (!preload && waves <= 1) return Pipeline::kDefault;

    overlap = true;
    policy.nonpersistent = false;
    return preload ? Pipeline::kPreload : Pipeline::kRing;
}

static const char* kernel_suffix(Pipeline pipeline) {
    if (pipeline == Pipeline::kPreload) return "_bias_preload";
    if (pipeline == Pipeline::kRing) return "_bias_ring";
    return "_bias";
}

template <typename Native>
static auto build(Pipeline pipeline, typename Native::Args& args) {
    auto& name = args.launch_info.kernel_name;
    if constexpr (Native::kRowBias) {
        name += kernel_suffix(pipeline);
        if (pipeline == Pipeline::kPreload)
            return compiler->build_cached<PipelineRuntime<Native, true>>(name, args);
        if (pipeline == Pipeline::kRing)
            return compiler->build_cached<PipelineRuntime<Native, false>>(name, args);
    } else if constexpr (Native::kSplitKPartial) {
        name += "_bias_partial";
    }
    return compiler->build_cached<Native>(name, args);
}

struct Plan {
    std::optional<ConfigResult> tile;
    int splits = 1;
    bool try_buffered = false;
};

// Trade row padding for one fewer output wave. A long K reduction
// can use idle CUs without requiring an extra wave of partial products.
static std::optional<Plan> one_wave(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d,
                                   int m, int n, int k) {
    constexpr int kWarpM = 48, kWarpN = 32, kBlockM = 3 * kWarpM, kBlockN = 4 * kWarpN;
    constexpr int kBlockK = 64, kDirectStages = 4, kStages = 6, kMinRings = 8;
    constexpr int kMinSplits = 2, kMaxSplits = 4, kMmaColumns = 16;
    const auto prop = device_runtime->get_prop();
    const int sms = get_num_tensor_sms_810e();
    if (sms != prop->multiProcessorCount || device_runtime->get_num_simt_sms() < sms ||
        k < kMinRings * kDirectStages * kBlockK || k % kBlockK || n % kMmaColumns ||
        !a.is_contiguous() || !b.is_contiguous() || !d.is_contiguous() ||
        heuristics_runtime->get_deterministic_algorithms())
        return std::nullopt;
    const int columns = ceil_div(n, kBlockN);
    const int64_t tiles = int64_t(ceil_div(m, kBlockM)) * columns;
    if (tiles > sms || tiles == 0 || 4 * int64_t(m) * n < 3 * tiles * kBlockM * kBlockN)
        return std::nullopt;
    const bool fp32 = d.scalar_type() == torch::kFloat;
    if (tiles * kMinSplits > sms) {
        // The 128-row square tile may spill into another wave. FP32
        // output and ragged columns also lack the buffered BF16 store.
        const int64_t square_tiles = int64_t(ceil_div(m, kBlockN)) * columns;
        if (square_tiles <= sms && n % kBlockN == 0 && (!fp32 || columns == 1)) return std::nullopt;
        const auto smem = deep_gemm_bf16_common::get_smem_config(kDirectStages, k, kBlockM, kBlockN, kBlockK, 2);
        if (std::get<0>(smem) > prop->sharedMemPerMultiprocessor) return std::nullopt;
        const ConfigResult tile{int(tiles), kBlockM, kBlockN, kBlockK, kWarpM, kWarpN, kDirectStages, smem};
        return Plan{tile};
    }
    const int splits = tiles * kMaxSplits <= sms ? kMaxSplits : kMinSplits;
    if (fp32 || k % (splits * kBlockK) || k / splits < kMinRings * kStages * kBlockK) return std::nullopt;
    const int64_t scratch_bytes = int64_t(splits) * m * n * sizeof(float);
    const int64_t input_bytes = int64_t(k) * (int64_t(m) + n) * sizeof(at::BFloat16);
    if (2 * scratch_bytes > prop->l2CacheSize || 8 * scratch_bytes > input_bytes) return std::nullopt;
    const int panel = k / splits;
    const auto smem = deep_gemm_bf16_common::get_smem_config(kStages, panel, kBlockM, kBlockN, kBlockK, 2);
    if (std::get<0>(smem) > prop->sharedMemPerMultiprocessor) return std::nullopt;
    ConfigResult tile{int(tiles), kBlockM, kBlockN, kBlockK, kWarpM, kWarpN, kStages, smem};
    return Plan{tile, splits};
}

static std::optional<ConfigResult> select_wave_tile(const torch::Tensor& a, const torch::Tensor& b,
                                                    const torch::Tensor& d, int m, int n, int k) {
    std::optional<ConfigResult> configs;
    if (heuristics_runtime->get_deterministic_algorithms() || !a.is_contiguous() ||
        !b.is_contiguous() || !d.is_contiguous()) return std::nullopt;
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
            configs = ConfigResult{int(std::min<int64_t>(sms, count(t.rows, t.columns))),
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
        int cost = std::numeric_limits<int>::max();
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
        int64_t cost = std::numeric_limits<int64_t>::max();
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
        int best = std::numeric_limits<int>::max();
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
            configs = ConfigResult{int(count(bm, bn)), bm, bn, bk, kAtom, bn / 2, stages, smem};
    }
    if (!full_device || compact || m <= 192) return configs;
    using namespace deep_gemm_bf16_common;
    const auto tile = select_bf16_wave_tile(m, n, k, sms, true, true, true);
    if (!tile) return configs;
    const auto [ns, bm, bn, bk, wm, wn, wk, stages] = *tile;
    const bool refined = m < 1024, packed = bm == 512 && bn == 144;
    if (!refined && bn < 320 && bm != 320 && !packed && !(bm == 256 && bn == 288))
        return configs;
    const bool buffered = buffered_output_shape_stages(m, n, k) &&
                          buffered_output_automatic(m, n, k, false, false, true);
    const auto choice = buffered ? bf16_wave_choice(m, n, k, bm, bn, sms, false, true, 20)
                                 : Bf16WaveChoice::CuteFree;
    if (!refined && choice == Bf16WaveChoice::SplitTail) return std::nullopt;
    if (choice != Bf16WaveChoice::CuteFree) return configs;
    // Masked column tiles must save accumulator work over square tiles.
    if (!refined && !buffered && bm == kWide && bn > bm && n % bn && n % kWide == 0 &&
        output_waves(m, n, bm, bn, sms) * bn >= output_waves(m, n, kWide, kWide, sms) * kWide)
        return configs;
    const auto cost = [&](const auto& t) {
        return bf16_wave_tile_cost(m, n, std::get<1>(t), std::get<2>(t), sms,
                                   refined ? std::get<4>(t) : 0, std::get<5>(t));
    };
    if (!configs || (packed && !buffered) || cost(*tile) < cost(*configs))
        use_tile({bm, bn, wm, wn, stages});
    return configs;
}

static Plan select(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d, int m, int n, int k,
                   const std::optional<ConfigResult>& explicit_tile) {
    if (explicit_tile) return Plan{explicit_tile};
    if (auto tile = select_wave_tile(a, b, d, m, n, k)) {
        const int bm = std::get<1>(*tile), bn = std::get<2>(*tile);
        const bool wide = bm == 256 && bn > bm && n % bn != 0;
        const bool tall = bn == 256 && bm > bn;
        if ((tall || wide) && k > 2LL * m && n % 256 == 0 && d.scalar_type() == torch::kBFloat16) {
            using namespace deep_gemm_bf16_common;
            const int sms = get_num_tensor_sms_810e();
            const auto waves = output_waves(m, n, bm, bn, sms);
            if (tall && waves * bm > output_waves(m, n, bn, bn, sms) * bn)
                return Plan{tile, 1, true};
            if (wide) {
                const auto tail = bf16_tail_tile(m, n, k, sms, false);
                if (tail.enabled() && bf16_buffered_wave_x100(m, n, k, sms, false, tail) * bm <= waves * bn * 98)
                    return Plan{tile, 1, true};
            }
        }
        return Plan{tile};
    }
    if (auto wave = one_wave(a, b, d, m, n, k)) return *wave;
    if (d.scalar_type() == torch::kFloat) return {};

    const int sms = get_num_tensor_sms_810e();
    if (deep_gemm_bf16_common::buffered_output_shape_stages(m, n, k) &&
        !find_wave_tile(m, n, k, sms)) {
        bool buffered = deep_gemm_bf16_common::buffered_output_automatic(m, n, k, false, false, true);
        if (!buffered && sms == device_runtime->get_prop()->multiProcessorCount &&
            deep_gemm_adaptive::bf16_adaptive_enabled(m, n, k)) {
            const auto adaptive = deep_gemm_adaptive::get_adaptive_configs(m, n, k, sms, false, false, true);
            buffered = deep_gemm_bf16_common::buffered_nt_prefer(
                m, n, k, sms, std::get<1>(adaptive), std::get<2>(adaptive), std::get<3>(adaptive), true);
        }
        if (buffered) return Plan{std::nullopt, 1, true};
    }
    if (sms != device_runtime->get_prop()->multiProcessorCount) return {};
    constexpr int kTileRows = 96;
    constexpr int kWarpRows = kTileRows / 2;
    constexpr int kTileK = 64;
    constexpr int kStreamColumns = 256;
    constexpr int kShortColumns = 128;
    constexpr int kStreamStages = 4;
    constexpr int kShortStages = 2;
    constexpr int kPipelineRings = 2;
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
            return Plan{ConfigResult{sms, kTileRows, columns, kTileK, kWarpRows, columns / 4, stages, smem}};
    }
    return {};
}

// The merge consumes the same epilogue parameter block as ordinary accumulation.
template <typename Epilogue>
struct MergeRuntime final : LaunchRuntime<MergeRuntime<Epilogue>> {
    struct Args {
        LaunchArgs launch_args;
        typename Epilogue::Params params;
        int splits;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/ppu0010_bf16_gemm_cutlass3.cuh>
static_assert(sizeof(deep_gemm::BF16GemmEpilogueParams) == {});
extern "C" __global__ void ppu0015_bf16_bias_merge(deep_gemm::BF16GemmEpilogueParams p) {{
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= p.count) return;
    float value = p.product[index];
    #pragma unroll
    for (int part = 1; part < {}; ++part)
        value += p.product[part * p.count + index];
    value += float(static_cast<const __ppu_bfloat16*>(p.c)[index % p.n]);
    static_cast<__ppu_bfloat16*>(p.d)[index] = __ppu_bfloat16(value);
}}
)", sizeof(typename Epilogue::Params), args.splits);
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.params));
    }
};

template <typename Epilogue, typename LaunchPartial>
static void launch_split_k(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d, const void* bias,
                           int m, int n, int k, const Plan& plan, LaunchPartial launch_partial) {
    constexpr int kThreads = 256;
    auto partial = torch::empty({plan.splits, m, n}, d.options().dtype(torch::kFloat));
    launch_partial(a, b, partial, m, n, k / plan.splits, plan.tile, nullptr, {}, false);
    using Merge = MergeRuntime<Epilogue>;
    typename Merge::Args args{{dim3(ceil_div(d.numel(), int64_t(kThreads))), dim3(kThreads), 0},
                              {partial.data_ptr<float>(), bias, d.data_ptr(), d.numel(), n, 0}, plan.splits};
    const auto runtime = compiler->build("ppu0015_bf16_bias_merge", Merge::generate(args));
    Merge::launch(runtime, args);
}

template <typename Epilogue, auto LaunchPartial, auto LaunchFp32, auto LaunchBf16, auto LaunchBuffered>
static void launch(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d,
                   const torch::Tensor& bias, int m, int n, int k, const std::optional<ConfigResult>& configs,
                   DenseBf16Layout layout) {
    // Only packed NT supports the split-K and buffered plans. Other layouts use the dense tile selector.
    const auto plan = layout.nt() ? select(a, b, d, m, n, k, configs) : Plan{configs};
    if (plan.splits > 1)
        return launch_split_k<Epilogue>(a, b, d, bias.data_ptr(), m, n, k, plan, LaunchPartial);
    if (d.scalar_type() == torch::kFloat)
        return LaunchFp32(a, b, d, m, n, k, plan.tile, bias.data_ptr<float>(), layout, false);

    const auto* row = static_cast<const cutlass::bfloat16_t*>(bias.data_ptr());
    const bool pair_aligned = reinterpret_cast<uintptr_t>(row) % sizeof(uint32_t) == 0;
    if (plan.try_buffered && pair_aligned && LaunchBuffered(a, b, d, m, n, k, std::nullopt, row))
        return;
    LaunchBf16(a, b, d, m, n, k, plan.tile, row, layout, plan.tile.has_value() && !configs);
}

} // namespace bf16_bias
} // namespace deep_gemm
