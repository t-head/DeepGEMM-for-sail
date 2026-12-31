#pragma once

#include <torch/python.h>
#include <algorithm>
#include <cstdint>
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
#include "cutlass/kernel_hardware_info.hpp"
#include "cutlass/gemm/gemm.h"
#include "util/include/cutlass/util/packed_stride.hpp"
#include "compute_block_info.hpp"
#include "bf16_gemm.hpp"
#include "m_grouped_int8_gemm.hpp"

using namespace deep_gemm_bf16_common;
namespace deep_gemm {

using Config = std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>;

// A wide padded tile can cover multiple experts. For compact NT, one
// issuer can feed both inputs of a deep square when multiple M tiles
// per expert can reuse B. Preserve parallel issue for a single tile.
static bool prefer_deep_grouped_square(int m, int n, int k, int groups) {
    constexpr int side = 256, bk = 64, stages = 4;
    return m > int64_t(groups) * side && n >= 4 * side && k > 8 * stages * bk;
}

// A wide padded tile visiting multiple experts consumes one span per expert.
// An expert aligned to the full tile uses a single mainloop pass.
static Config get_wide_grouped_bf16_config(int m, int n, int k, int groups, int num_sms,
                                           bool use_psum_layout, bool b_is_mn_major,
                                           const hggcDeviceProp& prop, const Config& fallback) {
    constexpr int wide_bn = 256, bk = 64;
    int bm = 256, bn = wide_bn, stages = 3;
    const bool full_nt = use_psum_layout && !b_is_mn_major && num_sms == prop.multiProcessorCount;

    // For a long reduction with one short axis, put the larger tile on
    // the input that is streamed. Three slots leave room for C in both
    // orientations. Aligned N already has a separate small-M policy.
    constexpr int skinny = 16, rows = 128, cols = 320;
    constexpr int bk_a = 256, bk_b = 128, stream_stages = 3;
    if (full_nt && k >= 8 * stream_stages * bk_a && (m <= skinny || n <= skinny)) {
        const int64_t wave_n = int64_t(num_sms) * cols;
        // Preserve at least seven eighths of the rounded N extent.
        const auto waves = ceil_div<int64_t>(n, wave_n);
        const bool stream_a = n <= skinny && m >= int64_t(num_sms) * rows;
        const bool stream_b = m <= skinny && n % 128 != 0 && 8LL * n >= 7 * waves * wave_n;
        if (stream_a || stream_b) {
            const int tile_m = stream_a ? rows : skinny;
            const int tile_n = stream_a ? skinny : cols;
            const int tile_k = stream_a ? bk_a : bk_b;
            const auto smem = deep_gemm_bf16_common::get_smem_config(stream_stages, k, tile_m, tile_n, tile_k, 2);
            if (std::get<0>(smem) <= prop.sharedMemPerBlockOptin)
                return {num_sms, tile_m, tile_n, tile_k, skinny, stream_a ? skinny : 32, stream_stages, smem};
        }
    }

    // In compact mode m bounds every replay, not the current valid row count.
    // The ends stay on device. Use the capacity only to estimate tile reuse
    // and the maximum output footprint, never to infer expert boundaries.
    if (m % bm != 0 && !(full_nt && m >= int64_t(groups) * bm && k >= 16 * bk &&
                         int64_t(m) * n >= prop.l2CacheSize))
        return fallback;

    const int64_t k_tiles = ceil_div(int64_t(k), int64_t(bk));
    const int64_t wide_tiles = int64_t(m / bm) * ceil_div(int64_t(n), int64_t(bn));
    const int64_t waves = ceil_div(wide_tiles, int64_t(num_sms));
    // For compact groups, use a narrow full-C tile when A/B traffic per wide
    // tile is at most twice the cost of reading C and writing D.
    if (use_psum_layout && int64_t(k) * (bm + bn) <= 4LL * bm * bn) {
        // One square tile shares A across four narrow strips. Require
        // enough capacity for two M tiles per expert on average even at
        // one-quarter fill. Only the device knows the actual row counts.
        const bool reuse_wide = full_nt && n % wide_bn == 0 && n >= 8 * wide_bn &&
                                int64_t(m) * n >= prop.l2CacheSize / 2 &&
                                m >= 8LL * groups * bm && k >= 4 * bk;
        if (!reuse_wide) {
            bn = 64;
            stages = 2;
            // An equal-area square cuts A/B storage from 80 to 64 KiB.
            // For C and D fitting in L2, require another K step after the
            // initial fill and at least two M tiles per expert on average.
            const bool reuse_square = int64_t(m) * n >= prop.l2CacheSize / 4 ||
                                      (k > stages * bk && m >= 2LL * groups * bm);
            if (full_nt && reuse_square && n % 128 == 0 && 2LL * n <= int64_t(num_sms) * bn)
                bm = bn = 128;
        }
    } else if (use_psum_layout) {
        if (n % bn != 0)
            return fallback;
        // A 256-square S3 and S4 both leave room for one resident CTA.
        // The fourth slot allows one more outstanding A/B pair for long NT
        // reductions. Retain the previous choice on restricted grids.
        const int64_t output_bytes = 2LL * m * n;
        constexpr int deep_stages = 4;
        constexpr int deep_bytes = deep_stages * (2 * wide_bn) * bk * sizeof(uint16_t);
        const bool long_nt = full_nt && prefer_deep_grouped_square(m, n, k, groups);
        if ((long_nt && prop.sharedMemPerBlockOptin >= deep_bytes) ||
            output_bytes < 2LL * prop.l2CacheSize ||
            (num_sms != prop.multiProcessorCount && waves >= k_tiles))
            stages = deep_stages;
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
    if (std::get<0>(smem) > prop.sharedMemPerBlockOptin)
        return fallback;
    return {num_sms, bm, bn, bk, 64, bn == wide_bn ? 64 : 32, stages, smem};
}

static Config get_grouped_bf16_with_c_config(int m, int n, int k, int groups, int num_sms,
                                             bool use_psum_layout, bool aligned_cd, bool b_is_mn_major) {
    bool from_lut = false;
    const auto fallback = deep_gemm_bf16_common::get_best_configs(
        m, n, k, 1, num_sms, GemmType::MGroupedContiguous, 256, &from_lut);
    if (from_lut || !aligned_cd || n % 8 != 0 || k % 8 != 0)
        return fallback;
    const auto prop = device_runtime->get_prop();
    if (prop->major != 8 || prop->minor != 9)
        return fallback;
    auto best = get_wide_grouped_bf16_config(m, n, k, groups, num_sms, use_psum_layout,
                                               b_is_mn_major, *prop, fallback);

    // Only compact scheduling rounds each expert to whole tiles. Row IDs
    // can split a CTA into serial spans. Keep the original dispatch for
    // those spans and for manually restricted grids.
    constexpr int parent_m = 128, bk = 64;
    if (!use_psum_layout || num_sms != prop->multiProcessorCount || std::get<1>(best) != parent_m)
        return best;

    const int parent_n = std::get<2>(best);
    // Share A across two strips for tall outputs. With streaming weights,
    // deepen a square tile without splitting M or changing the B footprint.
    constexpr int square_stages = 3;
    const int64_t weight_bytes = 2LL * n * k;
    const bool tall = m >= 2LL * groups * parent_m && int64_t(m / parent_m) * (n / parent_m) * 4 >= num_sms;
    const bool streaming = !b_is_mn_major && parent_n == parent_m && m > parent_m / 2 &&
                           weight_bytes >= prop->l2CacheSize / 2 && 2LL * n >= int64_t(num_sms) * parent_m;
    if (parent_n >= 64 && parent_n <= parent_m && n % parent_m == 0 &&
        k >= 4 * square_stages * bk && (tall || streaming)) {
        // S3 and S4 both keep two resident CTAs on this square tile.
        const int stages = streaming ? 4 : square_stages;
        const auto smem = deep_gemm_bf16_common::get_smem_config(stages, k, parent_m, parent_m, bk, 2);
        if (std::get<0>(smem) <= prop->sharedMemPerBlockOptin)
            return {num_sms, parent_m, parent_m, bk, 32, 64, stages, smem};
    }

    // A dense estimate can leave CUs idle. Halve the longer tile axis
    // when each expert has enough work on average, or the smaller M tile
    // still covers the whole buffer even with only one active expert.
    if (!b_is_mn_major && std::get<0>(best) < num_sms && parent_n >= 32 && parent_n <= 256 &&
        n % parent_n == 0 && k >= 2 * bk) {
        constexpr int thin_k = 128, thin_stages = 5;
        const bool thin = groups > 1 && m <= parent_m / 2 && parent_n == 32 &&
                          k >= 8 * thin_stages * thin_k && weight_bytes >= prop->l2CacheSize / 2;
        if (thin || m >= 2LL * groups * parent_m) {
            const int bm = parent_n > parent_m ? parent_m : parent_m / 2;
            const int bn = std::min(parent_n, parent_m);
            const int tile_k = thin ? thin_k : bk;
            const int stages = thin ? thin_stages : (bn == 32 ? 4 : 3);
            const int wm = bn == 32 ? 16 : 32;
            const int wn = bm == parent_m ? 64 : std::min(32, bn / 2);
            const auto smem = deep_gemm_bf16_common::get_smem_config(stages, k, bm, bn, tile_k, 2);
            if (std::get<0>(smem) <= prop->sharedMemPerBlockOptin)
                return {num_sms, bm, bn, tile_k, wm, wn, stages, smem};
        }
    }

    const bool single_k = k <= bk, single_m = m <= parent_m;
    // For short K, split only if the CTA area shrinks. Otherwise require
    // four or more turns of a four-stage pipeline and aligned N tiles.
    if (single_k) {
        if (parent_n < 64)
            return best;
    } else if (k < 16 * bk || n % 128 != 0 || (!single_m && (parent_n != 256 || n % 256 != 0))) {
        return best;
    }

    // Prefix ends live on the device and can change at each graph replay.
    // Bound the work without reading them. Each active expert needs one
    // row for its first M tile and another BM rows for every extra tile.
    const auto max_m_tiles = [](int64_t rows, int64_t active, int bm) {
        return active + (rows - active) / bm;
    };
    struct Estimate {
        double distributed = 0, hot = 0, underfilled = 0;
        int64_t m_tiles_per_wave = 0;
        bool tail_risk = false;
    };
    const auto estimate = [&](const Config& cfg) -> Estimate {
        const auto& [cus, bm, bn, tile_k, wm, wn, stages, smem] = cfg;
        const int bytes = std::get<0>(smem);
        if (bytes > prop->sharedMemPerBlockOptin)
            return {};
        const auto occ = estimate_gemm_occupancy(
            bm, bn, tile_k, wm, wn, tile_k, bytes, 16, 16, 32, prop->sharedMemPerMultiprocessor,
            prop->maxThreadsPerBlock, prop->maxThreadsPerMultiProcessor / prop->warpSize,
            prop->regsPerMultiprocessor / prop->warpSize);
        if (!occ.occ)
            return {};
        const auto nt = ceil_div<int64_t>(n, bn);
        const auto kt = ceil_div<int64_t>(k, tile_k);
        const int busy = std::min(occ.we_per_cu, occ.occ * occ.warps_per_cta);
        const bool full_c = (stages - 1) * (bm + bn) * tile_k >= bm * bn;
        // Full-C candidates have 32 or 64 columns per warp within an AIU
        // strip. The 32-column fallback cannot use the two-atom exchange.
        const int stores = !full_c ? 4 : (bn >= 64 && kt > stages ? 1 : 2);
        const int per_cta = std::min(occ.we_per_cu, occ.warps_per_cta);
        const double engines = double(num_sms) * occ.we_per_cu;
        const double scale = engines / (double(cus) * busy);
        const int64_t grid = int64_t(cus) * occ.occ;
        const auto cost = [&](int64_t rows, int64_t experts) {
            const auto active = std::min(rows, experts);
            const auto mt = max_m_tiles(rows, active, bm);
            // Use BF16 words as common units. The measured M890P ratio
            // is about 160 MACs/word. Charge at least one CTA of work.
            const double issue = std::max(mt * nt * scale, engines / per_cta);
            const double mma = issue * bm * bn * kt * tile_k / 160.0;
            // A repeats along N, B along M. When splitting a single
            // parent M tile, count B once only if both halves fit in a wave.
            const auto b_tiles = single_m && 2 * nt <= grid ? active : mt;
            const double inputs = double(rows) * (single_m ? 1 : nt) + double(b_tiles) * n;
            const double ab = inputs * k * scale;
            // Expose one pipeline slot plus C traffic and relative store count.
            const auto depth = std::min<int64_t>(stages, kt);
            return std::max(mma, ab) + std::min(mma, ab) / depth + double(rows) * n * (1 + stores);
        };
        // The first M tile crossing a wave boundary leaves a sparse
        // tail if more than 1/8 of its N tiles already fit.
        const bool crosses_wave = grid / nt < max_m_tiles(m, std::min(m, groups), bm);
        const bool tail_risk = crosses_wave && 8 * (grid % nt) > nt;
        return {cost(m, groups), cost(m, 1), cost(ceil_div<int64_t>(m, 4), groups),
                grid / nt, tail_risk};
    };

    const auto base = estimate(best);
    if (base.distributed == 0)
        return best;
    // Require a 4% improvement over the parent on distributed work.
    double best_cost = 0.96 * base.distributed;
    const auto consider = [&](int bm, int bn, int warp_n, int stages) {
        // Splitting a hot expert in M can reload B. Widening N can
        // reduce parallelism when only one expert is active. In either
        // case require room for two experts' weights in L2.
        if (single_m && !single_k && (m > bm || bn > parent_n) && weight_bytes >= prop->l2CacheSize / 2)
            return;
        if (4LL * n < 3LL * ceil_div<int64_t>(n, bn) * bn)
            return;
        const auto smem = deep_gemm_bf16_common::get_smem_config(stages, k, bm, bn, bk, 2);
        // Four M warps reduce the live accumulator count for K-major
        // weights on the small square and wide rectangular tiles.
        const bool split_m = !b_is_mn_major && ((stages == 3 && (bm == 64 || (bn == 512 && n >= k))) ||
                                                (stages == 4 && bn == 256));
        const int warp_m = bm / (split_m ? 4 : 2);
        const Config candidate{num_sms, bm, bn, bk, warp_m, warp_n, stages, smem};
        const auto trial = estimate(candidate);
        if (trial.distributed == 0 || trial.distributed >= best_cost)
            return;
        // One hot expert can require a second M tile even when every
        // other expert has one row. Count it against the parent's wave.
        if (single_m && stages > 2 && trial.tail_risk &&
            trial.m_tiles_per_wave < base.m_tiles_per_wave + (m > bm))
            return;
        // Do not widen an underfilled grid. Comparing waves using a
        // reduced parent CU count would overstate the new tile's benefit.
        if (bm == parent_m && bn > parent_n &&
            (std::get<0>(fallback) != num_sms ||
             trial.m_tiles_per_wave < std::max<int64_t>(1, base.m_tiles_per_wave)))
            return;
        // Deepening the same rectangle costs a resident CTA. If many
        // M tiles fit in one wave, sparse routes can leave it idle.
        if (bm == parent_m && bn == parent_n && trial.m_tiles_per_wave > stages)
            return;

        // Rank by distributed work, but veto any loss on a hot
        // expert or a quarter-full buffer.
        if (trial.hot >= base.hot || trial.underfilled >= base.underfilled)
            return;
        best_cost = trial.distributed;
        best = candidate;
    };
    if (single_k || single_m) {
        // One retired slot holds all of C. For long K, keep S2 only
        // for a full CU grid and no risk of splitting a hot expert.
        if (single_k || (m <= 64 && std::get<0>(best) == num_sms))
            consider(64, 64, 32, 2);
        if (!single_k)
            consider(64, 64, 32, 3);
        // S4 fits four CTAs per CU. When the column blocks of one expert
        // fill over two thirds of this resident grid, three experts still
        // fit in three waves, with two more K slots than S2.
        if (!single_k && !b_is_mn_major && std::get<1>(best) == 64 && std::get<2>(best) == 64 &&
            std::get<6>(best) == 2 && weight_bytes >= prop->l2CacheSize / 2) {
            constexpr int tile = 64, stages = 4;
            const auto smem = deep_gemm_bf16_common::get_smem_config(stages, k, tile, tile, bk, 2);
            const int64_t cols = ceil_div<int64_t>(n, tile);
            const int64_t grid = int64_t(num_sms) * (prop->sharedMemPerMultiprocessor / std::get<0>(smem));
            if (std::get<0>(smem) <= prop->sharedMemPerBlockOptin && 3 * cols > 2 * grid && cols < grid)
                return {num_sms, tile, tile, bk, 16, 32, stages, smem};
        }
    } else {
        // Keep the number of expert-local M tiles fixed. Widening M can
        // waste a full wave on a nearly empty preallocated buffer.
        const bool compact_output = m <= int64_t(groups) * parent_m && 2LL * m * n <= 2LL * prop->l2CacheSize;
        // S3 and S4 hold all of C. Use 16 warps for a K-major weight
        // that cannot stay in L2 with a second expert's weights. Leave
        // space for one strip of A, C and D from a single hot expert.
        const int64_t strip_bytes = 2LL * parent_m * (k + 2LL * n);
        if (compact_output)
            consider(128, 256, 64, 4);
        else if (!b_is_mn_major && weight_bytes > prop->l2CacheSize / 2 &&
                 weight_bytes <= prop->l2CacheSize - strip_bytes && 2LL * k >= n)
            consider(128, 256, 32, 3);
        // With one active expert, 512 columns pay off only for streaming
        // K-major weights. A shorter strip retains more parallel CTAs.
        if (!b_is_mn_major && n % 512 == 0 && weight_bytes >= prop->l2CacheSize)
            consider(128, 512, 64, 3);
        else
            consider(128, 384, 64, 3);
    }
    return best;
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
        cfg = get_grouped_bf16_with_c_config(
            m, n, k, num_groups, num_sms, use_psum_layout, cd_address_bits % 16 == 0, BIsMNMajor);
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
    cutlass::bfloat16_t* input_b = reinterpret_cast<cutlass::bfloat16_t*>(rhs.data_ptr<at::BFloat16>());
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
                        use_psum_layout ? "MGroupedContiguousWithPsumLayout" : "MGroupedContiguous",
                        "Default", kernel_name, enable_sbo_overlap, with_c, stage_c},
        .launch_args = {grid, block, SMSIZE},
        .kernel_params = params};
    if (stage_c && !configs.has_value() && use_psum_layout && !BIsMNMajor && block_k == 64 &&
        num_sms_new == device_runtime->get_prop()->multiProcessorCount) {
        // Only default compact NT tiles opt into ordered A/B issue.
        const bool deep = num_stages == 4 && prefer_deep_grouped_square(m, n, k, num_groups);
        const bool square = block_m == 256 && block_n == 256 && (num_stages == 3 || deep);
        const bool wide_n = block_m == 128 && block_n == 512 && num_stages == 3 && n >= k;
        args.launch_info.ordered_ab = square || wide_n;
    }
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
