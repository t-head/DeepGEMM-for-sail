#pragma once
#include <torch/extension.h>
#include "../../utils/utils.hpp"
#include "../../utils/layout.hpp"
#include "bf16_gemm.hpp"
#include "fp4_gemm.hpp"
#include "fp8_gemm.hpp"
#include "int8_gemm.hpp"
#include "../../jit/compiler.hpp"
#include "../../jit/kernel_runtime.hpp"
#include <deep_gemm/impls/dense_fused_args.hpp>

namespace deep_gemm::dense_fused {
template <class Params>
struct DenseRuntime : LaunchRuntime<DenseRuntime<Params>> {
    struct Args {
        LaunchArgs launch_args;
        const char* name;
        std::string function;
        Params params;
        bool cooperative = false;
    };
    static std::string generate_impl(const Args& args) {
        if constexpr (std::is_same_v<Params, AddNormArgs>) {
            return fmt::format(R"(
#include <deep_gemm/experimental/bf16_gemm_nt_with_add_norm.cuh>
using namespace deep_gemm::dense_fused;
static_assert(sizeof(AddNormArgs) == {});
extern "C" __global__ __launch_bounds__({}, 1) void {}(AddNormArgs p) {{
    extern __shared__ __align__(128) char smem[];
    deep_gemm::dense_fused::{}(p, smem);
}}
)", sizeof(Params), args.launch_args.block_dim.x, args.name, args.function);
        }
        constexpr const char* type = [] {
            if constexpr (std::is_same_v<Params, AddNormArgs>) return "AddNormArgs";
            if constexpr (std::is_same_v<Params, SwiGLUArgs>) return "SwiGLUArgs";
            if constexpr (std::is_same_v<Params, PrepareArgs>) return "PrepareArgs";
            if constexpr (std::is_same_v<Params, BlockArgs>) return "BlockArgs";
            if constexpr (std::is_same_v<Params, W4A8TileArgs>) return "W4A8TileArgs";
            if constexpr (std::is_same_v<Params, W4A8BiasDecodeArgs>) return "W4A8BiasDecodeArgs";
            if constexpr (std::is_same_v<Params, RepackArgs>) return "RepackArgs";
            static_assert(std::is_same_v<Params, AddNormArgs> || std::is_same_v<Params, SwiGLUArgs> ||
                          std::is_same_v<Params, PrepareArgs> || std::is_same_v<Params, BlockArgs> ||
                          std::is_same_v<Params, W4A8BiasDecodeArgs> || std::is_same_v<Params, W4A8TileArgs> ||
                          std::is_same_v<Params, RepackArgs>);
        }();
        constexpr const char* header = std::is_same_v<Params, SwiGLUArgs>
            ? "deep_gemm/experimental/bf16_gemm_nt_with_swiglu.cuh" : "deep_gemm/impls/dense_fused.cuh";
        return fmt::format(R"(
#include <{}>
using namespace deep_gemm::dense_fused;
static_assert(sizeof({}) == {});
extern "C" __global__ void {}({} p) {{ deep_gemm::dense_fused::{}(p); }}
)", header, type, sizeof(Params), args.name, type, args.function);
    }
    static void launch_impl(const KernelHandle& kernel, LaunchConfigHandle config, Args args) {
        if (get_env<int>("show_log")) {
            const auto& launch = args.launch_args;
            printf("%s: %s grid=(%u,%u,%u) threads=%u shared_bytes=%d\n", args.name, args.function.c_str(),
                   launch.grid_dim.x, launch.grid_dim.y, launch.grid_dim.z, launch.block_dim.x, launch.smem_size);
        }
        LaunchAttrHandle attr{};
        if (args.cooperative) {
#if HGGCRT_VERSION >= 12080 and defined(DG_JIT_USE_RUNTIME_API)
            attr.id = hggcLaunchAttributeCooperative;
            attr.val.cooperative = 1;
#else
            attr.id = HG_LAUNCH_ATTRIBUTE_COOPERATIVE;
            attr.value.cooperative = 1;
#endif
            config.attrs = &attr;
            config.numAttrs = 1;
        }
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.params));
    }
    static auto compile_key(const Args& args) { return args.function; }
    static void run(const Args& args) {
        const auto kernel = compiler->build_cached<DenseRuntime>(args.name, args);
        if (args.cooperative && !is_compile_only()) {
            auto limited = args;
            int resident = 0;
#if HGGCRT_VERSION >= 12080 and defined(DG_JIT_USE_RUNTIME_API)
            DG_HGGC_RUNTIME_CHECK(hggcFuncSetAttribute(
                kernel->kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, args.launch_args.smem_size));
            DG_HGGC_RUNTIME_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(
                &resident, kernel->kernel, args.launch_args.block_dim.x, args.launch_args.smem_size));
#else
            DG_HGGC_DRIVER_CHECK(lazy_hgFuncSetAttribute(
                kernel->kernel, HG_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, args.launch_args.smem_size));
            DG_HGGC_DRIVER_CHECK(hgOccupancyMaxActiveBlocksPerMultiprocessor(
                &resident, kernel->kernel, args.launch_args.block_dim.x, args.launch_args.smem_size));
#endif
            TORCH_CHECK(resident > 0, "No resident blocks for cooperative AddNorm");
            limited.launch_args.grid_dim.x = std::min(limited.launch_args.grid_dim.x, unsigned(resident * get_num_sms()));
            DenseRuntime::launch(kernel, limited);
            return;
        }
        DenseRuntime::launch(kernel, args);
    }
};

using Tensor = torch::Tensor;

// Limit the number of K partitions by the available parallelism. Each
// additional 16-row tile reuses B but also increases live accumulator state.
// Keep at least two K128 panels per warp to amortize the reduction.
static void launch_w4_bias_stripe(const W4A8TileArgs& p) {
    constexpr int tile = 16;
    const int reuse = p.m > tile ? 2 : 1;
    const int strips = ceil_div(p.m, reuse * tile);
    const auto grid = int64_t(p.n / tile) * strips;
    const int warps = get_num_sms() * (reuse == 1 ? 48 : 32);
    int parts = 1;
    while (parts < 8 && 2 * parts * grid <= warps && 2 * parts <= p.k / 256)
        parts *= 2;
    const auto fn = fmt::format("w4a8_bias_stripe<{}, {}>", parts, reuse);
    DenseRuntime<W4A8TileArgs>::run({{dim3(p.n / tile, strips), dim3(32 * parts), 0}, "w4_row_bias_stripe", fn, p});
}

// Dense W4A8 has one weight matrix and no expert routing. Decode directly on
// the caller stream, then use the dense mixed-format MMA with a row epilogue.
static bool try_w4a8_bias(const Tensor& a, const Tensor& sa, const Tensor& b, const Tensor& sb,
                         const Tensor& out, const Tensor& bias, float inv_scale) {
    const int m = a.size(0), n = b.size(0), k = a.size(1);
    constexpr int64_t kMaxDecodeBytes = 256LL << 20;
    if (reinterpret_cast<uintptr_t>(a.data_ptr()) % 128 ||
        reinterpret_cast<uintptr_t>(b.data_ptr()) % 16 ||
        (reinterpret_cast<uintptr_t>(out.data_ptr()) | reinterpret_cast<uintptr_t>(bias.data_ptr())) % 4)
        return false;
    if (m <= 64 && k >= 128 && reinterpret_cast<uintptr_t>(sb.data_ptr()) % 4 == 0) {
        W4A8TileArgs p{{static_cast<const uint8_t*>(a.data_ptr()), b.data_ptr<uint8_t>(),
                        {sa.data_ptr(), 1, 0, 1, k, false}, {sb.data_ptr(), 0, 0, 1, 32, false},
                        bias.data_ptr(), out.data_ptr(), k, k / 2, 0, n, m, n, k}, inv_scale};
        launch_w4_bias_stripe(p);
        return true;
    }
    // Preserve the streamed implementation when the decoded matrix is too large.
    if (int64_t(n) * k > kMaxDecodeBytes)
        return false;
    auto decoded = torch::empty({n, k}, a.options().dtype(at::kFloat8_e5m2));
    auto scale_a = torch::empty({m}, sa.options());
    auto scale_b = torch::empty({n}, sa.options());
    W4A8BiasDecodeArgs p{b.data_ptr<uint8_t>(), sb.data_ptr<uint8_t>(), sa.data_ptr<float>(),
                         static_cast<uint8_t*>(decoded.data_ptr()), scale_a.data_ptr<float>(),
                         scale_b.data_ptr<float>(), m, n, k, inv_scale};
    const int blocks = (std::max(n * (k / 32), m) - 1) / 256 + 1;
    DenseRuntime<W4A8BiasDecodeArgs>::run({{dim3(blocks), dim3(256), 0}, "w4a8_bias_decode",
                                           "decode_w4a8_bias", p});
    gemm_a8w8_per_channel_nt(a, scale_a, decoded, scale_b, out, m, n, k, std::nullopt, &bias);
    return true;
}

using Pair = std::pair<Tensor, Tensor>;
using Addend = std::optional<Tensor>;
using Recipe = std::tuple<int, int, int>;
using OperandRecipe = std::pair<int, int>;

// Checks that tensor `a` resides on the caller's current M890P device. Raises a
// Torch error for an unsupported device or a device mismatch.
static void check_board(const Tensor& a) {
    int device;
    DG_HGGC_RUNTIME_CHECK(hggcGetDevice(&device));
    TORCH_CHECK(a.is_cuda() && a.get_device() == device && is_ppu1v5_device(),
                "This operator requires the current Zhenwu M890P device (PPU 1.5)");
}

// Returns whether the byte spans of tensors `a` and `b` intersect. Empty
// tensors have no span; gaps within a strided view count toward its span.
static bool overlaps(const Tensor& a, const Tensor& b) {
    if (!a.numel() || !b.numel()) return false;
    // Returns the half-open byte range covering all elements of strided tensor
    // `t`.
    auto span = [](const Tensor& t) {
        uint64_t extent = 1;
        for (int i = 0; i < t.dim(); ++i) extent += (t.size(i) - 1) * t.stride(i);
        const auto first = reinterpret_cast<uintptr_t>(t.data_ptr());
        return std::make_pair(first, first + extent * t.element_size());
    };
    const auto x = span(a), y = span(b);
    return x.first < y.second && y.first < x.second;
}

// Validates `sf` for an operand with `rows` rows and `k` logical columns. The
// pair `recipe` gives rows and K elements per scale group. A `segmented`
// operand requires packed UE8M0. Returns a descriptor borrowing the scale data
// and its strides.
static Scales check_scales(const Tensor& sf, int rows, int k, OperandRecipe recipe, bool segmented) {
    const auto [gr, gk] = recipe;
    const bool packed = sf.scalar_type() == torch::kInt;
    TORCH_CHECK(gr > 0 && (gk == 32 || gk == 128), "Expected positive row granularity and K granularity 32 or 128");
    TORCH_CHECK(packed || (!segmented && sf.scalar_type() == torch::kFloat), "Invalid scale dtype");
    const int width = (packed ? 4 : 1) * gk;
    TORCH_CHECK(sf.dim() == 2 && sf.size(0) == ceil_div(int64_t(rows), int64_t(gr)) &&
                sf.size(1) == ceil_div(int64_t(k), int64_t(width)), "Invalid scale shape");
    if (packed && sf.numel()) {
        TORCH_CHECK((sf.size(0) == 1 || sf.stride(0) == 1) &&
                    sf.stride(1) >= sf.size(0) && sf.stride(1) % 4 == 0, "Expected MN-major aligned packed UE8M0");
    }
    return {sf.data_ptr(), sf.stride(0), sf.stride(1), gr, gk, packed};
}

// Restore tiles whose scale range requires FP32 per-group accumulation.
static void repair_product(const Tensor& d, BlockArgs args, bool segmented, bool a4, bool b4,
                           bool general_scales, bool column_tail) {
    const auto output = d.scalar_type() == torch::kFloat ? "float" : "BF16";
    if (!segmented && !general_scales && args.addend && args.pitch_c == 0) {
        constexpr int kStrip = 1024, kThreads = 128;
        const auto fn = fmt::format("repair_bias_rect<{}, {}, {}, {}>", a4, b4, output, column_tail);
        DenseRuntime<BlockArgs>::run({{dim3(ceil_div(args.n, kStrip), ceil_div(args.m, kStrip)), dim3(kThreads), 0},
                                       "repair_bias_rect", fn, args});
        return;
    }
    const auto fn = column_tail
        ? fmt::format("repair_scaled_tiles<{}, {}, {}, {}, {}, true>", segmented, a4, b4, output, general_scales)
        : fmt::format("repair_scaled_tiles<{}, {}, {}, {}, {}>", segmented, a4, b4, output, general_scales);
    // Divide the available M tiles among the device's 128-thread CTA slots.
    // Capping each strip at eight tiles bounds the serial work on flagged rows.
    constexpr int threads = 128;
    const int m_tiles = ceil_div(args.m, 64), n_tiles = column_tail ? ceil_div(args.n, 64) : args.n / 64;
    const auto prop = device_runtime->get_prop();
    const int64_t slots = int64_t(device_runtime->get_num_simt_sms()) *
                          (prop->maxThreadsPerMultiProcessor / threads);
    const int tiles_per_strip = int(std::clamp<int64_t>(
        ceil_div(int64_t(m_tiles) * n_tiles, std::max<int64_t>(1, slots)), 1, 8));
    DenseRuntime<BlockArgs>::run({{dim3(n_tiles, ceil_div(m_tiles, tiles_per_strip)), dim3(threads), 0},
                                   "repair_scaled_tiles", fn, args});
}

// Prepare input once per matrix instead of promoting every K32 partial dot
// once per output. No hidden tensor cache: all scratch lives on this stream.
// Writes the scaled product of operands `x` and `w` plus optional addend `c` to
// `d`. The descriptor `args` supplies their pointers, scales, strides and
// dimensions. Flags `a4` and `b4` identify packed FP4 operands; `segmented`
// selects the padded A layout and `general_scales` enables arbitrary supported
// scale groups. Rows unsafe to prepare in BF16 are recomputed.
static void prepared_product(const Tensor& x, const Tensor& w, const Tensor& d,
                             const Addend& c, BlockArgs args, bool segmented, bool a4, bool b4,
                             bool general_scales) {
    auto row_flags = torch::empty({int64_t(args.m) + args.n},
                                  x.options().dtype(torch::kUInt8));
    args.unsafe_a = row_flags.data_ptr<uint8_t>();
    args.unsafe_b = args.unsafe_a + args.m;
    const auto bf16_options = x.options().dtype(torch::kBFloat16);
    auto lhs = torch::empty({args.m, args.k}, bf16_options);
    auto rhs = torch::empty({args.n, args.k}, bf16_options);
    constexpr int rows_per_block = 4;
    const int blocks_a = ceil_div(args.m, rows_per_block);
    auto flags = row_flags.data_ptr<uint8_t>();
    PrepareArgs prep{
        {args.a, args.sa, lhs.data_ptr(), flags, args.pitch_a, args.m, args.k},
        {args.b, args.sb, rhs.data_ptr(), flags + args.m,
         args.pitch_b, args.n, args.k}, blocks_a};
    const auto prepare = fmt::format("prepare_operands<{}, {}, {}, {}>", a4, b4, segmented, general_scales);
    DenseRuntime<PrepareArgs>::run({{dim3(blocks_a + ceil_div(args.n, rows_per_block)), dim3(128), 0},
                                    "prepare_scaled_operands", prepare, prep});
    // BF16 preparation preserves the input within the checked scale range.
    bf16_gemm(lhs, rhs, d, args.m, args.n, args.k, std::nullopt, c);
    const bool column_tail = args.n % 64 != 0;
    repair_product(d, args, segmented, a4, b4, general_scales, column_tail);
}

// Returns a K-contiguous view or copy of the 2D byte operand `t`. Accepts unit
// K stride or the dense transpose of a contiguous matrix.
static Tensor k_major_operand(const Tensor& t) {
    if (t.stride(-1) == 1) return t;
    TORCH_CHECK(t.dim() == 2 && t.t().is_contiguous(), "Expected a K-major or dense MN-major operand");
    TORCH_CHECK(t.size(0) <= INT_MAX - 64 && t.size(1) <= INT_MAX - 64, "MN-major dimensions too large");
    const int rows = int(t.size(0)), k = int(t.size(1));
    if (rows % 4 || k % 4 || reinterpret_cast<uintptr_t>(t.data_ptr()) % 4) return t.contiguous();
    auto packed = torch::empty({rows, k}, t.options());
    if (packed.numel()) {
        RepackArgs args{static_cast<const uint8_t*>(t.data_ptr()), static_cast<uint8_t*>(packed.data_ptr()), rows, k};
        DenseRuntime<RepackArgs>::run({{dim3(ceil_div(k, 64), std::min(65535, ceil_div(rows, 64))), dim3(256), 0},
                                      "transpose_mn_e4m3", "transpose_mn_words<false>", args});
    }
    return packed;
}

// Writes the scaled NT product of (values, scales) pairs `a` and `b` to `d`,
// adding optional `c` as a broadcast row or a full matrix. Use `recipe` for
// shared (A rows, B rows, K) scale groups, or `ra` and `rb` for per-operand
// (rows, K) groups. The raw entry requires `segmented` to be false.
static void raw_gemm(const Pair& a, const Pair& b, const Tensor& d, const Addend& c,
                     const std::optional<Recipe>& recipe,
                     const std::optional<OperandRecipe>& ra, const std::optional<OperandRecipe>& rb,
                     bool segmented) {
    TORCH_INTERNAL_ASSERT(!segmented);
    check_board(a.first);
    TORCH_CHECK(a.first.dim() == (segmented ? 3 : 2) && b.first.dim() == 2 && d.dim() == 2, "Invalid GEMM tensor ranks");
    // An int8 tensor stores two packed E2M1 values per byte in this API.
    const bool a_is_fp4 = a.first.scalar_type() == torch::kInt8;
    const bool b_is_fp4 = b.first.scalar_type() == torch::kInt8;
    for (const auto& t : {b.first, a.second, b.second, d})
        TORCH_CHECK(t.device() == a.first.device(), "GEMM operands must share a device");
    TORCH_CHECK((a_is_fp4 || a.first.scalar_type() == torch::kFloat8_e4m3fn) &&
                (b_is_fp4 || b.first.scalar_type() == torch::kFloat8_e4m3fn), "Expected E4M3FN or packed E2M1 int8");
    TORCH_CHECK((!a_is_fp4 || a.first.stride(-1) == 1) && (!b_is_fp4 || b.first.stride(-1) == 1),
                "Packed FP4 operands must be K-major");
    TORCH_CHECK(!overlaps(d, a.first) && !overlaps(d, b.first), "Output overlaps an input");
    const auto x = segmented ? a.first : k_major_operand(a.first);
    const auto w = segmented ? b.first : k_major_operand(b.first);
    const auto m = x.size(0), n = w.size(0), k = w.size(1) * (b_is_fp4 ? 2 : 1);
    TORCH_CHECK(m <= int64_t(65535) * 16 && n <= INT_MAX - 64 && k <= INT_MAX - 32 && k % 32 == 0,
                "Unsupported GEMM dimensions for the 2D launch grid");
    TORCH_CHECK(d.sizes() == at::IntArrayRef({m, n}) && d.stride(1) == 1 &&
                (m <= 1 || d.stride(0) >= n) &&
                (d.scalar_type() == torch::kBFloat16 || d.scalar_type() == torch::kFloat), "Invalid GEMM output");
    TORCH_CHECK(x.stride(-1) == 1 && w.stride(1) == 1, "Raw quantized data must be K-major");
    if (segmented) {
        TORCH_CHECK(!a_is_fp4 && !b_is_fp4 && k > 0 && x.size(1) * 256 == k && x.size(2) == 256 && x.stride(1) == 384 &&
                    x.stride(0) == x.size(1) * 384 && d.scalar_type() == torch::kBFloat16, "Invalid segmented layout or dtype");
    } else {
        TORCH_CHECK(x.size(1) * (a_is_fp4 ? 2 : 1) == k, "Logical K mismatch");
    }
    TORCH_CHECK(ra.has_value() == rb.has_value() && !(recipe && ra), "Use a shared recipe or both operand recipes");
    const auto shared = recipe.value_or(Recipe{1, b.second.scalar_type() == torch::kFloat ? 128 : 1, 128});
    // Mirror the dense FP8 entry. A single FP32 scale per row spans the full reduction.
    const bool channelwise = c && !recipe && !ra && !rb && !a_is_fp4 && !b_is_fp4 && k > 0 &&
        a.second.scalar_type() == torch::kFloat && b.second.scalar_type() == torch::kFloat &&
        a.second.sizes() == at::IntArrayRef({m, 1}) && b.second.sizes() == at::IntArrayRef({n, 1});
    const auto row_scales = [k](const Tensor& sf) {
        return Scales{sf.data_ptr(), sf.stride(0), 0, 1, int(k), false};
    };
    // Raw W4A8 tails outside the packed-weight layout can still consume one scale per A row.
    const bool mixed_row_scale = c && !a_is_fp4 && b_is_fp4 && k > 0 && ra &&
        *ra == OperandRecipe{1, int(k)} && a.second.scalar_type() == torch::kFloat &&
        a.second.sizes() == at::IntArrayRef({m, 1});
    const auto sa = channelwise || mixed_row_scale ? row_scales(a.second) :
        check_scales(a.second, m, k, ra.value_or(OperandRecipe{std::get<0>(shared), std::get<2>(shared)}), segmented);
    const auto sb = channelwise ? row_scales(b.second) :
        check_scales(b.second, n, k, rb.value_or(OperandRecipe{std::get<1>(shared), std::get<2>(shared)}), segmented);
    for (const auto& t : {a.second, b.second}) TORCH_CHECK(!overlaps(d, t), "Output overlaps an input");
    int64_t c_stride = 0;
    bool row_bias = false;
    if (c) {
        TORCH_CHECK(c->device() == d.device() && c->scalar_type() == d.scalar_type() && c->dim() == 2 &&
                    c->size(1) == n && c->stride(1) == 1, "Invalid C dtype, device or columns");
        const bool alias = c->data_ptr() == d.data_ptr() && c->sizes() == d.sizes() && c->strides() == d.strides();
        row_bias = c->size(0) == 1 && !alias;
        TORCH_CHECK((row_bias && c->is_contiguous()) || (!row_bias && c->sizes() == d.sizes()), "Invalid GEMM addend shape");
        TORCH_CHECK(alias || !overlaps(*c, d), "C and D overlap");
        c_stride = row_bias ? 0 : c->stride(0);
    }
    constexpr int kScaleBlock = 128;
    const bool blockwise = !sa.packed && !sb.packed && sa.gran_rows == 1 && sb.gran_rows == kScaleBlock &&
        sa.gran_k == kScaleBlock && sb.gran_k == kScaleBlock;
    // Limit only broadcast Bias. Full C (including in-place M=1) keeps the raw GEMM recipes.
    if (row_bias) {
        if (!a_is_fp4 && !b_is_fp4) {
            TORCH_CHECK(channelwise || blockwise, "FP8 row bias requires FP32 Blockwise or Channelwise scales");
        } else if (!a_is_fp4 && b_is_fp4) {
            TORCH_CHECK(mixed_row_scale && sb.gran_rows == 1 && sb.gran_k == 32,
                        "FP8 x FP4 row bias requires Channelwise A and Groupwise K32 B");
        } else {
            TORCH_CHECK(!b_is_fp4, "FP4 x FP4 row bias requires fp4_gemm_nt with uint8 inputs and FP32 bias");
        }
    }
    if (!m || !n) return;
    // The dense mainloop reads contiguous rows, and the epilogue stores BF16 pairs.
    // Keep the strided/FP32 fallback on the same one-scale-per-row descriptors.
    constexpr int kAiuLineBytes = 128;
    constexpr int kOutputPairBytes = 2 * sizeof(at::BFloat16);
    if (row_bias && channelwise && is_ppu1v5_device() && d.scalar_type() == torch::kBFloat16 && d.is_contiguous() &&
        x.is_contiguous() && w.is_contiguous() && a.second.is_contiguous() && b.second.is_contiguous() &&
        n % 2 == 0 && (reinterpret_cast<uintptr_t>(d.data_ptr()) |
                       reinterpret_cast<uintptr_t>(c->data_ptr())) % kOutputPairBytes == 0 &&
        (reinterpret_cast<uintptr_t>(x.data_ptr()) | reinterpret_cast<uintptr_t>(w.data_ptr())) % kAiuLineBytes == 0) {
        gemm_a8w8_per_channel_nt(x, a.second, w, b.second, d, m, n, k, std::nullopt, &*c);
        return;
    }
    const char* kind = segmented ? "segmented_k256" : "raw_scaled_gemm";
    const auto profile_guard = [&] {
        if (!profiling_enabled()) return HgtxRangeGuard();
        DgProfParam profile;
        profile.set_dense_fused_params(kind, m, n, k, current_stream());
        profile.add_params("a4", int(a.first.scalar_type() == torch::kInt8))
            .add_params("b4", int(b.first.scalar_type() == torch::kInt8))
            .add_params("with_c", int(c.has_value())).add_params("fp32_out", int(d.scalar_type() == torch::kFloat))
            .add_params("a_scale_rows", sa.gran_rows).add_params("b_scale_rows", sb.gran_rows)
            .add_params("a_scale_k", sa.gran_k).add_params("b_scale_k", sb.gran_k)
            .add_params("a_scale_packed", int(sa.packed)).add_params("b_scale_packed", int(sb.packed));
        if ((c && !row_bias) || !a.first.is_contiguous() || !b.first.is_contiguous() || !d.is_contiguous())
            profile.add_params("replayable", 0);
        return show_gemm_ut(profile);
    }();
    BlockArgs args{static_cast<const uint8_t*>(x.data_ptr()), static_cast<const uint8_t*>(w.data_ptr()), sa, sb,
                   c ? c->data_ptr() : nullptr, d.data_ptr(), x.stride(0), w.stride(0), c_stride, d.stride(0),
                   int(m), int(n), int(k)};
    constexpr int kOutputVector = 8;
    // Reuse the dense mainloop's predicated final K block. Scale tensors
    // already hold ceil(K / 128) groups, including the remainder.
    const bool blockwise_fp8_row_bias = row_bias && !segmented && get_ppu_arch() == AC_PPU0015 && !a_is_fp4 && !b_is_fp4 &&
        blockwise && k >= kScaleBlock &&
        d.scalar_type() == torch::kBFloat16 && d.is_contiguous() && n % kOutputVector == 0 &&
        x.is_contiguous() && w.is_contiguous() && b.second.is_contiguous() &&
        (reinterpret_cast<uintptr_t>(d.data_ptr()) | reinterpret_cast<uintptr_t>(c->data_ptr())) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(x.data_ptr()) % kScaleBlock == 0 &&
        reinterpret_cast<uintptr_t>(w.data_ptr()) % kScaleBlock == 0;
    if (blockwise_fp8_row_bias) {
        constexpr int kCompactWarpRows = 48;
        constexpr int kCompactTileRows = 2 * kCompactWarpRows;
        constexpr int kWideTileRows = 4 * kCompactWarpRows;
        constexpr int kSingleTileBaseRows = kScaleBlock;
        constexpr int kColsPerTile = 2 * kScaleBlock;
        constexpr int kStages = 4;
        constexpr int kPipelineRings = 2;
        const int sms = get_num_sms();
        const int64_t column_tiles = n / kColsPerTile;
        std::optional<ConfigTuple> bias_tile;
        // A wider row tile removes the second read of B and of the bias
        // once the column tiles can keep a full device wave occupied.
        if (n % kColsPerTile == 0 && column_tiles >= sms &&
            k / kScaleBlock >= kPipelineRings * kStages) {
            if (m > kSingleTileBaseRows && m <= kWideTileRows) {
                bias_tile = deep_gemm_fp8_common::make_config_result(
                    sms, k, kWideTileRows, kColsPerTile, kScaleBlock, kCompactWarpRows, 64, kStages);
            } else if (m > kSingleTileBaseRows / 2 && m <= kCompactTileRows) {
                bias_tile = deep_gemm_fp8_common::make_config_result(
                    sms, k, kCompactTileRows, kColsPerTile, kScaleBlock, kCompactWarpRows, 32, kStages);
            }
            if (bias_tile && std::get<0>(std::get<7>(*bias_tile)) >
                    device_runtime->get_prop()->sharedMemPerMultiprocessor)
                bias_tile.reset();
        }
        if (a.second.is_contiguous()) {
            fp8_gemm<true, true>(x, a.second, w, b.second, d, m, n, k, bias_tile, std::nullopt, &*c);
        } else {
            fp8_gemm<false, true>(x, a.second, w, b.second, d, m, n, k, bias_tile, std::nullopt, &*c);
        }
        return;
    }

    const auto output = d.scalar_type() == torch::kFloat ? "float" : "BF16";
    // Checks the base address and row stride of byte tensor `t` against the
    // requested byte `alignment`.
    auto aligned = [](const Tensor& t, int alignment) {
        return reinterpret_cast<uintptr_t>(t.data_ptr()) % alignment == 0 && t.stride(0) % alignment == 0;
    };
    const bool packed = k > 0 && k % 128 == 0 && n % 16 == 0 && sa.packed && sb.packed &&
                        sa.gran_rows == 1 && sb.gran_rows == 1 && sa.gran_k == 32 && sb.gran_k == 32 &&
                        aligned(x, a_is_fp4 ? 2 : 4) && aligned(w, b_is_fp4 ? 2 : 4);
    // A single row scale has zero K stride. Prepare both operands once
    // when a partial N tile cannot use preprocessed W4A8 weights.
    if (row_bias && mixed_row_scale && sb.packed && sb.gran_rows == 1 && sb.gran_k == 32 &&
        m > 1 && n % 16 == 0 && n % 64 != 0 && k % 128 == 0 &&
        d.scalar_type() == torch::kBFloat16 && d.is_contiguous() && aligned(x, 16) && aligned(w, 16) &&
        (reinterpret_cast<uintptr_t>(d.data_ptr()) | reinterpret_cast<uintptr_t>(c->data_ptr())) % 16 == 0) {
        prepared_product(x, w, d, c, args, false, false, true, true);
        return;
    }
    const bool small_grid_split = packed && m > 1 && m < 64 && k >= 4 * 128 &&
        ((m + 15) / 16) * ((n + 63) / 64) < get_num_sms();
    const bool split = packed && m == 1 && k >= 512 && (!(a_is_fp4 && b_is_fp4) || (aligned(x, 4) && aligned(w, 4)));
    // One CTA normally covers 16 rows and 64 columns. Split its four warps
    // across K only when the ordinary grid would leave entire CUs idle.
    // Four independent K128 slices are needed to use all four warps.
    if (small_grid_split) {
        const auto fn = fmt::format("packed_gemm<{}, {}, {}, {}, true, {}>", segmented, a_is_fp4, b_is_fp4, output, row_bias);
        DenseRuntime<BlockArgs>::run({{dim3(n / 16, (m + 15) / 16), dim3(128), 0}, kind, fn, args});
        return;
    }

    const bool native_fp4_aiu = packed && a_is_fp4 && b_is_fp4 &&
        m >= 2 && m <= 96 && n >= 2560 && n % 64 == 0 && k >= 2048 &&
        x.stride(0) <= INT_MAX && w.stride(0) <= INT_MAX &&
        aligned(x, 16) && aligned(w, 16);
    if (native_fp4_aiu) {
        const int row_tiles = (int(m) + 15) / 16;
        const int reuse = m > 64 && n >= 7168 ? 3 : 1;
        const auto fn = fmt::format("aiu_narrow_gemm<false, true, true, {}, {}, false>", output, reuse);
        DenseRuntime<BlockArgs>::run({{dim3(n / 64, ceil_div(row_tiles, reuse)), dim3(128), 0}, kind, fn, args});
        return;
    }
    const bool mid_m_preparation = m > 32 && m <= 48 && k >= 5120 &&
        ((segmented && n >= 25600 && k >= 6144) ||
         (!segmented && a_is_fp4 == b_is_fp4 && n >= 7168));
    // Three 16-row tiles can share one B panel without starving the device
    // when the resulting N grid supplies at least 1.5 CTAs per CU. Below that
    // point, the reduced CTA count costs more than the saved panel reads.
    const bool three_tile_fp8_reuse = packed && !segmented && !a_is_fp4 && !b_is_fp4 &&
        m > 32 && m <= 48 && k >= 3584 && n % 64 == 0 &&
        2 * (n / 64) >= 3 * get_num_sms() && x.stride(0) <= INT_MAX && w.stride(0) <= INT_MAX &&
        aligned(x, 16) && aligned(w, 16);
    if (three_tile_fp8_reuse) {
        const auto fn = fmt::format("aiu_narrow_gemm<false, false, false, {}, 3, false>", output);
        DenseRuntime<BlockArgs>::run({{dim3(n / 64, 1), dim3(128), 0}, kind, fn, args});
        return;
    }
    // One dense FP8 M16 tile can load a contiguous K256 panel in one AIU
    // request per operand, halving K-stage barriers versus the K128 path.
    // A complete N-grid wave keeps the CUs occupied while each CTA holds
    // the larger double-buffered panel.
    const bool dense_k256_panel = packed && !segmented && !a_is_fp4 && !b_is_fp4 &&
        m > 1 && m <= 16 && n % 64 == 0 && n / 64 >= get_num_sms() && k % 256 == 0 &&
        x.stride(0) <= INT_MAX && w.stride(0) <= INT_MAX &&
        aligned(x, 16) && aligned(w, 16);
    if (dense_k256_panel) {
        const auto fn = fmt::format("aiu_k256_segmented_gemm<{}, 1, false>", output);
        DenseRuntime<BlockArgs>::run({{dim3(n / 64, 1), dim3(128), 0}, kind, fn, args});
        return;
    }
    if (packed && ((m > 48 && m < 64 && n >= 5120 && k >= 4096) || mid_m_preparation) && n % 64 == 0 &&
        aligned(x, a_is_fp4 ? 8 : 16) && aligned(w, b_is_fp4 ? 8 : 16) && d.is_contiguous() &&
        reinterpret_cast<uintptr_t>(d.data_ptr()) % 16 == 0 &&
        (!c || (reinterpret_cast<uintptr_t>(c->data_ptr()) % 16 == 0 && c->size(0) == 1 &&
                c->data_ptr() != d.data_ptr()))) {
        prepared_product(x, w, d, c, args, segmented, a_is_fp4, b_is_fp4, false);
        return;
    }
    if (packed && m > 1 && m < 64 && n % 64 == 0 && x.stride(0) <= INT_MAX && w.stride(0) <= INT_MAX &&
        aligned(x, 16) && aligned(w, 16)) {
        const int row_tiles = (m + 15) / 16;
        // Segmented A leaves a 128-byte hole between K256 chunks. Sharing
        // each B panel across output-row tiles avoids loading it again.
        // Limit reuse by the row CTA count needed to fill one device wave.
        const int cta_rows = std::max(1, int(ceil_div(int64_t(get_num_sms()), n / 64)));
        const int reuse = segmented ? std::max(1, row_tiles / cta_rows) : 1;
        const bool post_mma_copy = m <= 16 && !segmented && !a_is_fp4 &&
                                   n / 64 >= get_num_sms();
        const auto fn = fmt::format("aiu_narrow_gemm<{}, {}, {}, {}, {}, {}>",
                                    segmented, a_is_fp4, b_is_fp4, output, reuse, post_mma_copy);
        DenseRuntime<BlockArgs>::run({{dim3(n / 64, ceil_div(row_tiles, reuse)), dim3(128), 0}, kind, fn, args});
        return;
    }
    if (m >= 64 && k > 0 && n % 64 == 0 && aligned(x, a_is_fp4 ? 8 : 16) && aligned(w, b_is_fp4 ? 8 : 16)) {
        // A separate output is necessary for replay of exceptional scale tiles.
        if (d.is_contiguous() &&
            reinterpret_cast<uintptr_t>(d.data_ptr()) % 16 == 0 && (!c || reinterpret_cast<uintptr_t>(c->data_ptr()) % 16 == 0) && (!c || (c->size(0) == 1 && c->data_ptr() != d.data_ptr()))) {
            prepared_product(x, w, d, c, args, segmented, a_is_fp4, b_is_fp4, !packed);
            return;
        }
    }
    if (packed && m >= 64 && n % 64 == 0 && aligned(x, a_is_fp4 ? 8 : 16) && aligned(w, b_is_fp4 ? 8 : 16)) {
        const auto fn = fmt::format("tiled_gemm<{}, {}, {}, {}>", segmented, a_is_fp4, b_is_fp4, output);
        DenseRuntime<BlockArgs>::run({{dim3(n / 64, (m + 63) / 64), dim3(128), 0}, kind, fn, args});
        return;
    }
    const bool general_split = !packed && m == 1 && k >= 512 && k % 128 == 0 && n % 16 == 0 &&
                               aligned(x, a_is_fp4 ? 2 : 4) && aligned(w, b_is_fp4 ? 2 : 4);
    const int cols = (split || general_split) ? 16 : 64;
    auto function = general_split ? fmt::format("single_row_gemm<{}, {}, {}, {}, true>", segmented, a_is_fp4, b_is_fp4, output)
                  : packed ? (split ? fmt::format("single_row_gemm<{}, {}, {}, {}>", segmented, a_is_fp4, b_is_fp4, output)
                                    : fmt::format("packed_gemm<{}, {}, {}, {}, false, {}>", segmented, a_is_fp4, b_is_fp4, output, row_bias))
                           : fmt::format("block_gemm<{}, {}, {}, {}>", segmented, a_is_fp4, b_is_fp4, output);
    DenseRuntime<BlockArgs>::run({{dim3((n + cols - 1) / cols, (m + 15) / 16), dim3(128), 0}, kind, function, args});
}

}  // namespace deep_gemm::dense_fused
