#pragma once

#include "../heuristics/bf16_linear.hpp"
#include "bf16_gemm.hpp"

namespace deep_gemm::linear {

inline bool show_log() {
    const char* value = std::getenv("show_log");
    return value && std::atoi(value) != 0;
}

// Each runtime owns its include digest.
struct Bf16LinearBiasRuntime final : LaunchRuntime<Bf16LinearBiasRuntime> {
    using Key = std::tuple<bool, bool, bool>;
    static Key compile_key(const Key& key) { return key; }
    static std::string generate_impl(const Key& key) {
        const auto& [final, split, wide] = key;
        return fmt::format("#define DG_BIAS_FINAL {}\n#define DG_BIAS_SPLIT {}\n#define DG_BIAS_WIDTH {}\n"
                           "#include <deep_gemm/impls/bf16_linear_bias.cuh>\n", int(final), int(split), wide ? 8 : 2);
    }
};

struct Bf16LinearForwardRuntime final : LaunchRuntime<Bf16LinearForwardRuntime> {
    using Key = std::tuple<bool, int, int, bool, int, int, int, int, int, int, int>;
    static Key compile_key(const Key& key) { return key; }
    static std::string generate_impl(const Key& key) {
        const auto& [bias, n, tail_rows, fixed_warp, bm, bn, wm, wn, stages, parts, column_rows] = key;
        return fmt::format("namespace deep_gemm {{ constexpr bool kLinearBias = {}; constexpr int kLinearN = {}; "
                           "constexpr int kLinearTailRows = {}; constexpr int kOddStageWarp = {}; "
                           "constexpr int kShortM = {}, kShortN = {}, kShortWM = {}, kShortWN = {}, kShortStages = {}; "
                           "constexpr int kTailParts = {}, kColumnRows = {}; }}\n"
                           "#include <deep_gemm/impls/bf16_linear_forward.cuh>\n",
                           bias, n, tail_rows, fixed_warp ? 0 : 1, bm, bn, wm, wn, stages, parts, column_rows);
    }
};

struct Bf16LinearBackwardRuntime final : LaunchRuntime<Bf16LinearBackwardRuntime> {
    using Key = std::tuple<bool, int, int, int, bool, bool, bool, int, int, int, bool, int, bool, int>;
    static Key compile_key(const Key& key) { return key; }
    static std::string generate_impl(const Key& key) {
        const auto& [expansion, group, k, n, split_wave, split_row, scaled, tail_rows, short_dx, short_dn, one_ring, last_steps, balance_wgrad, tail_bonus] = key;
        return fmt::format("namespace deep_gemm {{ constexpr bool kLinearExpansion = {}; "
                           "constexpr int kWgradGroup = {}; constexpr int kInputWidth = {}; "
                           "constexpr int kOutputWidth = {}; constexpr bool kSplitWave = {}, kSplitRow = {}; "
                           "constexpr bool kScaledLead = {}; constexpr int kDgradTailRows = {}, kShortDX = {}, kShortDN = {}; constexpr bool kOneRing = {}; constexpr int kLastSteps = {}; constexpr bool kBalanceWgrad = {}; constexpr int kTailBonus = {}; }}\n"
                           "#include <deep_gemm/impls/bf16_linear_backward.cuh>\n",
                           expansion, group, k, n, split_wave, split_row, scaled, tail_rows, short_dx, short_dn, one_ring, last_steps, balance_wgrad, tail_bonus);
    }
};

inline std::optional<torch::Tensor> bias_grad(const torch::Tensor& grad, bool concurrent) {
    // HGRTC miscompiles the vector reduction. Let the caller use ATen sum.
    if (get_env<int>("DG_JIT_USE_HGRTC", 0)) return std::nullopt;
    if (grad.is_neg() || grad.dim() != 2 || grad.scalar_type() != torch::kBFloat16 || !grad.is_cuda() ||
        !grad.is_contiguous() || reinterpret_cast<uintptr_t>(grad.data_ptr()) % 16)
        return std::nullopt;
    const auto rows = grad.size(0), cols = grad.size(1);
    // At 1024 rows ATen already reduces the gradient across multiple CTAs.
    const bool medium = concurrent && cols == 5120 && rows >= 1024 && rows < 4096;
    if ((!medium && rows < 4096) || rows > 131072 || cols < 4096 || cols > 16384 || cols % 256)
        return std::nullopt;
    int device;
    DG_HGGC_RUNTIME_CHECK(hggcGetDevice(&device));
    if (grad.get_device() != device || !is_ppu1v5_device()) return std::nullopt;

    // Match ATen's 128-thread reduction grid with four outputs per thread.
    const auto prop = device_runtime->get_prop();
    if (prop->multiProcessorCount != 39 || prop->maxThreadsPerMultiProcessor != 2048)
        return std::nullopt;
    const int n = int(cols), grid = prop->multiProcessorCount * (prop->maxThreadsPerMultiProcessor / 128);
    // ATen bisects the rows once when BF16 byte offsets exceed INT32_MAX.
    const bool split = grad.numel() > (1LL << 30);
    const auto group_count = [=](int m) {
        return std::max((grid + n / 128 - 1) / (n / 128), (m + 1023) / 1024);
    };
    const int groups = group_count(split ? rows / 2 : rows);
    const int tail = split ? group_count(rows - rows / 2) : 0;
    // Use one 64-thread CTA per CU for the wide, concurrent bias reduction.
    const bool wide = concurrent && n == 13824 && rows >= 16384;
    const auto partial = compiler->build_cached<Bf16LinearBiasRuntime>(
        "bf16_deep_gemm_bias_partial", std::make_tuple(false, split, wide));
    const auto final = compiler->build_cached<Bf16LinearBiasRuntime>(
        "bf16_deep_gemm_bias_final", std::make_tuple(true, split, false));
    auto scratch = torch::empty({groups + tail, n}, grad.options().dtype(torch::kFloat32));
    // On the auxiliary stream the initial clear lets the joint GEMM start first.
    auto db = torch::zeros({n}, grad.options());
    if (!is_compile_only()) {
        auto input = grad.data_ptr<at::BFloat16>();
        auto tmp = scratch.data_ptr<float>();
        auto output = db.data_ptr<at::BFloat16>();
        const auto stream = current_stream();
        const int blocks = medium ? grid : concurrent ? (wide ? 1 : 2) * prop->multiProcessorCount
                                                     : (groups + tail) * n / 64;
        const auto p = construct_launch_config(partial->kernel, stream, 0, dim3(blocks), dim3(wide ? 64 : 128));
        const auto f = construct_launch_config(final->kernel, stream, 0, dim3(n / 32), dim3(128));
        DG_HGGC_UNIFIED_CHECK(launch_kernel(partial->kernel, p, input, tmp, int(rows), n, groups, tail));
        DG_HGGC_UNIFIED_CHECK(launch_kernel(final->kernel, f, tmp, output, n, groups, tail));
    }
    return db;
}

using T = cutlass::bfloat16_t;
using Params = kernel::DenseGemmParams<T, T>;

inline T* ptr(const torch::Tensor& t) {
    return reinterpret_cast<T*>(t.data_ptr<at::BFloat16>());
}

inline void forward(const Projection& p, const ForwardPlan& tile, const torch::Tensor& x,
                    const torch::Tensor& weight, const std::optional<torch::Tensor>& bias,
                    const torch::Tensor& out) {
    const int m = p.m, n = p.n, k = p.k;
    const kernel::DenseGemmParams<T, T> params{ptr(x), ptr(weight), ptr(out), m, n, k, k, k, n,
                                               {uint32_t(m), uint32_t(n), uint32_t(k), nullptr}};
    const T* row = bias ? ptr(*bias) : nullptr;
    const auto runtime = compiler->build_cached<Bf16LinearForwardRuntime>(
        "bf16_deep_gemm_cute_free_linear_forward", Bf16LinearForwardRuntime::Key{
            bias.has_value(), n, tile.tail_rows, tile.fixed_warp, tile.m, tile.n, tile.wm, tile.wn, tile.stages,
            tile.parts, tile.column_rows});
    if (!is_compile_only()) {
        const int threads = tile.m ? (tile.m / tile.wm) * (tile.n / tile.wn) * 32 : 512;
        const int smem = tile.m ? (tile.m + tile.n) * 128 * tile.stages : 256 * 1024;
        const int blocks = tile.m ? ((m + tile.m - 1) / tile.m) * ((n + tile.n - 1) / tile.n) : 39;
        if (show_log())
            fmt::print("[DeepGemm] bf16_linear_forward path={} M={} N={} K={} bias={} "
                       "tile={}x{}x64 tail_rows={} grid={} block={} smem={}\n",
                       tile.m ? "short" : "persistent", m, n, k, bias.has_value(),
                       tile.m ? tile.m : 256, tile.m ? tile.n : 256, tile.tail_rows, blocks, threads, smem);
        const auto config = construct_launch_config(runtime->kernel, current_stream(), smem,
                                                    dim3(blocks), dim3(threads));
        DG_HGGC_UNIFIED_CHECK(launch_kernel(runtime->kernel, config, params, row));
    }
}

inline void backward(const Projection& p, const torch::Tensor& grad, const torch::Tensor& x,
                     const torch::Tensor& weight, const torch::Tensor& dx, const torch::Tensor& dw,
                     torch::Tensor* bias_grad) {
    const int m = p.m, n = p.n, k = p.k;
    const auto plan = backward_plan(p);
    const Params w{ptr(grad), ptr(x), ptr(dw), int(n), int(k), int(m), int(m), int(m), int(k),
                   {uint32_t(n), uint32_t(k), uint32_t(m), nullptr}};
    const Params d{ptr(grad), ptr(weight), ptr(dx), int(m), int(k), int(n), int(n), int(n), int(k),
                   {uint32_t(m), uint32_t(k), uint32_t(n), nullptr}};
    const bool bias_eligible = bias_grad && plan.short_dx && (p.video_in || p.video_out) &&
                               reinterpret_cast<uintptr_t>(grad.data_ptr()) % 16 == 0;
    const Bf16LinearBackwardRuntime::Key key{
        plan.expansion, plan.group, k, n, plan.split_wave, plan.split_row, plan.scaled, plan.tail_rows,
        plan.short_dx, plan.short_dn, plan.one_ring, plan.last_steps, plan.balance, plan.tail_bonus};
    const auto runtime = compiler->build_cached<Bf16LinearBackwardRuntime>(
        "bf16_deep_gemm_cute_free_linear_backward", key);
    if (!is_compile_only()) {
        constexpr int blocks = 39, threads = 512, smem = 256 * 1024;
        if (show_log())
            fmt::print("[DeepGemm] bf16_linear_backward path=joint M={} N={} K={} fused_db={} "
                       "dx={}x{}x64 dw=256x256x64 tail_rows={} grid={} block={} smem={}\n",
                       m, n, k, bias_eligible, plan.short_dx ? plan.short_dx : 256,
                       (plan.short_dx && plan.short_dn) ? plan.short_dn : 256, plan.tail_rows, blocks, threads, smem);
        const auto config = construct_launch_config(runtime->kernel, current_stream(), smem,
                                                    dim3(blocks), dim3(threads));
        T* db = nullptr;
        if (bias_eligible) {
            *bias_grad = torch::empty({n}, grad.options());
            db = ptr(*bias_grad);
        }
        DG_HGGC_UNIFIED_CHECK(launch_kernel(runtime->kernel, config, w, d, plan.waves, plan.head, db));
    }
}

} // namespace deep_gemm::linear
