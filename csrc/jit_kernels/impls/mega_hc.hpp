#pragma once

#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAGuard.h>
#include <array>
#include <limits>
#include <map>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include "../../jit/compiler.hpp"
#include "../../jit/kernel_runtime.hpp"
#include "../heuristics/mega_hc.hpp"
#define DG_HC_ARGS_ONLY
#include <deep_gemm/impls/ppu_mega_hc.cuh>
#undef DG_HC_ARGS_ONLY

namespace deep_gemm::hc {

class MegaHcRuntime final : public LaunchRuntime<MegaHcRuntime> {
public:
    struct Kernel {
        const char* name;
        std::string call;
        LaunchArgs launch_args;
        bool cooperative;
    };

    struct Launch {
        LaunchArgs launch_args;
        Args kernel_args;
        bool cooperative;
    };

    static std::string generate_impl(const Kernel& k) {
        const auto bounds = std::string_view(k.name) == "ppu_mega_hc_up_mix" ? std::string{}
            : fmt::format("__launch_bounds__({}, {})", k.launch_args.block_dim.x, k.cooperative ? 3 : 1);
        return fmt::format(R"(
#include <deep_gemm/impls/ppu_mega_hc.cuh>
static_assert(sizeof(deep_gemm::hc::Args) == {});
extern "C" __global__ {} void {}(deep_gemm::hc::Args args) {{
    deep_gemm::hc::{};
}}
)", sizeof(Args), bounds, k.name, k.call);
    }

    static void launch_impl(const KernelHandle& kernel, LaunchConfigHandle config, const Launch& launch) {
        LaunchAttrHandle attr{};
        if (launch.cooperative) {
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
            attr.id = hggcLaunchAttributeCooperative;
            attr.val.cooperative = 1;
#else
            attr.id = HG_LAUNCH_ATTRIBUTE_COOPERATIVE;
            attr.value.cooperative = 1;
#endif
            config.attrs = &attr;
            config.numAttrs = 1;
        }
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, launch.kernel_args));
    }
};

struct Step {
    std::shared_ptr<KernelRuntime> runtime;
    LaunchArgs launch_args;
    bool cooperative;

    void run(const Args& a) const {
        MegaHcRuntime::launch(runtime, MegaHcRuntime::Launch{launch_args, a, cooperative});
    }
};

inline Step prepare(const char* name, const std::string& call, dim3 grid, int threads, bool coop = false) {
    static auto compiler = LazyInit<HGCCCompiler>([] { return std::make_shared<HGCCCompiler>(); });
    MegaHcRuntime::Kernel k{name, call, {grid, dim3(threads), 0}, coop};
    auto runtime = compiler->build(name, MegaHcRuntime::generate(k));
    return {runtime, k.launch_args, coop};
}

// Only code and launch dimensions are cached. Pointers always come from this call.
struct Prepared {
    Plan plan;
    std::vector<Step> steps;
};

inline Prepared prepare_plan(const Plan& plan, int m, int h) {
    Prepared result{plan, {}};
    auto& steps = result.steps;
    if (m <= kMaxDecodeRows) {
        const int rows = decode_rows(m);
        const int threads = plan.pipeline && rows == 16 ? 128 : rows * 4;
        steps.push_back(prepare("ppu_mega_hc_decode", fmt::format(
            "decode<{},{},{},{},{},{}>(args)", h, rows, plan.splits, plan.stagger,
            plan.pipeline, plan.pipeline && rows == m), kDecodeBlocks, threads, true));
        return result;
    }
    const int n = h / 8 + 4;
    for (auto [count, tile] : plan.chunks) {
        if (h == 2048)
            steps.push_back(prepare("ppu_mega_hc_norm", "norm_reuse(args)", count, 256));
        else if (plan.norm_warps != 3)
            steps.push_back(prepare("ppu_mega_hc_norm", fmt::format("norm_striped<{},1>(args)", plan.norm_warps),
                                    4 * count, 32 * plan.norm_warps));
        else
            steps.push_back(prepare("ppu_mega_hc_norm", "norm_striped<3,2>(args)", 2 * count, 192));
        const auto [bm, bn, wm, wn] = down_tile(h, tile, plan.chunks.size() > 1);
        steps.push_back(prepare("ppu_mega_hc_down", fmt::format(
            "split_down<{},{},{},{},{}>(args,{},{})", bm, bn, wm, wn, plan.splits > 1, n, 4 * h),
            dim3(ceil_div(count, bm), ceil_div(n, bn), plan.splits), (bm / wm) * (bn / wn) * 32));
    }
    steps.push_back(prepare("ppu_mega_hc_act", fmt::format("reduce_act<{}>(args)", n),
                            ceil_div(m * n / 4, 256), 256));
    const int bm = plan.up_rows;
    steps.push_back(prepare("ppu_mega_hc_up_mix", fmt::format("prefill_up_mix<{},{},{},{}>(args)",
                            h, bm, plan.stagger, m % bm != 0), ceil_div(m, bm) * (h / 32), 256));
    return result;
}

inline void execute(const Prepared& p, Args a, int h) {
    a.splits = p.plan.splits;
    if (a.m <= kMaxDecodeRows) {
        // Keep separate generations for the two Split-K candidates.
        if (a.splits != 12) ++a.state;
        p.steps.front().run(a);
        return;
    }
    // A single projection plane fits in the still-unused Mix output.
    if (a.splits == 1) a.partials = reinterpret_cast<float*>(a.y);
    // The Split-K reduction expects full-M planes. Streamed chunks use a single plane.
    DG_HOST_ASSERT(p.plan.chunks.size() == 1 || a.splits == 1);
    const auto parent = at::cuda::getCurrentCUDAStream();
    const bool overlap = p.plan.chunks.size() > 1;
    auto side = parent;
    if (overlap) {
        side = at::cuda::getStreamFromPool();
        if (side == parent) side = at::cuda::getStreamFromPool();
    }
    at::cuda::CUDAEvent ready, done;
    Args part = a;
    int i = 0;
    for (const auto& chunk : p.plan.chunks) {
        part.m = chunk.rows;
        p.steps[i++].run(part);
        const auto& down = p.steps[i++];
        if (overlap) {
            ready.record(parent);
            ready.block(side);
            const c10::cuda::CUDAStreamGuard guard(side);
            down.run(part);
        } else {
            down.run(part);
        }
        part.input += part.m * h;
        part.residual += part.m * 4 * h;
        part.gate += part.m * 4;
        part.updated += part.m * 4 * h;
        part.normed += part.m * 4 * h;
        part.partials += part.m * (h / 8 + 4);
    }
    if (overlap) {
        done.record(side);
        done.block(parent);
    }
    p.steps[i++].run(a);
    p.steps[i].run(a);
}

inline Prepared tune(const std::vector<Plan>& plans, Args a, int h, int repeats) {
    float best_time = std::numeric_limits<float>::max();
    Prepared best{};
    for (const auto& plan : plans) {
        auto candidate = prepare_plan(plan, a.m, h);
        // The first batch warms each candidate before the three timed batches.
        using Event = at::cuda::CUDAEvent;
        Event events[] = {Event(0), Event(0), Event(0), Event(0)};
        for (auto& event : events) {
            for (int i = 0; i < repeats; ++i) execute(candidate, a, h);
            event.record();
        }
        events[3].synchronize();
        std::array<float, 3> times;
        for (int i = 0; i < 3; ++i) times[i] = events[i].elapsed_time(events[i + 1]);
        std::sort(times.begin(), times.end());
        if (times[1] < best_time) {
            best_time = times[1];
            best = std::move(candidate);
        }
    }
    return best;
}

inline Prepared autotune(const std::vector<Plan>& plans, Args a, int h, int sms) {
    // Time several launches for short batches to amortize event overhead.
    const int repeats = a.m <= kMaxDecodeRows ? 8 : std::clamp(4096 / a.m, 2, 8);
    auto best = tune(plans, a, h, repeats);
    if (a.m > 128) {
        auto finalists = up_variants(best.plan);
        if (a.m % 256 == 0) add_mixed_plans(finalists, a.m, h, sms, best.plan.chunks);
        best = tune(finalists, a, h, std::max(3, repeats));
    }
    if (a.m > kMaxDecodeRows && h == 2560)
        best = tune(norm_variants(best.plan), a, h, repeats);
    if (get_env<int>("show_log", 0)) {
        fmt::print("MegaHC H={} M={} splits={} up_rows={} stagger={} pipeline={} norm_warps={} down:", h, a.m,
                   best.plan.splits, best.plan.up_rows, best.plan.stagger, best.plan.pipeline, best.plan.norm_warps);
        for (const auto& chunk : best.plan.chunks) fmt::print(" {}x{}", chunk.rows, chunk.tile);
        fmt::print("\n");
    }
    return best;
}

inline void precompile(int m, int h, int sms) {
    const auto plans = candidates(m, h, sms);
    for (const auto& plan : plans) prepare_plan(plan, m, h);
    if (m <= kMaxDecodeRows) return;
    // Up and Norm kernels are independent of Down tile and split count.
    const auto& base = plans.front();
    if (m > 128)
        for (const auto& plan : up_variants(base)) prepare_plan(plan, m, h);
    if (h == 2560)
        for (const auto& plan : norm_variants(base)) prepare_plan(plan, m, h);
}

inline torch::Tensor decode_state(c10::cuda::CUDAStream stream, const torch::TensorOptions& options, bool capture) {
    static std::unordered_map<c10::cuda::CUDAStream, torch::Tensor> counters;
    const auto it = counters.find(stream);
    if (it != counters.end()) return it->second;

    constexpr int words = sizeof(DecodeState) / sizeof(unsigned);
    auto state = torch::zeros({2, words}, options.dtype(torch::kInt));
    // Graph-private allocations cannot be reused by subsequent eager launches.
    if (!capture) counters.emplace(stream, state);
    return state;
}

inline void run(Args a, int h, const torch::TensorOptions& options) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    static std::map<std::tuple<int, int, int>, Prepared> cache;
    const auto stream = at::cuda::getCurrentCUDAStream();
    const auto* prop = at::cuda::getCurrentDeviceProperties();
    const int sms = prop->multiProcessorCount;
    const int m = a.m, rank = h / 8;
    const bool decode = m <= kMaxDecodeRows;
    if (decode) DG_HOST_ASSERT(prop->cooperativeLaunch && sms == kDecodeSms);
    if (is_compile_only()) return precompile(m, h, sms);

    const bool capture = c10::cuda::currentStreamCaptureStatusMayInitCtx() != c10::cuda::CaptureStatus::None;
    torch::Tensor state;
    if (decode) {
        state = decode_state(stream, options, capture);
        a.state = static_cast<DecodeState*>(state.data_ptr());
    }

    const auto key = std::make_tuple(stream.device_index(), m, h);
    const auto cached = cache.find(key);
    const bool cold = cached == cache.end();
    const auto plans = cold ? candidates(m, h, sms, !capture) : std::vector<Plan>{};
    int splits = cold ? plans.front().splits : cached->second.plan.splits;
    if (cold && !capture)
        for (const auto& plan : plans) splits = std::max(splits, plan.splits);

    // One allocation covers all FP32 split planes and the BF16 activation.
    const int rows = decode ? decode_rows(m) : m;
    const int plane_floats = splits > 1 ? splits * rows * (rank + 4) : 0;
    auto scratch = torch::empty({plane_floats + m * rank / 2}, options.dtype(torch::kFloat));
    a.partials = scratch.data_ptr<float>();
    a.activation = reinterpret_cast<BF*>(a.partials + plane_floats);

    if (!cold) return execute(cached->second, a, h);
    if (capture) return execute(prepare_plan(plans.front(), m, h), a, h);
    const auto result = cache.emplace(key, autotune(plans, a, h, sms));
    execute(result.first->second, a, h);
}

} // namespace deep_gemm::hc
