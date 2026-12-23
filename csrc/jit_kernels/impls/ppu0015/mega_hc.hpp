#pragma once

#if __has_include(<c10/cuda/CUDAEvent.h>)
#include <c10/cuda/CUDAEvent.h>
#else
#include <ATen/cuda/CUDAEvent.h>
#endif
#include <deep_gemm/common/profiling_interface.cuh>
#include <c10/core/thread_pool.h>
#include <c10/cuda/CUDAGuard.h>
#include <memory>
#include <tuple>
#include <map>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include "../../../jit/compiler.hpp"
#include "../../../jit/kernel_runtime.hpp"
#include "../../heuristics/ppu0015/mega_hc.hpp"
#define DG_HC_ARGS_ONLY
#include <deep_gemm/impls/ppu0015_mega_hc.cuh>
#undef DG_HC_ARGS_ONLY

namespace deep_gemm::hc {

class PPU0015_MegaHcRuntime final : public LaunchRuntime<PPU0015_MegaHcRuntime> {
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
        const auto bounds = std::string_view(k.name) == "ppu0015_mega_hc_up_mix" ? std::string{}
            : fmt::format("__launch_bounds__({}, {})", k.launch_args.block_dim.x, k.cooperative ? 3 : 1);
        return fmt::format(R"(
#include <deep_gemm/impls/ppu0015_mega_hc.cuh>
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
        PPU0015_MegaHcRuntime::launch(runtime, PPU0015_MegaHcRuntime::Launch{launch_args, a, cooperative});
    }
};

inline Step prepare(const char* name, const std::string& call, dim3 grid, int threads, bool coop = false) {
    static auto compiler = LazyInit<HGCCCompiler>([] { return std::make_shared<HGCCCompiler>(); });
    PPU0015_MegaHcRuntime::Kernel k{name, call, {grid, dim3(threads), 0}, coop};
    auto runtime = compiler->build(name, PPU0015_MegaHcRuntime::generate(k));
    if (coop) {
        // The grid waits on its own producers. Verify the selected kernel
        // can make progress before its first launch, including graph capture.
        int resident = 0;
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
        DG_HGGC_RUNTIME_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(
            &resident, runtime->kernel, threads, 0));
#else
        DG_HGGC_DRIVER_CHECK(hgOccupancyMaxActiveBlocksPerMultiprocessor(
            &resident, runtime->kernel, threads, 0));
#endif
        TORCH_CHECK(resident * kDecodeSms >= static_cast<int>(grid.x), "mega_hc: insufficient cooperative grid residency");
    }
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
    if (plan.decode()) {
        const int rows = plan.rows;
        const bool full_tile = rows == m && (plan.pipeline || rows == 128);
        steps.push_back(prepare("ppu0015_mega_hc_decode", fmt::format(
            "decode<{},{},{},{},{},{},{}>(args)", h, rows, plan.splits, plan.stagger,
            plan.pipeline, full_tile, plan.cache_norm), kDecodeBlocks, plan.decode_threads(), true));
        return result;
    }
    const int n = h / 8 + 4;
    const int branches = plan.norm_branches, threads = plan.norm_warps * 32;
    const int groups = branches / plan.branches_per_group;
    const auto norm_call = fmt::format("prefill_norm<{},{},{},{},{}>(args)", h, plan.norm_warps / groups,
                                       groups, plan.branches_per_group, plan.cache_norm);
    for (auto [count, tile] : plan.chunks) {
        steps.push_back(prepare("ppu0015_mega_hc_norm", norm_call, 4 * count / branches, threads));
        const auto [bm, bn, wm, wn] = down_tile(h, m, tile);
        steps.push_back(prepare("ppu0015_mega_hc_down", fmt::format(
            "split_down<{},{},{},{},{}>(args,{},{})", bm, bn, wm, wn, plan.splits > 1, n, 4 * h),
            dim3(ceil_div(count, bm), ceil_div(n, bn), plan.splits), (bm / wm) * (bn / wn) * 32));
    }
    steps.push_back(prepare("ppu0015_mega_hc_act", fmt::format("reduce_act<{}>(args)", n),
                            ceil_div(m * n / 4, 256), 256));
    const int bm = plan.up_rows;
    steps.push_back(prepare("ppu0015_mega_hc_up_mix", fmt::format("prefill_up_mix<{},{},{},{},{}>(args)",
                            h, bm, plan.stagger, m % bm != 0, plan.pair_up_rows),
                            ceil_div(m, bm) * (h / 32), 256));
    return result;
}

inline void execute(const Prepared& p, Args a, int h) {
    a.splits = p.plan.splits;
    if (p.plan.decode()) {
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

using DecodeStates = std::map<std::pair<int, int>, torch::Tensor>;

// A graph and its executable retain the owner through the last in-flight
// replay. The runtime callback must not call device APIs, even indirectly
// through the tensor allocator.
inline std::shared_ptr<DecodeStates> make_capture_states(hggcGraph_t graph) {
    using Owner = std::shared_ptr<DecodeStates>;
    // Avoid initializing the process-wide inter-op pool at graph teardown.
    static c10::ThreadPool cleanup(1);
    auto states = std::make_shared<DecodeStates>();
    auto owner = std::make_unique<Owner>(states);
    hggcUserObject_t object{};
    DG_HGGC_RUNTIME_CHECK(hggcUserObjectCreate(
        &object, owner.get(), [](void* ptr) {
            cleanup.run([ptr] { delete static_cast<Owner*>(ptr); });
        }, 1, hggcUserObjectNoDestructorSync));
    owner.release();  // The user object now owns the reference.
    const auto result = hggcGraphRetainUserObject(graph, object, 1, hggcGraphUserObjectMove);
    if (result != hggcSuccess) {
        hggcUserObjectRelease(object);
        DG_HGGC_RUNTIME_CHECK(result);
    }
    return states;
}

inline torch::Tensor decode_state(c10::cuda::CUDAStream stream, const torch::TensorOptions& options,
                                  int h, int splits) {
    // With fixed H and splits, every flag read by a reducer was written in
    // the preceding launch, even when the generation counter wraps.
    struct StreamStates {
        DecodeStates eager;
        std::weak_ptr<DecodeStates> captured;
        unsigned long long capture_id = 0;
    };
    static std::unordered_map<c10::cuda::CUDAStream, StreamStates> counters;
    auto& cache = counters[stream];

    hggcStreamCaptureStatus status{};
    unsigned long long id = 0;
    hggcGraph_t graph{};
    DG_HGGC_RUNTIME_CHECK(hggcStreamGetCaptureInfo(current_stream(), &status, &id, &graph));
    TORCH_CHECK(status != hggcStreamCaptureStatusInvalidated, "mega_hc: invalidated stream capture");
    std::shared_ptr<DecodeStates> captured;
    if (status == hggcStreamCaptureStatusActive) {
        if (cache.capture_id == id) captured = cache.captured.lock();
        if (!captured) {
            captured = make_capture_states(graph);
            cache.captured = captured;
            cache.capture_id = id;
        }
    }
    auto& state = (captured ? *captured : cache.eager)[{h, splits}];
    if (!state.defined()) {
        constexpr int words = sizeof(DecodeState) / sizeof(unsigned);
        state = torch::zeros({words}, options.dtype(torch::kInt));
    }
    return state;
}

inline void run_mega_hc(Args a, int h, const BF* decode_up, const BF* prefill_up,
                        const torch::TensorOptions& options) {
    TORCH_CHECK(!get_env<int>("DG_JIT_USE_HGRTC", 0), "mega_hc requires HGCC. Set DG_JIT_USE_HGRTC=0.");
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    static std::map<std::tuple<int, int, int, int>, Prepared> cache;
    const auto stream = at::cuda::getCurrentCUDAStream();
    const int sms = device_runtime->get_num_simt_sms();
    const int m = a.m;
    const auto key = std::make_tuple(stream.device_index(), m, h, sms);
    auto it = cache.find(key);
    if (it == cache.end()) {
        const auto plan = select_mega_hc_plan(m, h, sms);
        if (plan.decode()) {
            const auto prop = device_runtime->get_prop();
            TORCH_CHECK(prop->cooperativeLaunch && prop->multiProcessorCount == kDecodeSms && sms == kDecodeSms,
                        "mega_hc: cooperative decode requires the full 39-SM budget");
        }
        it = cache.emplace(key, prepare_plan(plan, m, h)).first;
    }
    const auto& prepared = it->second;
    const auto& plan = prepared.plan;
    if (get_env<int>("show_log", 0)) {
        fmt::print("MegaHC H={} M={} sms={} splits={} stagger={} scratch_bytes={}",
                   h, m, sms, plan.splits, plan.stagger, plan.scratch_floats * sizeof(float));
        if (plan.decode()) {
            fmt::print(" decode_rows={} threads={} pipeline={}", plan.rows, plan.decode_threads(), plan.pipeline);
        } else {
            fmt::print(" up_rows={} pair_up_rows={} norm_warps={} norm_branches={} down:",
                       plan.up_rows, plan.pair_up_rows, plan.norm_warps, plan.norm_branches);
            for (const auto& chunk : plan.chunks) fmt::print(" {}x{}", chunk.rows, chunk.tile);
        }
        fmt::print("\n");
    }
    if (is_compile_only()) return;

    torch::Tensor state;
    if (plan.decode()) {
        state = decode_state(stream, options, h, plan.splits);
        a.state = static_cast<DecodeState*>(state.data_ptr());
    }

    a.up_weight = plan.decode() ? decode_up : prefill_up;
    auto scratch = torch::empty({plan.scratch_floats}, options.dtype(torch::kFloat));
    a.partials = scratch.data_ptr<float>();
    a.activation = reinterpret_cast<BF*>(a.partials + plan.plane_floats);
    execute(prepared, a, h);
}

} // namespace deep_gemm::hc
