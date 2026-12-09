#pragma once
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
    };
    static std::string generate_impl(const Args& args) {
        const char* type = std::is_same_v<Params, RowArgs> ? "RowArgs" :
                           std::is_same_v<Params, PrepareArgs> ? "PrepareArgs" :
                           std::is_same_v<Params, K32ScalesArgs> ? "K32ScalesArgs" :
                           std::is_same_v<Params, ReblockOperandArgs> ? "ReblockOperandArgs" :
                           std::is_same_v<Params, ReblockPairArgs> ? "ReblockPairArgs" :
                           std::is_same_v<Params, SegmentedSplitArgs> ? "SegmentedSplitArgs" :
                           std::is_same_v<Params, RepairQueueArgs> ? "RepairQueueArgs" :
                           std::is_same_v<Params, RepackArgs> ? "RepackArgs" : "BlockArgs";
        // ACU on this JIT wrapper measured 144 registers, zero spill, and
        // six CTAs/CU. The collector independently uses 24 registers.
        const char* bounds=std::is_same_v<Params,RepairQueueArgs> &&
            args.function=="repair_segmented_queue" ? "__launch_bounds__(128,6)" : "";
        return fmt::format(R"(
#include <deep_gemm/impls/dense_fused.cuh>
using namespace deep_gemm::dense_fused;
static_assert(sizeof({}) == {});
extern "C" __global__ {} void {}({} p) {{ deep_gemm::dense_fused::{}(p); }}
)", type, sizeof(Params), bounds, args.name, type, args.function);
    }
    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.params));
    }
    static auto compile_key(const Args& args) { return args.function; }
    static void run(const Args& args) {
        if (get_env<int>("show_log"))
            printf("%s: %s grid=(%u,%u) threads=%u\n", args.name, args.function.c_str(),
                   args.launch_args.grid_dim.x, args.launch_args.grid_dim.y, args.launch_args.block_dim.x);
        DenseRuntime::launch(compiler->build_cached<DenseRuntime>(args.name, args), args);
    }
};
}  // namespace deep_gemm::dense_fused
