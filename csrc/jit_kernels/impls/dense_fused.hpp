#pragma once
#include <torch/extension.h>
#include "../../utils/utils.hpp"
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
        constexpr const char* type = [] {
            if constexpr (std::is_same_v<Params, RowArgs>) return "RowArgs";
            if constexpr (std::is_same_v<Params, RepackArgs>) return "RepackArgs";
            static_assert(std::is_same_v<Params, RowArgs> || std::is_same_v<Params, RepackArgs>);
        }();
        constexpr const char* bounds = "";
        const char* header = "deep_gemm/impls/dense_fused.cuh";
        if constexpr (std::is_same_v<Params, RowArgs>)
            header = args.function == "swiglu" || args.function == "vector_swiglu"
                         ? "deep_gemm/experimental/bf16_gemm_nt_with_swiglu_n5632_k1024.cuh" : "deep_gemm/experimental/bf16_gemm_nt_with_add_norm_n1024_k2816.cuh";
        return fmt::format(R"(
#include <{}>
using namespace deep_gemm::dense_fused;
static_assert(sizeof({}) == {});
extern "C" __global__ {} void {}({} p) {{ deep_gemm::dense_fused::{}(p); }}
)", header, type, sizeof(Params), bounds, args.name, type, args.function);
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

using Tensor = torch::Tensor;
using Pair = std::pair<Tensor, Tensor>;
using Addend = std::optional<Tensor>;
using Recipe = std::tuple<int, int, int>;
using OperandRecipe = std::pair<int, int>;

static void check_board(const Tensor& a) {
    int device;
    DG_HGGC_RUNTIME_CHECK(hggcGetDevice(&device));
    TORCH_CHECK(a.is_cuda() && a.get_device() == device && is_ppu1v5_device(),
                "This operator requires the current Zhenwu M890P device (PPU 1.5)");
}

// Bounding spans also cover distinct tensor/storage objects backed by the same memory.
static bool overlaps(const Tensor& a, const Tensor& b) {
    if (!a.numel() || !b.numel()) return false;
    auto span = [](const Tensor& t) {
        uint64_t extent = 1;
        for (int i = 0; i < t.dim(); ++i) extent += (t.size(i)-1) * t.stride(i);
        const auto first = reinterpret_cast<uintptr_t>(t.data_ptr());
        return std::make_pair(first, first + extent * t.element_size());
    };
    const auto x = span(a), y = span(b);
    return x.first < y.second && y.first < x.second;
}

}  // namespace deep_gemm::dense_fused
