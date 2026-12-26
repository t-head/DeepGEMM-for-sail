/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
 * SPDX-License-Identifier: MIT
 **************************************************************************************************/

#pragma once
#include <torch/extension.h>
#include "../../utils/utils.hpp"
#include "../../utils/layout.hpp"
#include "ppu0010/bf16_gemm.hpp"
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
            if constexpr (std::is_same_v<Params, SegmentedFp8Args>) return "SegmentedFp8Args";
            if constexpr (std::is_same_v<Params, RepackArgs>) return "RepackArgs";
            static_assert(std::is_same_v<Params, AddNormArgs> || std::is_same_v<Params, SwiGLUArgs> ||
                          std::is_same_v<Params, PrepareArgs> || std::is_same_v<Params, BlockArgs> ||
                          std::is_same_v<Params, RepackArgs> || std::is_same_v<Params, SegmentedFp8Args>);
        }();
        constexpr const char* header = [] {
            if constexpr (std::is_same_v<Params, SwiGLUArgs>)
                return "deep_gemm/experimental/bf16_gemm_nt_with_swiglu.cuh";
            if constexpr (std::is_same_v<Params, SegmentedFp8Args>)
                return "deep_gemm/experimental/fp8_gemm_nt_segmented_k.cuh";
            return "deep_gemm/impls/fp8_gemm_bias.cuh";
        }();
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
using Pair = std::pair<Tensor, Tensor>;
using Addend = std::optional<Tensor>;
using Recipe = std::tuple<int, int, int>;
using OperandRecipe = std::tuple<int, int>;

static void check_current_ppu1v5_device(const Tensor& a) {
    int device;
    DG_HGGC_RUNTIME_CHECK(hggcGetDevice(&device));
    TORCH_CHECK(a.is_cuda() && a.get_device() == device,
                "Input must be on the current device");
    TORCH_CHECK(is_ppu1v5_device(), "This operator requires PPU1.5");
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

}  // namespace deep_gemm::dense_fused
