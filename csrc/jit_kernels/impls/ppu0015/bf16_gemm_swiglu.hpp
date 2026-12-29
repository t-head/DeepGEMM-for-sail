/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
 * SPDX-License-Identifier: MIT
 **************************************************************************************************/

#pragma once

#include "../ppu0010/bf16xfp32_gemm.hpp"
#include <deep_gemm/impls/dense_fused_args.hpp>

namespace deep_gemm::dense_fused {

struct SwiGLURuntime final : LaunchRuntime<SwiGLURuntime> {
    using Params = PPU0015_DenseBf16xFp32GemmCuteFreeRuntimeT<cutlass::bfloat16_t>::GemmKernelParams;
    struct Args {
        LaunchArgs launch_args;
        Params params;
        DualBPolicyTile tile;
        swiglu_config::Store store;
        swiglu_config::Prefetch prefetch;
        bool cache_coordinates;
    };

    static auto compile_key(const Args& args) {
        const auto& t = args.tile;
        return std::make_tuple(t.bm, t.bn, t.bk, t.wm, t.wn, t.stages,
                               int(args.store), int(args.prefetch), args.cache_coordinates);
    }

    static std::string generate_impl(const Args& args) {
        const auto& t = args.tile;
        return fmt::format(R"(
#define BF16_HGRTC
#include <deep_gemm/experimental/bf16_swiglu_dual_b.cuh>

using namespace deep_gemm::dense_fused::swiglu_config;
using Kernel = SwiGLUKernel<{}, {}, {}, {}, {}, {}, Store({}), Prefetch({}), {}>;
static_assert(sizeof(Kernel::Params) == {});
static_assert(Kernel::SharedStorageSize == {});
extern "C" __launch_bounds__(Kernel::MaxThreadsPerBlock, 1)
__global__ void ppu0015_bf16_swiglu_dual_b(Kernel::Params params) {{
    extern __shared__ char smem[];
    Kernel{{}}(params, smem);
}}
)", t.bm, t.bn, t.bk, t.wm, t.wn, t.stages, int(args.store), int(args.prefetch),
            args.cache_coordinates, sizeof(Params), args.launch_args.smem_size);
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.params));
    }
};

static void launch_swiglu(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d,
                          int m, int sms, const DualBPolicyTile& t, bool buffered) {
    using namespace swiglu_config;
    using Element = cutlass::bfloat16_t;
    const auto props = device_runtime->get_prop();
    const int bytes = dual_b::shared_storage_bytes(t.bm, t.bn, t.bk, t.wm, t.wn, t.bk, t.stages, false, 1, false);
    const int resident = props->sharedMemPerMultiprocessor / bytes;
    DG_HOST_ASSERT(sms > 0 && resident > 0 && t.stages >= 2);
    const int tiles = ceil_div(m, t.bm) * ceil_div(kOutputWidth, t.bn);
    const int blocks = std::min(resident * sms, tiles);
    const int warps = (t.bm / t.wm) * (t.bn / t.wn);
    auto store = Store::kDirect;
    auto prefetch = Prefetch::kNone;
    constexpr int kDoubleBuffer = 2;
    constexpr uintptr_t kVectorStoreAlignmentBytes = sizeof(uint4);
    // Buffered vector epilogues issue 16-byte uint4 stores; fall back to
    // 4-byte direct stores when D is only 4/8/12-byte aligned.
    const bool aligned_vector_store = reinterpret_cast<uintptr_t>(d.data_ptr()) % kVectorStoreAlignmentBytes == 0;
    if (buffered && aligned_vector_store) {
        // The last A stage holds packed output while stage zero fills for the next tile.
        constexpr int kVectorElements = kVectorStoreAlignmentBytes / sizeof(Element);
        const int scratch = warps * (kMmaRows / 2) * (t.wn + kVectorElements);
        const int stage = t.bm * t.bk;
        if (tiles / blocks >= kDoubleBuffer && scratch <= stage)
            prefetch = kProjectionK >= kDoubleBuffer * t.bk && kDoubleBuffer * t.bk >= t.bm
                ? Prefetch::kNextTileAndWeights : Prefetch::kNextTile;

        // Keep the projections resident if the output alone would evict them.
        const auto wave_bytes = int64_t(blocks) * t.bm * t.bn * sizeof(Element);
        const auto l2 = static_cast<size_t>(props->l2CacheSize);
        store = Store::kBuffered;
        if (resident >= kDoubleBuffer && d.nbytes() > l2 &&
            a.nbytes() + b.nbytes() + kDoubleBuffer * wave_bytes <= l2) {
            store = prefetch != Prefetch::kNone && kDoubleBuffer * scratch <= stage
                ? Store::kPingPong : Store::kWriteThrough;
        }
    }

    const auto* weights = static_cast<const Element*>(b.data_ptr());
    SwiGLURuntime::Args args{
        {dim3(blocks), dim3(warps * kWarpThreads), bytes},
        {static_cast<const Element*>(a.data_ptr()), weights, weights + kOutputWidth * kProjectionK,
         static_cast<Element*>(d.data_ptr()), 0.f, m, kOutputWidth, kProjectionK,
         kProjectionK, kProjectionK, kOutputWidth, {uint32_t(m), kOutputWidth, kProjectionK, nullptr}},
        t, store, prefetch, prefetch != Prefetch::kNone && resident >= kDoubleBuffer};
    auto runtime = compiler->build_cached<SwiGLURuntime>("ppu0015_bf16_swiglu_dual_b", args);
    if (!is_compile_only()) SwiGLURuntime::launch(runtime, args);
}

}  // namespace deep_gemm::dense_fused
