#pragma once

#include "fp8_q_b_gemm.hpp"

#include <limits>

#include <ATen/cuda/CUDAContext.h>
#include <torch/python.h>
#include <deep_gemm/common/gemm_occ_model.cuh>
#include <deep_gemm/common/profiling_interface.cuh>
#include <deep_gemm/layout/v41f_qkv_lora.cuh>

#include "../../../jit/compiler.hpp"
#include "../../../jit/kernel_runtime.hpp"
#include "../../heuristics/ppu0015/v41f_qkv_lora.hpp"

namespace deep_gemm::experimental {

using ScaledTensor = std::pair<torch::Tensor, torch::Tensor>;

class V41fQkvRowsRuntime final : public LaunchRuntime<V41fQkvRowsRuntime> {
public:
    struct Args {
        LaunchArgs launch_args;
        V41fQkvRowsArgs rows;
        bool use_fp32_rows, uniform_fp8;
    };

    static auto compile_key(const Args& args) {
        return std::make_tuple(args.launch_args.block_dim.x, args.use_fp32_rows, args.uniform_fp8);
    }

    static std::string generate_impl(const Args& args) {
        const auto [threads, use_fp32_rows, uniform_fp8] = compile_key(args);
        return fmt::format(R"(
#include <deep_gemm/impls/ppu_v41f_qkv_lora.cuh>
static_assert(sizeof(deep_gemm::experimental::V41fQkvRowsArgs) == {});
extern "C" __global__ __launch_bounds__({})
void ppu0015_v41f_qkv_rows(deep_gemm::experimental::V41fQkvRowsArgs args) {{
    deep_gemm::experimental::v41f_qkv_rows<{}, {}>(args);
}}
)", sizeof(V41fQkvRowsArgs), threads, use_fp32_rows, uniform_fp8);
    }

    static void launch_impl(const KernelHandle& kernel, LaunchConfigHandle config, const Args& args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.rows));
    }
};

inline V41fQkvRowsArgs make_v41f_qkv_rows_args(
        const torch::Tensor& projected, const torch::Tensor& q_norm_weight,
        const torch::Tensor& kv_norm_weight, const torch::Tensor& positions,
        const torch::Tensor& cos_sin, const torch::Tensor& slots,
        const torch::Tensor& q_a, const torch::Tensor& q_a_scale, const torch::Tensor& cache, float eps,
        bool skip_slot_zero) {
    const uint64_t page_size = cache.size(1);
    constexpr uint64_t radix = uint64_t{1} << 32;
    const auto reciprocal = static_cast<uint32_t>((radix + page_size - 1) / page_size);
    return {projected.data_ptr(), q_norm_weight.data_ptr(), kv_norm_weight.data_ptr(),
            positions.data_ptr<int32_t>(), cos_sin.data_ptr<float>(), slots.data_ptr<int32_t>(),
            static_cast<uint8_t*>(q_a.data_ptr()), q_a_scale.data_ptr<float>(), static_cast<uint8_t*>(cache.data_ptr()),
            cache.size(0) * cache.size(1), cache.size(1), cache.stride(0), static_cast<int>(projected.size(0)), eps,
            reciprocal, skip_slot_zero};
}

inline void log_v41f_row_launch(const char* path, const KernelHandle& kernel, const LaunchArgs& launch) {
    int registers = 0, stack_bytes = 0;
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
    hggcFuncAttributes attributes{};
    DG_HGGC_RUNTIME_CHECK(hggcFuncGetAttributes(&attributes, kernel));
    registers = attributes.numRegs;
    stack_bytes = attributes.localSizeBytes;
#else
    DG_HGGC_DRIVER_CHECK(hgFuncGetAttribute(&registers, HG_FUNC_ATTRIBUTE_NUM_REGS, kernel));
    DG_HGGC_DRIVER_CHECK(hgFuncGetAttribute(&stack_bytes, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel));
#endif
    printf("[V41fQkvLora] %s grid:%u, threads:%u, SMSIZE:%d, vreg:%d, stack:%d\n",
           path, launch.grid_dim.x, launch.block_dim.x, launch.smem_size, registers, stack_bytes);
}

inline void launch_v41f_qkv_rows(const V41fQkvRowsArgs& rows, bool use_fp32_rows, bool uniform_fp8) {
    constexpr int kThreads = 128;
    constexpr int kRowsPerCTA = kThreads / 64;
    const V41fQkvRowsRuntime::Args args{
        {dim3(ceil_div<int64_t>(rows.m, kRowsPerCTA)), dim3(kThreads), 0}, rows, use_fp32_rows, uniform_fp8,
    };
    const auto& runtime = compiler->build_cached<V41fQkvRowsRuntime>("ppu0015_v41f_qkv_rows", args);
    if (get_env<int>("show_log", 0))
        log_v41f_row_launch("standalone rows", runtime->kernel, args.launch_args);
    V41fQkvRowsRuntime::launch(runtime, args);
}

template <bool Cooperative>
class V41fProjectionRuntime final : public LaunchRuntime<V41fProjectionRuntime<Cooperative>> {
public:
    struct Args {
        LaunchArgs launch_args;
        V41fProjectionArgs projection;
        V41fQkvRowsArgs rows;
        const V41fProjectionPlan& plan;
        int n, k;
        bool use_fp32_rows, uniform_fp8;
    };

    static auto compile_key(const Args& args) {
        using Pipeline = V41fProjectionSchedule::Pipeline;
        const auto& [bm, bn, bk, wm, wn, stages] = args.plan.tile;
        const auto& schedule = args.plan.schedule;
        return std::make_tuple(args.n, args.k, bm, bn, bk, wm, wn, stages, schedule.m_blocks_per_group,
                               args.plan.dense_s2, schedule.pipeline != Pipeline::Standard,
                               schedule.pipeline == Pipeline::PrefetchAndFuseScaleStore,
                               schedule.packed_scale_multiply, args.launch_args.block_dim.x, args.launch_args.smem_size,
                               Cooperative && args.use_fp32_rows, Cooperative && args.uniform_fp8,
                               args.projection.index_output != nullptr);
    }

    static std::string generate_impl(const Args& args) {
        const auto [n, k, bm, bn, bk, wm, wn, stages, groups, s2, prefetch, fuse_scale_store,
                    packed_scale_multiply, threads, smem, use_fp32_rows, uniform_fp8, split_index] = compile_key(args);
        auto code = fmt::format(R"(
#include <deep_gemm/common/gemm_occ_model.cuh>
#include <deep_gemm/impls/ppu_v41f_qkv_projection.cuh>
using namespace deep_gemm;
using namespace deep_gemm::experimental;
using Projection = V41fProjection<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>;
static_assert(sizeof(V41fProjectionArgs) == {});
static_assert(Projection::MaxThreadsPerBlock == {});
static_assert(Projection::SharedStorageSize <= {});
)", n, k, bm, bn, bk, wm, wn, stages, groups, s2, prefetch, fuse_scale_store, packed_scale_multiply,
    split_index, sizeof(V41fProjectionArgs), threads, smem);
        if constexpr (Cooperative) {
            return code + fmt::format(R"(
#include <deep_gemm/common/api_builtin.cuh>
#if !DG_PPU_USE_LEGACY_SDK_API
#include <sail/cooperative_groups.h>
#else
#include <cooperative_groups.h>
namespace sail {{ namespace cooperative_groups = ::cooperative_groups; }}
#endif
#include <deep_gemm/impls/ppu_v41f_qkv_lora.cuh>
static_assert(sizeof(V41fQkvRowsArgs) == {});
extern "C" __global__ __launch_bounds__(Projection::MaxThreadsPerBlock, 1)
void ppu0015_v41f_projection_rows(V41fProjectionArgs projection, V41fQkvRowsArgs rows) {{
    extern __shared__ char smem[];
    Projection::run(projection, smem);
    sail::cooperative_groups::this_grid().sync();
    const int rows_per_cta = blockDim.x / 64;
    for (int row = blockIdx.x * rows_per_cta + threadIdx.x / 64;
         row < rows.m; row += gridDim.x * rows_per_cta)
        v41f_qkv_row<{}, {}>(rows, row);
}}
)", sizeof(V41fQkvRowsArgs), use_fp32_rows, uniform_fp8);
        } else {
            const auto& hw = PpuHwParams::instance();
            return code + fmt::format(R"(
using Occ = GemmOccModel<{}, {}, {}, {}, {}, {}, Projection::SharedStorageSize,
                         8, 8, 32, {}, {}, {}, {}, false, 6>;
extern "C" __global__
__launch_bounds__(Projection::MaxThreadsPerBlock, Occ::kMinBlocksPerMultiprocessor)
void ppu0015_v41f_projection(V41fProjectionArgs projection) {{
    extern __shared__ char smem[];
    Projection::run(projection, smem);
}}
)", bm, bn, bk, wm, wn, bk, hw.tsm_per_cu, hw.max_threads_per_cta,
    hw.max_warps_per_cu, hw.total_vreg_per_cu);
        }
    }

    static void launch_impl(const KernelHandle& kernel, LaunchConfigHandle config, const Args& args) {
        if constexpr (Cooperative) {
            LaunchAttrHandle attr{};
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
            attr.id = hggcLaunchAttributeCooperative;
            attr.val.cooperative = 1;
#else
            attr.id = HG_LAUNCH_ATTRIBUTE_COOPERATIVE;
            attr.value.cooperative = 1;
#endif
            config.attrs = &attr;
            config.numAttrs = 1;
            DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.projection, args.rows));
        } else {
            DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.projection));
        }
    }
};

template <bool Cooperative = false>
inline void launch_v41f_projection(
        const ScaledTensor& input, const ScaledTensor& weight, const torch::Tensor& output,
        const V41fProjectionPlan& plan, const V41fQkvRowsArgs& rows = {},
        bool use_fp32_rows = false, bool uniform_fp8 = false, const torch::Tensor* index_q = nullptr) {
    using Runtime = V41fProjectionRuntime<Cooperative>;
    const auto& tile = plan.tile;
    const int threads = (tile.m / tile.warp_m) * (tile.n / tile.warp_n) * 32;
    const int smem = plan.smem;
    typename Runtime::Args args{
        {dim3(plan.num_sms), dim3(threads), smem},
        {input.first.data_ptr(), weight.first.data_ptr(), input.second.data_ptr<float>(),
         weight.second.data_ptr<float>(), output.data_ptr(), static_cast<int32_t>(input.first.size(0)),
         index_q ? index_q->data_ptr() : nullptr},
        rows, plan, static_cast<int>(weight.first.size(0)), static_cast<int>(input.first.size(1)),
        use_fp32_rows, uniform_fp8,
    };
    constexpr const char* name = Cooperative ? "ppu0015_v41f_projection_rows" : "ppu0015_v41f_projection";
    const auto& runtime = compiler->build_cached<Runtime>(name, args);
    if (is_compile_only())
        return;

    // Occupancy must use the requested shared-memory limit on the first launch.
    int active = 0;
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
    DG_HGGC_RUNTIME_CHECK(hggcFuncSetAttribute(
        runtime->kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem));
    DG_HGGC_RUNTIME_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(&active, runtime->kernel, threads, smem));
#else
    DG_HGGC_DRIVER_CHECK(lazy_hgFuncSetAttribute(
        runtime->kernel, HG_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem));
    DG_HGGC_DRIVER_CHECK(hgOccupancyMaxActiveBlocksPerMultiprocessor(&active, runtime->kernel, threads, smem));
#endif
    TORCH_CHECK(active > 0, "v41f_qkv_lora projection has no resident blocks");
    args.launch_args.grid_dim.x *= active;
    if (get_env<int>("show_log", 0))
        log_v41f_row_launch(name, runtime->kernel, args.launch_args);
    Runtime::launch(runtime, args);
}

inline HgtxRangeGuard profile_v41f_qkv_lora(int m, int n, const torch::Tensor& cos_sin,
                                         const torch::Tensor& cache, float eps, bool skip_slot_zero,
                                         bool packet_q_b, bool projected_split, bool native_q8) {
    if (!profiling_enabled())
        return HgtxRangeGuard{};
    DgProfParam params("V41fQkvLora", "fp8");
    params.add_params("m", m);
    params.add_params("n", n);
    params.add_params("cos_rows", cos_sin.size(0));
    params.add_params("cache_pages", cache.size(0));
    params.add_params("slots_per_page", cache.size(1));
    params.add_params("page_stride_bytes", cache.stride(0));
    if (cache.size(3) == kV41KVRank) {
        params.add_params("cache_slot_bytes", kV41KVRank);
        params.add_params("skip_slot_zero", static_cast<int>(skip_slot_zero));
    }
    if (packet_q_b)
        params.add_params("packet_q_b", 1);
    if (projected_split)
        params.add_params("projected_split", 1);
    if (native_q8)
        params.add_params("native_q8", 1);
    params.add_params("eps", fmt::format("{:.{}g}", eps, std::numeric_limits<float>::max_digits10));
    return show_gemm_ut(params);
}

inline void log_v41f_projection(const char* name, const V41fProjectionPlan& plan) {
    const auto& [block_m, block_n, block_k, warp_m, warp_n, stages] = plan.tile;
    printf("[V41fQkvLora] %s ThreadblockShape[%d, %d, %d], WarpShape[%d, %d, %d], "
           "num_stages:%d, SMSIZE:%d, num_sms:%d, dense_s2:%d\n",
           name, block_m, block_n, block_k, warp_m, warp_n, block_k,
           stages, plan.smem, plan.num_sms, plan.dense_s2);
}

inline void run_v41f_qkv_lora(
        const V41fQkvPlan& plan, const ScaledTensor& x, const ScaledTensor& qkv_weight,
        const ScaledTensor& q_b_weight, const torch::Tensor& q_norm_weight,
        const torch::Tensor& kv_norm_weight, const torch::Tensor& positions,
        const torch::Tensor& cos_sin, const torch::Tensor& slots, const torch::Tensor& q,
        const torch::Tensor& cache, float eps, bool uniform_fp8, bool skip_slot_zero,
        bool packet_q_b, const torch::Tensor* index_q, bool tuned) {
    constexpr int kProjectionWidth = kV41QRank + kV41KVRank;
    const int m = static_cast<int>(x.first.size(0));
    const int n = static_cast<int>(q_b_weight.first.size(0));
    const bool native_q8 = packet_q_b && q.scalar_type() == torch::kFloat8_e4m3fn;
    const auto profiling_guard = profile_v41f_qkv_lora(
        m, n, cos_sin, cache, eps, skip_slot_zero, packet_q_b, !packet_q_b && index_q, native_q8);
    if (get_env<int>("show_log", 0)) {
        printf("[V41fQkvLora] path=%s, M:%d, N:%d\n",
               plan.cooperative_rows ? "cooperative (2 kernels)" : "standalone rows (3 kernels)", m, n);
        log_v41f_projection("A", plan.projection);
        if (!packet_q_b)
            log_v41f_projection("B", plan.q_b);
    }

    const auto projected = torch::empty({m, kProjectionWidth}, q.options().dtype(torch::kBFloat16));
    const auto q_a = torch::empty({m, kV41QRank}, x.first.options());
    const auto q_a_scale = torch::empty({m, 1}, x.second.options());
    const auto rows = make_v41f_qkv_rows_args(projected, q_norm_weight, kv_norm_weight,
                                            positions, cos_sin, slots, q_a, q_a_scale, cache, eps, skip_slot_zero);
    // At small M the packed BF16 path has lower standalone row latency.
    const bool use_fp32_rows = !uniform_fp8 && m > 128;
    if (plan.cooperative_rows) {
        launch_v41f_projection<true>(x, qkv_weight, projected, plan.projection, rows, use_fp32_rows, uniform_fp8);
    } else {
        launch_v41f_projection(x, qkv_weight, projected, plan.projection);
        launch_v41f_qkv_rows(rows, use_fp32_rows, uniform_fp8);
    }
    if (packet_q_b) {
        launch_fp8_q_b(q_a, q_a_scale, q_b_weight.first, q_b_weight.second, q,
                      native_q8 ? positions.data_ptr<int32_t>() : nullptr,
                      native_q8 ? cos_sin.data_ptr<float>() : nullptr,
                      native_q8, std::nullopt, index_q, tuned);
    } else {
        launch_v41f_projection({q_a, q_a_scale}, q_b_weight, q, plan.q_b, {}, false, false, index_q);
    }
}

} // namespace deep_gemm::experimental
