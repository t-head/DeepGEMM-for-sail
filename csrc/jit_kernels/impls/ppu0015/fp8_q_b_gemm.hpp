#pragma once

#include "../ppu0010/int8_gemm.hpp"
#include "../../heuristics/ppu0015/fp8_q_b.hpp"

namespace deep_gemm {

class PPU0015_QBFP8GemmRuntime final : public LaunchRuntime<PPU0015_QBFP8GemmRuntime> {
public:
    using Base = PPU0015_DenseINT8GemmCutlass3Runtime;
    struct Components : Base::Components {
        static constexpr const char* epilogue =
            "deep_gemm::q_b_detail::Epilogue<DG_Q_B_NATIVE_Q8, DG_Q_B_PACKET, BLOCK_M, BLOCK_N, "
            "DG_Q_B_SPLIT_INDEX, DG_Q_B_FULL_ROWS, DG_Q_B_VECTOR_ROPE, DG_Q_B_PREFETCH_COLS, DG_Q_B_PROJECTED>";
    };
    using Stride = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    // Keep the field order in sync with q_b_detail::Epilogue::Arguments.
    // Pointer element types differ between BF16/FP8 but have the same ABI.
    struct EpilogueArgs {
        const void* ptr_C;
        Stride stride_C;
        void* ptr_D;
        Stride stride_D;
        const int32_t* positions;
        const float* angles;
        void* ptr_index;
    };
    struct KernelParams {
        Base::GemmUniversalMode mode;
        Base::GemmProblemSize problem_shape;
        Base::MainLoopArguments mainloop;
        EpilogueArgs epilogue;
        cutlass::KernelHardwareInfo hw_info;
        DenseGemmTileSchedulerArguments scheduler;
        void* workspace;
    };
    struct Args {
        Base::Args base;
        LaunchArgs launch_args;
        KernelParams kernel_params;
        bool native_q8;
        bool packet_store;
        bool prefetch_next;
        bool split_index;
        int tail_factor;
        bool full_rows;
        bool short_tail;
        int prefill_alignment;  // 0 for the existing plan, otherwise guaranteed M tiles per group.

        bool unroll_k, vector_rope;
        int prefetch_cols;
        bool projected;
    };

    static auto compile_key(const Args& args) {
        return std::tuple_cat(Base::compile_key(args.base),
                              std::make_tuple(args.native_q8, args.packet_store, args.prefetch_next,
                                              args.split_index, args.tail_factor, args.full_rows,
                                              args.unroll_k, args.vector_rope, args.prefetch_cols, args.short_tail,
                                              args.prefill_alignment, args.projected));
    }

    static std::string generate_impl(const Args& args) {
        const char* tail_kernel_name = args.short_tail ? "deep_gemm::q_b_detail::ShortTailKernel"
            : args.tail_factor == 2 ? "deep_gemm::q_b_detail::TailKernel2"
                                    : "deep_gemm::q_b_detail::TailKernel4";
        // LaunchRuntime caches one include hash per runtime type, not per key.
        // The tail includes the regular epilogue, so both paths hash both headers.
        Base::SourceConfig source;
        source.header = "deep_gemm/impls/ppu0015_fp8_q_b_tail.cuh";
        const bool masked_q8 = args.native_q8 && !args.full_rows && !args.short_tail;
        source.dispatch_arguments = fmt::format(", deep_gemm::q_b_detail::Pipeline<{}, {}, {}, {}>",
            args.prefill_alignment, int(args.native_q8), int(masked_q8),
            int(!args.prefill_alignment && args.unroll_k));
        if (args.prefetch_next) source.kernel = tail_kernel_name;
        auto code = Base::generate_base_impl<Components>(args.base, source);
        code.insert(0, fmt::format(
            "#define DG_Q_B_NATIVE_Q8 {}\n#define DG_Q_B_PACKET {}\n"
            "#define DG_Q_B_SPLIT_INDEX {}\n#define DG_Q_B_FULL_ROWS {}\n"
            "#define DG_Q_B_VECTOR_ROPE {}\n#define DG_Q_B_PREFETCH_COLS {}\n#define DG_Q_B_PROJECTED {}\n",
            int(args.native_q8), int(args.packet_store), int(args.split_index),
            int(args.full_rows || args.short_tail), int(args.vector_rope), args.prefetch_cols,
            int(args.projected)));
        if (args.prefill_alignment) {
            // Short tails run separately. Only 129..255 remaining rows
            // require predication in the 256-row FP8 mainloop.
            code.insert(0, fmt::format("#define DG_Q_B_PREFILL {}\n#define DG_Q_B_PREFILL_Q8 {}\n"
                                       "#define DG_Q_B_MASKED_Q8 {}\n",
                                       args.prefill_alignment, int(args.native_q8), int(masked_q8)));
        }
        return code;
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& configs, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, configs, args.kernel_params));
    }
};

inline void launch_fp8_q_b(const torch::Tensor& a, const torch::Tensor& as,
                          const torch::Tensor& b, const torch::Tensor& bs,
                          const torch::Tensor& out, const int32_t* positions,
                          const float* angles, bool native_q8,
                          const std::optional<ConfigTuple>& configs = std::nullopt,
                          const torch::Tensor* index_out = nullptr, bool tuned = true,
                          bool projected = false) {
    const int m = static_cast<int>(a.size(0));
    const bool split_index = index_out != nullptr;
    const int n = split_index ? 36864 : 32768;
    constexpr int k = 1280;
    const auto plan = q_b_detail::select_plan(m, native_q8, split_index,
        reinterpret_cast<uintptr_t>(angles) % 16 == 0, get_num_sms(), tuned, configs);
    const auto& [ns, bm, bn, bk, wm, wn, stages, smem] = plan.tile;
    int device = 0;
    DG_HGGC_RUNTIME_CHECK(hggcGetDevice(&device));
    if (configs) {
        int shared_limit = 0;
        DG_HGGC_RUNTIME_CHECK(hggcDeviceGetAttribute(&shared_limit, hggcDevAttrMaxSharedMemoryPerMultiprocessor, device));
        TORCH_CHECK(std::get<0>(smem) <= shared_limit, "Q_B GEMM configuration exceeds shared memory");
    }
    cutlass::KernelHardwareInfo hw{device, ns};
    using Runtime = PPU0015_QBFP8GemmRuntime;
    auto sa = cute::make_stride(int64_t(k), cute::Int<1>{}, int64_t(m) * k);
    auto sb = cute::make_stride(int64_t(k), cute::Int<1>{}, int64_t(n) * k);
    auto sd = cute::make_stride(int64_t(32768), cute::Int<1>{}, int64_t(m) * 32768);
    const std::string name = "ppu0015_fp8_gemm_nt_q_b";
    Runtime::Base::Args base{};
    base.type_info = "cutlass::float_e4m3_t";
    base.launch_info = {bm, bn, bk, wm, wn, bk, plan.dense_s2, stages,
                        "Normal", "Default", name, false};
    base.kernel_params.problem_shape = {m, n, k, 1};
    Runtime::Args args{
        base,
        {get_grid_shape(ns), dim3((bm / wm) * (bn / wn) * 32), std::get<0>(smem)},
        {cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k, 1},
         {a.data_ptr(), sa, b.data_ptr(), sb, as.data_ptr<float>(), bs.data_ptr<float>()},
         {nullptr, sd, out.data_ptr(), sd, positions, angles,
          split_index ? index_out->data_ptr() : nullptr}, hw,
         {uint32_t(m), uint32_t(n), uint32_t(k), nullptr}, nullptr},
        native_q8, plan.packet && !projected, plan.prefetch_next, split_index, plan.tail_factor,
        plan.full_rows, plan.short_tail, plan.prefill_alignment,
        plan.unroll_k, plan.vector_rope, plan.prefetch_cols, projected};
    const auto& runtime = compiler->build_cached<Runtime>(name, args);
    if (is_compile_only())
        return;
    int blocks = 0;
    const auto threads = args.launch_args.block_dim.x;
    const auto shared_bytes = args.launch_args.smem_size;
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
    DG_HGGC_RUNTIME_CHECK(hggcFuncSetAttribute(
        runtime->kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
    DG_HGGC_RUNTIME_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, runtime->kernel, threads, shared_bytes));
#else
    DG_HGGC_DRIVER_CHECK(lazy_hgFuncSetAttribute(
        runtime->kernel, HG_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared_bytes));
    DG_HGGC_DRIVER_CHECK(hgOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, runtime->kernel, threads, shared_bytes));
#endif
    TORCH_CHECK(blocks > 0, "Q_B GEMM has no resident blocks");
    // Prefetched columns are specialized for exactly one worker per CU.
    if (!plan.prefetch_cols)
        args.launch_args.grid_dim.x *= blocks;
    if (get_env<int>("show_log", 0)) {
        printf("[Q_B GEMM] M:%d, N:%d, mode=%s, split_index:%d, split_index_fallback:%d, "
               "packet_store:%d, prefetch_next:%d, dense_s2:%d, tail_factor:%d, "
               "ThreadblockShape[%d, %d, %d], WarpShape[%d, %d, %d], "
               "num_stages:%d, SMSIZE:%d, num_sms:%d, blocks_per_sm:%d\n",
               m, n, tuned ? "tuned" : "general", split_index, plan.split_index_fallback,
               args.packet_store, args.prefetch_next, plan.dense_s2, args.tail_factor,
               bm, bn, bk, wm, wn, bk, stages, shared_bytes, ns, blocks);
        fflush(stdout);
    }
    Runtime::launch(runtime, args);
}
} // namespace deep_gemm
