#pragma once

#include "../ppu0010/int8_gemm.hpp"

namespace deep_gemm {

class PPU0015_QBFP8GemmRuntime final : public LaunchRuntime<PPU0015_QBFP8GemmRuntime> {
public:
    using Base = PPU0015_DenseINT8GemmCutlass3Runtime;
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

        bool unroll_k() const {
            const auto m = cute::get<0>(kernel_params.problem_shape);
            return (full_rows && m >= 1024) ||
                   (prefetch_next && m > 384 && launch_args.grid_dim.x == 39 && vector_rope());
        }

        bool vector_rope() const {
            return native_q8 && packet_store && !split_index &&
                   reinterpret_cast<uintptr_t>(kernel_params.epilogue.angles) % 16 == 0;
        }

        bool single_tile() const {
            return prefetch_next && cute::get<0>(kernel_params.problem_shape) <= 256 &&
                   launch_args.grid_dim.x == 39 && vector_rope();
        }
    };

    static auto compile_key(const Args& args) {
        return std::tuple_cat(Base::compile_key(args.base),
                              std::make_tuple(args.native_q8, args.packet_store, args.prefetch_next,
                                              args.split_index, args.tail_factor, args.full_rows,
                                              args.unroll_k(), args.vector_rope(), args.single_tile(), args.short_tail,
                                              args.prefill_alignment));
    }

    static std::string generate_impl(const Args& args) {
        const char* tail_kernel_name = args.short_tail ? "deep_gemm::q_b_detail::ShortTailKernel"
            : args.tail_factor == 2 ? "deep_gemm::q_b_detail::TailKernel2"
                                    : "deep_gemm::q_b_detail::TailKernel4";
        // LaunchRuntime caches one include hash per runtime type, not per key.
        // The tail includes the regular epilogue, so both paths hash both headers.
        auto code = Base::generate_impl(args.base, "deep_gemm/impls/ppu0015_fp8_q_b_tail.cuh",
            args.prefetch_next ? tail_kernel_name
                               : "cutlass::gemm::kernel::DenseGemmKernel");
        const auto start = code.find("using CollectiveEpilogue = ");
        const auto end = code.find("\n\nusing TileScheduler", start);
        DG_HOST_ASSERT(start != std::string::npos && end != std::string::npos);
        code.replace(start, end - start, fmt::format(
            "using CollectiveEpilogue = deep_gemm::q_b_detail::Epilogue<{}, {}, BLOCK_M, BLOCK_N, {}, {}, {}, {}>;",
            args.native_q8 ? "true" : "false", args.packet_store ? "true" : "false",
            args.split_index ? "true" : "false", (args.full_rows || args.short_tail) ? "true" : "false",
            args.vector_rope() ? "true" : "false", args.single_tile() ? "true" : "false"));
        if (args.prefill_alignment) {
            // Short tails run separately. Only 129..255 remaining rows
            // require predication in the 256-row FP8 mainloop.
            const bool masked_q8 = args.native_q8 && !args.full_rows && !args.short_tail;
            code.insert(0, fmt::format("#define DG_Q_B_PREFILL {}\n#define DG_Q_B_PREFILL_Q8 {}\n"
                                       "#define DG_Q_B_MASKED_Q8 {}\n",
                                       args.prefill_alignment, int(args.native_q8), int(masked_q8)));
        } else if (args.unroll_k()) {
            code.insert(0, "#define DG_Q_B_UNROLL_K3 1\n");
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
                          const torch::Tensor* index_out = nullptr, bool tuned = true) {
    const int m = static_cast<int>(a.size(0));
    const bool split_index = index_out != nullptr;
    const int n = split_index ? 36864 : 32768;
    constexpr int k = 1280;
    TORCH_CHECK(!split_index || !configs, "Combined packet Q-B requires automatic tiling");
    int num_sms = get_num_sms();
    bool from_lut = false;
    // Calling get_best_configs without a runtime LUT kind still consults its
    // built-in LUT. Call the PPU heuristic directly for general-mode packet Q-B.
    auto [ns, bm, bn, bk, wm, wn, stages, smem] = tuned
        ? deep_gemm_int8::get_best_configs(
              m, n, k, 1, num_sms, GemmType::Normal, 256,
              deep_gemm_int8::get_a8w8_lut_kind(torch::kFloat8_e4m3fn), &from_lut)
        : deep_gemm_int8::get_best_configs_ppu1v5(m, n, k, 1, num_sms, GemmType::Normal, 256);
    const bool standalone_q8 = tuned && native_q8 && !split_index && num_sms == 39;
    const bool full_q8 = standalone_q8 && m % 256 == 0;
    // One masked S4 tile can reuse the M=256 tail prefetch without padding.
    const bool aligned_q8 = !configs && standalone_q8 && reinterpret_cast<uintptr_t>(angles) % 16 == 0;
    const bool partial_q8 = aligned_q8 && m > 128 && m < 256;
    // Leave at most 128 rows to the half-sized mainloop, so all 256-row
    // tiles in this specialization can use the unmasked epilogue.
    const bool short_tail = aligned_q8 && m > 512 && m % 256 != 0 && m % 256 <= 128;
    const bool small_q8 = standalone_q8 && m > 48 && m < 128;
    const bool mid_q8 = tuned && native_q8 && !full_q8 && !partial_q8 &&
                        m > 128 && m <= (split_index ? 256 : 384);
    bool packet = (tuned && m >= 192) || partial_q8;
    bool dense_s2 = false;
    if (configs) {
        std::tie(ns, bm, bn, bk, wm, wn, stages, smem) = configs.value();
        TORCH_CHECK(bm > 0 && bn > 0 && bk > 0 && wm > 0 && wn > 0 && stages >= 2 &&
                    bm % wm == 0 && bn % wn == 0 && bk % 32 == 0 &&
                    wm % 16 == 0 && wn % 16 == 0 && ns > 0,
                    "Invalid Q_B GEMM configuration");
        TORCH_CHECK((bm / wm) * (bn / wn) * 32 <= 1024,
                    "Q_B GEMM configuration exceeds the thread limit");
        packet = bn == 256 && wn == 64;
        smem = deep_gemm_int8::get_smem_config(stages, k, bm, bn, bk, 1);
        dense_s2 = deep_gemm_adaptive::int8_adaptive_enabled(m, n, k);
    } else if (small_q8 || mid_q8 || (tuned && m == 128)) {
        // Round small Q8 tiles to whole WM32 warps. Three 128-row S2 tiles
        // cover M=257..384 before the 256-row S4 path takes over.
        ns = num_sms; bm = small_q8 ? ceil_div(m, 32) * 32 : 128; bn = 256;
        bk = 128; wm = 32; wn = 64; stages = bm == 64 ? 3 : 2;
        packet = true; dense_s2 = true;
        smem = deep_gemm_int8::get_smem_config(stages, k, bm, bn, bk, 1);
    } else if (packet) {
        ns = num_sms; bm = bn = 256;
        bk = 128; wm = wn = 64; stages = 4;
        smem = deep_gemm_int8::get_smem_config(stages, k, bm, bn, bk, 1);
    } else if (tuned && !from_lut && deep_gemm_adaptive::int8_adaptive_enabled(m, n, k)) {
        dense_s2 = true;
    }
    if (tuned && !configs && bn == 256 && wn == 64) {
        packet = true;
    }
    // The main query uses packet column order; the indexer tail keeps plain
    // row order. Do not let one CTA tile cross that layout boundary.
    const bool split_index_fallback = split_index && 32768 % bn != 0;
    if (split_index_fallback) {
        ns = num_sms; bm = 128; bn = 128; bk = 128; wm = 32; wn = 64; stages = 3;
        smem = deep_gemm_int8::get_smem_config(stages, k, bm, bn, bk, 1);
        packet = false;
        dense_s2 = false;
    }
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
    base.launch_info = {bm, bn, bk, wm, wn, bk, dense_s2, stages,
                        "Normal", "Default", name, false};
    base.kernel_params.problem_shape = {m, n, k, 1};
    const int num_blocks = ceil_div(m, bm) * ceil_div(n, bn);
    const int rem = ns > 0 ? (num_blocks % ns) : 0;
    const int default_factor = native_q8 ? 2 : 4;
    const int tail_factor = (rem > 0 && rem * default_factor > ns && rem * 2 <= ns) ? 2 : default_factor;
    const bool use_prefetch_next =
        packet && (m >= 192 || partial_q8) && bm == 256 && bn == 256 && bk == 128 &&
        wm == 64 && wn == 64 && stages == 4;
    // The full-tile scheduler excludes the last short Q8 tile. Key the JIT
    // by the guaranteed M grouping, so different lengths can reuse one kernel.
    int prefill_alignment = 0;
    if (tuned && !configs && !split_index && num_sms == 39 && use_prefetch_next &&
        m >= 2048 && (!native_q8 || aligned_q8)) {
        const int rows = short_tail ? m / bm : ceil_div(m, bm);
        prefill_alignment = rows % 2 == 0 ? 2 : 1;
    }
    Runtime::Args args{
        base,
        {get_grid_shape(ns), dim3((bm / wm) * (bn / wn) * 32), std::get<0>(smem)},
        {cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k, 1},
         {a.data_ptr(), sa, b.data_ptr(), sb, as.data_ptr<float>(), bs.data_ptr<float>()},
         {nullptr, sd, out.data_ptr(), sd, positions, angles,
          split_index ? index_out->data_ptr() : nullptr}, hw,
         {uint32_t(m), uint32_t(n), uint32_t(k), nullptr}, nullptr},
        native_q8, packet,
        use_prefetch_next,
        split_index,
        tail_factor, use_prefetch_next && full_q8, short_tail, prefill_alignment};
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
    args.launch_args.grid_dim.x *= blocks;
    if (get_env<int>("show_log", 0)) {
        printf("[Q_B GEMM] M:%d, N:%d, mode=%s, split_index:%d, split_index_fallback:%d, "
               "packet_store:%d, prefetch_next:%d, dense_s2:%d, tail_factor:%d, "
               "ThreadblockShape[%d, %d, %d], WarpShape[%d, %d, %d], "
               "num_stages:%d, SMSIZE:%d, num_sms:%d, blocks_per_sm:%d\n",
               m, n, tuned ? "tuned" : "general", split_index, split_index_fallback,
               args.packet_store, args.prefetch_next, dense_s2, args.tail_factor,
               bm, bn, bk, wm, wn, bk, stages, shared_bytes, ns, blocks);
        fflush(stdout);
    }
    Runtime::launch(runtime, args);
}
} // namespace deep_gemm
