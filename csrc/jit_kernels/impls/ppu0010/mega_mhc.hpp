#pragma once

#include <torch/python.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "../../../jit/compiler.hpp"
#include "../../../jit/kernel_runtime.hpp"
#include "../../heuristics/runtime.hpp"
#include "../../../utils/exception.hpp"
#include "../../../utils/utils.hpp"
#include "../../heuristics/ppu0010/mega_mhc.hpp"
#include <deep_gemm/common/profiling_interface.cuh>
#define DG_MHC_ARGS_ONLY
#include <deep_gemm/impls/ppu0015_mega_mhc_common.cuh>
#undef DG_MHC_ARGS_ONLY

namespace deep_gemm {

template <typename DeviceProp>
static bool mega_mhc_cooperative_supported(const DeviceProp* prop) {
    return prop->cooperativeLaunch && !get_env<int>("DG_MEGA_MHC_DISABLE_COOP", 0);
}

static const char* mega_mhc_sf_layout(const MegaMhcConfig& c) {
    if (c.store_int8) return "token";
    if (c.store_fp8) {
        if (c.per_token_fp8) return c.store_fp4 ? "token_fp4" : "token";
        if (c.shared_sf_block_m > 0) return c.store_fp4 ? "extra_fp4" : "extra";
        return c.store_fp4 ? "col_fp4" : "col";
    }
    return c.store_fp4 ? "fp4" : "none";
}

class PPU0010_MegaMhcRuntime final : public LaunchRuntime<PPU0010_MegaMhcRuntime> {
public:
    struct Args {
        MegaMhcConfig config;
        LaunchArgs launch_args;
        mhc::Args kernel_args;
        bool cooperative = false;
    };

    static bool shared_add(const Args& args) {
        return args.config.phase == MegaMhcPhase::Main && args.kernel_args.shared_expert != nullptr;
    }

    static const char* kernel_name(const Args& args) {
        const auto& c = args.config;
        if (c.tc01) {
            if (c.phase == MegaMhcPhase::Pre) return "ppu0010_mega_mhc_tc01_pre";
            if (c.phase == MegaMhcPhase::Finish) return "ppu0010_mega_mhc_tc01_finish";
            return "ppu0010_mega_mhc_tc01";
        }
        if (c.phase == MegaMhcPhase::FnBf16) return "ppu0015_mega_mhc_fn_bf16";
        const bool add = shared_add(args);
        if (c.large_tsm) return add ? "ppu0015_mega_mhc_large_tsm_shared_add" : "ppu0015_mega_mhc_large_tsm";
        if (c.decode_k_warps > 0) return add ? "ppu0015_mega_mhc_decode_shared_add" : "ppu0015_mega_mhc_decode";
        if (c.fn_bf16 && c.single && c.shifted && !c.local && c.stream_chunk == 0) {
            if (c.phase == MegaMhcPhase::Finish) return "ppu0015_mega_mhc_prefill_finish";
            return add ? "ppu0015_mega_mhc_prefill_main_shared_add" : "ppu0015_mega_mhc_prefill_main";
        }
        if (add) return c.single ? "ppu0015_mega_mhc_single_shared_add" : "ppu0015_mega_mhc_shared_add";
        if (!c.shifted) return "ppu0015_mega_mhc_normal";
        return c.single ? "ppu0015_mega_mhc_single" : "ppu0015_mega_mhc";
    }

    static int include_group(const MegaMhcConfig& c) {
        if (c.tc01) return 0;
        if (c.phase == MegaMhcPhase::FnBf16) return 1;
        if (c.large_tsm) return 2;
        return 3;
    }

    // Mega-mHC dispatches across four distinct top-level device headers (tc01,
    // common/FnBf16, large_tsm, and ppu0015_mega_mhc). Cache the recursive include
    // hash per header group so cache keys stay order-independent and invalidate
    // whenever any header in that group changes.
    static std::string generate(const Args& args) {
        auto code = generate_impl(args);
        if (args.config.per_token_fp8 && heuristics_runtime->get_dsv41_dense_pow2())
            code.insert(0, "#define DG_DSV41_DENSE_POW2 1\n");
        static std::array<std::string, 4> include_hashes;
        static std::array<std::once_flag, 4> include_hash_once;
        const int group = include_group(args.config);
        std::call_once(include_hash_once[group], [&]() {
            include_hashes[group] = include_parser->get_hash_value(code);
        });
        // Main consumes the optional operand. FnBf16 and Finish share a binary
        // across modes, but must also invalidate cached kernels on Args ABI changes.
        code = fmt::format("// Includes' hash value: {}\n// MegaMHC Args: {} bytes\n{}{}",
                           include_hashes[group], sizeof(mhc::Args),
                           shared_add(args) ? "#define DG_MHC_SHARED_ADD 1\n" : "", code);
        if (get_env<int>("DG_JIT_DEBUG"))
            printf("Generated kernel code:\n%s\n", code.c_str());
        return code;
    }

    static std::string generate_impl(const Args& args) {
        const auto& c = args.config;
        if (c.tc01 && c.phase == MegaMhcPhase::Pre) return fmt::format(R"(
#include <deep_gemm/impls/ppu0010_mega_mhc_tc01.cuh>
extern "C"
__global__ __launch_bounds__(128) void ppu0010_mega_mhc_tc01_pre(deep_gemm::mhc::Args args) {{
    deep_gemm::mhc::ppu0010_mega_mhc_tc01_prenorm_device<{},{},{},{},{},{}>(args);
}}
)", c.hidden, c.splits, c.tc01_round_b, c.tc01_pre_chunk, c.shifted, c.shifted && c.store_int8);
        if (c.tc01 && c.phase == MegaMhcPhase::Finish) return fmt::format(R"(
#include <deep_gemm/impls/ppu0010_mega_mhc_tc01.cuh>
extern "C"
__global__ __launch_bounds__(128) void ppu0010_mega_mhc_tc01_finish(deep_gemm::mhc::Args args) {{
    deep_gemm::mhc::ppu0010_mega_mhc_tc01_coeff_device<{},{},{},{},{}>(args);
}}
)", c.hidden, c.splits, c.iterations, c.shifted, !c.shifted && c.store_int8);
        if (c.tc01) return fmt::format(R"(
#include <deep_gemm/impls/ppu0010_mega_mhc_tc01.cuh>
extern "C"
__global__ __launch_bounds__(128) void ppu0010_mega_mhc_tc01(deep_gemm::mhc::Args args) {{
    deep_gemm::mhc::ppu0010_mega_mhc_tc01_device<{},{},{},{}>(args);
}}
)", c.hidden, c.splits, c.tc01_round_b, c.tc01_stages);
        if (c.phase == MegaMhcPhase::FnBf16) return fmt::format(R"(
#include <deep_gemm/impls/ppu0015_mega_mhc_common.cuh>
extern "C"
__global__ __launch_bounds__(256) void ppu0015_mega_mhc_fn_bf16(deep_gemm::mhc::Args args) {{
    deep_gemm::mhc::ppu0015_mega_mhc_fn_bf16_device<{}, {}>(args);
}}
)", c.hidden, c.large_tsm);
        if (c.decode_k_warps > 0) {
            const auto spec = fmt::format(
                "ppu0015_mega_mhc_decode_device<{},{},{},{},{},{},{},{},{},{}>",
                c.hidden, c.splits, c.tile_m, c.decode_k_warps,
                c.tail_rows, c.store_bf16, c.store_fp8,
                c.shared_sf_block_m, c.per_token_fp8, c.store_fp4);
            // KW=1 schedules up to three CTAs per CU. Extra registers for the
            // shared input must not force a fallback with a different K reduction.
            const bool keep_kw1_resident = shared_add(args) && c.decode_k_warps == 1;
            return fmt::format(R"(
#include <deep_gemm/impls/ppu0015_mega_mhc.cuh>
extern "C"
__global__ __launch_bounds__({}{}) void {}(deep_gemm::mhc::Args args) {{
    deep_gemm::mhc::{}(args);
}}
)", args.launch_args.block_dim.x, keep_kw1_resident ? ", 3" : "", kernel_name(args), spec);
        }
        if (c.large_tsm) {
            const auto spec = fmt::format(
                "ppu0015_mega_mhc_large_tsm_device<{},{},{},{},{},{},{},{},{},{},{},{},{}>",
                c.hidden, c.splits, c.iterations, c.tail_rows,
                c.store_bf16, c.store_fp8, c.per_token_fp8, c.store_fp4,
                c.large_tsm_sched, c.large_tsm_fp32_res, c.large_tsm_fuse_fn,
                c.large_tsm_sms, c.large_tsm_die_isolated);
            return fmt::format(R"(
#include <deep_gemm/impls/ppu0015_mega_mhc_large_tsm.cuh>
extern "C"
__global__ __launch_bounds__(256, 4) void {}(deep_gemm::mhc::Args args) {{
    deep_gemm::mhc::{}(args);
}}
)", kernel_name(args), spec);
        }
        if (c.fn_bf16 && c.single && c.shifted && !c.local && c.stream_chunk == 0) {
            if (c.phase == MegaMhcPhase::Finish) {
                const bool use_256_triple = c.store_fp8 && c.per_token_fp8 && c.store_fp4;
                const int finish_threads = use_256_triple ? 256 :
                    (((c.store_fp8 && c.per_token_fp8) || (c.store_fp4 && !c.store_fp8)) ? 128 : 64);
                const int finish_min_blocks = use_256_triple ? 4 : 8;
                const auto spec = fmt::format(
                    "ppu0015_mega_mhc_prefill_finish_device<{},{},{},{},{},{},{},{},{}>",
                    c.hidden, c.splits, c.iterations, c.tail_rows,
                    c.store_bf16, c.store_fp8, c.shared_sf_block_m, c.per_token_fp8, c.store_fp4);
                return fmt::format(R"(
#include <deep_gemm/impls/ppu0015_mega_mhc.cuh>
extern "C"
__global__ __launch_bounds__({}, {}) void {}(deep_gemm::mhc::Args args) {{
    deep_gemm::mhc::{}(args);
}}
)", finish_threads, finish_min_blocks, kernel_name(args), spec);
            }
            const auto spec = fmt::format(
                "ppu0015_mega_mhc_prefill_main_device<{},{},{},{}>",
                c.hidden, c.splits, c.iterations, c.tail_rows);
            return fmt::format(R"(
#include <deep_gemm/impls/ppu0015_mega_mhc.cuh>
extern "C"
__global__ __launch_bounds__(128, 8) void {}(deep_gemm::mhc::Args args) {{
    deep_gemm::mhc::{}(args);
}}
)", kernel_name(args), spec);
        }
        if (c.single && c.local && c.compact_k && c.shifted && c.tile_m == 64 && c.task_splits == 1 && !c.fn_bf16) {
            const auto spec = fmt::format(
                "ppu0015_mega_mhc_decode_tm64_device<{},{},{},{},{},{},{},{},{}>",
                c.hidden, c.splits, c.iterations, c.tail_rows,
                c.store_bf16, c.store_fp8, c.shared_sf_block_m, c.per_token_fp8, c.store_fp4);
            return fmt::format(R"(
#include <deep_gemm/impls/ppu0015_mega_mhc.cuh>
extern "C"
__global__ __launch_bounds__(128, 6) void {}(deep_gemm::mhc::Args args) {{
    deep_gemm::mhc::{}(args);
}}
)", kernel_name(args), spec);
        }
        std::string specialization;
        if (c.single) {
            specialization = fmt::format(
                "ppu0015_mega_mhc_device<{},{},{},false,true,{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}>",
                c.hidden, c.splits, c.iterations, c.local, c.tile_m, c.task_splits,
                c.tail_rows, c.tail_tokens, c.vector_coefficients,
                c.store_bf16, c.store_fp8, c.shared_sf_block_m, c.per_token_fp8, c.shifted, c.stream_chunk, c.compact_k, c.per_group_barrier, c.fn_bf16, c.store_fp4);
        } else {
            specialization = fmt::format("ppu0015_mega_mhc_device<{},{},{},{},false,false,32,2,false,false,true,{},{},{},{},{},0,false,false,false,{}>",
                                         c.hidden, c.splits, c.iterations, c.full_rows,
                                         c.store_bf16, c.store_fp8, c.shared_sf_block_m, c.per_token_fp8, c.shifted, c.store_fp4);
        }
        const bool force_compact_occ = c.single && c.local && c.compact_k && c.shifted && c.tile_m == 32 && c.task_splits == 1 && !c.fn_bf16;
        return fmt::format(R"(
#include <deep_gemm/impls/ppu0015_mega_mhc.cuh>
extern "C"
__global__ __launch_bounds__({}{}) void {}(deep_gemm::mhc::Args args) {{
    deep_gemm::mhc::{}(args);
}}
)", args.launch_args.block_dim.x, force_compact_occ ? ", 12" : "", kernel_name(args), specialization);
    }

    static void launch_impl(const KernelHandle& kernel, LaunchConfigHandle config, Args args) {
        LaunchAttrHandle attr{};
        if (args.cooperative) {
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
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.kernel_args));
    }
};

struct PreparedMegaMhc {
    std::shared_ptr<KernelRuntime> runtime;
    PPU0010_MegaMhcRuntime::Args args;
};

static PreparedMegaMhc prepare_mega_mhc(PPU0010_MegaMhcRuntime::Args args, int num_sms,
                                       int physical_num_sms, bool cooperative_supported) {
    static auto mhc_compiler = LazyInit<HGCCCompiler>([]() { return std::make_shared<HGCCCompiler>(); });
    auto name = PPU0010_MegaMhcRuntime::kernel_name(args);
    auto runtime = mhc_compiler->build(name, PPU0010_MegaMhcRuntime::generate(args));
    if (args.config.large_tsm && args.config.phase == MegaMhcPhase::Main) {
        if (cooperative_supported) {
            int resident_blocks = 0;
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
            DG_HGGC_RUNTIME_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(
                &resident_blocks, runtime->kernel, args.launch_args.block_dim.x, args.launch_args.smem_size));
#else
            DG_HGGC_DRIVER_CHECK(hgOccupancyMaxActiveBlocksPerMultiprocessor(
                &resident_blocks, runtime->kernel, args.launch_args.block_dim.x, args.launch_args.smem_size));
#endif
            const uint64_t total_ctas = uint64_t(args.launch_args.grid_dim.x) * args.launch_args.grid_dim.y;
            args.cooperative = resident_blocks > 0 && uint64_t(resident_blocks) * physical_num_sms >= total_ctas;
        }
        if (!args.cooperative) {
            return {runtime, args};
        }
    }
    if (!args.config.large_tsm && args.config.single && args.config.phase == MegaMhcPhase::Main &&
        cooperative_supported && !(args.config.fn_bf16 && !args.config.local)) {
        int resident_blocks = 0;
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
        DG_HGGC_RUNTIME_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(
            &resident_blocks, runtime->kernel, args.launch_args.block_dim.x, 0));
#else
        DG_HGGC_DRIVER_CHECK(hgOccupancyMaxActiveBlocksPerMultiprocessor(
            &resident_blocks, runtime->kernel, args.launch_args.block_dim.x, 0));
#endif
        args.cooperative = resident_blocks * physical_num_sms >=
            args.launch_args.grid_dim.x * args.launch_args.grid_dim.y;
    }
    if (args.config.local && !args.cooperative && args.config.phase == MegaMhcPhase::Main) {
        if (args.config.decode_k_warps > 0 || (args.config.compact_k && args.config.tile_m == 64)) {
            args.config.decode_k_warps = 0;
            args.config.tile_m = 32;
            args.launch_args.block_dim = dim3(64);
        }
        if (args.config.compact_k)
            args.config.splits = std::min(args.config.splits, args.config.hidden / 64);
        const int t = args.kernel_args.tokens;
        args.config.full_rows = (t % 64 == 0);
        args.config.tail_rows = (t % args.config.tile_m != 0);
        args.config.tail_tokens = (t % (args.config.tile_m / 8) != 0);
        const unsigned int total_blocks = args.launch_args.grid_dim.x * args.launch_args.grid_dim.y;
        args.launch_args.grid_dim.y = 1;
        args.config.local = false;
        args.config.stream_chunk = 0;
        args.config.compact_k = false;
        args.config.per_group_barrier = false;
        args.config.vector_coefficients = args.kernel_args.tokens != 1248;
        name = PPU0010_MegaMhcRuntime::kernel_name(args);
        runtime = mhc_compiler->build(name, PPU0010_MegaMhcRuntime::generate(args));
        int fallback_resident_blocks = 0;
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
        DG_HGGC_RUNTIME_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(
            &fallback_resident_blocks, runtime->kernel, args.launch_args.block_dim.x, args.launch_args.smem_size));
#else
        DG_HGGC_DRIVER_CHECK(hgOccupancyMaxActiveBlocksPerMultiprocessor(
            &fallback_resident_blocks, runtime->kernel, args.launch_args.block_dim.x, args.launch_args.smem_size));
#endif
        const unsigned int max_resident = std::min<unsigned int>(
            static_cast<unsigned int>(num_sms * 8),
            static_cast<unsigned int>(std::max(1, fallback_resident_blocks) * physical_num_sms));
        args.launch_args.grid_dim.x = std::min<unsigned int>(total_blocks, max_resident);
    }
    if (get_env<int>("show_log", 0)) {
        const auto& c = args.config;
        const auto& launch = args.launch_args;
        int registers = 0, stack_bytes = 0, shared_bytes = 0, resident_blocks = 0;
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
        hggcFuncAttributes attributes{};
        DG_HGGC_RUNTIME_CHECK(hggcFuncGetAttributes(&attributes, runtime->kernel));
        registers = attributes.numRegs;
        stack_bytes = attributes.localSizeBytes;
        shared_bytes = attributes.sharedSizeBytes;
        DG_HGGC_RUNTIME_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(
            &resident_blocks, runtime->kernel, launch.block_dim.x, launch.smem_size));
#else
        DG_HGGC_DRIVER_CHECK(hgFuncGetAttribute(&registers, HG_FUNC_ATTRIBUTE_NUM_REGS, runtime->kernel));
        DG_HGGC_DRIVER_CHECK(hgFuncGetAttribute(&stack_bytes, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, runtime->kernel));
        DG_HGGC_DRIVER_CHECK(hgFuncGetAttribute(&shared_bytes, HG_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, runtime->kernel));
        DG_HGGC_DRIVER_CHECK(hgOccupancyMaxActiveBlocksPerMultiprocessor(
            &resident_blocks, runtime->kernel, launch.block_dim.x, launch.smem_size));
#endif
        const char* path = c.phase == MegaMhcPhase::Pre ? "prenorm" :
            c.phase == MegaMhcPhase::Finish ? "coefficient" :
            c.phase == MegaMhcPhase::FnBf16 ? "fn_bf16" :
            c.large_tsm ? "large_tsm" :
            c.decode_k_warps > 0 ? "decode" :
            c.tc01 ? "projection" : c.single ? (c.local ? "local" : "persistent") : "general";
        const char* sf_layout = mega_mhc_sf_layout(c);
        const auto tile = c.phase == MegaMhcPhase::Pre ?
            fmt::format("tokens_per_cta:1, hidden_chunk:{}", c.tc01_pre_chunk) :
            c.phase == MegaMhcPhase::Finish ?
            fmt::format("tokens_per_cta:{}, coefficients:24",
                        c.shifted ? (launch.block_dim.x >= 128 ? launch.block_dim.x / 32 : launch.block_dim.x / 16) : 1) :
            c.phase == MegaMhcPhase::FnBf16 ?
            fmt::format("elements:{}", 24 * 4 * c.hidden) :
            fmt::format("ThreadblockShape[{}, {}, {}]", c.single ? c.tile_m : 64, c.single ? 24 : 32, c.compact_k ? 32 : 64);
        const std::string out_desc =
            std::string(c.store_bf16 ? "bf16" : "") +
            (c.store_fp8 ? (c.store_bf16 ? "+fp8" : "fp8") : "") +
            (c.store_fp4 ? ((c.store_bf16 || c.store_fp8) ? "+fp4" : "fp4") : "") +
            (c.store_int8 ? (c.store_bf16 ? "+int8" : "int8") : "");
        printf("[MegaMhc] kernel:%s path:%s mode:%s hidden:%d sinkhorn_iters:%d\n"
               "problem:[%d, 24, %d]\n"
               "%s, num_splits:%d, task_splits:%d\n"
               "grid:[%u,%u,%u], BlockSize:%u, num_sms:%d, cooperative:%d\n"
               "output:%s sf_layout:%s shared_sf_block_m:%d\n"
               "smem_size:%d, vreg:%d, stack:%d, max_active_tb_num:%d\n",
               name, path, c.shifted ? "shifted" : "normal",
               c.hidden, c.iterations, args.kernel_args.tokens, 4 * c.hidden,
               tile.c_str(), c.splits, c.single ? c.task_splits : 1,
               launch.grid_dim.x, launch.grid_dim.y, launch.grid_dim.z, launch.block_dim.x, num_sms, args.cooperative,
               out_desc.c_str(), sf_layout, c.shared_sf_block_m,
               shared_bytes + launch.smem_size, registers, stack_bytes, resident_blocks);
    }
    return {runtime, args};
}

static std::mutex mega_mhc_submit_mutex;

// Monotonic 64-bit phase counters advance by S per launch with no exit reset.
// Each stream preallocates a 2D counter pool indexed by split count S so graph
// captures for any batch size / split count reuse disjoint zeroed slices without
// requiring per-split warmup or aliasing different monotonic strides.
static bool use_phase_barrier(const MegaMhcConfig& c) {
    if (c.tc01 || c.phase != MegaMhcPhase::Main) return false;
    if (c.large_tsm || c.decode_k_warps > 0) return true;
    return c.single && c.shifted && c.local && c.stream_chunk == 0 &&
           (c.tile_m == 32 || (c.tile_m == 64 && c.compact_k)) &&
           c.task_splits == 1 && c.splits >= 24 && !c.fn_bf16;
}

// A captured graph retains the allocation used during capture. Calls and graph
// replays sharing a capture stream must remain serialized on that stream.
static int* mega_mhc_counters(int64_t count, int64_t base_reserve, int64_t phase_splits,
                              const torch::TensorOptions& options) {
    const auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int64_t kMaxPhaseSplits = 256;
    constexpr int64_t kDefaultCap = 128;
    static std::unordered_map<c10::cuda::CUDAStream, std::vector<torch::Tensor>> counters;
    static std::unordered_map<c10::cuda::CUDAStream, std::vector<torch::Tensor>> phase_pools;

    const bool capturing = c10::cuda::currentStreamCaptureStatusMayInitCtx() != c10::cuda::CaptureStatus::None;
    if (!capturing) {
        auto& pool = phase_pools[stream];
        const int64_t need_phase = phase_splits > 0 ? std::max(count, kDefaultCap) : kDefaultCap;
        if (pool.empty() || pool.back().size(1) < need_phase) {
            const int64_t cap = pool.empty() ? need_phase : std::max(need_phase, 2 * pool.back().size(1));
            pool.push_back(torch::zeros({kMaxPhaseSplits, cap}, options.dtype(torch::kInt64)));
        }
        auto& base_bufs = counters[stream];
        const int64_t need_base = std::max(std::max(phase_splits == 0 ? count : int64_t(0), base_reserve), kDefaultCap);
        if (base_bufs.empty() || base_bufs.back().numel() < need_base) {
            const int64_t cap = base_bufs.empty() ? need_base : std::max(need_base, 2 * base_bufs.back().numel());
            base_bufs.push_back(torch::zeros({cap}, options.dtype(torch::kInt)));
        }
    }

    if (!count) return nullptr;
    if (phase_splits == 0) {
        auto& buffers = counters[stream];
        DG_HOST_ASSERT(!buffers.empty() && buffers.back().numel() >= count and
                       "Warm up Mega-mHC on the capture stream with sufficient workspace capacity before capture");
        return buffers.back().data_ptr<int>();
    }
    DG_HOST_ASSERT(phase_splits >= 1 && phase_splits <= kMaxPhaseSplits);
    auto& pool = phase_pools[stream];
    DG_HOST_ASSERT(!pool.empty() && pool.back().size(1) >= count and
                   "Warm up Mega-mHC on the capture stream with sufficient workspace capacity before capture");
    const auto& buf = pool.back();
    return reinterpret_cast<int*>(buf.data_ptr<int64_t>() + (phase_splits - 1) * buf.size(1));
}

static void run_mega_mhc(const MegaMhcPlan& plan, mhc::Args kernel_args,
                         const torch::TensorOptions& options) {
    std::lock_guard<std::mutex> lock(mega_mhc_submit_mutex);
    const auto* prop = at::cuda::getCurrentDeviceProperties();
    const bool cooperative_supported = mega_mhc_cooperative_supported(prop);
    MegaMhcPlan active_plan = plan;
    const int num_sms = active_plan.num_sms;
    std::array<PreparedMegaMhc, 3> kernels;
    int num_kernels = 0;
    MegaMhcConfig final_cfg = active_plan.config;
    if (!active_plan.config.tc01) {
        PPU0010_MegaMhcRuntime::Args main_args{active_plan.config, active_plan.launch_args, kernel_args};
        auto main_k = prepare_mega_mhc(main_args, num_sms, prop->multiProcessorCount,
                                       cooperative_supported);
        // Host-side !cooperativeLaunch is already filtered out before JIT in select_mega_mhc_plan();
        // keep this post-compile residency safety net so cross-CTA barriers can never deadlock if a
        // compiled kernel fails to reach the required cooperative CTA residency.
        if (active_plan.config.large_tsm && !main_k.args.cooperative) {
            const auto& c = active_plan.config;
            active_plan = select_mega_mhc_plan(
                kernel_args.tokens, c.hidden, c.iterations, num_sms, 0, false,
                c.store_bf16, c.store_fp8, c.shared_sf_block_m, c.per_token_fp8,
                prop->multiProcessorCount, c.shifted, c.store_fp4, c.store_int8,
                /*allow_large_tsm=*/false);
            main_args = {active_plan.config, active_plan.launch_args, kernel_args};
            main_k = prepare_mega_mhc(main_args, num_sms, prop->multiProcessorCount,
                                      cooperative_supported);
        }
        final_cfg = main_k.args.config;
        if (active_plan.config.local && !final_cfg.local) {
            const int t = kernel_args.tokens;
            active_plan.num_counters = ceil_div<int64_t>(t, final_cfg.tile_m) + 4;
            active_plan.num_partials =
                ceil_div<int64_t>(t, kMegaMhcGeneralTileM) * final_cfg.splits * kMegaMhcGeneralTileM * 26 +
                (align<int64_t>(t, final_cfg.tile_m) - t) * 5 * final_cfg.hidden / 2;
        }
        const bool need_fn_kernel = final_cfg.fn_bf16 && !(final_cfg.large_tsm && final_cfg.large_tsm_fuse_fn);
        if (need_fn_kernel) {
            auto fn_args = main_k.args;
            fn_args.config.phase = MegaMhcPhase::FnBf16;
            fn_args.launch_args = {dim3(final_cfg.hidden == 5120 ? 240 : num_sms * 4), dim3(256), 0};
            fn_args.cooperative = false;
            kernels[num_kernels++] = prepare_mega_mhc(fn_args, num_sms, prop->multiProcessorCount, false);
        }
        kernels[num_kernels++] = std::move(main_k);
        if (!final_cfg.large_tsm && final_cfg.fn_bf16 && final_cfg.single && final_cfg.shifted &&
            !final_cfg.local && final_cfg.stream_chunk == 0) {
            auto fin_args = main_args;
            fin_args.config = final_cfg;
            fin_args.config.phase = MegaMhcPhase::Finish;
            fin_args.launch_args = active_plan.finish_launch;
            fin_args.cooperative = false;
            kernels[num_kernels++] = prepare_mega_mhc(fin_args, num_sms, prop->multiProcessorCount, false);
        }
    } else {
        PPU0010_MegaMhcRuntime::Args tc_args{active_plan.config, active_plan.launch_args, kernel_args};
        tc_args.config.phase = MegaMhcPhase::Pre;
        tc_args.launch_args = active_plan.pre_launch;
        kernels[num_kernels++] = prepare_mega_mhc(tc_args, num_sms, prop->multiProcessorCount, false);
        tc_args.config.phase = MegaMhcPhase::Main;
        tc_args.launch_args = active_plan.launch_args;
        kernels[num_kernels++] = prepare_mega_mhc(tc_args, num_sms, prop->multiProcessorCount, false);
        tc_args.config.phase = MegaMhcPhase::Finish;
        tc_args.launch_args = active_plan.finish_launch;
        kernels[num_kernels++] = prepare_mega_mhc(tc_args, num_sms, prop->multiProcessorCount, false);
    }

    const bool is_large_tsm = final_cfg.large_tsm;
    const bool is_prefill_split = !is_large_tsm && final_cfg.fn_bf16 && final_cfg.single &&
                                  final_cfg.shifted && !final_cfg.local && final_cfg.stream_chunk == 0;
    const int64_t partial_bytes = align<int64_t>(active_plan.num_partials * sizeof(float), 128);
    const int64_t output_bytes = (!kernel_args.y && !final_cfg.tc01 && !is_large_tsm) ?
        align<int64_t>(int64_t(kernel_args.tokens) * final_cfg.hidden * sizeof(__ppu_bfloat16), 128) : 0;
    const int64_t fn_bf16_offset = align<int64_t>(partial_bytes + output_bytes, 128);
    const int64_t fn_bf16_bytes = final_cfg.fn_bf16 ?
        2 * int64_t(24) * 4 * final_cfg.hidden * sizeof(__ppu_bfloat16) : 0;
    const int64_t weight_scaled_offset = align<int64_t>(fn_bf16_offset + fn_bf16_bytes, 128);
    const int64_t weight_scaled_bytes = (is_prefill_split || is_large_tsm) ?
        int64_t(final_cfg.hidden) * sizeof(float) : 0;
    const int64_t total_scratch_bytes = weight_scaled_bytes
        ? (weight_scaled_offset + weight_scaled_bytes)
        : (fn_bf16_bytes ? fn_bf16_offset + fn_bf16_bytes : partial_bytes + output_bytes);
    const auto scratch = torch::empty({total_scratch_bytes}, options.dtype(torch::kByte));
    kernel_args.partials = static_cast<float*>(scratch.data_ptr());
    if (output_bytes)
        kernel_args.y = reinterpret_cast<__ppu_bfloat16*>(static_cast<uint8_t*>(scratch.data_ptr()) + partial_bytes);
    kernel_args.weight_scaled = weight_scaled_bytes
        ? reinterpret_cast<float*>(static_cast<uint8_t*>(scratch.data_ptr()) + weight_scaled_offset)
        : nullptr;
    kernel_args.fn_bf16 = final_cfg.fn_bf16
        ? reinterpret_cast<__ppu_bfloat16*>(static_cast<uint8_t*>(scratch.data_ptr()) + fn_bf16_offset)
        : nullptr;
    if (!final_cfg.tc01) {
        const int64_t base_reserve = ceil_div<int64_t>(kernel_args.tokens, 32) + 4;
        const int64_t phase_splits = use_phase_barrier(final_cfg)
            ? int64_t(final_cfg.splits) : 0LL;
        kernel_args.counters = mega_mhc_counters(
            active_plan.num_counters, base_reserve, phase_splits, options);
        if (is_large_tsm && final_cfg.large_tsm_fuse_fn) {
            const int64_t fuse_ng = (final_cfg.large_tsm_sched == 1)
                ? int64_t(final_cfg.large_tsm_sms)
                : ceil_div<int64_t>(kernel_args.tokens, final_cfg.tile_m);
            kernel_args.split_counters = mega_mhc_counters(
                80 + final_cfg.splits, 0, fuse_ng, options);
        }
    } else {
        kernel_args.counters = mega_mhc_counters(
            active_plan.num_counters, active_plan.num_counters, 0LL, options);
    }
    kernel_args.stagger_cycles = active_plan.stagger_cycles;
    for (int i = 0; i < num_kernels; ++i)
        kernels[i].args.kernel_args = kernel_args;

    DgProfParam dg_prof_params;
    if (deep_gemm::profiling_enabled()) {
        const auto& c = final_cfg;
        dg_prof_params.set_mega_mhc_params(kernel_args.tokens, c.hidden, c.iterations, current_stream());
        dg_prof_params.add_params("mode", c.shifted ? "shifted" : "normal");
        if (kernel_args.shared_expert) dg_prof_params.add_params("shared_expert", 1);
        if (c.store_int8 || c.store_fp8 || c.store_fp4) {
            dg_prof_params.add_params("data_type", c.store_int8 ? "int8" : "fp8");
            if (c.store_fp8 || c.store_fp4)
                dg_prof_params.add_params("sf_layout", mega_mhc_sf_layout(c));
            dg_prof_params.add_params("store_bf16", static_cast<int>(c.store_bf16));
            if (c.store_fp8 && c.shared_sf_block_m > 0)
                dg_prof_params.add_params("shared_sf_block_m", c.shared_sf_block_m);
        }
        dg_prof_params.add_params("num_splits", final_cfg.splits);
        dg_prof_params.add_params("num_sms", num_sms);
    }
    auto profiling_guard = show_gemm_ut(dg_prof_params);
    for (int i = 0; i < num_kernels; ++i)
        PPU0010_MegaMhcRuntime::launch(kernels[i].runtime, kernels[i].args);
}

} // namespace deep_gemm
