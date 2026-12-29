#pragma once

#include <torch/python.h>
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "../../../jit/compiler.hpp"
#include "../../../jit/device_runtime.hpp"
#include "../../../jit/kernel_runtime.hpp"
#include "../../../utils/exception.hpp"
#include "../../../utils/format.hpp"
#include "../../../utils/layout.hpp"
#include "../../../utils/math.hpp"
#include "../../../utils/utils.hpp"
#include "../../heuristics/ppu0010/common_mqa.hpp"
#include <deep_gemm/common/profiling_interface.cuh>

namespace deep_gemm {

// Compute tile rows, independent of the physical page size.
static constexpr int kPagedMqaBlockKV = 64;

// ---------------------------------------------------------------- metadata

// Builds the `schedule_metadata` table consumed by the paged kernel. A tiny single-block kernel.
class PagedMqaLogitsMetadataRuntime final : public LaunchRuntime<PagedMqaLogitsMetadataRuntime> {
public:
    struct KernelArguments {
        uint32_t batch_size;
        uint32_t next_n;
        const uint32_t* context_lens;
        uint32_t* schedule_metadata;
    };

    struct LaunchInfo {
        int split_kv, num_sms;
        std::string kernel_name;
    };

    struct Args {
        LaunchInfo launch_info;
        LaunchArgs launch_args;
        KernelArguments kernel_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(
            R"(
#include <deep_gemm/scheduler/paged_mqa_logits_scheduler.cuh>
namespace deep_gemm {{

constexpr uint32_t SPLIT_KV = {};
constexpr uint32_t kNumSMs = {};

extern "C"
__global__ void {}(
  const uint32_t batch_size,
  const uint32_t next_n,
  const uint32_t* __restrict__ context_lens,
  uint32_t* __restrict__ schedule_metadata
) {{
  smxx_paged_mqa_logits_metadata_device<SPLIT_KV, kNumSMs>(
      batch_size, next_n, context_lens, schedule_metadata);
}}
}}
)",
            args.launch_info.split_kv, args.launch_info.num_sms, args.launch_info.kernel_name);
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        const auto& p = args.kernel_args;
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, p.batch_size, p.next_n, p.context_lens, p.schedule_metadata));
    }
};

class FP4VarlenMetadataRuntime final : public LaunchRuntime<FP4VarlenMetadataRuntime> {
public:
    static constexpr const char* kKernelName = "ppu0015_attention_paged_mqa_logits_metadata_varlen";
    static constexpr int kSharedWorkspaceRows = 1024;

    struct Args {
        LaunchArgs launch_args;
        int block_q, split_kv, workers, num_cus, singleton_cost_multiplier, shared_rows;
        uint32_t nq;
        const uint32_t* lengths;
        const uint32_t* indices;
        uint32_t* metadata;
        uint32_t* units;
        uint64_t* suffix;
        bool tune_windows;
        int compact_workers;
    };
    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/scheduler/paged_mqa_logits_scheduler.cuh>
extern "C" __global__ void {}(
    uint32_t nq, const uint32_t* lengths, const uint32_t* indices,
    uint32_t* metadata, uint32_t* units, uint64_t* suffix) {{
    deep_gemm::fp4_varlen_metadata<{}, {}, {}, {}, {}, {}, {}, {}, {}>(nq, lengths, indices,
        reinterpret_cast<deep_gemm::FP4VarlenCTAStart*>(metadata),
        units, suffix);
}}
)", kKernelName, args.block_q, args.split_kv, args.workers, args.singleton_cost_multiplier,
            args.shared_rows, args.num_cus, args.tune_windows, args.compact_workers, args.launch_args.block_dim.x);
    }
    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.nq, args.lengths,
                                            args.indices, args.metadata, args.units, args.suffix));
    }
};

class FP8VarlenMetadataRuntime final : public LaunchRuntime<FP8VarlenMetadataRuntime> {
public:
    static constexpr const char* kKernelName = "ppu0015_attention_paged_mqa_logits_metadata_varlen_fp8";

    struct Args {
        LaunchArgs launch_args;
        int block_q, split_kv, workers, singleton_workers, singleton_setup_steps, queries_per_warp, max_kv_pack;
        uint32_t nq, scratch_rows;
        const uint32_t* lengths;
        const uint32_t* indices;
        uint32_t* metadata;
        uint32_t* costs;
        uint64_t* prefix;
    };
    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/scheduler/paged_mqa_logits_scheduler.cuh>
extern "C" __global__ void {}(
    uint32_t nq, const uint32_t* lengths, const uint32_t* indices,
    uint32_t* metadata, uint32_t* costs, uint64_t* prefix) {{
    deep_gemm::fp8_varlen_metadata<{}, {}, {}, {}, {}, {}, {}, {}, {}>(nq, lengths, indices,
        reinterpret_cast<deep_gemm::FP4VarlenCTAStart*>(metadata),
        reinterpret_cast<deep_gemm::PagedMqaCostInfo*>(costs), prefix);
}}
)", kKernelName, args.block_q, args.split_kv, args.workers, args.singleton_setup_steps, args.queries_per_warp,
    args.max_kv_pack, args.launch_args.block_dim.x, args.scratch_rows, args.singleton_workers);
    }
    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.nq, args.lengths,
                                            args.indices, args.metadata, args.costs, args.prefix));
    }
};

// ---------------------------------------------------------------- paged logits

// Host-side mirror of `cutlass::gemm::kernel::PPU0010_PagedMqaLogits<...>::Arguments`.
//
// NOTES: the paged kernel takes this struct directly as its kernel argument -- unlike the non-paged
// one we deliberately do NOT wrap it in a `HostParams` block that the kernel unpacks. Constructing
// `Params` inside the kernel costs registers, and this kernel's vreg budget is already tight
// (measured 216/256): the wrapper pushed it to 232 with a 16-byte stack spill and demoted address
// arithmetic from scalar to vector registers, costing ~20% throughput.
struct PagedMqaLogitsArguments {
    const void* ptr_q;
    const void* ptr_k;
    const float* k_scales;
    const void* weights;
    uint32_t batch_size;
    uint64_t logits_stride;
    uint64_t kv_cache_stride_bytes;
    uint64_t block_table_stride;
    const uint32_t* context_lens;
    void* logits;
    const uint32_t* block_table;
    const uint32_t* schedule_meta;
    const uint32_t* indices;
};

// Host-side mirror of `PPU0015_PagedMqaLogitsFP4<...>::Arguments`: same as above plus the packed e8m0
// scale pointers for Q and K.
template <typename TableOffset>
struct PagedMqaLogitsFP4Arguments {
    const void* ptr_q;
    const uint32_t* q_sf;
    const void* ptr_k;
    const uint32_t* k_sf;
    const void* weights;
    uint32_t batch_size;
    uint64_t logits_stride;
    uint64_t kv_cache_stride_bytes;
    TableOffset block_table_stride;
    const uint32_t* context_lens;
    void* logits;
    const uint32_t* block_table;
    const uint32_t* schedule_meta;
    const uint32_t* indices;
};

// One runtime for both paged flavours; they share the full template parameter list
// (SPLIT_MBLOCK is always false for non-FP4).
template <typename ArgumentsT>
class PagedMqaLogitsRuntime final : public LaunchRuntime<PagedMqaLogitsRuntime<ArgumentsT>> {
public:
    struct LaunchInfo {
        std::string include_header, kernel_class;
        std::string element_qk, element_acc, element_logits, element_weights;
        int next_n, num_heads, head_dim;
        int page_kv, split_kv, block_kv, warp_kv, num_q_stages, num_kv_stages;
        bool split_mblock;
        std::string scale_mode;
        int smem_size, num_threads;
        std::string kernel_name;
        std::string kernel_template_args;
    };

    struct Args {
        LaunchInfo launch_info;
        LaunchArgs launch_args;
        ArgumentsT kernel_params;
    };

    static std::string generate_impl(const Args& args) {
        const auto& info = args.launch_info;
        return fmt::format(
            R"(
#include <{}>
namespace deep_gemm {{
using namespace cute;

using ElementQK = {};
using ElementAcc = {};
using ElementLogits = {};
using ElementWeights = {};
constexpr uint32_t kNextN = {};
constexpr uint32_t kNumHeads = {};
constexpr uint32_t kHeadDim = {};
constexpr uint32_t PAGE_KV = {};
constexpr uint32_t SPLIT_KV = {};
constexpr uint32_t BLOCK_KV = {};
constexpr uint32_t WARP_KV = {};
constexpr uint32_t kNumQStages = {};
constexpr uint32_t kNumKVStages = {};
constexpr bool SPLIT_MBLOCK = {};
constexpr uint32_t kScaleMode = {};

using AttnKernel = cutlass::gemm::kernel::{}<
  ElementQK, ElementAcc, ElementLogits, ElementWeights,
  kNextN, kNumHeads, kHeadDim, PAGE_KV, SPLIT_KV, BLOCK_KV, WARP_KV,
  kNumQStages, kNumKVStages, SPLIT_MBLOCK, kScaleMode{}
>;

// The host computes these instead of reading them off the kernel type, so pin them down here
static_assert(AttnKernel::SharedStorageSize == {}, "host/device shared memory size mismatch");
static_assert(AttnKernel::MaxThreadsPerBlock == {}, "host/device thread count mismatch");

extern "C"
__launch_bounds__(AttnKernel::MaxThreadsPerBlock, AttnKernel::MinBlocksPerMultiprocessor)
__global__ void {}(
  typename AttnKernel::Params params
) {{
  extern __shared__ char smem[];
  AttnKernel op;
  op(params, smem);
}}
}}
)",
            info.include_header, info.element_qk, info.element_acc, info.element_logits, info.element_weights,
            info.next_n, info.num_heads, info.head_dim, info.page_kv, info.split_kv, info.block_kv, info.warp_kv,
            info.num_q_stages, info.num_kv_stages, info.split_mblock, info.scale_mode, info.kernel_class,
            info.kernel_template_args,
            info.smem_size, info.num_threads, info.kernel_name);
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.kernel_params));
    }
};

// Debug-only readback of normalized request runs. Production dispatch and Graph
// replay consume the GPU metadata directly and never inspect its contents here.
static void add_paged_varlen_dump_params(DgProfParam& params, const uint32_t* indices,
                                       const uint32_t* context_lens, uint32_t nq) {
    // Compile-only launches do not populate scheduling metadata.
    if (is_compile_only())
        return;
    hggcStreamCaptureStatus capture = hggcStreamCaptureStatusNone;
    DG_HGGC_RUNTIME_CHECK(hggcStreamIsCapturing(current_stream(), &capture));
    if (capture != hggcStreamCaptureStatusNone)
        return;
    std::vector<uint32_t> lengths(nq), ids(nq), bases;
    DG_HGGC_RUNTIME_CHECK(hggcMemcpyAsync(ids.data(), indices, ids.size() * sizeof(uint32_t),
                                          hggcMemcpyDeviceToHost, current_stream()));
    DG_HGGC_RUNTIME_CHECK(hggcMemcpyAsync(lengths.data(), context_lens, nq * sizeof(uint32_t),
                                          hggcMemcpyDeviceToHost, current_stream()));
    DG_HGGC_RUNTIME_CHECK(hggcStreamSynchronize(current_stream()));
    uint32_t previous_id = 0;
    for (uint32_t q = 0; q < nq; ++q) {
        const uint32_t id = ids[q];
        if (q == 0 or id != previous_id) bases.push_back(lengths[q]);
        ids[q] = static_cast<uint32_t>(bases.size() - 1);
        previous_id = id;
    }
    auto render = [](const std::vector<uint32_t>& values) {
        std::string out = "[";
        for (size_t i = 0; i < values.size(); ++i) {
            if (i) out += ',';
            out += std::to_string(values[i]);
        }
        return out + "]";
    };
    params.add_params("varlen_indices", render(ids));
    params.add_params("context_lens", render(lengths));
    params.add_params("distribution", render(bases));
}

// Grouped dumps already carry per-request bases and exact per-query lengths.
// The shared legacy helper would overwrite distribution with per-query values.
static HgtxRangeGuard show_paged_varlen_ut(DgProfParam& params) {
    if (not profiling_enabled())
        return HgtxRangeGuard();
    const auto message = params.format();
    if (ProfilingInterface::instance().show_params())
        std::cout << message << std::endl;
    return HgtxRangeGuard(message);
}

// The grid has one CTA per metadata worker. Occupancy is queried only for diagnostics.
template <typename ArgumentsT>
static void launch_paged_mqa_logits(const std::string& include_header, const std::string& kernel_class,
                                    const std::string& scale_mode, const deep_gemm_mqa_common::PagedMqaConfig& config,
                                    const LaunchArgs& launch, const std::string& element_qk,
                                    const std::string& element_acc, const std::string& element_logits,
                                    const std::string& element_weights, const std::string& dtype_tag,
                                    int num_heads, int head_dim, int page_kv, int block_kv, int max_context_len,
                                    int pool_pages, int64_t block_table_cols,
                                    const std::string& kernel_name, bool is_avg,
                                    const ArgumentsT& kernel_params, bool wide_table_offset,
                                    const deep_gemm_mqa_common::PagedTile* compute_tile = nullptr, bool independent = false,
                                    bool has_kv_scale = true) {
    using Runtime = PagedMqaLogitsRuntime<ArgumentsT>;
    const bool is_fp4 = dtype_tag == "fp4";
    const auto& tile = config.tile;
    const auto& physical = compute_tile ? *compute_tile : tile;
    const bool grouped = config.grouped;
    const bool grouped_input = kernel_params.indices != nullptr;
    const int next_n = config.next_n, num_threads = launch.block_dim.x, smem_size = launch.smem_size;

    const bool grouped_fp8 = grouped and not is_fp4;
    std::string kernel_template_args;
    if (grouped_fp8)
        kernel_template_args = fmt::format(", {}, {}, {}, {}, {}, {}, {}", physical.tb_per_cu,
            deep_gemm_mqa_common::FP8PagedVarlenConfig::pipeline_epilogue(max_context_len, num_heads, config.mma_heads), tile.direct_k_scale,
            tile.stage_k / tile.min_kv_stages, wide_table_offset ? "uint64_t" : "uint32_t",
            physical.split_kv, tile.tb_per_cu / physical.tb_per_cu);
    else if (not is_fp4)
        kernel_template_args = fmt::format(", {}, {}", tile.direct_k_scale, has_kv_scale);
    else if (grouped)
        kernel_template_args = fmt::format(", {}", tile.tb_per_cu);
    if (wide_table_offset and not grouped_fp8)
        kernel_template_args += is_fp4 and not grouped ? ", false, uint64_t" : ", uint64_t";

    if (config.tune_windows || config.prefetch_max_q_span || config.compact_workers) {
        if (!wide_table_offset) kernel_template_args += ", uint32_t";
        kernel_template_args += fmt::format(", {}, {}", config.tune_windows, config.prefetch_max_q_span);
        if (config.compact_workers) kernel_template_args += fmt::format(", true, {}", config.unroll_kv);
        if (config.cache_second_q) kernel_template_args += ", true";
    }

    const auto& args = typename Runtime::Args{
        .launch_info = {include_header, kernel_class, element_qk, element_acc, element_logits, element_weights,
                        next_n, num_heads, head_dim, page_kv, tile.split_kv, block_kv, tile.warp_kv,
                        tile.stage_q, tile.stage_k, tile.split_mblock, scale_mode, smem_size, num_threads, kernel_name,
                        kernel_template_args},
        .launch_args = launch,
        .kernel_params = kernel_params,
    };

    const auto& code = Runtime::generate(args);
    const auto& runtime = compiler->build(kernel_name, code);

    char* pEnv_params = std::getenv("show_log");
    if (pEnv_params && isdigit(*pEnv_params)) {
        const int num_sms = get_num_sms(), num_blocks = launch.grid_dim.x * launch.grid_dim.y * launch.grid_dim.z;
        int blocks_per_cu = 0;
        hgOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu, runtime->kernel, num_threads, smem_size);
        int num_regs = 0, local_size = 0;
        hgFuncGetAttribute(&num_regs, HG_FUNC_ATTRIBUTE_NUM_REGS, runtime->kernel);
        hgFuncGetAttribute(&local_size, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, runtime->kernel);

        printf("[paged_mqa_logits%s:]\n", is_fp4 ? "_fp4" : "");
        printf("kNumHeads:%d, kHeadDim:%d%s, kNextN:%d, PAGE_KV:%d, SPLIT_KV:%d\n", num_heads, head_dim,
               is_fp4 ? "(packed)" : "", next_n, page_kv, physical.split_kv);
        printf("ThreadblockShape[%d, %d], WarpShape[%d, %d], kNumQStages:%d, kNumKVStages:%d\n", block_kv,
               config.block_n(), physical.warp_kv, config.mma_heads, tile.stage_q, tile.stage_k);
        printf("num_sms:%d, max_blocks_per_cu:%d, threadblock_count:%d, num_threads:%d, scheduled_blocks_per_cu:%d\n",
               num_sms, blocks_per_cu, num_blocks, num_threads, physical.tb_per_cu);
        printf("smem_size:%d, vreg:%d, stack:%d\n", smem_size, num_regs, local_size);
        printf("weights_bf16:%s\n", element_weights == "__ppu_bfloat16" ? "true" : "false");
        if (independent)
            printf("schedule:independent_q\n");
        else if (grouped)
            printf("schedule:request_grouped, block_q:%d, split_kv:%d, worker_stride:%d\n",
                   next_n, tile.split_kv, tile.tb_per_cu / physical.tb_per_cu);
        if (num_sms * physical.tb_per_cu != num_blocks) {
            printf("Warning: num_blocks(%d) differs from metadata plan: num_sms(%d) * scheduled_blocks_per_cu(%d) = %d\n",
                   num_blocks, num_sms, physical.tb_per_cu, num_sms * physical.tb_per_cu);
        }
    }

    DgProfParam dg_prof_params;
    if (deep_gemm::profiling_enabled()) {
        dg_prof_params.set_paged_mqa_logits_params(
            dtype_tag, static_cast<int>(kernel_params.batch_size), grouped ? 1 : next_n, num_heads,
            is_fp4 ? head_dim * 2 : head_dim,
            reinterpret_cast<int*>(const_cast<uint32_t*>(kernel_params.context_lens)), current_stream(), is_avg);
        dg_prof_params.add_params("page_kv", page_kv);
        if (not has_kv_scale)
            dg_prof_params.add_params("unscaled_kv", true);
        dg_prof_params.add_params("max_context_len", max_context_len);
        if (element_logits == "__ppu_bfloat16")
            dg_prof_params.add_params("logits_dtype", std::string("bf16"));
        if (element_weights == "__ppu_bfloat16")
            dg_prof_params.add_params("weights_dtype", std::string("bf16"));
        if (grouped_input) {
            dg_prof_params.add_params("is_varlen", true);
            if (is_fp4) {
                dg_prof_params.add_params("pool_pages", pool_pages);
                dg_prof_params.add_params("block_table_cols", block_table_cols);
            }
            add_paged_varlen_dump_params(dg_prof_params, kernel_params.indices,
                                         kernel_params.context_lens, kernel_params.batch_size);
        }
    }
    {
        auto profiling_guard = grouped_input ? show_paged_varlen_ut(dg_prof_params) : deep_gemm::show_gemm_ut(dg_prof_params);
        Runtime::launch(runtime, args);
    }
}

// metadata_extra = (next_n, num_heads, logical_head_dim, qk_dtype).
// M890 torch::kInt8 denotes MXFP4; 810E torch::kInt8 denotes true INT8.
static torch::Tensor paged_mqa_logits_metadata(const torch::Tensor& context_lens, int batch_size, int page_kv,
                                               int num_sms,
                                               const std::tuple<int, int, int, torch::ScalarType>& metadata_extra,
                                               const std::optional<torch::Tensor>& indices = std::nullopt) {
    DG_HOST_ASSERT(page_kv == 16 or page_kv == 32 or (page_kv > 0 and page_kv % 64 == 0));
    const auto& [next_n, num_heads, logical_head_dim, qk_dtype] = metadata_extra;
    const bool is_fp4 = get_ppu_arch() == AC_PPU0015 and qk_dtype == torch::kInt8;
    const int head_dim = is_fp4 ? logical_head_dim / 2 : logical_head_dim;
    const auto config = deep_gemm_mqa_common::get_paged_mqa_logits_metadata_config(
        next_n, page_kv, num_heads, head_dim, qk_dtype, batch_size, num_sms, is_fp4, indices.has_value());
    const auto& mqa = config.mqa;
    const bool grouped = mqa.grouped;
    if (grouped and is_fp4) {
        // Both grids share a single scan. Two packed starts fit in one int32 pair.
        const int rows = config.num_workers + 1 + mqa.compact_workers / 2;
        const int metadata_words = rows * 2;
        constexpr int SharedRows = FP4VarlenMetadataRuntime::kSharedWorkspaceRows;
        const int shared_rows = mqa.compact_workers && batch_size <= 32 ? 32 :
                                (batch_size <= SharedRows ? SharedRows : 0);
        const int suffix_offset = align(metadata_words + batch_size, 2);
        // Retain the builder workspace through graph capture with the metadata owner.
        // Only the visible two-column view is consumed by the logits kernel.
        const int storage_words = shared_rows ? metadata_words : suffix_offset + batch_size * 2;
        auto storage = torch::empty({storage_words}, context_lens.options());
        auto metadata = storage.narrow(0, 0, metadata_words).view({rows, 2});
        auto* scratch = reinterpret_cast<uint32_t*>(storage.data_ptr());
        const auto& args = FP4VarlenMetadataRuntime::Args{
            .launch_args = {dim3(1, 1, 1), dim3(config.num_threads, 1, 1), config.smem_size},
            .block_q = mqa.next_n, .split_kv = mqa.tile.split_kv, .workers = config.num_workers,
            .num_cus = num_sms,
            .singleton_cost_multiplier = deep_gemm_mqa_common::FP4PagedVarlenConfig::kSingletonCostMultiplier,
            .shared_rows = shared_rows,
            .nq = static_cast<uint32_t>(batch_size),
            .lengths = reinterpret_cast<const uint32_t*>(context_lens.data_ptr()),
            .indices = reinterpret_cast<const uint32_t*>(indices->data_ptr()),
            .metadata = reinterpret_cast<uint32_t*>(metadata.data_ptr()),
            .units = shared_rows ? nullptr : scratch + metadata_words,
            .suffix = shared_rows ? nullptr : reinterpret_cast<uint64_t*>(scratch + suffix_offset),
            .tune_windows = config.sample_windows,
            .compact_workers = mqa.compact_workers,
        };
        const auto& runtime = compiler->build(FP4VarlenMetadataRuntime::kKernelName,
                                              FP4VarlenMetadataRuntime::generate(args));
        FP4VarlenMetadataRuntime::launch(runtime, args);
        return metadata;
    }
    if (grouped) {
        const int rows = config.num_workers + mqa.singleton_workers + 1;
        const int metadata_words = rows * 2;
        const int scratch_offset = align(metadata_words, 4);
        const uint32_t scratch_rows = deep_gemm_mqa_common::get_paged_mqa_metadata_scratch_rows(
            batch_size, config.num_threads, device_runtime->get_prop()->sharedMemPerBlock);
        // Retain the builder workspace through graph capture with the metadata owner.
        // Only the visible two-column view is consumed by the logits kernel.
        // Cost records and prefixes each need two words only on the global path.
        const int storage_words = scratch_rows ? metadata_words : scratch_offset + batch_size * 4;
        auto storage = torch::empty({storage_words}, context_lens.options());
        auto metadata = storage.narrow(0, 0, metadata_words).view({rows, 2});
        auto* scratch = scratch_rows ? nullptr
            : reinterpret_cast<uint32_t*>(storage.data_ptr()) + scratch_offset;
        const auto& args = FP8VarlenMetadataRuntime::Args{
            .launch_args = {dim3(1, 1, 1), dim3(config.num_threads, 1, 1), config.smem_size},
            .block_q = mqa.next_n, .split_kv = mqa.tile.split_kv, .workers = config.num_workers,
            .singleton_workers = mqa.singleton_workers,
            .singleton_setup_steps = deep_gemm_mqa_common::FP8PagedVarlenConfig::kSingletonSetupSteps + mqa.tile.min_kv_stages - 1,
            .queries_per_warp = mqa.mma_heads / num_heads,
            .max_kv_pack = mqa.tile.stage_k / mqa.tile.min_kv_stages,
            .nq = static_cast<uint32_t>(batch_size),
            .scratch_rows = scratch_rows,
            .lengths = reinterpret_cast<const uint32_t*>(context_lens.data_ptr()),
            .indices = reinterpret_cast<const uint32_t*>(indices->data_ptr()),
            .metadata = reinterpret_cast<uint32_t*>(metadata.data_ptr()),
            .costs = scratch,
            .prefix = scratch ? reinterpret_cast<uint64_t*>(scratch + batch_size * 2) : nullptr,
        };
        const auto& runtime = compiler->build(FP8VarlenMetadataRuntime::kKernelName,
                                              FP8VarlenMetadataRuntime::generate(args));
        FP8VarlenMetadataRuntime::launch(runtime, args);
        return metadata;
    }
    auto schedule_metadata = torch::empty(
        {config.num_workers + 1, 2}, context_lens.options());

    const std::string kernel_name = "ppu0010_attention_paged_mqa_logits_metadata";
    // kNumSMs is the total block count, rather than the number of physical CUs.
    const auto& args = PagedMqaLogitsMetadataRuntime::Args{
        .launch_info = {mqa.tile.split_kv, config.num_workers, kernel_name},
        .launch_args = {dim3(1, 1, 1), dim3(config.num_threads, 1, 1), config.smem_size},
        .kernel_args = {static_cast<uint32_t>(batch_size), static_cast<uint32_t>(next_n),
                        reinterpret_cast<const uint32_t*>(context_lens.data_ptr()),
                        reinterpret_cast<uint32_t*>(schedule_metadata.data_ptr())},
    };
    const auto& code = PagedMqaLogitsMetadataRuntime::generate(args);
    const auto& runtime = compiler->build(kernel_name, code);
    PagedMqaLogitsMetadataRuntime::launch(runtime, args);

    return schedule_metadata;
}

// Host entry for the paged MQA logits kernels. Recovers the value / scale views out of the fused KV
// cache, picks the tile config, allocates the padded logits buffer and launches.
//
// NOTES: shapes and dtypes have already been validated by `apis/attention.hpp`; the scalars are
// passed in so they are not re-extracted here.
static torch::Tensor paged_mqa_logits(const torch::Tensor& q, const torch::Tensor& fused_kv_cache,
                                      const torch::Tensor& weights, const torch::Tensor& context_lens,
                                      const torch::Tensor& block_table, const torch::Tensor& schedule_meta,
                                      int batch_size, int next_n, int num_heads, int head_dim, int num_kv_blocks,
                                      int page_kv, int schedule_meta_size, int max_context_len,
                                      torch::ScalarType logits_dtype, bool is_avg, const std::optional<torch::Tensor>& q_sf,
                                      const std::optional<torch::Tensor>& indices) {
    const bool is_fp4 = q_sf.has_value();
    const auto& qk_dtype = q.scalar_type();
    const int64_t kv_cache_stride_bytes = fused_kv_cache.stride(0);
    const int64_t block_table_stride = block_table.stride(0);

    // Plain E4M3 pages contain only K. Byte-packed pages append per-token scales.
    auto k = fused_kv_cache.as_strided({num_kv_blocks, page_kv, head_dim}, {kv_cache_stride_bytes, head_dim, 1});
    const bool has_kv_scale = fused_kv_cache.scalar_type() != torch::kFloat8_e4m3fn;
    torch::Tensor k_scales;
    if (has_kv_scale) {
        if (not is_fp4)
            k = k.view(qk_dtype);
        k_scales = fused_kv_cache
                       .as_strided({num_kv_blocks, page_kv * 4LL}, {kv_cache_stride_bytes, 1},
                                   fused_kv_cache.storage_offset() + static_cast<int64_t>(page_kv) * head_dim)
                       .view(is_fp4 ? torch::kInt32 : torch::kFloat32);
    }

    const bool is_int8_avg = is_avg and not is_fp4 and qk_dtype == torch::kInt8;
    // Grouped dispatch follows indices, never the opaque metadata shape.
    const auto config = deep_gemm_mqa_common::get_paged_mqa_config(
        next_n, page_kv, num_heads, head_dim, qk_dtype, is_fp4, indices.has_value(), batch_size, get_num_sms(),
        num_kv_blocks, block_table.numel(), max_context_len);
    const bool grouped = config.grouped;
    const auto& tile = config.tile;
    const int primary_rows = config.primary_workers + 1;
    if (grouped) {
        TORCH_CHECK(schedule_meta_size == primary_rows + config.singleton_workers + config.compact_workers / 2,
                    is_fp4 ? "request indices require grouped MXFP4 metadata generated with the same indices and current num_sms"
                           : "request indices require grouped FP8 metadata generated with the same indices and current num_sms");
    } else if (is_fp4) {
        TORCH_CHECK(schedule_meta_size == get_num_sms() * tile.tb_per_cu + 1,
                    "FP4 paged logits require matching metadata_extra=(next_n, H, 128, torch.int8) on M890 "
                    "and the current num_sms");
    }
    if (not is_fp4)
        TORCH_CHECK(not tile.split_mblock, "SPLIT_MBLOCK is only supported for FP4 paged kernel");

    const int logits_stride_alignment = deep_gemm_mqa_common::get_logits_stride_alignment(logits_dtype);
    DG_HOST_ASSERT(logits_stride_alignment % tile.split_kv == 0);
    const int aligned_max_context_len = align(max_context_len, logits_stride_alignment);
    auto logits = torch::empty({batch_size * next_n, aligned_max_context_len},
                               torch::TensorOptions().dtype(logits_dtype).device(q.device()));

    // INT8 AVG uses the weights slot for Q scales; FP8/FP4 AVG needs no weights.
    const void* weights_ptr = is_avg and not is_int8_avg ? nullptr : weights.data_ptr();
    const std::string scale_mode = is_int8_avg ? "deep_gemm::kScaleModeQHead" : is_avg ? "deep_gemm::kScaleModeUnity" : "deep_gemm::kScaleModeWeights";

    const bool weights_bf16 = logits_dtype == torch::kBFloat16 and weights.scalar_type() == torch::kBFloat16;
    const std::string element_weights = weights_bf16 ? "__ppu_bfloat16" : "float";
    const std::string element_logits = logits_dtype == torch::kFloat32 ? "float" : "__ppu_bfloat16";

    // NOTES: `dtype_tag` names the kernel because the C++ JIT uses it as the `extern "C"` symbol
    // name, and the `cutlass::` qualifier in `element_qk` is not a valid identifier
    std::string element_qk, element_acc, dtype_tag;
    if (is_fp4) {
        element_qk = "uint8_t", element_acc = "float", dtype_tag = "fp4";
    } else if (qk_dtype == torch::kFloat8_e4m3fn) {
        element_qk = "cutlass::float_e4m3_t", element_acc = "float", dtype_tag = "fp8";
    } else {
        element_qk = "int8_t", element_acc = "int32_t", dtype_tag = "int8";
    }

    const auto compute_config = deep_gemm_mqa_common::get_paged_mqa_compute_config(
        config, page_kv, num_heads, head_dim, qk_dtype, is_fp4, max_context_len, batch_size, get_num_sms());
    const bool independent = grouped && !compute_config.grouped;
    const auto math_tile = deep_gemm_mqa_common::get_paged_mqa_compute_tile(
        compute_config, head_dim, max_context_len, static_cast<int>(weights.element_size()), is_fp4, batch_size, get_num_sms());
    const int smem_size = deep_gemm_mqa_common::get_paged_smem_config(
        math_tile, compute_config.block_n(), num_heads, head_dim, static_cast<int>(q.element_size()), static_cast<int>(weights.element_size()),
        is_fp4, grouped);
    const int num_threads = deep_gemm_mqa_common::get_paged_num_threads(compute_config.query_tiles, math_tile.split_kv, math_tile.warp_kv);
    const bool compact = config.compact_workers && tile.stage_q == 1;
    const int workers = !grouped ? schedule_meta_size - 1 : compact ? config.compact_workers : config.primary_workers;
    const int worker_stride = grouped and not is_fp4 and not independent ? tile.tb_per_cu / math_tile.tb_per_cu : 1;
    DG_HOST_ASSERT(independent || tile.tb_per_cu % math_tile.tb_per_cu == 0);
    const LaunchArgs launch{independent ? dim3(get_num_sms(), math_tile.tb_per_cu)
                                       : dim3(workers / worker_stride),
                            dim3(num_threads), smem_size};
    const auto kernel_name = fmt::format("{}_attention_paged_mqa_logits_{}{}",
        dtype_tag == "int8" ? "ppu0010" : "ppu0015", dtype_tag, is_avg ? "_avg" : "");

    const auto* context_lens_ptr = reinterpret_cast<const uint32_t*>(context_lens.data_ptr());
    const auto* block_table_ptr = reinterpret_cast<const uint32_t*>(block_table.data_ptr());
    const auto* schedule_meta_ptr = reinterpret_cast<const uint32_t*>(schedule_meta.data_ptr());
    if (compact) schedule_meta_ptr += 2 * primary_rows;

    // Row offsets count int32 page IDs. Check the last row without overflowing the product.
    const bool wide_table_offset = batch_size > 1 and
        block_table_stride > std::numeric_limits<uint32_t>::max() / (batch_size - 1);
    const auto* group_ids = grouped ? reinterpret_cast<const uint32_t*>(indices->data_ptr()) : nullptr;
    if (is_fp4) {
        auto launch_fp4 = [&](auto table_stride) {
            auto args = PagedMqaLogitsFP4Arguments<decltype(table_stride)>{q.data_ptr(), reinterpret_cast<const uint32_t*>(q_sf->data_ptr()),
                k.data_ptr(), reinterpret_cast<const uint32_t*>(k_scales.data_ptr()), weights_ptr,
                static_cast<uint32_t>(batch_size), static_cast<uint64_t>(aligned_max_context_len),
                static_cast<uint64_t>(kv_cache_stride_bytes), table_stride,
                context_lens_ptr, logits.data_ptr(), block_table_ptr, schedule_meta_ptr, group_ids};
            launch_paged_mqa_logits(
                "deep_gemm/impls/ppu0015_fp4_paged_mqa_logits.cuh", grouped ? "PPU0015_GroupedPagedMqaLogitsFP4" : "PPU0015_PagedMqaLogitsFP4",
                scale_mode, config, launch, element_qk, element_acc, element_logits, element_weights, dtype_tag,
                num_heads, head_dim, page_kv, grouped ? deep_gemm_mqa_common::FP4PagedVarlenConfig::kBlockKV : kPagedMqaBlockKV,
                max_context_len, num_kv_blocks, block_table.size(1),
                grouped ? kernel_name + "_grouped" : kernel_name, is_avg, args, wide_table_offset);
        };
        if (wide_table_offset)
            launch_fp4(static_cast<uint64_t>(block_table_stride));
        else
            launch_fp4(static_cast<uint32_t>(block_table_stride));
    } else {
        PagedMqaLogitsArguments args{
            q.data_ptr(), k.data_ptr(), k_scales.defined() ? k_scales.data_ptr<float>() : nullptr, weights_ptr,
            static_cast<uint32_t>(batch_size), static_cast<uint64_t>(aligned_max_context_len),
            static_cast<uint64_t>(kv_cache_stride_bytes), static_cast<uint64_t>(block_table_stride),
            context_lens_ptr, logits.data_ptr(), block_table_ptr, schedule_meta_ptr, group_ids};
        launch_paged_mqa_logits(
            "deep_gemm/impls/ppu0010_paged_mqa_logits.cuh",
            independent ? "PPU0015_IndependentPagedMqaLogitsFP8" : grouped ? "PPU0015_GroupedPagedMqaLogitsFP8" : "PPU0010_PagedMqaLogits",
            scale_mode, compute_config, launch, element_qk, element_acc, element_logits,
            element_weights, dtype_tag, num_heads, head_dim, page_kv,
            independent ? deep_gemm_mqa_common::get_paged_mqa_block_kv(math_tile, page_kv, kPagedMqaBlockKV) : kPagedMqaBlockKV,
            max_context_len, num_kv_blocks, block_table.size(1),
            grouped ? kernel_name + "_grouped" : kernel_name, is_avg,
            args, wide_table_offset, &math_tile, independent, has_kv_scale);
        // Both launches read the same GPU-built schedule. Only one has work,
        // even when a graph replay changes the request grouping.
        if (config.singleton_workers && !independent) {
            const auto single = deep_gemm_mqa_common::get_paged_mqa_config(
                1, page_kv, num_heads, head_dim, qk_dtype, false, false, batch_size, get_num_sms());
            const int smem = deep_gemm_mqa_common::get_paged_smem_config(
                single.tile, single.block_n(), num_heads, head_dim, q.element_size(), weights.element_size(), false);
            const int threads = deep_gemm_mqa_common::get_paged_num_threads(1, single.tile.split_kv, single.tile.warp_kv);
            args.schedule_meta += 2 * workers;
            launch_paged_mqa_logits(
                "deep_gemm/impls/ppu0010_paged_mqa_logits.cuh", "PPU0010_PagedMqaLogits",
                scale_mode, single, LaunchArgs{dim3(config.singleton_workers), dim3(threads), smem},
                element_qk, element_acc, element_logits, element_weights, dtype_tag, num_heads, head_dim, page_kv,
                kPagedMqaBlockKV, max_context_len,
                num_kv_blocks, block_table.size(1), kernel_name, is_avg, args, wide_table_offset);
        }
    }

    // NOTES: the kernel writes into the padded buffer, the caller only sees the valid window
    return logits.slice(1, 0, max_context_len);
}

} // namespace deep_gemm
