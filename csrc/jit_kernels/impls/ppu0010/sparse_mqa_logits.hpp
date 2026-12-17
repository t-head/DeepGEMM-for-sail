#pragma once

#include <cctype>
#include <cstdint>
#include <limits>
#include <unordered_map>

#include <torch/extension.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAStream.h>

#include <deep_gemm/common/profiling_interface.cuh>
#include <deep_gemm/impls/sparse_mqa_logits_layout.cuh>

#include "../../../jit/compiler.hpp"
#include "../../../jit/device_runtime.hpp"
#include "../../../jit/kernel_runtime.hpp"
#include "../../heuristics/ppu0010/common_mqa.hpp"
#include "../../../utils/exception.hpp"
#include "../../../utils/format.hpp"
#include "../../../utils/math.hpp"
#include "../../../utils/utils.hpp"

namespace deep_gemm {

// Host launchers for sparse MQA logits and metadata generation.
// Layout structs/constants live in the shared device+host header
// `deep_gemm/impls/sparse_mqa_logits_layout.cuh`.
//
// MXFP4 and INT8, each with contiguous and paged KV storage.
namespace sparse_mqa_logits {

// Schedule table columns: one slot per CTA in the sparse main-kernel grid.
// Select by architecture because packed FP4 and true INT8 both use torch.int8.
inline int get_num_sparse_slots() {
    const auto [arch_major, arch_minor] = device_runtime->get_arch_pair();
    const uint32_t slots_per_cu = arch_major == 8 and arch_minor == 0
        ? kNumTbPerCuPPU0010 : kNumTbPerCuPPU0015;
    return get_num_sms() * slots_per_cu;
}

// Keep the #341 paged Q2 specialization off the P64, unpaged, and >=512-row
// paths. Retain #304's two-stage B8 plan (32 Verify rows) as well.
inline bool use_paged_sparse_fp4_q2_p128(const bool is_paged, const uint32_t page_kv,
                                       const uint32_t sparse_block_kv, const uint32_t num_max_sparse_blocks,
                                       const uint32_t rows) {
    if (!is_paged || page_kv != 128 || sparse_block_kv != 8 || num_max_sparse_blocks != 2048 ||
        rows < 64 || rows >= 512)
        return false;
    const auto [arch_major, arch_minor] = device_runtime->get_arch_pair();
    return arch_major == 8 && arch_minor == 9 && get_num_sms() == 39;
}

static uint32_t get_sparse_split_kv(const at::ScalarType& qk_dtype) {
    // Packed MXFP4 and INT8 both use int8 storage and the same 128-token split.
    DG_HOST_ASSERT(qk_dtype == torch::kInt8);
    return kSplitKV;
}

// With a reduced grid, the original merge and gather are faster for
// P128 decode batches that fit in one warp. Select both plans together.
static bool use_tuned_block8(uint32_t rows, uint32_t page_kv, uint32_t block_kv) {
    if (block_kv != 8 || !is_ppu1v5_device())
        return false;
    const auto prop = device_runtime->get_prop();
    return page_kv != 128 || rows > static_cast<uint32_t>(prop->warpSize) ||
           get_num_sms() == prop->multiProcessorCount;
}

// Both producers and consumers see the same shape, including graph
// replay into larger metadata buffers. Never dispatch on buffer capacity.
static bool use_independent_rows(uint32_t rows, uint32_t blocks, uint32_t block_kv,
                                 uint32_t page_kv, uint32_t slots) {
    return page_kv == 128 && rows >= kBlockQ * slots && blocks % (kSplitKV / kBlockQ / block_kv) == 0;
}

// Worst-case metadata buffer size. Each Q block (kBlockQ = 2 tokens) merges at most
// kBlockQ * num_max_sparse_blocks KV blocks, each split holds split_kv / sparse_block_kv of them;
// the schedule table is padded to a whole number of waves. Paged bounds splits per Q token
// instead (one token can own up to num_max_sparse_blocks blocks → cap/split splits).
static int64_t get_num_sparse_metadata_bytes(const int num_q_tokens, const int num_max_sparse_blocks,
                                             const int sparse_block_kv, const int num_slots,
                                             const bool is_paged = false) {
    DG_HOST_ASSERT(num_max_sparse_blocks > 0 and num_max_sparse_blocks % 4 == 0 and num_max_sparse_blocks <= 4096);
    DG_HOST_ASSERT(sparse_block_kv == 8 or sparse_block_kv == 16);
    const int64_t num_kv_blocks_per_split = kSplitKV / sparse_block_kv;
    const int64_t num_kv_split_bytes = sizeof(KVSplitHeader) + num_kv_blocks_per_split * sizeof(KVBlockInfo);
    const int64_t num_max_kv_splits = is_paged ?
        static_cast<int64_t>(num_q_tokens) * ceil_div<int64_t>(num_max_sparse_blocks, num_kv_blocks_per_split) :
        ceil_div<int64_t>(num_q_tokens, kBlockQ) *
            ceil_div<int64_t>(kBlockQ * static_cast<int64_t>(num_max_sparse_blocks), num_kv_blocks_per_split);
    DG_HOST_ASSERT(num_max_kv_splits <= std::numeric_limits<uint32_t>::max());
    const int64_t num_max_schedule_entries = align<int64_t>(num_max_kv_splits, num_slots);
    return static_cast<int64_t>(sizeof(MetadataHeader)) + num_max_kv_splits * num_kv_split_bytes +
           num_max_schedule_entries * sizeof(ScheduleEntry);
}

// ---------------------------------------------------------------- metadata kernel

class SparseMqaLogitsMetadataRuntime final : public LaunchRuntime<SparseMqaLogitsMetadataRuntime> {
public:
    struct KernelArguments {
        uint32_t num_q_tokens, num_kv_tokens;
        const uint32_t* cu_seq_len_k_start;
        const uint32_t* cu_seq_len_k_end;
        const uint32_t* context_lens;
        const uint32_t* block_table;
        uint32_t block_table_width, block_table_stride;
        const uint32_t* indices;
        const uint32_t* sparse_kv_block_indices;
        uint32_t num_max_sparse_blocks;
        uint8_t* metadata;
        uint8_t* workspace;
    };

    struct LaunchInfo {
        int num_max_blocks_cap, num_slots, sparse_block_kv, num_threads, smem_size;
        bool use_unaligned_ks, is_paged, independent, tuned;
        uint32_t page_kv;
        std::string kernel_name;
        bool paged_q2_p128;
    };

    struct Args {
        LaunchInfo launch_info;
        LaunchArgs launch_args;
        KernelArguments kernel_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(
            R"(
#include <deep_gemm/scheduler/sparse_mqa_logits_metadata.cuh>
#include <deep_gemm/scheduler/sparse_mqa_logits_q2_p128_metadata.cuh>
namespace deep_gemm {{

constexpr uint32_t kNumThreads = {};
constexpr uint32_t kNumMaxBlocksCap = {};
constexpr uint32_t kNumSlots = {};
constexpr uint32_t kSparseBlockKV = {};
constexpr bool kUseUnalignedKs = {};
constexpr bool kIsPaged = {};
constexpr uint32_t kPageKV = {};
constexpr bool kIndependent = {};
constexpr bool kTuned = {};
constexpr bool kScatter = {};

extern "C"
__global__ void {}(
  const uint32_t num_q_tokens, const uint32_t num_kv_tokens,
  const uint32_t* __restrict__ cu_seq_len_k_start, const uint32_t* __restrict__ cu_seq_len_k_end,
  const uint32_t* __restrict__ context_lens, const uint32_t* __restrict__ block_table,
  const uint32_t block_table_width, const uint32_t block_table_stride, const uint32_t* __restrict__ indices,
  const uint32_t* __restrict__ sparse_kv_block_indices, const uint32_t num_max_sparse_blocks,
  uint8_t* __restrict__ metadata, uint8_t* __restrict__ workspace) {{
  sparse_mqa_logits::{}sparse_mqa_logits_metadata_device<
      kNumThreads, kNumMaxBlocksCap, kNumSlots, kSparseBlockKV, kUseUnalignedKs, kIsPaged, kPageKV, kIndependent, kTuned{}>(
      num_q_tokens, num_kv_tokens, cu_seq_len_k_start, cu_seq_len_k_end, context_lens, block_table,
      block_table_width, block_table_stride, indices, sparse_kv_block_indices, num_max_sparse_blocks, metadata, workspace);
}}
}}
)",
            args.launch_info.num_threads, args.launch_info.num_max_blocks_cap, args.launch_info.num_slots,
            args.launch_info.sparse_block_kv, args.launch_info.use_unaligned_ks ? "true" : "false",
            args.launch_info.is_paged ? "true" : "false", args.launch_info.page_kv,
            args.launch_info.independent ? "true" : "false", args.launch_info.tuned ? "true" : "false",
            !args.launch_info.is_paged && args.kernel_args.num_q_tokens >= kBlockQ * args.launch_info.num_slots,
            args.launch_info.kernel_name, args.launch_info.paged_q2_p128 ? "paged_q2::" : "",
            args.launch_info.paged_q2_p128 ? "" : ", kScatter");
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config,
            args.kernel_args.num_q_tokens, args.kernel_args.num_kv_tokens,
            args.kernel_args.cu_seq_len_k_start, args.kernel_args.cu_seq_len_k_end,
            args.kernel_args.context_lens, args.kernel_args.block_table,
            args.kernel_args.block_table_width, args.kernel_args.block_table_stride, args.kernel_args.indices,
            args.kernel_args.sparse_kv_block_indices, args.kernel_args.num_max_sparse_blocks,
            args.kernel_args.metadata, args.kernel_args.workspace));
    }
};

// Captured kernels retain the workspace address. Match upstream's fixed-capacity, per-stream
// cache so a larger eager call cannot free storage still referenced by a graph. Counters are
// reset by the metadata kernel; one-time zeroing must happen during warmup, outside capture.
static torch::Tensor& get_sparse_workspace(const torch::TensorOptions& options, const int num_q_tokens) {
    constexpr int kNumMaxQTokens = 1 << 20;
    constexpr int64_t kNumWorkspaceBytes = sizeof(WorkspaceState) +
        static_cast<int64_t>(kNumMaxQTokens) * sizeof(QBlockInfo);
    DG_HOST_ASSERT(num_q_tokens > 0 and num_q_tokens <= kNumMaxQTokens);
    const auto stream = at::cuda::getCurrentCUDAStream();
    DG_HOST_ASSERT(options.device() == stream.device());
    static std::unordered_map<c10::cuda::CUDAStream, torch::Tensor> workspaces;
    auto& workspace = workspaces[stream];
    if (not workspace.defined()) {
        DG_HOST_ASSERT(c10::cuda::currentStreamCaptureStatusMayInitCtx() == c10::cuda::CaptureStatus::None and
                       "Warm up sparse MQA metadata on this device/stream before graph capture");
        workspace = torch::zeros({kNumWorkspaceBytes}, options.dtype(torch::kUInt8));
    }
    return workspace;
}

static void launch_sparse_mqa_logits_metadata(const torch::Tensor& metadata, torch::Tensor& workspace,
                                              const uint32_t num_q_tokens, const uint32_t num_kv_tokens,
                                              const uint32_t num_max_sparse_blocks, const uint32_t sparse_block_kv,
                                              const uint32_t* cu_seq_len_k_start_ptr,
                                              const uint32_t* cu_seq_len_k_end_ptr,
                                              const uint32_t* sparse_kv_block_indices_ptr,
                                              const bool use_unaligned_ks,
                                              const bool is_paged = false, const uint32_t page_kv = 0,
                                              const uint32_t* context_lens_ptr = nullptr,
                                              const uint32_t* block_table_ptr = nullptr,
                                              const uint32_t block_table_width = 0,
                                              const uint32_t block_table_stride = 0,
                                              const uint32_t* indices_ptr = nullptr) {
    const int num_slots = get_num_sparse_slots();
    // When the window fits in the TopK list the two rows share nearly all
    // blocks. Keep the merged schedule and its contiguous-page copies.
    const bool tuned = use_tuned_block8(num_q_tokens, page_kv, sparse_block_kv);
    const bool independent = tuned &&
        use_independent_rows(num_q_tokens, num_max_sparse_blocks, sparse_block_kv, page_kv, num_slots) &&
        uint64_t(block_table_width) * page_kv > num_max_sparse_blocks * sparse_block_kv;
    const uint32_t num_max_blocks_cap = get_num_sparse_blocks_bucket(num_max_sparse_blocks);
    // Independent rows use a different wire format; staged Q2 only emits merged pairs.
    const bool paged_q2_p128 = tuned && !independent && use_paged_sparse_fp4_q2_p128(
        is_paged, page_kv, sparse_block_kv, num_max_sparse_blocks, num_q_tokens);
    // The staged Q2 producer keeps both input rows alongside its packed output.
    const int smem_size = static_cast<int>(
        (paged_q2_p128 ? 4 : 2) * num_max_blocks_cap * sizeof(uint32_t));
    const auto kernel_name = paged_q2_p128
        ? "ppu0015_sparse_mqa_logits_metadata_q2_p128" : "ppu0010_sparse_mqa_logits_metadata";
    // Small grids have too few query pairs to occupy the device. Split
    // each sorted merge among more threads. For larger grids, reuse the
    // producers across rows to reduce contention on the reservation counter.
    // Neither choice changes the number of columns in the scoring schedule.
    const bool tune_paged = tuned && is_paged && page_kv == 128 && num_max_blocks_cap >= 128;
    const int num_threads = !paged_q2_p128 && tune_paged && num_q_tokens <= 128 ? 512 : 256;
    const uint32_t producer_multiplier = paged_q2_p128 ? 1
        : (tune_paged ? (num_q_tokens <= 4096 ? 1 : 2) : 4);
    uint32_t producers = num_slots * producer_multiplier;
    if (producer_multiplier == 1 && num_max_blocks_cap <= 1024) {
        // Spread the tail over complete pairs of passes instead of starting another merge.
        const uint32_t passes = num_q_tokens / producers;
        if (passes && passes % kBlockQ == 0)
            producers = ceil_div(num_q_tokens, passes);
    }
    const int num_metadata_ctas = is_paged
        ? static_cast<int>(std::min(num_q_tokens, producers))
        : ceil_div<int>(static_cast<int>(num_q_tokens), static_cast<int>(kBlockQ));

    auto args = SparseMqaLogitsMetadataRuntime::Args{
        .launch_info = {static_cast<int>(num_max_blocks_cap), num_slots, static_cast<int>(sparse_block_kv),
                        num_threads, smem_size, use_unaligned_ks, is_paged, independent, tuned, page_kv,
                        kernel_name, paged_q2_p128},
        .launch_args = {dim3(num_metadata_ctas, 1, 1),
                        dim3(num_threads, 1, 1), smem_size},
        .kernel_args = {num_q_tokens, num_kv_tokens,
                        cu_seq_len_k_start_ptr, cu_seq_len_k_end_ptr,
                        context_lens_ptr, block_table_ptr, block_table_width, block_table_stride, indices_ptr,
                        sparse_kv_block_indices_ptr,
                        num_max_sparse_blocks,
                        reinterpret_cast<uint8_t*>(metadata.data_ptr()),
                        reinterpret_cast<uint8_t*>(workspace.data_ptr())},
    };
    const auto& code = SparseMqaLogitsMetadataRuntime::generate(args);
    const auto& runtime = compiler->build(kernel_name, code);
    SparseMqaLogitsMetadataRuntime::launch(runtime, args);
}

// ---------------------------------------------------------------- main kernel

// Host-side mirror of `cutlass::gemm::kernel::PPUSparseMqaLogitsFP4<...>::Arguments`
// (Params == Arguments): bf16 logits / bf16 weights, packed fp4 q/k, packed ue8m0 scales.
// Contiguous fills ptr_k/k_sf; paged fills kv_cache/kv_page_stride_bytes (per-token 4B SF
// trailing each 64B packed row inside the fused page).
struct SparseMqaLogitsFP4Arguments {
    const uint8_t* ptr_q;
    const uint32_t* q_sf;
    const uint8_t* ptr_k;
    const uint32_t* k_sf;
    const uint8_t* kv_cache;
    uint32_t kv_page_stride_bytes;
    const void* weights;
    const uint8_t* metadata;
    void* logits;
    uint32_t logits_stride;
    uint32_t rows, blocks;
};

class SparseMqaLogitsFP4Runtime final : public LaunchRuntime<SparseMqaLogitsFP4Runtime> {
public:
    struct LaunchInfo {
        std::string kernel_name;
        uint32_t num_slots, sparse_block_kv;
        bool is_paged;
        uint32_t page_kv;
        int num_threads, smem_size;
        int kv_stages = 3;
        bool optimized_paged = false;
        bool compact_gather = false;
        bool independent = false;
        bool tight_pages = false;
        uint32_t pool_stages = 0;
    };

    struct Args {
        LaunchInfo launch_info;
        LaunchArgs launch_args;
        SparseMqaLogitsFP4Arguments kernel_params;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(
            R"(
#include <deep_gemm/impls/ppu0015_fp4_sparse_mqa_logits.cuh>
namespace deep_gemm {{

using AttnKernel = cutlass::gemm::kernel::PPUSparseMqaLogitsFP4<
  uint8_t, float, __ppu_bfloat16, __ppu_bfloat16,
  64, deep_gemm::sparse_mqa_logits::kSplitKV, 32, {}, 1, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>;

// The host computes these instead of reading them off the kernel type, so pin them down here
static_assert(AttnKernel::SharedStorageSize == {}, "host/device shared memory size mismatch");
static_assert(AttnKernel::MaxThreadsPerBlock == {}, "host/device thread count mismatch");

extern "C"
__global__ {} void {}(
  typename AttnKernel::Params params
) {{
  extern __shared__ char smem[];
  AttnKernel op;
  op(params, smem);
}}
}}
)",
            kSplitKV * kBlockQ / kNumWarpsPerCTAPPU0015,
            args.launch_info.kv_stages,
            args.launch_info.sparse_block_kv, args.launch_info.num_slots,
            args.launch_info.is_paged ? "true" : "false", args.launch_info.page_kv,
            args.launch_info.optimized_paged ? "true" : "false",
            args.launch_info.compact_gather ? "true" : "false",
            args.launch_info.independent ? "true" : "false",
            args.launch_info.tight_pages ? "true" : "false",
            args.launch_info.pool_stages,
            args.launch_info.smem_size, args.launch_info.num_threads,
            args.launch_info.optimized_paged && args.launch_info.kv_stages == 3
                ? fmt::format("__launch_bounds__({}, {})", args.launch_info.num_threads, kNumTbPerCuPPU0015) : "",
            args.launch_info.kernel_name);
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.kernel_params));
    }
};

// Shared launcher for the sparse main kernel (contiguous + paged). Contiguous passes the packed
// KV pool (`kv`/`kv_sf`) and leaves `kv_cache` empty; paged passes the fused cache and leaves
// `kv`/`kv_sf` empty.
static void launch_fp4_sparse_mqa_logits_impl(
    const torch::Tensor& q, const torch::Tensor& q_sf, const torch::Tensor& kv, const torch::Tensor& kv_sf,
    const torch::Tensor& kv_cache, const torch::Tensor& weights, const torch::Tensor& metadata,
    torch::Tensor& logits, const uint32_t logits_stride, const uint32_t sparse_block_kv,
    const uint32_t seq_len_q, const uint32_t seq_len_kv, const uint32_t num_max_sparse_blocks,
    const bool use_unaligned_ks, const bool is_paged) {
    constexpr int kNumThreads = kNumWarpsPerCTAPPU0015 * 32;
    constexpr uint32_t kQStages = 1;
    const uint32_t num_slots = get_num_sparse_slots();
    const uint32_t page_kv = is_paged ? static_cast<uint32_t>(kv_cache.size(1)) : 0;
    // This flag selects the paged block8 plan. The kernel selects threaded
    // gathers for non-paged block8 separately and keeps three KV stages.
    const bool optimized_paged = is_paged && (page_kv == 64 || page_kv == 128) && kNumThreads == 256 &&
                                 use_tuned_block8(seq_len_q, page_kv, sparse_block_kv);
    const bool independent = optimized_paged &&
        use_independent_rows(seq_len_q, num_max_sparse_blocks, sparse_block_kv, page_kv, num_slots);
    // On P128, keep two stages up to one query row per worker for compact
    // pools. For larger pools, switch earlier to hide gather latency.
    uint32_t short_grid_rows = 2048;
    uint32_t pool_stages = 0;
    if (optimized_paged && page_kv == 128) {
        const auto list_pages = ceil_div<int64_t>(num_max_sparse_blocks, page_kv / sparse_block_kv);
        const bool large_pool = kv_cache.size(0) > 2 * list_pages * seq_len_q;
        short_grid_rows = large_pool ? num_slots / 2 : num_slots;
        // At least four list spans per row and per worker. With sparse
        // reuse the slot load benefits from extra independent memory reads.
        const bool sparse_wave = !independent && num_max_sparse_blocks > 1024 &&
            kv_cache.size(0) > kBlockQ * kBlockQ * list_pages * std::max(num_slots, seq_len_q);
        if (sparse_wave || (independent && large_pool))
            pool_stages = seq_len_q <= short_grid_rows ? 2 : 3;
    }
    const uint32_t kKVStages = optimized_paged && !pool_stages && seq_len_q <= short_grid_rows ? 2 : 3;
    // Keep slot offsets local to each fragment on short P128 lists and
    // on P64 grids with more than two query pairs per worker.
    const bool compact_gather = optimized_paged && (page_kv == 128
        ? kKVStages == 3 && (num_max_sparse_blocks <= 1024 || (!independent && pool_stages))
        : kKVStages == 2 && seq_len_q > 2 * kBlockQ * num_slots);
    const deep_gemm_mqa_common::MqaLogitsConfig config{
        .block_q = 2, .block_qh = 64, .block_kv = 128, .warp_qh = 32,
        .warp_kv = kSplitKV * kBlockQ / kNumWarpsPerCTAPPU0015,
        .num_q_stages = kQStages, .num_kv_stages = kKVStages};
    const int smem_size = deep_gemm_mqa_common::get_smem_config(config, 64, 1, 2, true);
    const auto kernel_name = "ppu0015_attention_sparse_mqa_logits_fp4";
    const uint32_t page_stride = is_paged ? static_cast<uint32_t>(kv_cache.stride(0)) : 0;

    // The paged fast path computes offsets in 32-byte scale units.
    const bool tight_pages = independent && page_stride == page_kv * (kHeadDim / 2 + 4) &&
        static_cast<uint64_t>(kv_cache.size(0)) * page_stride <= (uint64_t{1} << 32) * 32;
    auto args = typename SparseMqaLogitsFP4Runtime::Args{
        .launch_info = {kernel_name, num_slots, sparse_block_kv, is_paged, page_kv, kNumThreads, smem_size,
                        static_cast<int>(kKVStages), optimized_paged, compact_gather, independent, tight_pages, pool_stages},
        .launch_args = {dim3(static_cast<int>(num_slots), 1, 1), dim3(kNumThreads, 1, 1), smem_size},
        .kernel_params = {reinterpret_cast<const uint8_t*>(q.data_ptr()),
                          reinterpret_cast<const uint32_t*>(q_sf.data_ptr()),
                          is_paged ? nullptr : reinterpret_cast<const uint8_t*>(kv.data_ptr()),
                          is_paged ? nullptr : reinterpret_cast<const uint32_t*>(kv_sf.data_ptr()),
                          is_paged ? reinterpret_cast<const uint8_t*>(kv_cache.data_ptr()) : nullptr,
                          page_stride,
                          weights.data_ptr(),
                          reinterpret_cast<const uint8_t*>(metadata.data_ptr()),
                          logits.data_ptr(),
                          logits_stride, seq_len_q, num_max_sparse_blocks},
    };
    const auto& code = SparseMqaLogitsFP4Runtime::generate(args);
    const auto& runtime = compiler->build(kernel_name, code);

    // Reported before the launch, as the dense `launch_mqa_logits` does, so the configuration is
    // on screen even when the launch itself fails
    char* pEnv_params = std::getenv("show_log");
    if (pEnv_params && isdigit(*pEnv_params)) {
        int num_regs = 0, local_size = 0;
        hgFuncGetAttribute(&num_regs, HG_FUNC_ATTRIBUTE_NUM_REGS, runtime->kernel);
        hgFuncGetAttribute(&local_size, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, runtime->kernel);
        int max_blocks_per_cu = 0;
        hgOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_cu, runtime->kernel, kNumThreads, smem_size);

        constexpr int kNumHeads = 32;      // sparse layout constant
        constexpr int kHeadDimPacked = 64; // 128 / 2 packed fp4
        printf("[sparse_mqa_logits_fp4:]\n");
        printf("kNumHeads:%d, kHeadDim:%d(packed), BLOCK_QH:%d", kNumHeads, kHeadDimPacked, config.block_qh);
        if (is_paged)
            printf(", PAGE_KV:%u", page_kv);
        printf(", SPARSE_BLOCK_KV:%u\n", sparse_block_kv);
        printf("ThreadblockShape[%d, %d], WarpShape[%d, %d], kNumQStages:%d, kNumKVStages:%d\n",
               config.block_kv, config.block_qh, config.warp_kv, config.warp_qh, kQStages, kKVStages);
        printf("num_sms:%d, max_blocks_per_cu:%d, threadblock_count:%d, num_threads:%d\n",
               get_num_sms(), max_blocks_per_cu, num_slots, kNumThreads);
        printf("smem_size:%d, vreg:%d, stack:%d\n", smem_size, num_regs, local_size);
        printf("weights_bf16:true\n");
        printf("optimized_paged:%d\n", optimized_paged);
    }
    DgProfParam dg_prof_params;
    if (deep_gemm::profiling_enabled()) {
        dg_prof_params.set_sparse_mqa_logits_params(
            "fp4", static_cast<int>(seq_len_q), static_cast<int>(seq_len_kv),
            static_cast<int>(sparse_mqa_logits::kNumHeads), static_cast<int>(sparse_mqa_logits::kHeadDim),
            static_cast<int>(sparse_block_kv), static_cast<int>(num_max_sparse_blocks), use_unaligned_ks,
            is_paged, current_stream());
        if (is_paged)
            dg_prof_params.add_params("page_kv", page_kv);
    }
    {
        auto profiling_guard = deep_gemm::show_gemm_ut(dg_prof_params);
        SparseMqaLogitsFP4Runtime::launch(runtime, args);
    }
}

static void launch_fp4_sparse_mqa_logits(
    const torch::Tensor& q, const torch::Tensor& q_sf, const torch::Tensor& kv, const torch::Tensor& kv_sf,
    const torch::Tensor& weights, const torch::Tensor& metadata, torch::Tensor& logits,
    const uint32_t logits_stride, const uint32_t sparse_block_kv,
    const uint32_t seq_len_q, const uint32_t seq_len_kv, const uint32_t num_max_sparse_blocks,
    const bool use_unaligned_ks) {
    launch_fp4_sparse_mqa_logits_impl(q, q_sf, kv, kv_sf, /*kv_cache=*/kv, weights, metadata, logits,
                                      logits_stride, sparse_block_kv, seq_len_q, seq_len_kv,
                                      num_max_sparse_blocks, use_unaligned_ks, /*is_paged=*/false);
}

static void launch_fp4_paged_sparse_mqa_logits(
    const torch::Tensor& q, const torch::Tensor& q_sf, const torch::Tensor& kv_cache,
    const torch::Tensor& weights, const torch::Tensor& metadata, torch::Tensor& logits,
    const uint32_t logits_stride, const uint32_t sparse_block_kv,
    const uint32_t seq_len_q, const uint32_t seq_len_kv, const uint32_t num_max_sparse_blocks) {
    const auto empty = torch::Tensor{};
    launch_fp4_sparse_mqa_logits_impl(q, q_sf, empty, empty, kv_cache, weights, metadata, logits,
                                      logits_stride, sparse_block_kv, seq_len_q, seq_len_kv,
                                      num_max_sparse_blocks, /*use_unaligned_ks=*/false, /*is_paged=*/true);
}

// Host-side mirror of PPUSparseMqaLogitsINT8::Arguments. Q scales are folded into weights.
struct SparseMqaLogitsINT8Arguments {
    const int8_t* ptr_q;
    const int8_t* ptr_k;
    const float* k_scales;
    const void* weights;
    const uint8_t* metadata;
    void* logits;
    uint32_t logits_stride;
    uint32_t num_q_tokens;
    uint32_t num_kv_tokens;
    const uint8_t* kv_cache;
    uint32_t kv_page_stride_bytes;
};

class SparseMqaLogitsINT8Runtime final : public LaunchRuntime<SparseMqaLogitsINT8Runtime> {
public:
    struct LaunchInfo {
        std::string kernel_name;
        uint32_t num_slots, sparse_block_kv;
        bool is_paged;
        uint32_t page_kv;
        int num_threads, smem_size;
    };

    struct Args {
        LaunchInfo launch_info;
        LaunchArgs launch_args;
        SparseMqaLogitsINT8Arguments kernel_params;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(
            R"(
#include <deep_gemm/impls/ppu0010_int8_sparse_mqa_logits.cuh>
namespace deep_gemm {{

using AttnKernel = cutlass::gemm::kernel::PPUSparseMqaLogitsINT8<
  int8_t, int32_t, __ppu_bfloat16, __ppu_bfloat16,
  64, deep_gemm::sparse_mqa_logits::kSplitKV, 32, 32, 1, 3, {}, {}, {}, {}>;

static_assert(AttnKernel::SharedStorageSize == {}, "host/device shared memory size mismatch");
static_assert(AttnKernel::MaxThreadsPerBlock == {}, "host/device thread count mismatch");
static_assert(sizeof(AttnKernel::Params) == {}, "host/device parameter size mismatch");

extern "C"
__global__ __launch_bounds__(AttnKernel::MaxThreadsPerBlock, AttnKernel::MinBlocksPerMultiprocessor)
void {}(typename AttnKernel::Params params) {{
  extern __shared__ char smem[];
  AttnKernel op;
  op(params, smem);
}}
}}
)",
            args.launch_info.sparse_block_kv, args.launch_info.num_slots,
            args.launch_info.is_paged ? "true" : "false", args.launch_info.page_kv,
            args.launch_info.smem_size, args.launch_info.num_threads,
            sizeof(SparseMqaLogitsINT8Arguments), args.launch_info.kernel_name);
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.kernel_params));
    }
};

static void launch_int8_sparse_mqa_logits_impl(
    const torch::Tensor& q, const torch::Tensor& kv, const torch::Tensor& k_scales,
    const torch::Tensor& kv_cache, const torch::Tensor& weights, const torch::Tensor& metadata, torch::Tensor& logits,
    const uint32_t logits_stride, const uint32_t sparse_block_kv,
    const uint32_t seq_len_q, const uint32_t seq_len_kv, const uint32_t num_max_sparse_blocks,
    const bool use_unaligned_ks, const bool is_paged) {
    // Preserve the metadata Q-pair / split / slot contract while using the dense INT8 warp tile.
    const deep_gemm_mqa_common::MqaLogitsConfig config{
        .block_q = 2, .block_qh = 64, .block_kv = 128, .warp_qh = 32, .warp_kv = 32,
        .num_q_stages = 1, .num_kv_stages = 3};
    constexpr int kNumThreads = 256;
    const uint32_t num_slots = get_num_sparse_slots();
    const int smem_size = deep_gemm_mqa_common::get_smem_config(config, 128, 1, 2, false) +
                          8 * get_num_sparse_kv_split_bytes(sparse_block_kv);
    const auto kernel_name = "ppu0010_attention_sparse_mqa_logits_int8";
    const uint32_t page_kv = is_paged ? static_cast<uint32_t>(kv_cache.size(1)) : 0;
    const uint32_t page_stride = is_paged ? static_cast<uint32_t>(kv_cache.stride(0)) : 0;
    auto args = SparseMqaLogitsINT8Runtime::Args{
        .launch_info = {kernel_name, num_slots, sparse_block_kv, is_paged, page_kv, kNumThreads, smem_size},
        .launch_args = {dim3(static_cast<int>(num_slots), 1, 1), dim3(kNumThreads, 1, 1), smem_size},
        .kernel_params = {q.data_ptr<int8_t>(), is_paged ? nullptr : kv.data_ptr<int8_t>(),
                          is_paged ? nullptr : k_scales.data_ptr<float>(),
                          weights.data_ptr(), metadata.data_ptr<uint8_t>(), logits.data_ptr(),
                          logits_stride, seq_len_q, seq_len_kv,
                          is_paged ? kv_cache.data_ptr<uint8_t>() : nullptr, page_stride},
    };
    const auto& code = SparseMqaLogitsINT8Runtime::generate(args);
    const auto& runtime = compiler->build(kernel_name, code);

    char* pEnv_params = std::getenv("show_log");
    if (pEnv_params && isdigit(*pEnv_params)) {
        int num_regs = 0, local_size = 0, max_blocks_per_cu = 0;
        hgFuncGetAttribute(&num_regs, HG_FUNC_ATTRIBUTE_NUM_REGS, runtime->kernel);
        hgFuncGetAttribute(&local_size, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, runtime->kernel);
        hgOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_cu, runtime->kernel, kNumThreads, smem_size);
        printf("[sparse_mqa_logits_int8:]\n");
        printf("kNumHeads:32, kHeadDim:128, BLOCK_QH:%d", config.block_qh);
        if (is_paged)
            printf(", PAGE_KV:%u", page_kv);
        printf(", SPARSE_BLOCK_KV:%u\n", sparse_block_kv);
        printf("ThreadblockShape[%d, %d], WarpShape[%d, %d], kNumQStages:%d, kNumKVStages:%d\n",
               config.block_kv, config.block_qh, config.warp_kv, config.warp_qh,
               config.num_q_stages, config.num_kv_stages);
        printf("num_sms:%d, max_blocks_per_cu:%d, threadblock_count:%u, num_threads:%d\n",
               get_num_sms(), max_blocks_per_cu, num_slots, kNumThreads);
        printf("smem_size:%d, vreg:%d, stack:%d\n", smem_size, num_regs, local_size);
        printf("weights_bf16:true\n");
    }

    DgProfParam dg_prof_params;
    if (deep_gemm::profiling_enabled()) {
        dg_prof_params.set_sparse_mqa_logits_params(
            "int8", static_cast<int>(seq_len_q), static_cast<int>(seq_len_kv),
            static_cast<int>(kNumHeads), static_cast<int>(kHeadDim),
            static_cast<int>(sparse_block_kv), static_cast<int>(num_max_sparse_blocks), use_unaligned_ks,
            is_paged, current_stream());
        if (is_paged)
            dg_prof_params.add_params("page_kv", page_kv);
    }
    {
        auto profiling_guard = deep_gemm::show_gemm_ut(dg_prof_params);
        SparseMqaLogitsINT8Runtime::launch(runtime, args);
    }
}

static void launch_int8_sparse_mqa_logits(
    const torch::Tensor& q, const torch::Tensor& kv, const torch::Tensor& k_scales,
    const torch::Tensor& weights, const torch::Tensor& metadata, torch::Tensor& logits,
    const uint32_t logits_stride, const uint32_t sparse_block_kv,
    const uint32_t seq_len_q, const uint32_t seq_len_kv, const uint32_t num_max_sparse_blocks,
    const bool use_unaligned_ks) {
    launch_int8_sparse_mqa_logits_impl(q, kv, k_scales, /*kv_cache=*/kv, weights, metadata, logits,
        logits_stride, sparse_block_kv, seq_len_q, seq_len_kv, num_max_sparse_blocks,
        use_unaligned_ks, /*is_paged=*/false);
}

static void launch_int8_paged_sparse_mqa_logits(
    const torch::Tensor& q, const torch::Tensor& kv_cache,
    const torch::Tensor& weights, const torch::Tensor& metadata, torch::Tensor& logits,
    const uint32_t logits_stride, const uint32_t sparse_block_kv,
    const uint32_t seq_len_q, const uint32_t seq_len_kv, const uint32_t num_max_sparse_blocks) {
    const auto empty = torch::Tensor{};
    launch_int8_sparse_mqa_logits_impl(q, empty, empty, kv_cache, weights, metadata, logits,
        logits_stride, sparse_block_kv, seq_len_q, seq_len_kv, num_max_sparse_blocks,
        /*use_unaligned_ks=*/false, /*is_paged=*/true);
}

} // namespace sparse_mqa_logits

} // namespace deep_gemm
