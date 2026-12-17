#pragma once

#include <map>
#include <memory>
#include <torch/python.h>
#include "../../jit/kernel_runtime.hpp"
#include "../../jit/compiler.hpp"
#include <deep_gemm/gemm_comm/reduce_scatter.cuh>
#include <deep_gemm/common/profiling_interface.cuh>
#include "../../utils/exception.hpp"
#include "../../utils/layout.hpp"
#include "../heuristics/gemm_comm.hpp"

namespace deep_gemm::gemm_comm {

struct GemmRSWorkspaceLayout {
    int64_t total_bytes, flag_offset, phase_elements, chunk_capacity;
};

inline GemmRSWorkspaceLayout get_gemm_rs_workspace_layout(int64_t rows, int64_t cols, int world) {
    TORCH_CHECK(world == 2 || world == 4 || world == 8, "invalid GEMM/RS workspace world size");
    TORCH_CHECK(rows > 0 && cols > 0 && cols % 16 == 0, "invalid GEMM/RS workspace dimensions");
    constexpr int64_t phase_alignment = 128;
    constexpr int64_t max_phase = std::numeric_limits<int>::max() / phase_alignment * phase_alignment;
    TORCH_CHECK(rows <= max_phase / cols, "GEMM/RS workspace packet indices must fit in int32");
    const int64_t packet_rows = get_gemm_rs_padded_rows((rows + world - 1) / world);
    TORCH_CHECK(packet_rows <= max_phase / world / cols, "GEMM/RS workspace packet indices must fit in int32");
    const int64_t phase = (world * packet_rows * cols + phase_alignment - 1) / phase_alignment * phase_alignment;
    const int64_t flag_offset = 2 * phase * sizeof(at::BFloat16);
    // BN is at least 16. Allow one completion flag per rank and one per column tile.
    const int64_t chunks = cols / 16;
    const int64_t flag_bytes = world * (1 + chunks) * GemmRSFlagStride * sizeof(int32_t);
    return {flag_offset + flag_bytes, flag_offset, phase, chunks};
}

inline int64_t get_gemm_rs_workspace_size(int64_t rows, int64_t cols, int world) {
    return get_gemm_rs_workspace_layout(rows, cols, world).total_bytes;
}

inline auto init_gemm_rs_workspace(const torch::Tensor& buffer, const torch::Tensor& peers,
                                   const torch::Tensor& completed, int rank, int64_t rows, int64_t cols) {
    TORCH_CHECK(peers.numel() <= 8, "invalid GEMM/RS workspace peer table");
    const auto layout = get_gemm_rs_workspace_layout(rows, cols, int(peers.numel()));
    TORCH_CHECK(rank >= 0 && rank < peers.numel() && buffer.is_cuda() &&
                    buffer.scalar_type() == torch::kUInt8 && buffer.dim() == 1 &&
                    buffer.is_contiguous() && buffer.numel() == layout.total_bytes &&
                    peers.device() == buffer.device() && peers.scalar_type() == torch::kLong && peers.is_contiguous() &&
                    completed.device() == buffer.device() && completed.scalar_type() == torch::kLong &&
                    completed.is_contiguous() && completed.numel() == 1,
                "invalid GEMM/RS workspace storage");
    auto slots = buffer.narrow(0, 0, layout.flag_offset).view(torch::kBFloat16).view({2, layout.phase_elements});
    auto flags = buffer.narrow(0, layout.flag_offset, layout.total_bytes - layout.flag_offset).view(torch::kInt32);
    auto flag_peers = peers + layout.flag_offset;
    std::array<int64_t, GemmRSStateWords> words{};
    words[Peers] = reinterpret_cast<int64_t>(peers.data_ptr());
    words[FlagPeers] = reinterpret_cast<int64_t>(flag_peers.data_ptr());
    words[Completed] = reinterpret_cast<int64_t>(completed.data_ptr());
    words[PhaseElements] = layout.phase_elements;
    words[Rank] = rank;
    words[ChunkCapacity] = layout.chunk_capacity;
    auto state = torch::tensor(at::ArrayRef<int64_t>(words), peers.options());
    return std::make_tuple(std::move(slots), std::move(flags), std::move(flag_peers), std::move(state));
}

class GemmRSConfigCache {
  public:
    const GemmRSConfig& get(GemmRSKind kind, const GemmRSShape& shape, int world) {
        auto key = std::make_tuple(kind, shape.m, shape.n, shape.k, get_num_sms());
        if (const auto cached = cache.find(key); cached != cache.end())
            return cached->second;
        return cache.emplace(std::move(key), select_gemm_rs_config(kind, shape, world)).first->second;
    }

  private:
    std::map<std::tuple<GemmRSKind, int, int, int, int>, GemmRSConfig> cache;
};

template <class NativeRuntime> struct Fp8GemmRSArgs {
    typename NativeRuntime::LaunchInfo launch_info;
    LaunchArgs launch_args;
    typename NativeRuntime::GemmKernelParams kernel_params;
    int m = 0, n = 0, k = 0, rank = 0, world = 1;
};

template <class Args>
inline void launch_cooperative_gemm_comm(const KernelHandle& kernel, const LaunchConfigHandle& config, const Args& args) {
    LaunchAttrHandle attr{};
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
    attr.id = hggcLaunchAttributeCooperative;
    attr.val.cooperative = 1;
#else
    attr.id = HG_LAUNCH_ATTRIBUTE_COOPERATIVE;
    attr.value.cooperative = 1;
#endif
    auto cooperative = config;
    cooperative.numAttrs = 1;
    cooperative.attrs = &attr;
    DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, cooperative, args.kernel_params));
}

inline void validate_gemm_rs_output_alignment(const torch::Tensor& out) {
    TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
                "GEMM/RS output must be 16-byte aligned");
}

inline bool gemm_rs_output_disjoint(const torch::Tensor& out, const torch::Tensor& input) {
    if (!input.defined() || !input.numel() || out.device() != input.device())
        return true;
    if (input.is_contiguous() || (input.dim() == 2 && input.stride(1) == 1))
        return is_contiguous_output_disjoint(out, input);
    if (input.dim() == 2 && input.stride(0) == 1)
        return is_contiguous_output_disjoint(out, input.transpose(0, 1));
    // A blockwise activation scale view can have arbitrary strides.
    const auto& storage = input.storage();
    const auto base = reinterpret_cast<uintptr_t>(storage.data_ptr().get());
    const auto output = reinterpret_cast<uintptr_t>(out.data_ptr());
    return output < base ? out.nbytes() <= base - output : storage.nbytes() <= output - base;
}

inline void validate_gemm_rs_output_storage(const torch::Tensor& out,
                                           std::initializer_list<const torch::Tensor*> inputs,
                                           const torch::Tensor& buffer) {
    for (const auto* input : inputs)
        TORCH_CHECK(gemm_rs_output_disjoint(out, *input), "GEMM/RS output must not overlap the inputs");
    TORCH_CHECK(gemm_rs_output_disjoint(out, buffer),
                "GEMM/RS output must not overlap the workspace buffer");
}

inline GemmRSShape validate_gemm_rs_operands(const torch::Tensor& a, const torch::Tensor& b,
                                            const torch::Tensor& out, int world, torch::ScalarType dtype) {
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "GEMM/RS requires matrix operands");
    constexpr int limit = std::numeric_limits<int>::max() - 4096;
    TORCH_CHECK(a.size(0) <= limit && b.size(0) <= limit && a.size(1) <= limit && a.size(1) == b.size(1),
                "GEMM/RS requires matching K and int32 tile and loop dimensions");
    const GemmRSShape shape{int(a.size(0)), int(b.size(0)), int(a.size(1))};
    validate_gemm_rs_shape(shape.m, shape.n, shape.k, world, false);
    TORCH_CHECK(a.is_cuda() && a.device() == b.device() && a.device() == out.device() &&
                    a.is_contiguous() && b.is_contiguous() &&
                    a.scalar_type() == dtype && b.scalar_type() == dtype,
                "GEMM/RS requires contiguous operands of the selected dtype on one device");
    TORCH_CHECK(out.is_contiguous() && out.scalar_type() == torch::kBFloat16 &&
                    out.sizes() == at::IntArrayRef({shape.m / world, shape.n}),
                "invalid BF16 output shard");
    if (world > 1)
        validate_gemm_rs_output_alignment(out);
    return shape;
}

using GemmRSFp8Operand = std::pair<torch::Tensor, torch::Tensor>;

inline bool validate_gemm_rs_scales(const GemmRSFp8Operand& a, const GemmRSFp8Operand& b,
                                   const GemmRSShape& shape) {
    const auto [m, n, k] = shape;
    const bool channelwise = a.second.sizes() == at::IntArrayRef({m, 1}) &&
                             b.second.sizes() == at::IntArrayRef({n, 1});
    if (!channelwise) {
        TORCH_CHECK(k > 512 && k % 128 == 0, "blockwise GEMM/RS requires K>512 and K%128=0");
        TORCH_CHECK(a.second.sizes() == at::IntArrayRef({m, k / 128}) &&
                        b.second.sizes() == at::IntArrayRef({(n + 127) / 128, k / 128}),
                    "invalid FP8 blockwise scale shapes");
    }
    TORCH_CHECK(a.second.scalar_type() == torch::kFloat && b.second.scalar_type() == torch::kFloat &&
                    a.second.device() == a.first.device() && b.second.device() == a.first.device() &&
                    b.second.is_contiguous() && (!channelwise || a.second.is_contiguous()),
                "GEMM/RS requires device FP32 scales with contiguous weight and channelwise activation scales");
    return channelwise;
}

inline void validate_gemm_rs_state(const torch::Tensor& state, const torch::Tensor& input, int rank, int world) {
    TORCH_CHECK(rank >= 0 && rank < world, "invalid GEMM/RS rank");
    TORCH_CHECK(state.defined() && state.device() == input.device() && state.is_contiguous() &&
                    state.scalar_type() == torch::kLong && state.numel() == GemmRSStateWords,
                "invalid GEMM/RS state table");
}

inline void validate_gemm_rs_config(const GemmCommTileConfig& config, bool channelwise) {
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    TORCH_CHECK(sms > 0 && sms <= get_num_sms(), "invalid GEMM/RS SM budget");
    validate_gemm_rs_tile({bm, bn, bk, wm, wn, stages}, channelwise);
    TORCH_CHECK(std::get<0>(smem) > 0 && std::get<0>(smem) <= gemm_comm_smem_capacity(),
                "invalid GEMM/RS shared-memory budget");
}

template <class Args> inline std::string gemm_rs_defines(const Args& args, int shared_packets = 0, int compact_min_m = 0) {
    const auto& info = args.launch_info;
    return fmt::format("#define DG_GEMM_RS_M {}\n#define DG_GEMM_RS_N {}\n#define DG_GEMM_RS_K {}\n"
                       "#define DG_GEMM_RS_RANK {}\n#define DG_GEMM_RS_WORLD {}\n"
                       "#define DG_GEMM_RS_COMPACT_MIN_M {}\n"
                       "#define DG_GEMM_RS_SHARED_PACKETS {}\n#define DG_GEMM_RS_SHARED_BUDGET {}\n",
                       args.m, args.n, args.k, args.rank, args.world, compact_min_m > 0 ? compact_min_m : info.warp_m,
                       shared_packets, args.launch_args.smem_size);
}

// Query the admitted grid of the selected kernel after compilation.
inline int get_gemm_comm_grid(const std::shared_ptr<KernelRuntime>& runtime, const LaunchArgs& args, int tiles) {
    if (args.smem_size > 0)
        DG_HGGC_DRIVER_CHECK(
            lazy_hgFuncSetAttribute(runtime->kernel, HG_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, args.smem_size));
    int blocks_per_cu = 0;
    TORCH_CHECK(hgOccupancyMaxActiveBlocksPerMultiprocessor(
                    &blocks_per_cu, runtime->kernel, args.block_dim.x, args.smem_size) == HGGC_SUCCESS,
                "failed to inspect GEMM communication kernel occupancy");
    return int(std::min<int64_t>(int64_t(args.grid_dim.x) * blocks_per_cu, tiles));
}

template <class Runtime>
struct GemmCommLaunchPlan {
    typename Runtime::Args args;
    std::shared_ptr<KernelRuntime> runtime;
    int num_sms;
};

// Launch or inspect the selected cached kernels. Tensor addresses and streams remain per-call.
template <class Runtime>
inline auto inspect_or_launch_gemm_rs(const GemmCommLaunchPlan<Runtime>& plan, bool launch,
                                      int shared_packets = 0, int warp_k = 0,
                                      const GemmCommLaunchPlan<Runtime>* local = nullptr) {
    const auto& [args, runtime, num_sms] = plan;
    TORCH_CHECK(args.launch_args.grid_dim.x > 0, "GEMM/RS kernel cannot reside");
    const auto launch_kernels = [&] {
        Runtime::launch(runtime, args);
        if (local)
            Runtime::launch(local->runtime, local->args);
    };
    int registers = 0, local_bytes = 0;
    if (launch) {
        if (profiling_enabled()) {
            DgProfParam profile("GemmReduceScatter", Runtime::DataType);
            const auto& i = args.launch_info;
            profile.add_params("quant_type", Runtime::QuantType)
                .add_params("m", args.m).add_params("n", args.n).add_params("k", args.k)
                .add_params("tp", args.world).add_params("rank", args.rank)
                .add_params("configs", fmt::format("[{},{},{},{},{},{},{}]", num_sms,
                    i.block_m, i.block_n, i.block_k, i.warp_m, i.warp_n, i.num_stages));
            if (warp_k > 0)
                profile.add_params("warp_k", warp_k);
            auto profiling_guard = show_gemm_ut(profile);
            launch_kernels();
        } else {
            launch_kernels();
        }
    }
    const bool show_log = launch && get_env<int>("show_log", 0);
    if (!launch || show_log) {
        TORCH_CHECK(hgFuncGetAttribute(&registers, HG_FUNC_ATTRIBUTE_NUM_REGS, runtime->kernel) == HGGC_SUCCESS &&
                        hgFuncGetAttribute(&local_bytes, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, runtime->kernel) ==
                            HGGC_SUCCESS,
                    "failed to inspect GEMM/RS kernel resources");
    }
    if (show_log) {
        const auto& i = args.launch_info;
        printf("[GemmReduceScatter_%s_%s:]\n", Runtime::DataType, Runtime::QuantType);
        printf("rank:%d, TP:%d, problem:[%d, %d, %d], path:%s, reduction:in-kernel\n",
               args.rank, args.world, args.m, args.n, args.k, shared_packets > 0 ? "staged-send" : "direct-send");
        printf("ThreadblockShape[%d, %d, %d], WarpShape[%d, %d, %d], num_stages:%d\n",
               i.block_m, i.block_n, i.block_k, i.warp_m, i.warp_n, warp_k > 0 ? warp_k : i.block_k, i.num_stages);
        printf("num_sms:%d, threadblock_count:%u, threads:%u, shared_packets:%d, SMSIZE:%d, vreg:%d, stack:%d\n",
               num_sms, args.launch_args.grid_dim.x, args.launch_args.block_dim.x, shared_packets,
               args.launch_args.smem_size, registers, local_bytes);
    }
    return std::make_tuple(registers, local_bytes, int(args.launch_args.grid_dim.x), args.launch_args.smem_size);
}

template <class Runtime>
inline auto resolve_gemm_rs_launch(typename Runtime::Args args, int tiles) {
    const int num_sms = args.launch_args.grid_dim.x;
    auto runtime = compiler->build_cached<Runtime>(args.launch_info.kernel_name, args);
    args.launch_args.grid_dim.x = get_gemm_comm_grid(runtime, args.launch_args, tiles);
    return GemmCommLaunchPlan<Runtime>{std::move(args), std::move(runtime), num_sms};
}

} // namespace deep_gemm::gemm_comm
