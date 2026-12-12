#pragma once

#include <functional>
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

#include <cstring>
#include <ATen/cuda/CUDAEvent.h>
#include <hggc_runtime_api.h>
#include "fp8_gemm.hpp"
#include "../heuristics/common_fp8_channelwise_gemm_comm.hpp"
#include "../heuristics/common_fp8_blockwise_gemm_comm.hpp"
#include <deep_gemm/common/utils_cutlass3.cuh>
#include <numeric>
#include <unordered_map>
#include "../heuristics/common_gemm_comm.hpp"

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

class GemmAGEpochRuntime final : public LaunchRuntime<GemmAGEpochRuntime> {
  public:
    struct Args {
        LaunchArgs launch_args;
        AgEpochParams kernel_params;
        int world, num_sms;
        bool finish;
    };
    static auto compile_key(const Args& a) {
        return std::make_tuple(a.world, a.num_sms, a.finish);
    }
    static std::string generate_impl(const Args& a) {
        return fmt::format(R"(
#include <deep_gemm/gemm_comm/all_gather.cuh>
extern "C" __global__ __launch_bounds__(32,1)
void {0}_ag_dma_epoch(deep_gemm::gemm_comm::AgEpochParams p) {{
    deep_gemm::gemm_comm::{0}_ag_epoch<{1},{2}>(p);
}}
)",
                           a.finish ? "finish" : "prepare", a.world, a.num_sms);
    }
    static void launch_impl(const KernelHandle& k, const LaunchConfigHandle& c, const Args& a) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(k, c, a.kernel_params));
    }
};

class GemmAGPeerWaitRuntime final : public LaunchRuntime<GemmAGPeerWaitRuntime> {
  public:
    struct Args {
        LaunchArgs launch_args;
        AgPeerWaitParams kernel_params;
    };
    static auto compile_key(const Args &) { return std::make_tuple(); }
    static std::string generate_impl(const Args &) {
        return R"(
#include <deep_gemm/gemm_comm/all_gather.cuh>
extern "C" __global__ __launch_bounds__(32,1)
void wait_ag_dma_peer(deep_gemm::gemm_comm::AgPeerWaitParams p) {
    deep_gemm::gemm_comm::wait_ag_peer(p);
}
)";
    }
    static void launch_impl(const KernelHandle& k, const LaunchConfigHandle& c, const Args& a) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(k, c, a.kernel_params));
    }
};

inline void all_gather_wait_peer(const torch::Tensor& state, int rank, int rows, bool launch,
                                 int chunk_rows, int world, bool tail_flags, bool binary_ready = false) {
    TORCH_CHECK(state.is_hggc() && state.is_contiguous() && state.scalar_type() == torch::kLong && state.numel() == 5 &&
                    (world == 2 || world == 4 || world == 8) && rank >= 0 && rank < world &&
                    rows > 0 && rows <= 32768 && chunk_rows > 0 && chunk_rows <= rows,
                "invalid AllGather peer wait arguments");
    const GemmAGPeerWaitRuntime::Args a{{dim3(1), dim3(32), 0},
                                     {state.data_ptr<int64_t>(), rank, world, ceil_div(rows, chunk_rows), tail_flags, binary_ready}};
    const auto& kernel = compiler->build_cached<GemmAGPeerWaitRuntime>("wait_ag_dma_peer", a);
    if (launch)
        GemmAGPeerWaitRuntime::launch(kernel, a);
}

class GemmAGPeerAdvanceRuntime final : public LaunchRuntime<GemmAGPeerAdvanceRuntime> {
  public:
    struct Args {
        LaunchArgs launch_args;
        AgEpochParams kernel_params;
        int world, num_sms;
        bool binary_ready = false;
    };
    static auto compile_key(const Args& a) { return std::make_tuple(a.world, a.num_sms, a.binary_ready); }
    static std::string generate_impl(const Args& a) {
        return fmt::format(R"(
#include <deep_gemm/gemm_comm/all_gather.cuh>
extern "C" __global__ __launch_bounds__(32,1)
void advance_ag_dma_peer(deep_gemm::gemm_comm::AgEpochParams p) {{
    deep_gemm::gemm_comm::advance_peer_epoch<{}, {}, false, {}>(p);
}}
)", a.world, a.num_sms, a.binary_ready ? "true" : "false");
    }
    static void launch_impl(const KernelHandle& k, const LaunchConfigHandle& c, const Args& a) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(k, c, a.kernel_params));
    }
};

inline void all_gather_advance_peer(const torch::Tensor &state, int rank, bool launch, int world,
                                  int chunks = 0, bool binary_ready = false) {
    TORCH_CHECK(state.is_hggc() && state.is_contiguous() && state.scalar_type() == torch::kLong && state.numel() == 5 &&
                    get_num_sms() > 0 && (world == 2 || world == 4 || world == 8) && rank >= 0 && rank < world,
                "invalid AllGather deferred prepare arguments");
    const GemmAGPeerAdvanceRuntime::Args a{{dim3(1), dim3(32), 0}, {state.data_ptr<int64_t>(), rank, chunks},
                                       world, get_num_sms(), binary_ready};
    const auto& kernel = compiler->build_cached<GemmAGPeerAdvanceRuntime>("advance_ag_dma_peer", a);
    if (launch)
        GemmAGPeerAdvanceRuntime::launch(kernel, a);
}

inline void all_gather_epoch(const torch::Tensor &state, int rank, int world, int num_sms, bool finish,
                             bool launch = true) {
    TORCH_CHECK(state.is_hggc() && state.is_contiguous() && state.scalar_type() == torch::kLong && state.numel() == 5 &&
                    (world == 2 || world == 4 || world == 8) && rank >= 0 && rank < world && num_sms > 0 &&
                    num_sms <= get_num_sms(),
                "invalid AllGather epoch state/group");
    const GemmAGEpochRuntime::Args a{{dim3(1), dim3(32), 0}, {state.data_ptr<int64_t>(), rank}, world, num_sms, finish};
    const auto& kernel =
        compiler->build_cached<GemmAGEpochRuntime>(finish ? "finish_ag_dma_epoch" : "prepare_ag_dma_epoch", a);
    if (launch)
        GemmAGEpochRuntime::launch(kernel, a);
}

inline void enqueue_all_gather_copies(const torch::Tensor& input, const torch::Tensor& epoch,
                                      const std::vector<uint64_t> &payloads, const std::vector<uint64_t> &flags,
                                      const std::vector<uint64_t> &streams, int rank, int world, int capacity,
                                      int chunk_rows, bool binary_ready = false) {
    const bool destination_major = input.dim() == 3;
    TORCH_CHECK(input.is_hggc() && input.is_contiguous() && input.scalar_type() == torch::kBFloat16 &&
                    (input.dim() == 2 || (destination_major && input.size(0) == world)) &&
                    input.size(-2) > 0 && input.size(-2) <= INT_MAX && input.size(-1) > 0 && input.size(-1) <= INT_MAX,
                "invalid collective copy source");
    TORCH_CHECK(epoch.is_hggc() && epoch.device() == input.device() && epoch.is_contiguous() &&
                    epoch.scalar_type() == torch::kInt && epoch.numel() == 1 &&
                    (world == 2 || world == 4 || world == 8) && rank >= 0 && rank < world &&
                    capacity >= input.size(-2) && chunk_rows > 0 && payloads.size() == size_t(world) &&
                    flags.size() == size_t(world) && streams.size() == size_t(2 * world),
                "invalid AllGather copy plan");
    for (int peer = 0; peer < world; ++peer)
        TORCH_CHECK(payloads[peer] && flags[peer] && streams[2 * peer] && streams[2 * peer + 1],
                    "null AllGather copy address");
    const int rows = int(input.size(-2)), k = int(input.size(-1));
    const int chunks = int((int64_t(rows) + chunk_rows - 1) / chunk_rows);
    const size_t packet_row_bytes = size_t(k) * 2;
    const auto src = reinterpret_cast<HGdeviceptr>(input.data_ptr());
    const auto stamp = reinterpret_cast<HGdeviceptr>(epoch.data_ptr<int>());
    const auto enqueue = [&](int step, int chunk) {
        const int peer = (rank - step + world) % world;
        const int die = (chunk + rank) % 2;
        const auto stream = reinterpret_cast<HGstream>(streams[2 * peer + die]);
        const int begin = chunk * chunk_rows;
        const int count = std::min(chunk_rows, rows - begin);
        const auto dst = HGdeviceptr(payloads[peer]) + (size_t(rank) * rows + begin) * packet_row_bytes;
        const size_t source_row = (destination_major ? size_t(peer) * rows : 0) + begin;
        DG_HGGC_DRIVER_CHECK(hgMemcpyAsync(dst, src + source_row * packet_row_bytes, count * packet_row_bytes, stream));
        const auto flag = HGdeviceptr(flags[peer]) + (int64_t(rank) * capacity + chunk) * 128;
        // The same CE stream orders readiness after its payload.
        if (binary_ready)
            DG_HGGC_DRIVER_CHECK(hgStreamWriteValue32(stream, flag, 1, 0));
        else
            DG_HGGC_DRIVER_CHECK(hgMemcpyAsync(flag, stamp, sizeof(int), stream));
    };
    for (int step = 1; step < world; ++step) {
        for (int die = 0; die < 2; ++die)
            for (int chunk = int(rank % 2 != die); chunk < chunks; chunk += 2)
                enqueue(step, chunk);
    }
}


// Shared transport state is prepared once and hidden behind the GEMM entry points.
template <class T>
inline T gemm_ag_field(const pybind11::dict& data, const char* name, T fallback = T{}) {
    return data.contains(name) && !data[name].is_none() ? data[name].cast<T>() : std::move(fallback);
}

inline void require_gemm_ag_warmup() {
    hggcStreamCaptureStatus capture;
    DG_HGGC_RUNTIME_CHECK(hggcStreamIsCapturing(current_stream(), &capture));
    TORCH_CHECK(capture == hggcStreamCaptureStatusNone, "warm the AllGather workspace before Graph capture");
}

// A Python workspace keeps plain allocation metadata and one opaque owner.
// Construct native plans only through the complete operation entry, never a
// separately bound constructor or transfer stage.
template <class T, class Factory>
inline std::shared_ptr<T> gemm_ag_cached(const pybind11::dict &data, const char *name, Factory &&factory) {
    if (data.contains("_native")) {
        auto capsule = data["_native"].cast<pybind11::capsule>();
        TORCH_CHECK(capsule.name() && std::string(capsule.name()) == name, "AllGather workspace owner type mismatch");
        return *capsule.get_pointer<std::shared_ptr<T>>();
    }
    require_gemm_ag_warmup();
    auto owner = factory(data);
    data["_native"] = pybind11::capsule(new std::shared_ptr<T>(owner), name,
                                        [](void *pointer) { delete static_cast<std::shared_ptr<T> *>(pointer); });
    return owner;
}

class GemmAGTransport {
    // The runtime is already linked by this extension. Keep the private CE
    // stream ABI here, together with its ownership, rather than in Python.
    struct CopyEngineApi {
        uint32_t size;
        void* reserved_before_create[5];
        hggcError_t (*create)(hggcStream_t*, unsigned int);
        void* reserved_before_hint[4];
        hggcError_t (*hint)(hggcStream_t, int, unsigned int);
    };

    static const CopyEngineApi& copy_engine_api() {
        static const auto* api = [] {
            constexpr unsigned char bytes[] = {
                0xc1, 0xad, 0x39, 0x08, 0xed, 0x14, 0x4e, 0x3d,
                0xb6, 0x58, 0x78, 0x3c, 0xa4, 0xbc, 0x01, 0xae};
            hggcUUID_t uuid{};
            static_assert(sizeof(uuid) == sizeof(bytes));
            std::memcpy(&uuid, bytes, sizeof(uuid));
            const void* address = nullptr;
            DG_HGGC_RUNTIME_CHECK(hggcGetExportTable(&address, &uuid));
            const auto* table = static_cast<const CopyEngineApi*>(address);
            TORCH_CHECK(table && table->size >= sizeof(CopyEngineApi) && table->create && table->hint,
                        "installed HGGC runtime lacks copy-stream/channel support");
            return table;
        }();
        return *api;
    }

    struct CopyStream {
        hggcStream_t value = nullptr;
        int device;
        explicit CopyStream(int device_) : device(device_) {}
        ~CopyStream() {
            if (!value) return;
            int previous;
            if (hggcGetDevice(&previous) != hggcSuccess) return;
            if (previous != device && hggcSetDevice(device) != hggcSuccess) return;
            (void)hggcStreamDestroy(value);
            if (previous != device) (void)hggcSetDevice(previous);
        }
    };
    std::vector<std::unique_ptr<CopyStream>> copy_streams;

    void initialize_streams() {
        if (!streams.empty()) return;
        require_gemm_ag_warmup();
        int device;
        DG_HGGC_RUNTIME_CHECK(hggcGetDevice(&device));
        TORCH_CHECK(device == state.get_device(), "AllGather transport device must be current");
        const auto& api = copy_engine_api();
        std::vector<std::unique_ptr<CopyStream>> owners;
        std::vector<uint64_t> handles;
        std::vector<c10::cuda::CUDAStream> wrapped;
        for (int peer = 0; peer < world; ++peer) {
            for (int die = 0; die < 2; ++die) {
                const int channel = die * 8 + (rank - peer + world) % world;
                auto owner = std::make_unique<CopyStream>(device);
                DG_HGGC_RUNTIME_CHECK(api.create(&owner->value, hggcStreamNonBlocking | (1u << 16)));
                DG_HGGC_RUNTIME_CHECK(api.hint(owner->value, 1, channel));  // COPY
                DG_HGGC_RUNTIME_CHECK(api.hint(owner->value, 2, channel));  // PEER
                handles.push_back(reinterpret_cast<uint64_t>(owner->value));
                wrapped.push_back(c10::cuda::getStreamFromExternal(
                    reinterpret_cast<cudaStream_t>(owner->value), device));
                owners.push_back(std::move(owner));
            }
        }
        copy_streams = std::move(owners);
        streams = std::move(handles);
        torch_streams = std::move(wrapped);
    }

    // CE streams join the caller stream through framework events, preserving
    // its Graph capture and device ownership rules.
    struct Events {
        std::vector<std::unique_ptr<at::cuda::CUDAEvent>> values;
        at::cuda::CUDAEvent *create() {
            values.push_back(std::make_unique<at::cuda::CUDAEvent>());
            return values.back().get();
        }
    };
    std::shared_ptr<Events> transfer_events;

  public:
    pybind11::object initialize = pybind11::none();
    struct Pending {
        std::shared_ptr<Events> events;
        std::vector<at::cuda::CUDAEvent *> done;
        int rows, chunk_rows;
    };
    torch::Tensor state, epochs;
    std::vector<torch::Tensor> payloads, flags;
    std::vector<uint64_t> addresses, flag_addresses, streams;
    std::vector<c10::cuda::CUDAStream> torch_streams;
    int rank, world, capacity, num_sms;
    bool retire_during_prepare, finish_kernel;
    bool binary_ready = false;

    GemmAGTransport(torch::Tensor state_, torch::Tensor epochs_, std::vector<torch::Tensor> payloads_,
                    std::vector<torch::Tensor> flags_, int rank_, int world_,
                    int capacity_, int num_sms_, bool retire_, bool finish_)
        : state(std::move(state_)), epochs(std::move(epochs_)), payloads(std::move(payloads_)), flags(std::move(flags_)),
          rank(rank_), world(world_), capacity(capacity_), num_sms(num_sms_),
          retire_during_prepare(retire_), finish_kernel(finish_) {
        TORCH_CHECK((world == 2 || world == 4 || world == 8) && rank >= 0 && rank < world &&
                        payloads.size() == size_t(world) && flags.size() == size_t(world),
                    "invalid AllGather transport metadata");
        for (int peer = 0; peer < world; ++peer) {
            addresses.push_back(reinterpret_cast<uint64_t>(payloads[peer].data_ptr()));
            flag_addresses.push_back(reinterpret_cast<uint64_t>(flags[peer].data_ptr()));
        }
    }

    void initialize_transport() {
        initialize_streams();
        if (!initialize.is_none()) {
            require_gemm_ag_warmup();
            auto initialize_ref = initialize;
            initialize = pybind11::none();
            auto initialize_once = initialize_ref();
            TORCH_CHECK(!initialize_once.is_none(), "AllGather initialization workspace has been released");
            try {
                initialize_once(pybind11::cpp_function([this](const torch::Tensor &source, int chunk_rows) {
                    finish(enqueue(source, 0, chunk_rows), false, true);
                }));
            } catch (...) {
                initialize = std::move(initialize_ref);
                throw;
            }
        }
    }

    void prepare(bool launch, int chunks = 0) {
        if (launch)
            initialize_transport();
        if (retire_during_prepare || binary_ready)
            all_gather_advance_peer(state, rank, launch, world, chunks, binary_ready);
        else
            all_gather_epoch(state, rank, world, num_sms, false, launch);
    }

    Pending enqueue(const torch::Tensor &input, int block_m, int chunk_rows, bool prepared = false,
                    const std::function<void()> &run_consumer = {}) {
        const int rows = input.size(-2), k = input.size(-1);
        if (!prepared)
            prepare(true, ceil_div(rows, chunk_rows));
        if (block_m && rows % block_m) {
            TORCH_CHECK(input.dim() == 2, "partial AllGather owner requires a matrix");
            payloads[rank].narrow(0, int64_t(rank) * rows * k, int64_t(rows) * k).copy_(input.reshape({-1}), true);
        }
        // One stream-ordered event per CE stream suffices across calls and
        // retained Graphs. Each workspace owns its transport and event set.
        if (!transfer_events) {
            require_gemm_ag_warmup();
            auto events = std::make_shared<Events>();
            for (int index = 0; index <= 2 * world; ++index)
                events->create();
            transfer_events = std::move(events);
        }
        const auto& events = transfer_events;
        const auto ready = events->values[0].get();
        ready->record(at::cuda::getCurrentCUDAStream());
        const bool two_dies = ceil_div(rows, chunk_rows) > 1;
        std::vector<int> active;
        for (int step = 1; step < world; ++step) {
            const int peer = (rank - step + world) % world;
            for (int die = 0; die < 2; ++die)
                if (two_dies || die == rank % 2) active.push_back(2 * peer + die);
        }
        for (int index : active)
            ready->block(torch_streams[index]);
        hggcStreamCaptureStatus capture = hggcStreamCaptureStatusNone;
        if (run_consumer)
            DG_HGGC_RUNTIME_CHECK(hggcStreamIsCapturing(current_stream(), &capture));
        // Fork copy streams from the producer before the ready-flag consumer.
        // In eager mode, post copies first so blocking launch remains safe.
        const bool overlap = capture != hggcStreamCaptureStatusNone;
        if (run_consumer && overlap)
            run_consumer();
        auto epoch = epochs.view(torch::kInt).narrow(0, 0, 1);
        enqueue_all_gather_copies(input, epoch, addresses, flag_addresses, streams, rank, world, capacity, chunk_rows,
                                 binary_ready);
        Pending pending{events, {}, rows, chunk_rows};
        for (int index : active) {
            auto done = events->values[index + 1].get();
            done->record(torch_streams[index]);
            pending.done.push_back(done);
        }
        if (run_consumer && !overlap)
            run_consumer();
        return pending;
    }

    void finish(const Pending &pending, bool retired = false, bool force_kernel = false) const {
        for (auto done : pending.done)
            done->block(at::cuda::getCurrentCUDAStream());
        // A priming transfer has no GEMM to consume incoming packets. Import
        // them before the next call may clear the binary readiness words.
        if (binary_ready && force_kernel)
            all_gather_wait_peer(state, rank, pending.rows, true, pending.chunk_rows, world, false, true);
        if (retired) return;
        if (finish_kernel || force_kernel) {
            all_gather_epoch(state, rank, world, num_sms, true);
        } else {
            auto epoch = epochs.view(torch::kInt).narrow(0, 0, 1);
            const int64_t offset = (int64_t(world) * capacity + 1 + rank * num_sms) * 32;
            for (const auto &peer : flags)
                peer.narrow(0, offset, 1).copy_(epoch, true);
        }
    }
};

inline std::shared_ptr<GemmAGTransport> gemm_ag_transport(const pybind11::dict &data, const char *field) {
    if (!data.contains(field) || data[field].is_none())
        return {};
    auto metadata = data[field].cast<pybind11::dict>();
    return gemm_ag_cached<GemmAGTransport>(metadata, "deep_gemm.GemmAGTransport", [](const auto &d) {
        auto transport = std::make_shared<GemmAGTransport>(
            d["state"].template cast<torch::Tensor>(), d["epochs"].template cast<torch::Tensor>(),
            d["payloads"].template cast<std::vector<torch::Tensor>>(),
            d["flags"].template cast<std::vector<torch::Tensor>>(),
            d["rank"].template cast<int>(), d["world"].template cast<int>(), d["capacity"].template cast<int>(),
            d["num_sms"].template cast<int>(), d["retire"].template cast<bool>(), d["finish"].template cast<bool>());
        if (d.contains("initialize")) {
            transport->initialize = d["initialize"].template cast<pybind11::object>();
            d.attr("pop")("initialize");
        }
        return transport;
    });
}

using GemmAGResources = std::tuple<int, int, int, int>;


inline int default_packet_scale_rows(int padding) {
    return std::min(32, padding / int(sizeof(float)));
}

// AllGather runtimes do not carry ReduceScatter profiling metadata.
// Keep their launch/resource inspection independent of the RS contract.
template <class Runtime, class Args>
inline auto inspect_or_launch_gemm_ag(const std::shared_ptr<KernelRuntime>& runtime,
                                         const Args& args, bool launch) {
    int registers = 0, local_bytes = 0;
    if (launch) {
        Runtime::launch(runtime, args);
    } else {
        TORCH_CHECK(hgFuncGetAttribute(&registers, HG_FUNC_ATTRIBUTE_NUM_REGS, runtime->kernel) == HGGC_SUCCESS &&
                        hgFuncGetAttribute(&local_bytes, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, runtime->kernel) ==
                            HGGC_SUCCESS,
                    "failed to inspect AllGather GEMM kernel resources");
    }
    return std::make_tuple(registers, local_bytes, int(args.launch_args.grid_dim.x), args.launch_args.smem_size);
}

template <class Runtime>
inline auto inspect_or_launch_gemm_ag(const GemmCommLaunchPlan<Runtime>& plan, bool launch) {
    return inspect_or_launch_gemm_ag<Runtime>(plan.runtime, plan.args, launch);
}

template <class Native_, bool Channelwise>
class Fp8GemmAGRuntime final : public LaunchRuntime<Fp8GemmAGRuntime<Native_, Channelwise>> {
  public:
    using Native = Native_;
    struct Args : Native::Args {
        int m, n, k, rank, world, packet_padding;
        Fp8GemmAGKernelConfig operation;
    };
    static std::string generate(const Args& a) {
        auto code = generate_impl(a);
        IncludeParser parser;
        auto source = fmt::format("// Includes' hash value: {}\n{}", parser.get_hash_value(code), code);
        if (get_env<int>("DG_JIT_DEBUG"))
            printf("Generated kernel code:\n%s\n", source.c_str());
        return source;
    }
    static int compiled_rank(const Args& a) {
        return Fp8GemmAGProtocol(a.operation, Channelwise, a.k).per_peer ? -1 : a.rank;
    }
    static auto compile_key(const Args& a) {
        return std::make_tuple(Native::compile_key(a), a.m, a.n, a.k, compiled_rank(a), a.world,
                               a.operation.transport, a.operation.producer, a.operation.producer_ctas,
                               a.operation.chunk_rows, a.operation.split_k_parts, a.operation.local_first, a.packet_padding,
                               a.operation.late_wait, a.operation.local_wave, a.operation.native_mma,
                               a.operation.promotion, ce_column_expand(a),
                               a.kernel_params.hw_info.cu_count);
    }
    static bool use_ce_column_reuse(const Args& a) {
        const Fp8GemmAGProtocol protocol(a.operation, Channelwise, a.k);
        return !Channelwise &&
               (protocol.tile_packet || a.operation.transport == Fp8GemmAGTransport::CopyEngine ||
                (a.operation.native_mma && protocol.packed_producer)) &&
               !a.operation.late_wait && !a.operation.local_wave &&
               a.k <= 512 && a.launch_info.block_k == 128 && a.k % 128 == 0 && a.launch_info.num_stages == 2 &&
               a.n % (a.launch_info.block_n * KernelAiuMultistageOnN::N_EXPAND) == 0;
    }
    static int ce_column_expand(const Args& a) {
        constexpr int original = KernelAiuMultistageOnN::N_EXPAND;
        if (!a.operation.native_mma || !use_ce_column_reuse(a))
            return original;
        const int tiles = ceil_div(a.m, a.launch_info.block_m) * (a.n / a.launch_info.block_n);
        const int grid = int(a.launch_args.grid_dim.x);
        return ceil_div(tiles / 2, grid) * 2 < ceil_div(tiles / original, grid) * original ? 2 : original;
    }
    static Fp8GemmAGGeometry geometry(const Args& a) {
        const auto& tile = a.launch_info;
        return {a.m, a.n, a.k, a.world, tile.block_m, tile.block_n,
                tile.block_k, tile.warp_m, tile.num_stages, a.kernel_params.hw_info.cu_count};
    }
    static bool use_static_native_shape(const Args& a) {
        const Fp8GemmAGProtocol protocol(a.operation, Channelwise, a.k);
        return !Channelwise && !protocol.quantize && a.operation.transport == Fp8GemmAGTransport::CopyEngine &&
               geometry(a).static_native_shape();
    }
    static std::string problem_declaration(const Args &a) {
        const Fp8GemmAGProtocol p(a.operation, Channelwise, a.k);
        const bool rank_tail = !Channelwise && p.tile_packet && a.m / a.world % a.launch_info.block_m;
        const bool late_stripes = p.scale_stripes && a.operation.late_wait;
        const bool late_rank = !Channelwise && p.tile_packet && a.operation.late_wait;
        const bool ordered =
            !Channelwise && (a.m <= a.launch_info.block_m || a.operation.native_mma) &&
            ((p.packed_producer && !a.operation.chunk_rows) || p.split_k || (p.blockwise_prefetch && !p.row_chunks));
        const bool per_row =
            Channelwise && p.per_peer && a.m == a.world && a.k >= 2048 && a.launch_args.block_dim.x == 128;
        const char *transport[] = {"Peer", "CopyEngine", "RowPacket", "TilePacket", "ScaleStripes"};
        const char *producer[] = {"Ready", "Peer", "Packed"};
        return fmt::format(
            R"(
struct AllGatherPolicy : gemm_comm::Fp8GemmAGPolicy {{
    static constexpr bool Enabled = true, Channelwise = {0};
    static constexpr auto Transport = gemm_comm::Fp8GemmAGTransport::{1};
    static constexpr auto Producer = gemm_comm::Fp8GemmAGProducer::{2};
    static constexpr int CopyCTAs = {3}, ChunkRows = {4}, SplitK = {5}, Promotion = {6}, RowWarps = {7};
    static constexpr int PacketPadding = {8}, PacketRows = {9}, ScalePanelRows = {10}, ScaleStripes = {11};
    static constexpr bool LocalFirst = {12}, LocalWave = {13}, NativeMma = {14};
    static constexpr bool PacketLateWait = {15}, ProducerWait = {16}, OrderedPhases = {17};
    static constexpr bool StaticNativeShape = {18}, PrefetchAllB = {19}, WeightHint = {20}, ColumnReuse = {21};
    static constexpr bool PromoteFp8 = {22};
    static constexpr int ColumnExpand = {31}, NumSms = {32};
}};
using AllGather = gemm_comm::Fp8GemmAGProblem<{23},{24},{25},{26},{27},{28},{29},{30},AllGatherPolicy>;
)",
            int(Channelwise), transport[int(a.operation.transport)], producer[int(a.operation.producer)],
            a.operation.producer_ctas, a.operation.chunk_rows, p.split_k ? a.operation.split_k_parts : 0,
            a.operation.promotion,
            per_row       ? 4
            : p.pair_rows ? 2
                          : int(p.warp_rows),
            a.packet_padding, p.tile_packet ? (rank_tail ? a.m / a.world : a.launch_info.block_m) : 0,
            p.scale_stripes ? std::gcd(a.m / a.world, default_packet_scale_rows(a.packet_padding)) : 0,
            late_stripes ? 2 : 0, int(a.operation.local_first), int(a.operation.local_wave),
            int(a.operation.native_mma), int(a.operation.late_wait), int(late_stripes || late_rank),
            int(ordered || (Channelwise && p.per_peer)), int(use_static_native_shape(a)),
            int(p.blockwise_prefetch || ((late_stripes || late_rank) && geometry(a).prefetch_all_weights())),
            int(!Channelwise && ((p.scale_stripes && !late_stripes) || (p.tile_packet && !late_rank))),
            int(use_ce_column_reuse(a)), int(Channelwise && a.k > 4096), a.m, a.n, a.k, a.world, compiled_rank(a),
            a.launch_info.block_m, a.launch_info.block_n, a.launch_info.block_k, ce_column_expand(a),
            a.kernel_params.hw_info.cu_count);
    }

    static std::string generate_impl(const Args& a) {
        const Fp8GemmAGProtocol p(a.operation, Channelwise, a.k);
        typename Native::SourceConfig source;
        source.declarations = problem_declaration(a);
        source.kernel_arguments = "AllGather, ";
        const bool late_rank = !Channelwise && p.tile_packet && a.operation.late_wait;
        const bool async_stripes = p.scale_stripes && !a.operation.late_wait;
        const bool native_bounds =
            a.operation.native_mma ||
            (!Channelwise && ((a.operation.transport == Fp8GemmAGTransport::CopyEngine && !a.operation.late_wait) ||
                              async_stripes || (p.tile_packet && !late_rank)));
        if (!native_bounds)
            source.min_blocks = "1";
        if constexpr (Channelwise) {
            source.header = "deep_gemm/gemm_comm/fp8_channelwise_gemm_comm.cuh";
            source.kernel = "gemm_comm::Fp8ChannelwiseAGGemm";
            source.dispatch = "cutlass::gemm::GemmCommMainloopPPUAiuA8W8";
            source.dispatch_arguments = "AllGather, ";
            return Native::generate_base_impl(a, source);
        } else {
            source.header = "deep_gemm/gemm_comm/fp8_blockwise_gemm_comm.cuh";
            source.kernel = "gemm_comm::Fp8BlockwiseAGGemm";
            const bool native_input = (a.operation.native_mma && p.packed_producer) ||
                                      (!p.quantize && use_ce_column_reuse(a)) ||
                                      (p.tile_packet && a.m / a.world % a.launch_info.block_m);
            const bool column_pipeline = a.k <= 512 && a.k % 128 == 0 && a.launch_info.block_k == 128 &&
                a.launch_info.num_stages == 2 && a.n % (a.launch_info.block_n * KernelAiuMultistageOnN::N_EXPAND) == 0;
            source.enable_n_stage = native_input || !column_pipeline;
            if (ce_column_expand(a) == 2)
                source.n_expand = "2";
            const bool bind_packet =
                late_rank || (!p.tile_packet && !a.operation.native_mma && !p.split_k && (p.packet || p.quantize));
            if (bind_packet && async_stripes)
                source.mainloop = fmt::format("deep_gemm::fp8_ag::PacketScaleMainloop<NativeCollectiveMainloop, {}, "
                                              "{}, AllGather::ScalePanelRows>",
                                              a.k, a.packet_padding);
            else if (bind_packet || a.launch_info.block_k == 512)
                source.mainloop =
                    "typename cutlass::gemm::collective::RebindFp8SlabMma<NativeCollectiveMainloop, AllGather>::type";
            return Native::generate_impl(a, source);
        }
    }
    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, const Args& a) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, a.kernel_params));
    }
};
inline void validate_fp8_gemm_ag(const std::pair<torch::Tensor, torch::Tensor>& a,
                                    const std::pair<torch::Tensor, torch::Tensor>& b, const torch::Tensor& out,
                                    const torch::Tensor& state, int m, int rank, int world, bool channelwise,
                                    bool inline_quant = false, bool cta_split_k = false,
                                    bool packet_layout = false, int packet_tile_rows = 0) {
    TORCH_CHECK(a.first.dim() == 2 && b.first.dim() == 2 && out.dim() == 2, "FP8 AllGather operands must be matrices");
    const int64_t n = b.first.size(0), k = b.first.size(1);
    validate_fp8_ag_shape(m, n, k, world);
    const int activation_rows = packet_tile_rows ? packet_tile_rows : m / world;
    TORCH_CHECK(rank >= 0 && rank < world && a.first.sizes() == std::vector<int64_t>({activation_rows, k}) &&
                    out.sizes() == std::vector<int64_t>({m, n}),
                "invalid FP8 AllGather shapes/group");
    const auto activation_type = inline_quant ? at::ScalarType::BFloat16 : at::ScalarType::Float8_e4m3fn;
    TORCH_CHECK(a.first.is_hggc() && a.first.device() == out.device() && a.first.scalar_type() == activation_type &&
                    (a.first.is_contiguous() || packet_layout),
                "invalid AllGather activation dtype or layout");
    TORCH_CHECK(b.first.is_hggc() && b.first.device() == out.device() &&
                    b.first.scalar_type() == at::ScalarType::Float8_e4m3fn && b.first.is_contiguous(),
                "weight must be a contiguous E4M3FN matrix");
    TORCH_CHECK(out.is_hggc() && out.scalar_type() == torch::kBFloat16 && out.is_contiguous(),
                "output must be contiguous BF16");
    const int groups = channelwise ? 1 : k / 128;
    TORCH_CHECK(k % 128 == 0 && (inline_quant ||
                    a.second.sizes() == std::vector<int64_t>({activation_rows, groups})) &&
                    b.second.sizes() == std::vector<int64_t>({channelwise ? n : (n + 127) / 128, groups}),
                "invalid FP8 scale shapes");
    for (const auto& t : {a.second, b.second})
        TORCH_CHECK(t.is_hggc() && t.device() == out.device() && t.scalar_type() == torch::kFloat32,
                    "FP8 scales must be device FP32");
    TORCH_CHECK(b.second.is_contiguous() && a.second.stride(0) > 0 && a.second.stride(1) > 0,
                "weight scales must be contiguous; activation scale strides must be positive");
    if (packet_layout) {
        const int64_t row_bytes = a.first.stride(0);
        const int64_t padding = row_bytes - k;
        TORCH_CHECK(k % 512 == 0 && k <= 8192 &&
                        (padding == 32 || padding == 64 || padding == 128 || padding == 256) &&
                        padding >= groups * sizeof(float) && a.first.stride(1) == 1 &&
                        a.second.stride(0) == row_bytes / 4 && a.second.stride(1) == 1 &&
                        reinterpret_cast<uintptr_t>(a.first.data_ptr()) % 128 == 0 &&
                        static_cast<const char *>(a.first.data_ptr()) + k == a.second.data_ptr(),
                    "FP8 AllGather packet requires aligned FP8 data followed by per-row scales");
    }
    TORCH_CHECK(state.is_hggc() && state.device() == out.device() && state.scalar_type() == torch::kLong &&
                    state.is_contiguous() && state.numel() == (cta_split_k ? 10 : 8),
                "invalid FP8 AllGather plan state");
}
struct Fp8GemmAGLaunchGeometry {
    int n, k, rows, warps, padding, tiles, quant_tasks, comm_ctas, resident_sms, math_tiles;
};

inline auto resolve_fp8_gemm_ag_launch(const std::pair<torch::Tensor, torch::Tensor>& a,
                                  const std::pair<torch::Tensor, torch::Tensor>& b, const torch::Tensor& out,
                                  const torch::Tensor& state, int m, int rank, int world, bool channelwise,
                                  const GemmCommTileConfig& config, const Fp8GemmAGKernelConfig& operation) {
    const Fp8GemmAGProtocol protocol(operation, channelwise, b.first.size(1));
    TORCH_CHECK(!protocol.copy_engine || (!protocol.quantize && operation.producer_ctas == 0),
                "CE transport requires ready FP8 inputs and no inline producer CTAs");
    TORCH_CHECK(operation.split_k_parts == 1 || operation.split_k_parts == 2 ||
                    operation.split_k_parts == 4 || operation.split_k_parts == 8,
                "FP8 split-K parts must be 1, 2, 4 or 8");
    TORCH_CHECK(!protocol.split_k || operation.producer == Fp8GemmAGProducer::Packed,
                "split-K requires a packed inline producer");
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    validate_fp8_ag_tile({bm, bn, bk, wm, wn, stages}, channelwise);
    TORCH_CHECK(sms > 0 && sms <= get_num_sms() && std::get<0>(smem) > 0 &&
                    std::get<0>(smem) <= gemm_comm_smem_capacity(), "invalid FP8 AllGather native budget");
    validate_fp8_gemm_ag(a, b, out, state, m, rank, world, channelwise,
                           protocol.quantize, protocol.split_k, protocol.packet,
                           protocol.tile_packet ? (!channelwise && m / world % bm ? m / world : bm) : 0);
    const int n = b.first.size(0), k = b.first.size(1), rows = m / world;
    TORCH_CHECK(!operation.native_mma || (!channelwise && protocol.packed_producer &&
                    m <= fp8_ag_native_mma_m_limit(world, k) && k >= 512),
                "native Blockwise math requires packed producers within the fanout byte budget and K >= 512");
    const bool peer_channelwise_push = channelwise && protocol.per_peer;
    const int peer_limit = peer_channelwise_push ? fp8_ag_peer_m_limit(world, k) : 128;
    const bool quant_mode = protocol.per_peer ? operation.producer_ctas == world && m <= peer_limit && k <= 8192 : !channelwise && protocol.packed;
    const int quant_limit = peer_channelwise_push ? peer_limit : operation.native_mma ? fp8_ag_native_mma_m_limit(world, k) :
                            protocol.blockwise_prefetch ? 2048 : protocol.split_k ? 512 : protocol.pair_rows ? 1024 : protocol.warp_rows ? 512 : 256;
    const bool quant_chunk = protocol.split_k ? operation.chunk_rows == 0 :
        protocol.row_chunks ? operation.chunk_rows % 4 == 0 && operation.chunk_rows < rows && world * ceil_div(rows, operation.chunk_rows) <= 32 : operation.chunk_rows == 0;
    TORCH_CHECK(!protocol.quantize || (quant_mode && m <= quant_limit && k % 512 == 0 &&
                                 operation.producer_ctas > 0 && quant_chunk && !operation.local_first),
                "invalid inline FP8 quantization shape or transport");
    TORCH_CHECK(operation.producer_ctas >= 0 && operation.producer_ctas <= get_num_sms() * (operation.native_mma ? 8 : 1) && operation.chunk_rows >= 0 &&
                    (protocol.split_k || protocol.copy_engine || operation.chunk_rows <= m), "invalid FP8 AllGather row/copy plan");
    const bool channelwise_packet = channelwise && !protocol.quantize &&
        (protocol.tile_packet || protocol.row_packet);
    const int warps = (bm / wm) * (bn / wn) * operation.warp_k;
    TORCH_CHECK(operation.warp_k == 1 || ((operation.warp_k == 2 || operation.warp_k == 4) &&
                    (channelwise_packet || peer_channelwise_push) && warps <= 16),
                "channelwise warp K partitioning requires a CE packet or dedicated peer push and at most 16 warps");
    TORCH_CHECK(operation.warp_k == 1 || (channelwise && bk % 128 == 0 && bk / operation.warp_k >= 64),
                "FP8 warp K partitioning requires K128 tiles and at least 64 K elements per warp");
    TORCH_CHECK(!protocol.pair_rows || (warps % 2 == 0 && warps <= 16), "paired row quantization requires paired warps");
    TORCH_CHECK(!protocol.split_k || (!channelwise && m <= 256 && bk == 128 && warps >= 4 && n <= 4096 &&
                            k % bk == 0 && k / bk >= operation.split_k_parts),
                "fused peer split-K requires complete K128 tiles and enough partitions in a narrow Blockwise GEMM");
    TORCH_CHECK(channelwise || protocol.quantize || (bm / wm) * (bn / wn) >= 4 || protocol.packet || protocol.tile_packet,
                "two-warp blockwise tiles require the corrected input mainloop");
    TORCH_CHECK(operation.promotion >= 0 && operation.promotion <= 2 &&
                    (!operation.promotion || (channelwise && k > 4096)),
                "tile-boundary accumulation promotion requires long-K channelwise FP8");
    if (protocol.tile_packet) {
        const bool tail = !channelwise && rows % bm != 0;
        const int packed_rows = tail ? rows : bm;
        const int groups = channelwise ? 1 : k / 128;
        const int64_t codes_bytes = int64_t(packed_rows) * k;
        const int64_t total_bytes = int64_t(m) * (k + groups * sizeof(float));
        const bool aligned_copy = tail ? operation.chunk_rows == rows && !operation.late_wait :
            operation.chunk_rows >= bm && operation.chunk_rows <= rows && operation.chunk_rows % bm == 0;
        TORCH_CHECK(!protocol.quantize && rows % 32 == 0 &&
                        rows <= 32768 && k <= 8192 && k % 512 == 0 &&
                        a.first.storage_offset() == int64_t(rank) * rows * (total_bytes / m) &&
                        bm % 32 == 0 && aligned_copy &&
                        reinterpret_cast<uintptr_t>(a.first.data_ptr()) % 128 == 0 &&
                        static_cast<const char *>(a.first.data_ptr()) + codes_bytes == a.second.data_ptr() &&
                        a.second.stride(0) == 1 && a.second.stride(1) == packed_rows && a.first.storage().nbytes() >= total_bytes,
                    "FP8 rank packet requires aligned rank-local activation tiles and group-major scales");
    }
    const int padding = protocol.packet ? a.first.stride(0) - k : 0;
    const int default_stripe_rows = default_packet_scale_rows(padding);
    const int stripe_rows = std::gcd(rows, default_stripe_rows);
    const bool stripe_chunk = rows < default_stripe_rows ? operation.chunk_rows == rows :
                              stripe_rows == default_stripe_rows && operation.chunk_rows % 32 == 0;
    TORCH_CHECK(!protocol.scale_stripes || (!channelwise && stripe_rows >= 4 && rows % stripe_rows == 0 &&
                    bm % stripe_rows == 0 && !protocol.quantize && warps >= 4 && bk % 128 == 0 &&
                    padding >= 128 && rows <= 32768 && operation.chunk_rows > 0 && operation.chunk_rows <= rows && stripe_chunk),
                "copy-engine scale stripes require complete aligned blockwise panels and native scale-producer warps");
    TORCH_CHECK(!protocol.row_packet ||
                    (padding == 128 && operation.chunk_rows > 0 && operation.chunk_rows <= rows && rows <= 32768),
                "copy-engine FP8 packets require 128-byte padding and valid chunk rows");
    const bool native_cw_wait = channelwise && operation.late_wait && operation.transport == Fp8GemmAGTransport::CopyEngine &&
                                m <= bm && m <= 128 && operation.chunk_rows == rows && operation.local_first;
    TORCH_CHECK(!operation.late_wait || native_cw_wait || protocol.scale_stripes || protocol.tile_packet ||
                    (channelwise && protocol.row_packet),
                "late packet wait requires a supported copy-engine GEMM layout");
    TORCH_CHECK(!operation.local_wave || (operation.local_first && rows % bm == 0 &&
                                  (protocol.scale_stripes || protocol.tile_packet || protocol.row_packet)),
                "a custom CE traversal requires rank-local tiles");
    const int row_tiles = ceil_div(m, bm);
    const int tiles = row_tiles * ceil_div(n, bn), partitions = operation.split_k_parts;
    const int quant_tasks = channelwise ? ceil_div(rows, protocol.pair_rows ? warps / 2 : 1) :
        ceil_div(rows * (k / (protocol.packed ? 512 : 128)), warps);
    const int peer_ctas = protocol.row_chunks ? world * ceil_div(rows, operation.chunk_rows) : world;
    const int comm_ctas = protocol.per_peer ? peer_ctas : 0;
    const int resident_sms = protocol.per_peer || protocol.split_k ? get_num_sms() : sms;
    const int math_tiles = protocol.split_k ? std::min(tiles * partitions, get_num_sms() * 8) : tiles + comm_ctas;
    return Fp8GemmAGLaunchGeometry{n, k, rows, warps, padding, tiles, quant_tasks,
                                  comm_ctas, resident_sms, math_tiles};
}

class Fp8GemmAGPacketRuntime final : public LaunchRuntime<Fp8GemmAGPacketRuntime> {
  public:
    struct Args {
        LaunchArgs launch_args;
        const void* input;
        void* packet;
        const int64_t* epoch_state;
        int rows, k, padding, world, rank, packet_tile_rows, scale_rows, num_sms;
        bool channelwise, rank_packet, rank_tail, cta_per_row, pair_per_row;
        int ready_chunks = 0;
    };
    static auto compile_key(const Args& a) {
        return std::make_tuple(a.k, a.padding, a.channelwise, a.world, a.rank_packet, a.packet_tile_rows,
                              a.rank_tail, a.scale_rows, a.num_sms, a.cta_per_row, a.pair_per_row);
    }
    static std::string generate_impl(const Args& a) {
        return fmt::format(R"(
#include <deep_gemm/gemm_comm/all_gather.cuh>
struct PacketStage {{
    static constexpr int K = {0}, Padding = {1}, World = {2}, NumSms = {3};
    static constexpr int PacketRows = {4}, ScalePanelRows = {5};
    static constexpr bool Channelwise = {6}, ScaleStripes = {7}, RankTail = {8};
    static constexpr bool CtaPerRow = {9}, PairPerRow = {10};
}};
extern "C" __global__ void fp8_quant_packet(const void *input, void *packet, int rows{11}) {{
    deep_gemm::fp8_ag::stage_packet<PacketStage>(input, packet, rows, {12});
}}
)",
                           a.k, a.padding, a.world, a.num_sms, a.rank_packet ? std::max(1, a.packet_tile_rows) : 0,
                           a.scale_rows, int(a.channelwise), int(a.scale_rows > 0), int(a.rank_tail),
                           int(a.cta_per_row), int(a.pair_per_row), a.world ? ", const int64_t *state, int rank, int ready_chunks" : "",
                           a.world ? "state, rank, ready_chunks" : "nullptr, 0");
    }
    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, const Args& a) {
        if (a.world)
            DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, a.input, a.packet, a.rows, a.epoch_state, a.rank, a.ready_chunks));
        else
            DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, a.input, a.packet, a.rows));
    }
};

inline void pack_fp8_gemm_ag(const torch::Tensor& input, const torch::Tensor& packet, bool channelwise,
                             const std::optional<torch::Tensor>& epoch_state, int world, int rank, bool rank_packet,
                             int packet_tile_rows, bool scale_stripes, bool launch = true, int ready_chunks = 0) {
    const int max_k = epoch_state && !channelwise && !rank_packet && !scale_stripes ? 4096 : 8192;
    TORCH_CHECK(input.is_hggc() && input.is_contiguous() && input.dim() == 2 &&
                    input.scalar_type() == torch::kBFloat16 && input.size(0) > 0 && input.size(0) <= 32768 &&
                    input.size(1) > 0 && input.size(1) <= max_k && input.size(1) % 512 == 0,
                "invalid BF16 input for an FP8 AllGather packet");
    const int rows = input.size(0), k = input.size(1);
    const int scale_bytes = sizeof(float) * (channelwise ? 1 : k / 128);
    TORCH_CHECK(packet.dim() == 2 && packet.size(0) == rows, "invalid FP8 packet shape");
    const int padding = packet.size(1) - k;
    const bool valid_layout = rank_packet ? (rows % 32 == 0 && padding == scale_bytes &&
                                  (packet_tile_rows == 0 || (packet_tile_rows >= 32 && packet_tile_rows <= rows &&
                                                           packet_tile_rows % 32 == 0))) :
                                  (packet_tile_rows == 0 && (padding == 32 || padding == 64 || padding == 128 || padding == 256) &&
                                   padding >= scale_bytes);
    TORCH_CHECK(valid_layout &&
                    packet.device() == input.device() && packet.scalar_type() == torch::kUInt8 &&
                    packet.is_contiguous() &&
                    reinterpret_cast<uintptr_t>(input.data_ptr()) % (channelwise ? 8 : 16) == 0 &&
                    reinterpret_cast<uintptr_t>(packet.data_ptr()) % 128 == 0,
                "invalid FP8 AllGather packet layout");
    const int scale_rows = scale_stripes ? std::gcd(rows, default_packet_scale_rows(padding)) : 0;
    TORCH_CHECK(!scale_stripes || (!channelwise && !rank_packet && scale_rows >= 4 && rows % scale_rows == 0 &&
                                  (!epoch_state || padding >= 128)),
                "FP8 scale stripes require complete blockwise row panels");
    if (epoch_state) {
        TORCH_CHECK((world == 2 || world == 4 || world == 8) && rank >= 0 && rank < world && get_num_sms() > 0 &&
                        (padding == 128 || scale_stripes || packet_tile_rows > 0) && epoch_state->device() == input.device() &&
                        epoch_state->is_contiguous() &&
                        epoch_state->scalar_type() == torch::kLong && epoch_state->numel() == 5,
                    "invalid epoch state for FP8 packet copy-engine preparation");
    } else {
        TORCH_CHECK(world == 0 && rank == 0, "FP8 packet rank requires CE epoch state");
    }
    // With a few long rows, assigning a CTA per row lets more warps and CUs pack them.
    const bool cta_per_row = channelwise && k >= 2048 &&
        (rows <= 4 || (k <= 4096 && rows <= get_num_sms()));
    // A pair per row fills more of the first CU wave for the CE pack
    // without launching one CTA for every row of a medium shard.
    const bool pair_per_row = channelwise && !cta_per_row && epoch_state &&
        k >= 2048 && k <= 4096 && rows <= 2 * get_num_sms();
    const int row_groups = channelwise ? (cta_per_row ? 4 : (pair_per_row || k > 4096 ? 2 : 1)) : k / 512;
    const int grid = ceil_div(rows * row_groups, 4) + int(epoch_state.has_value());
    const Fp8GemmAGPacketRuntime::Args args{
        {dim3(grid), dim3(128), 0}, input.data_ptr(), packet.data_ptr(),
        epoch_state ? epoch_state->data_ptr<int64_t>() : nullptr,
        rows, k, padding, world, rank, packet_tile_rows, scale_rows, get_num_sms(),
        channelwise, rank_packet, packet_tile_rows > 0 && rows % packet_tile_rows != 0, cta_per_row, pair_per_row, ready_chunks};
    auto kernel = compiler->build_cached<Fp8GemmAGPacketRuntime>("fp8_quant_packet", args);
    if (launch) Fp8GemmAGPacketRuntime::launch(kernel, args);
}

class Fp8GemmAGStageRuntime final : public LaunchRuntime<Fp8GemmAGStageRuntime> {
  public:
    struct Args {
        LaunchArgs launch_args;
        Fp8GemmAGStageParams kernel_params;
        int bm, num_sms;
        bool bulk_scales;
        bool defer_retirement, pair_rows;
    };
    static auto compile_key(const Args& a) {
        const auto& p = a.kernel_params;
        return std::make_tuple(p.m, p.k, p.world, p.bf16 ? 0 : p.rank, p.groups, p.row_stride, p.group_stride, a.bm, int(a.bulk_scales),
                               bool(p.bf16), a.defer_retirement, a.pair_rows,
                               a.num_sms, a.launch_args.grid_dim.x);
    }
    static std::string generate_impl(const Args& a) {
        const auto& p = a.kernel_params;
        return fmt::format(R"(
#include <deep_gemm/gemm_comm/all_gather.cuh>
struct NativeStage {{
    static constexpr int M = {0}, K = {1}, World = {2}, Rank = {3}, Groups = {4};
    static constexpr int BM = {5}, NumSms = {6}, Blocks = {7};
    static constexpr int64_t RowStride = {8}, GroupStride = {9};
    static constexpr bool Quantize = {10}, BulkScales = {11}, DeferRetirement = {12}, PairRows = {13};
}};
extern "C" __global__ __launch_bounds__(128, 1)
void fp8_ag_ce_stage(deep_gemm::gemm_comm::Fp8GemmAGStageParams p) {{
    deep_gemm::fp8_ag::stage_native<NativeStage>(p);
}}
)",
                           p.m, p.k, p.world, p.bf16 ? 0 : p.rank, p.groups, a.bm, a.num_sms, a.launch_args.grid_dim.x,
                           p.row_stride, p.group_stride, int(bool(p.bf16)), int(a.bulk_scales), int(a.defer_retirement),
                           int(a.pair_rows));
    }
    static void launch_impl(const KernelHandle& k, const LaunchConfigHandle& c, const Args& a) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(k, c, a.kernel_params));
    }
};
inline void stage_fp8_gemm_ag(const torch::Tensor& input, const torch::Tensor& scales, const torch::Tensor& state,
                            int world, int rank, int bm, bool bulk_scales, int num_sms,
                            const std::optional<torch::Tensor>& bf16, bool defer_retirement, bool pair_rows, bool launch = true) {
    TORCH_CHECK(input.is_hggc() && input.is_contiguous() && input.dim() == 2 &&
                    input.scalar_type() == at::ScalarType::Float8_e4m3fn && scales.is_hggc() &&
                    scales.device() == input.device() && scales.dim() == 2 && scales.scalar_type() == torch::kFloat32 &&
                    scales.size(0) == input.size(0) && state.is_hggc() && state.device() == input.device() &&
                    state.scalar_type() == torch::kLong && state.is_contiguous() && state.numel() == 8 &&
                    (world == 2 || world == 4 || world == 8) && rank >= 0 && rank < world,
                "invalid FP8 CE stage operands");
    const int lm = input.size(0), k = input.size(1), groups = scales.size(1);
    TORCH_CHECK(lm > 0 && k > 0 && k % 128 == 0 && (groups == 1 || groups == k / 128) && scales.stride(0) > 0 &&
                    scales.stride(1) > 0,
                "invalid FP8 CE scales");
    const bool dense_scale_bulk = bulk_scales && bf16.has_value() && groups > 1 && bm == lm &&
                                  scales.stride(0) == 1 && scales.stride(1) >= lm * world;
    TORCH_CHECK(bm > 0 && (!bulk_scales || dense_scale_bulk) &&
                    num_sms > 0 && num_sms <= get_num_sms(),
                "invalid FP8 CE stage geometry");
    TORCH_CHECK(!bf16 || (k % 512 == 0 && bf16->is_contiguous() &&
                          bf16->device() == input.device() && bf16->sizes() == input.sizes() &&
                          bf16->scalar_type() == torch::kBFloat16),
                "CE quantization requires contiguous BF16 activations and a supported scale layout");
    TORCH_CHECK(!pair_rows || (bf16 && groups == 1 && k > 2048 && k <= 8192),
                "paired CE rows require channelwise BF16 quantization with 2048 < K <= 8192");
    const int staging_blocks = (lm % bm) ? std::min(16, ceil_div(lm * k / 16, 128)) : 0;
    const int quant_blocks = groups == 1 ? ceil_div(lm, pair_rows ? 2 : k <= 2048 ? 4 : 1) :
                             dense_scale_bulk ? ((lm % 32 ? (lm + 62) / 32 : lm / 32) * groups) :
                             ceil_div(lm * groups, 16);
    const int blocks = bf16 ? std::min(num_sms, quant_blocks) :
                             std::min(num_sms, std::max(1, std::max(ceil_div(lm, 32), staging_blocks)));
    Fp8GemmAGStageRuntime::Args a{{dim3(blocks), dim3(128), 0},
                                {state.data_ptr<int64_t>(), input.data_ptr(), scales.data_ptr<float>(),
                                 bf16 ? bf16->data_ptr() : nullptr, lm * world, k, world, rank, groups,
                                 scales.stride(0), scales.stride(1)},
                                bm,
                                num_sms,
                                bulk_scales,
                                defer_retirement,
                                pair_rows};
    const auto kernel = compiler->build_cached<Fp8GemmAGStageRuntime>("fp8_ag_ce_stage", a);
    if (bf16) {
        a.launch_args.grid_dim.x = num_sms;
        a.launch_args.grid_dim.x = get_gemm_comm_grid(
            kernel, a.launch_args, std::min(num_sms * 4, quant_blocks));
        TORCH_CHECK(a.launch_args.grid_dim.x > 0, "FP8 CE quantization cannot reside");
    }
    if (launch) Fp8GemmAGStageRuntime::launch(kernel, a);
}

struct Fp8GemmAGWorkspace final {
    int m = 0, n = 0, k = 0;
    enum class Kind { Peer, Packet, Native, Prequantized };
    Kind kind = Kind::Prequantized;
    bool channelwise = false;
    int rank = 0, world = 0, num_sms = 0;
    GemmCommTileConfig config;
    torch::Tensor state, codes, scales, packet, send;
    std::shared_ptr<GemmAGTransport> transport;
    Fp8GemmAGKernelConfig operation;
    bool bulk_scales = false;

    template <class Kernel>
    GemmAGResources run(const std::pair<torch::Tensor, torch::Tensor> &a,
                        const std::pair<torch::Tensor, torch::Tensor> &b, const torch::Tensor &out, bool launch,
                        const Kernel &kernel) {
        launch = launch && !is_compile_only();
        TORCH_CHECK(num_sms == get_num_sms(), "FP8 AllGather workspace budget changed");
        const bool raw = kind != Kind::Prequantized;
        TORCH_CHECK(a.first.dim() == 2 && b.first.dim() == 2 && a.second.dim() == 2 && b.second.dim() == 2 &&
                        out.dim() == 2 && a.first.size(0) == m / world && a.first.size(1) == k &&
                        b.first.size(0) == n && b.first.size(1) == k &&
                        b.first.size(0) > 0 && b.first.size(0) % 2 == 0 &&
                        out.size(0) == m && out.size(1) == b.first.size(0),
                    "invalid FP8 AllGather workspace operands");
        TORCH_CHECK(a.first.scalar_type() == (raw ? torch::kBFloat16 : torch::kFloat8_e4m3fn) &&
                        b.first.scalar_type() == torch::kFloat8_e4m3fn &&
                        a.second.scalar_type() == torch::kFloat32 && b.second.scalar_type() == torch::kFloat32 &&
                        out.scalar_type() == torch::kBFloat16 && a.first.is_contiguous() &&
                        b.first.is_contiguous() && out.is_contiguous(), "invalid FP8 AllGather operand layouts");
        for (const auto& tensor : {a.first, a.second, b.first, b.second, out})
            TORCH_CHECK(tensor.is_hggc() && tensor.device() == state.device(),
                        "FP8 AllGather operands must be on the workspace device");
        TORCH_CHECK(kind != Kind::Packet || reinterpret_cast<uintptr_t>(a.first.data_ptr()) % (channelwise ? 8 : 16) == 0,
                    "FP8 packet activation requires 8-byte channelwise or 16-byte blockwise alignment");
        const int groups = channelwise ? 1 : b.first.size(1) / 128;
        TORCH_CHECK(b.second.size(0) == (channelwise ? b.first.size(0) : ceil_div(b.first.size(0), int64_t(128))) &&
                        b.second.size(1) == groups && b.second.is_contiguous() &&
                        (raw || (a.second.size(0) == m / world && a.second.size(1) == groups &&
                                 a.second.stride(0) > 0 && a.second.stride(1) > 0)), "invalid FP8 AllGather scales");
        const bool staged = kind == Kind::Packet || kind == Kind::Native;
        const auto operand = staged ? std::make_pair(codes, scales) : a;
        // Resolve validation, compilation and occupancy before a producer can
        // advance its epoch. A rejected call leaves the workspace reusable.
        const auto consumer = kernel(operand, b, out, *this);
        torch::Tensor bits;
        if (kind == Kind::Native || (kind == Kind::Prequantized && transport))
            bits = operand.first.view(torch::kBFloat16).reshape({m / world, -1});
        if (launch && transport)
            transport->initialize_transport();
        std::optional<GemmAGTransport::Pending> pending;
        GemmAGResources result{};
        const auto run_consumer = [&] { result = inspect_or_launch_gemm_ag(consumer, launch); };
        if (kind == Kind::Packet) {
            const bool rank_packet = operation.transport == Fp8GemmAGTransport::TilePacket;
            const bool scale_stripes = operation.transport == Fp8GemmAGTransport::ScaleStripes;
            pack_fp8_gemm_ag(a.first, packet, channelwise, transport->state,
                                  world, rank, rank_packet, rank_packet ? int(codes.size(0)) : 0, scale_stripes, launch,
                                  ceil_div(m / world, operation.chunk_rows));
            if (launch) pending = transport->enqueue(send, 0, operation.chunk_rows / (rank_packet ? 32 : 1), true, run_consumer);
        } else if (kind == Kind::Native || (kind == Kind::Prequantized && transport)) {
            const bool raw = kind == Kind::Native;
            stage_fp8_gemm_ag(operand.first, operand.second, state, world, rank, raw ? m / world : std::get<1>(config),
                            bulk_scales, num_sms, raw ? std::optional<torch::Tensor>(a.first) : std::nullopt,
                            raw, raw && channelwise && k > 2048, launch);
            if (launch) {
                pending = transport->enqueue(bits, 0, operation.chunk_rows, true, run_consumer);
            }
        }
        if (!pending) run_consumer();
        if (pending)
            transport->finish(*pending, kind != Kind::Prequantized, kind == Kind::Prequantized);
        return result;
    }
};

inline std::shared_ptr<Fp8GemmAGWorkspace> make_fp8_gemm_ag_workspace(const pybind11::dict& data) {
    const auto kind = data["kind"].cast<std::string>();
    auto p = std::make_shared<Fp8GemmAGWorkspace>();
    using Kind = Fp8GemmAGWorkspace::Kind;
    TORCH_CHECK(kind == "peer" || kind == "packet" || kind == "native" || kind == "prequantized",
                "invalid FP8 AllGather workspace kind");
    p->kind = kind == "peer" ? Kind::Peer : kind == "packet" ? Kind::Packet :
              kind == "native" ? Kind::Native : Kind::Prequantized;
    p->channelwise = data["channelwise"].cast<bool>();
    p->m = data["m"].cast<int>();
    p->n = data["n"].cast<int>();
    p->k = data["k"].cast<int>();
    p->rank = data["rank"].cast<int>();
    p->world = data["world"].cast<int>();
    p->num_sms = data["num_sms"].cast<int>();
    p->config = data["config"].cast<GemmCommTileConfig>();
    p->state = data["state"].cast<torch::Tensor>();
    p->transport = gemm_ag_transport(data, "transport");
    p->codes = gemm_ag_field<torch::Tensor>(data, "codes");
    p->scales = gemm_ag_field<torch::Tensor>(data, "scales");
    p->packet = gemm_ag_field<torch::Tensor>(data, "packet");
    p->send = gemm_ag_field<torch::Tensor>(data, "send");
    const auto transport = gemm_ag_field<std::string>(data, "transport_kind", "peer");
    const auto producer = gemm_ag_field<std::string>(data, "producer", "ready");
    static const std::unordered_map<std::string, Fp8GemmAGTransport> transports{
        {"peer", Fp8GemmAGTransport::Peer}, {"ce", Fp8GemmAGTransport::CopyEngine},
        {"row_packet", Fp8GemmAGTransport::RowPacket}, {"tile_packet", Fp8GemmAGTransport::TilePacket},
        {"scale_stripes", Fp8GemmAGTransport::ScaleStripes}};
    static const std::unordered_map<std::string, Fp8GemmAGProducer> producers{
        {"ready", Fp8GemmAGProducer::Ready}, {"packed", Fp8GemmAGProducer::Packed},
        {"peer", Fp8GemmAGProducer::Peer}};
    TORCH_CHECK(transports.count(transport) && producers.count(producer), "unknown FP8 AllGather protocol");
    p->operation.transport = transports.at(transport);
    if (p->transport)
        p->transport->binary_ready = p->channelwise && p->operation.transport == Fp8GemmAGTransport::RowPacket;
    p->operation.producer = producers.at(producer);
    p->operation.producer_ctas = gemm_ag_field<int>(data, "producer_ctas");
    p->operation.chunk_rows = gemm_ag_field<int>(data, "chunk_rows");
    p->operation.split_k_parts = gemm_ag_field<int>(data, "split_k_parts", 1);
    p->operation.promotion = gemm_ag_field<int>(data, "promotion");
    p->operation.warp_k = gemm_ag_field<int>(data, "warp_k", 1);
    p->operation.local_first = gemm_ag_field<bool>(data, "local_first");
    p->operation.late_wait = gemm_ag_field<bool>(data, "ce_late_wait");
    p->operation.local_wave = gemm_ag_field<bool>(data, "local_wave");
    p->operation.native_mma = gemm_ag_field<bool>(data, "native_mma");
    p->bulk_scales = gemm_ag_field<bool>(data, "bulk_scales");
    return p;
}

inline pybind11::dict fp8_gemm_ag_config_dict(const Fp8GemmAGConfig& plan) {
    pybind11::dict options;
    options["config"] = plan.config ? pybind11::cast(*plan.config) : pybind11::none();
    options["family"] = plan.family == Fp8GemmAGFamily::Peer ? "peer" :
                         plan.family == Fp8GemmAGFamily::Native ? "native" : "packet";
    if (plan.family == Fp8GemmAGFamily::Peer) {
        options["producer"] = plan.producer == Fp8GemmAGProducer::Packed ? "packed" : "peer";
        if (plan.actors) options["actors"] = plan.actors;
        if (plan.chunk_rows) options["chunk_rows"] = plan.chunk_rows;
        if (plan.warp_k != 1) options["_cw_warp_k"] = plan.warp_k;
        if (plan.promotion) options["_cw_tile_promotion"] = plan.promotion;
        if (plan.native_mma) options["_bw_native_mma"] = true;
        if (plan.split_k_parts > 1) options["_split_k_parts"] = plan.split_k_parts;
    } else if (plan.family == Fp8GemmAGFamily::Native) {
        options["chunk_rows"] = plan.chunk_rows;
        if (plan.bulk_scales) options["_bulk_scale_push"] = true;
    } else {
        options["_ce_chunk_rows"] = plan.chunk_rows;
        if (plan.late_wait) options["_ce_late_wait"] = true;
        if (plan.rank_packet) options["_rank_packet"] = true;
        if (plan.warp_k != 1) options["_cw_ce_warp_k"] = plan.warp_k;
        if (plan.promotion) options["_cw_tile_promotion"] = plan.promotion;
        if (plan.local_wave) options["_ce_local_wave"] = true;
        if (plan.padding != 128) options["_packet_padding"] = plan.padding;
        if (plan.scale_stripes) options["_scale_stripes"] = plan.scale_stripes;
    }
    return options;
}

} // namespace deep_gemm::gemm_comm
