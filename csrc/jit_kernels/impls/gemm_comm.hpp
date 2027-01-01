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

#include <ATen/cuda/CUDAEvent.h>
#include <hggc.h>
#include <hggc_runtime_api.h>
#include "ppu0010/bf16_gemm.hpp"
#include "ppu0015/fp8_gemm.hpp"
#include <deep_gemm/common/utils_cutlass3.cuh>
#include <numeric>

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

// A context owns its cache. Only a miss may choose a tile or allocate communication storage.
template <class Value, class Options = std::tuple<>>
class GemmCommConfigCache {
    using Key = std::tuple<GemmCommKind, int, int, int, int, int, Options>;
    std::map<Key, Value> entries;

  public:
    template <class Select>
    Value& get(GemmCommKind kind, GemmCommShape shape, int world, const Options& options, Select&& select) {
        Key key{kind, shape.m, shape.n, shape.k, world, get_num_sms(), options};
        if (const auto cached = entries.find(key); cached != entries.end())
            return cached->second;
        return entries.emplace(std::move(key), select()).first->second;
    }
};

using GemmRSConfigCache = GemmCommConfigCache<GemmRSConfig, bool>;

inline const GemmRSConfig& get_gemm_rs_config(GemmRSConfigCache& cache, GemmCommKind kind,
                                              GemmCommShape shape, int world, bool b_n_major = false) {
    return cache.get(kind, shape, world, b_n_major, [&] {
        return select_gemm_rs_config(kind, shape, world, std::nullopt, b_n_major);
    });
}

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

// Validate storage on the original views before resolving any lazy input signs.
inline std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> prepare_bf16_comm_operands(
        const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& out, bool launch) {
    TORCH_CHECK(!out.is_neg(), "BF16 communication output must not be a lazy negative view");
    if (!launch) return {a, b, out};
    TORCH_CHECK(!out.is_inference() || c10::InferenceMode::is_enabled(),
                "Inplace update to inference tensor outside InferenceMode is not allowed.");
    // As in dense BF16, dispatch modes must see the write before saved storage changes.
    return {a.is_neg() ? a.resolve_neg() : a, b.is_neg() ? b.resolve_neg() : b,
            at::isTensorSubclassLike(out) ? torch::empty_like(out) : out};
}

inline void finish_bf16_comm_output(const torch::Tensor& out, const torch::Tensor& target, bool raw_store = true) {
    if (!out.is_same(target))
        out.copy_(target);
    else if (raw_store)
        record_bf16_output_write(out);
}

inline GemmCommShape validate_gemm_rs_operands(const torch::Tensor& a, const torch::Tensor& b,
                                            const torch::Tensor& out, int world, torch::ScalarType dtype,
                                            bool b_n_major = false) {
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "GEMM/RS requires matrix operands");
    TORCH_CHECK(!b_n_major || is_ppu1v5_device(), "BF16 NN GEMM/RS requires PPU0015");
    constexpr int limit = std::numeric_limits<int>::max() - 4096;
    const auto n = b.size(b_n_major ? 1 : 0);
    TORCH_CHECK(a.size(0) <= limit && n <= limit && a.size(1) <= limit && a.size(1) == b.size(b_n_major ? 0 : 1),
                "GEMM/RS requires matching K and int32 tile and loop dimensions");
    const GemmCommShape shape{int(a.size(0)), int(n), int(a.size(1))};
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

using GemmCommFp8Operand = std::pair<torch::Tensor, torch::Tensor>;

inline bool validate_gemm_rs_scales(const GemmCommFp8Operand& a, const GemmCommFp8Operand& b,
                                   const GemmCommShape& shape) {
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
                                      const GemmCommLaunchPlan<Runtime>* local = nullptr, bool b_n_major = false) {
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
            if (b_n_major)
                profile.add_params("layout", "nn");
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

inline GemmCommKind gemm_comm_kind(const std::string& kind) {
    if (kind == "bf16") return GemmCommKind::BF16;
    if (kind == "fp8_channelwise") return GemmCommKind::FP8Channelwise;
    TORCH_CHECK(kind == "fp8_blockwise", "invalid GEMM communication precision");
    return GemmCommKind::FP8Blockwise;
}

template <class Cache>
struct GemmCommContext {
    GemmCommContext(int device, int rank, int world, int64_t max_rows)
        : device(device), rank(rank), world(world), max_rows(max_rows) {
        TORCH_CHECK(rank >= 0 && rank < world && max_rows > 0, "invalid GEMM communication context");
    }

    void validate_device(const torch::Tensor& input) const {
        TORCH_CHECK(input.get_device() == device && at::cuda::current_device() == device,
                    "GEMM communication requires the workspace device to be current");
    }

    const int device, rank, world;
    const int64_t max_rows;
    Cache configs;
};

struct GemmRSContext : GemmCommContext<GemmRSConfigCache> {
    GemmRSContext(int device, int rank, int world, int64_t max_rows, int64_t max_cols,
                  std::optional<torch::Tensor> buffer, std::optional<torch::Tensor> state)
        : GemmCommContext(device, rank, world, max_rows), max_cols(max_cols),
          buffer(buffer.value_or(torch::Tensor{})), state(state.value_or(torch::Tensor{})) {}

    void validate(const GemmCommShape& shape, const torch::Tensor& input, bool launch = true) const {
        validate_device(input);
        TORCH_CHECK(shape.m <= max_rows && shape.n <= max_cols, "operand shape exceeds GEMM/RS workspace capacity");
        if (world > 1) {
            TORCH_CHECK(!launch || buffer.defined(), "GEMM/RS launch requires allocated workspace storage");
            validate_gemm_rs_state(state, input, rank, world);
        }
    }

    const int64_t max_cols;
    const torch::Tensor buffer, state;
};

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
void ppu0015_{0}_ag_dma_epoch(deep_gemm::gemm_comm::AgEpochParams p) {{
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
void ppu0015_wait_ag_dma_peer(deep_gemm::gemm_comm::AgPeerWaitParams p) {
    deep_gemm::gemm_comm::wait_ag_peer(p);
}
)";
    }
    static void launch_impl(const KernelHandle& k, const LaunchConfigHandle& c, const Args& a) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(k, c, a.kernel_params));
    }
};

inline void all_gather_wait_peer(const torch::Tensor& state, int rank, int rows, bool launch,
                                 int chunk_rows, int world, bool binary_ready = false) {
    TORCH_CHECK(state.is_cuda() && state.is_contiguous() && state.scalar_type() == torch::kLong && state.numel() == 5 &&
                    (world == 2 || world == 4 || world == 8) && rank >= 0 && rank < world &&
                    rows > 0 && rows <= 32768 && chunk_rows > 0 && chunk_rows <= rows,
                "invalid AllGather peer wait arguments");
    const GemmAGPeerWaitRuntime::Args a{{dim3(1), dim3(32), 0},
                                     {state.data_ptr<int64_t>(), rank, world, ceil_div(rows, chunk_rows), binary_ready}};
    const auto& kernel = compiler->build_cached<GemmAGPeerWaitRuntime>("ppu0015_wait_ag_dma_peer", a);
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
void ppu0015_advance_ag_dma_peer(deep_gemm::gemm_comm::AgEpochParams p) {{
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
    TORCH_CHECK(state.is_cuda() && state.is_contiguous() && state.scalar_type() == torch::kLong && state.numel() == 5 &&
                    get_num_sms() > 0 && (world == 2 || world == 4 || world == 8) && rank >= 0 && rank < world,
                "invalid AllGather deferred prepare arguments");
    const GemmAGPeerAdvanceRuntime::Args a{{dim3(1), dim3(32), 0}, {state.data_ptr<int64_t>(), rank, chunks},
                                       world, get_num_sms(), binary_ready};
    const auto& kernel = compiler->build_cached<GemmAGPeerAdvanceRuntime>("ppu0015_advance_ag_dma_peer", a);
    if (launch)
        GemmAGPeerAdvanceRuntime::launch(kernel, a);
}

inline void all_gather_epoch(const torch::Tensor &state, int rank, int world, int num_sms, bool finish,
                             bool launch = true) {
    TORCH_CHECK(state.is_cuda() && state.is_contiguous() && state.scalar_type() == torch::kLong && state.numel() == 5 &&
                    (world == 2 || world == 4 || world == 8) && rank >= 0 && rank < world && num_sms > 0 &&
                    num_sms <= get_num_sms(),
                "invalid AllGather epoch state/group");
    const GemmAGEpochRuntime::Args a{{dim3(1), dim3(32), 0}, {state.data_ptr<int64_t>(), rank}, world, num_sms, finish};
    const auto& kernel =
        compiler->build_cached<GemmAGEpochRuntime>(finish ? "ppu0015_finish_ag_dma_epoch" : "ppu0015_prepare_ag_dma_epoch", a);
    if (launch)
        GemmAGEpochRuntime::launch(kernel, a);
}

// Keep the TP8 stream budget and divide it evenly among rank slots.
// Smaller groups can pipeline more chunks without extra peer traffic.
constexpr int kGemmAGCopyStreams = 16;

inline int gemm_ag_copy_stream(int rank, int peer, int chunk, int queues) {
    return peer * queues + (unsigned(chunk) + rank) % queues;
}

inline void enqueue_all_gather_copies(const torch::Tensor& input, const torch::Tensor& epoch,
                                      const std::vector<uint64_t> &payloads, const std::vector<uint64_t> &flags,
                                      const std::vector<uint64_t> &streams, int rank, int world, int capacity,
                                      int chunk_rows, int queues, bool binary_ready) {
    const bool destination_major = input.dim() == 3;
    TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.scalar_type() == torch::kBFloat16 &&
                    (input.dim() == 2 || (destination_major && input.size(0) == world)) &&
                    input.size(-2) > 0 && input.size(-2) <= INT_MAX && input.size(-1) > 0 && input.size(-1) <= INT_MAX,
                "invalid collective copy source");
    TORCH_CHECK(epoch.is_cuda() && epoch.device() == input.device() && epoch.is_contiguous() &&
                    epoch.scalar_type() == torch::kInt && epoch.numel() == 1 &&
                    (world == 2 || world == 4 || world == 8) && rank >= 0 && rank < world &&
                    capacity >= input.size(-2) && chunk_rows > 0 && payloads.size() == size_t(world) &&
                    flags.size() == size_t(world) && streams.size() == kGemmAGCopyStreams &&
                    queues > 0 && queues <= kGemmAGCopyStreams / world,
                "invalid AllGather copy plan");
    for (int peer = 0; peer < world; ++peer)
        TORCH_CHECK(payloads[peer] && flags[peer], "null AllGather copy address");
    for (auto stream : streams)
        TORCH_CHECK(stream, "null AllGather copy stream");
    const int rows = int(input.size(-2)), k = int(input.size(-1));
    const int chunks = int((int64_t(rows) + chunk_rows - 1) / chunk_rows);
    const size_t packet_row_bytes = size_t(k) * 2;
    const auto src = reinterpret_cast<HGdeviceptr>(input.data_ptr());
    const auto stamp = reinterpret_cast<HGdeviceptr>(epoch.data_ptr<int>());
    // Submit each chunk to all peers before starting the next one. This
    // lets every rank consume the first tiles while later copies are queued.
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int begin = chunk * chunk_rows;
        const int count = std::min(chunk_rows, rows - begin);
        const size_t offset = (size_t(rank) * rows + begin) * packet_row_bytes;
        const int64_t flag_offset = (int64_t(rank) * capacity + chunk) * 128;
        for (int step = 1; step < world; ++step) {
            const int peer = (rank - step + world) % world;
            const int index = gemm_ag_copy_stream(rank, peer, chunk, queues);
            const auto stream = reinterpret_cast<HGstream>(streams[index]);
            const auto dst = HGdeviceptr(payloads[peer]) + offset;
            const size_t source_row = (destination_major ? size_t(peer) * rows : 0) + begin;
            DG_HGGC_DRIVER_CHECK(hgMemcpyAsync(dst, src + source_row * packet_row_bytes, count * packet_row_bytes, stream));
            const auto flag = HGdeviceptr(flags[peer]) + flag_offset;
            // Publish readiness on the same stream as the payload.
            if (binary_ready)
                DG_HGGC_DRIVER_CHECK(hgStreamWriteValue32(stream, flag, 1, 0));
            else
                DG_HGGC_DRIVER_CHECK(hgMemcpyAsync(flag, stamp, sizeof(int), stream));
        }
    }
}


inline void require_gemm_ag_warmup() {
    hggcStreamCaptureStatus capture;
    DG_HGGC_RUNTIME_CHECK(hggcStreamIsCapturing(current_stream(), &capture));
    TORCH_CHECK(capture == hggcStreamCaptureStatusNone, "warm the AllGather workspace before Graph capture");
}

class GemmAGTransport {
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
        std::vector<std::unique_ptr<CopyStream>> owners;
        std::vector<uint64_t> handles;
        std::vector<c10::cuda::CUDAStream> wrapped;
        // HGGC schedules copies without explicit channel hints.
        for (int i = 0; i < kGemmAGCopyStreams; ++i) {
            auto owner = std::make_unique<CopyStream>(device);
            DG_HGGC_RUNTIME_CHECK(hggcStreamCreateWithFlags(&owner->value, hggcStreamNonBlocking));
            handles.push_back(reinterpret_cast<uint64_t>(owner->value));
            wrapped.push_back(c10::cuda::getStreamFromExternal(owner->value, device));
            owners.push_back(std::move(owner));
        }
        copy_streams = std::move(owners);
        streams = std::move(handles);
        torch_streams = std::move(wrapped);
    }

    // Copy streams join the caller stream through framework events, preserving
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
            auto initialize_once = std::move(initialize);
            initialize = pybind11::none();
            try {
                initialize_once(pybind11::cpp_function([this](const torch::Tensor &source, int chunk_rows) {
                    finish(enqueue(source, 0, chunk_rows), false, true);
                }));
            } catch (...) {
                initialize = std::move(initialize_once);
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
        const int chunks = ceil_div(rows, chunk_rows);
        if (!prepared)
            prepare(true, chunks);
        // One stream-ordered event per copy stream suffices across calls and
        // retained Graphs. Each workspace owns its transport and event set.
        if (!transfer_events) {
            require_gemm_ag_warmup();
            auto events = std::make_shared<Events>();
            for (int index = 0; index <= kGemmAGCopyStreams; ++index)
                events->create();
            transfer_events = std::move(events);
        }
        const auto& events = transfer_events;
        const auto ready = events->values[0].get();
        ready->record(at::cuda::getCurrentCUDAStream());
        // Short shards cannot amortize extra stream joins. Beyond double
        // buffering, assign at least four chunks to each additional stream.
        const int queues = std::clamp(chunks / 4, 2, kGemmAGCopyStreams / world);
        const int active_queues = std::min(queues, chunks);
        std::vector<int> active;
        for (int step = 1; step < world; ++step) {
            const int peer = (rank - step + world) % world;
            for (int chunk = 0; chunk < active_queues; ++chunk)
                active.push_back(gemm_ag_copy_stream(rank, peer, chunk, queues));
        }
        for (int index : active)
            ready->block(torch_streams[index]);
        // The local staging copy and peer transfers only read the input.
        // Keep the copy ordered before the consumer on the current stream.
        if (block_m && rows % block_m) {
            TORCH_CHECK(input.dim() == 2, "partial AllGather owner requires a matrix");
            payloads[rank].narrow(0, int64_t(rank) * rows * k, int64_t(rows) * k).copy_(input.reshape({-1}), true);
        }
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
                                 queues, binary_ready);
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
            all_gather_wait_peer(state, rank, pending.rows, true, pending.chunk_rows, world, true);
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

struct Fp8GemmAGWorkspace;

// Plan entries borrow tensors. The symmetric owner outlives all plans and
// retained Graphs. Only cold allocation and rendezvous cross into Python.
struct GemmAGBuffer {
    pybind11::object owner;
    torch::Tensor buffer, peers, flag_peers, epochs, state;
    std::vector<torch::Tensor> payloads, flags;
    int capacity = 0;

    std::shared_ptr<GemmAGTransport> transport(int rank, bool retire = false) const {
        const int world = int(payloads.size());
        auto result = std::make_shared<GemmAGTransport>(state, epochs, payloads, flags, rank, world,
                                                        capacity, get_num_sms(), retire, world == 8);
        if (world == 8)
            result->initialize = owner.attr("_initialize_transport");
        return result;
    }
};

struct Bf16ResidentGrid {
    int tiles, parts, blocks;
};

inline Bf16ResidentGrid bf16_resident_grid(int m, int n, const ResidentTile& tile,
                                          bool persistent, bool tiny, int sms) {
    const auto& [bm, bn, wm, wn, stages, copies] = tile;
    const int tiles = ceil_div(m, bm) * ceil_div(n, bn);
    const int parts = tiny ? tiny_bf16_parts(m) : 1;
    return {tiles, parts, persistent ? std::min(sms, tiles) : tiles * parts + (tiny ? copies : 0)};
}

struct GemmAGStorage {
    using Tensor = torch::Tensor;
    static constexpr int64_t flag_bytes = 128;
    pybind11::object owner;
    int rank, world, max_rows, k, num_sms;
    bool ce_available = owner.attr("ce_available").cast<bool>();

    // Native FP8 plans share a single publication/retirement sequence. Each
    // staging grid has its own CTA tickets, including after a Graph replay.
    struct Native {
        GemmAGBuffer data;
        Tensor scales, scale_peers;
        std::shared_ptr<GemmAGTransport> transport;
    };
    std::optional<Native> native = std::nullopt;

    // Row packets use binary readiness. Tile packets use epoch counters.
    // Reuse storage across M and N without mixing the two protocols.
    struct Packet {
        GemmAGBuffer data;
        std::shared_ptr<GemmAGTransport> transport;
    };
    std::optional<Packet> row_packet, tile_packet;

    // Two alternating M*K phases share tickets only when the same number of
    // CTAs advance them, with the same producer count and flag protocol.
    using ResidentLayout = std::tuple<int, int, int, bool, bool>;
    std::map<ResidentLayout, Tensor> resident_states{};

    Tensor resident(GemmCommShape shape, const Bf16GemmAGConfig& plan) {
        const auto& tile = plan.resident.value();
        const bool tiny = plan.block_k == kTinyBf16K;
        const auto grid = bf16_resident_grid(shape.m, shape.n, tile, plan.persistent, tiny, num_sms);
        const ResidentLayout layout{shape.m, grid.blocks, std::get<5>(tile), plan.persistent, tiny};
        auto& state = resident_states[layout];
        if (!state.defined())
            state = carrier(2LL * shape.m, k).state;
        return state;
    }

    static int64_t align(int64_t n, int64_t unit) {
        return (n + unit - 1) / unit * unit;
    }

    static int64_t ptr(const Tensor& tensor) {
        return reinterpret_cast<int64_t>(tensor.data_ptr());
    }

    void retain(const std::vector<Tensor>& tensors, const std::vector<Tensor>& counters = {}) const {
        owner.attr("retain")(tensors, counters);
    }

    GemmAGBuffer allocate(int64_t bytes, int64_t clear_from) const {
        TORCH_CHECK(bytes > 0 && clear_from >= 0 && clear_from < bytes, "invalid AllGather allocation");
        GemmAGBuffer b;
        b.owner = owner.attr("allocate")(bytes, clear_from);
        b.buffer = b.owner.attr("buffer").cast<Tensor>();
        b.peers = b.owner.attr("_peers").cast<Tensor>();
        return b;
    }

    GemmAGBuffer carrier(int64_t rows, int64_t width) const {
        const int64_t capacity = (rows + world - 1) / world;
        const int64_t lines = world * capacity + 1 + world * num_sms;
        TORCH_CHECK(lines <= INT_MAX / 32 && width <= (INT64_MAX - lines * flag_bytes - 256) / 2 / rows,
                    "AllGather workspace exceeds readiness or payload indexing");
        const int64_t phase = align(rows * width, 128);
        const int64_t offset = phase * 2;
        const int64_t bytes = lines * flag_bytes;
        auto b = allocate(offset + bytes, offset);
        b.capacity = int(capacity);
        for (const auto& v : b.owner.attr("_views").cast<std::vector<Tensor>>()) {
            b.payloads.push_back(v.narrow(0, 0, offset).view(torch::kBFloat16));
            b.flags.push_back(v.narrow(0, offset, bytes).view(torch::kInt32));
        }
        b.flag_peers = b.peers + offset;
        b.epochs = torch::zeros({num_sms}, b.peers.options());
        b.state = torch::tensor({ptr(b.peers), ptr(b.flag_peers), ptr(b.epochs), phase, capacity}, b.peers.options());
        retain({b.flag_peers, b.state}, {b.epochs, b.flags.at(rank)});
        b.owner.attr("bind")(rows, width, capacity, b.epochs, b.flags[rank]);
        owner.attr("carriers").attr("append")(b.owner);
        return b;
    }

    std::pair<Tensor, Tensor> peer(GemmCommShape shape, int groups, int chunk_rows, int parts,
                                   int tiles, bool per_peer, bool inline_producer) const {
        const auto [m, n, width] = shape;
        const int rows = m / world;
        const int64_t offset = align(int64_t(m) * width, 512);
        const int64_t phase = align(offset + align(m, 32) * groups * sizeof(float), 512);
        const int64_t chunks = chunk_rows ? ceil_div(rows, chunk_rows) : 1;
        const int64_t bytes = world * (chunks + 1) * flag_bytes;
        // Clear both scale tails and readiness flags before advertising either phase.
        auto b = allocate(2 * phase + bytes, offset);
        auto flags = b.buffer.narrow(0, 2 * phase, bytes);
        auto flag_peers = b.peers + 2 * phase;
        auto tickets = torch::zeros({num_sms * 8}, b.peers.options());
        auto counts = torch::zeros({world * chunks + (inline_producer ? 2 : 1)}, b.peers.options());
        auto scales = torch::empty({rows, groups}, b.buffer.options().dtype(torch::kFloat32));
        std::vector<int64_t> words{ptr(b.peers), ptr(flag_peers), ptr(tickets), ptr(counts), phase, offset,
                                   scales.stride(0), per_peer ? rank : scales.stride(1)};
        if (parts > 1) {
            auto partials = torch::empty({parts, m, n}, scales.options());
            auto arrivals = torch::zeros({tiles}, b.peers.options());
            words.insert(words.end(), {ptr(partials), ptr(arrivals)});
            retain({partials}, {arrivals});
        }
        auto state = torch::tensor(words, b.peers.options());
        retain({flag_peers, state, scales}, {flags, tickets, counts});
        owner.attr("peer_counters") = pybind11::make_tuple(flags, tickets, counts);
        return {state, scales};
    }

    void prepare_native(Fp8GemmAGWorkspace& plan, int groups, int bm, bool quantize);
    void prepare_packet(Fp8GemmAGWorkspace& plan, int groups, int padding, int tile);
};

using GemmAGResources = std::tuple<int, int, int, int>;

inline void log_gemm_ag_tile(const GemmCommTileConfig& config) {
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    printf("ThreadblockShape[%d, %d, %d], WarpShape[%d, %d], num_stages:%d, num_sms:%d\n",
           bm, bn, bk, wm, wn, stages, sms);
}

// One range spans transport and math. Only caller overrides are replay
// inputs: forcing the automatically selected tile would bypass dispatch.
template <class Context, class Launch>
inline GemmAGResources launch_gemm_ag(const Context& ctx, GemmCommShape shape, bool launch,
                                     const std::optional<GemmCommTileConfig>& configs, int chunk_rows,
                                     const char* route, const Launch& run, bool b_n_major = false) {
    if (!launch) return run();
    if (get_env<int>("show_log", 0))
        printf("[AllGatherGemm] rank:%d, TP:%d, problem:[%d, %d, %d], path:%s\n",
               ctx.rank, ctx.world, shape.m, shape.n, shape.k, route);
    if (!profiling_enabled()) return run();
    const bool bf16 = ctx.kind == GemmCommKind::BF16;
    DgProfParam profile("AllGatherGemm", bf16 ? "bf16" : "fp8");
    profile.add_params("quant_type", bf16 ? "non_quantized" : ctx.channelwise() ? "channel" : "block")
        .add_params("m", shape.m).add_params("n", shape.n).add_params("k", shape.k)
        .add_params("tp", ctx.world).add_params("rank", ctx.rank)
        .add_params("num_sms", ctx.num_sms).add_params("route", route);
    if (!bf16)
        profile.add_params("quantize", ctx.n != 0);
    if (b_n_major)
        profile.add_params("layout", "nn");
    if (bf16 && ctx.transport && !ctx.transport->retire_during_prepare)
        profile.add_params("backend", "ce");
    if (ctx.compute_sms)
        profile.add_params("compute_sms", ctx.compute_sms);
    if (chunk_rows)
        profile.add_params("chunk_rows", chunk_rows);
    if (configs) {
        const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = *configs;
        profile.add_params("configs", fmt::format("[{},{},{},{},{},{},{}]", sms, bm, bn, bk, wm, wn, stages));
    }
    auto guard = show_gemm_ut(profile);
    return run();
}

inline int default_packet_scale_rows(int padding) {
    return std::min(32, padding / int(sizeof(float)));
}

template <class Runtime, class Args>
inline auto inspect_or_launch_gemm_ag(const std::shared_ptr<KernelRuntime>& runtime,
                                         const Args& args, bool launch) {
    int registers = 0, local_bytes = 0;
    if (launch)
        Runtime::launch(runtime, args);
    const bool show_log = launch && get_env<int>("show_log", 0);
    if (!launch || show_log) {
        TORCH_CHECK(hgFuncGetAttribute(&registers, HG_FUNC_ATTRIBUTE_NUM_REGS, runtime->kernel) == HGGC_SUCCESS &&
                        hgFuncGetAttribute(&local_bytes, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, runtime->kernel) ==
                            HGGC_SUCCESS,
                    "failed to inspect AllGather GEMM kernel resources");
    }
    if (show_log)
        printf("threadblock_count:%u, threads:%u, SMSIZE:%d, vreg:%d, stack:%d\n",
               args.launch_args.grid_dim.x, args.launch_args.block_dim.x, args.launch_args.smem_size,
               registers, local_bytes);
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
        Fp8GemmAGProtocol protocol;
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
        return a.protocol.per_peer ? -1 : a.rank;
    }
    static auto compile_key(const Args& a) {
        return std::make_tuple(Native::compile_key(a), a.m, a.n, a.k, compiled_rank(a), a.world,
                               a.operation.transport, a.operation.producer, a.operation.prequantized,
                               a.operation.producer_ctas, a.operation.chunk_rows, a.operation.split_k_parts,
                               a.operation.local_first, a.packet_padding, a.operation.late_wait,
                               a.operation.local_wave, a.operation.native_mma, ce_column_expand(a),
                               a.kernel_params.hw_info.cu_count);
    }
    static bool use_ce_column_reuse(const Args& a) {
        const auto& protocol = a.protocol;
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
        const auto& protocol = a.protocol;
        return !Channelwise && !protocol.inline_producer && a.operation.transport == Fp8GemmAGTransport::CopyEngine &&
               geometry(a).static_native_shape();
    }
    static std::string problem_declaration(const Args &a) {
        const auto& p = a.protocol;
        const bool rank_tail = !Channelwise && p.tile_packet && a.m / a.world % a.launch_info.block_m;
        const bool producer_wait = !Channelwise && a.operation.late_wait;
        const bool ordered =
            ((!Channelwise && a.m <= a.launch_info.block_m) || a.operation.native_mma) &&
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
    static constexpr int CopyCTAs = {3}, ChunkRows = {4}, SplitK = {5}, RowWarps = {6};
    static constexpr int PacketPadding = {7}, PacketRows = {8}, ScalePanelRows = {9}, ScaleStripes = {10};
    static constexpr bool LocalFirst = {11}, LocalWave = {12}, NativeMma = {13};
    static constexpr bool PacketLateWait = {14}, ProducerWait = {15}, OrderedPhases = {16};
    static constexpr bool StaticNativeShape = {17}, PrefetchAllB = {18}, WeightHint = {19}, ColumnReuse = {20};
    static constexpr int ColumnExpand = {29}, NumSms = {30};
    static constexpr bool Prequantized = {31};
}};
using AllGather = gemm_comm::Fp8GemmAGProblem<{21},{22},{23},{24},{25},{26},{27},{28},AllGatherPolicy>;
)",
            int(Channelwise), transport[int(a.operation.transport)], producer[int(a.operation.producer)],
            a.operation.producer_ctas, a.operation.chunk_rows, p.split_k ? a.operation.split_k_parts : 0,
            per_row       ? 4
            : p.pair_rows ? 2
                          : int(p.warp_rows),
            a.packet_padding, p.tile_packet ? (rank_tail ? a.m / a.world : a.launch_info.block_m) : 0,
            p.scale_stripes ? std::gcd(a.m / a.world, default_packet_scale_rows(a.packet_padding)) : 0,
            p.scale_stripes && producer_wait ? 2 : 0, int(a.operation.local_first), int(a.operation.local_wave),
            int(a.operation.native_mma), int(a.operation.late_wait), int(producer_wait),
            int(ordered || (Channelwise && p.per_peer)), int(use_static_native_shape(a)),
            int(p.blockwise_prefetch || (producer_wait && geometry(a).prefetch_all_weights())),
            int(!producer_wait && (p.scale_stripes || (!Channelwise && p.tile_packet))),
            int(use_ce_column_reuse(a)), a.m, a.n, a.k, a.world, compiled_rank(a),
            a.launch_info.block_m, a.launch_info.block_n, a.launch_info.block_k, ce_column_expand(a),
            a.kernel_params.hw_info.cu_count, int(a.operation.prequantized));
    }

    static std::string generate_impl(const Args& a) {
        const auto& p = a.protocol;
        typename Native::SourceConfig source;
        source.declarations = problem_declaration(a);
        source.kernel_arguments = "AllGather, ";
        const bool late_panel = !Channelwise && a.operation.late_wait && !p.scale_stripes;
        const bool async_stripes = p.scale_stripes && !a.operation.late_wait;
        const bool native_bounds =
            a.operation.native_mma ||
            (!Channelwise && ((a.operation.transport == Fp8GemmAGTransport::CopyEngine && !a.operation.late_wait) ||
                              async_stripes || (p.tile_packet && !late_panel)));
        if (!native_bounds)
            source.min_blocks = "1";
        if constexpr (Channelwise) {
            source.header = "deep_gemm/gemm_comm/fp8_channelwise_gemm_comm.cuh";
            source.kernel = "gemm_comm::Fp8ChannelwiseAGGemm";
            source.dispatch = "cutlass::gemm::Fp8ChannelwiseMainloop";
            // Peer producers and packet consumers can fold complete groups of K tiles.
            const bool promote = use_dense_fp8_promotion(a.k);
            const bool grouped = promote && (p.per_peer || p.packet || p.tile_packet);
            source.dispatch_arguments = fmt::format(
                ", cutlass::gemm::Fp8Promotion<{0}, {1}, {1}>, gemm_comm::Fp8ChannelwiseAGPolicy<AllGather>",
                promote, grouped);
            return Native::generate_base_impl(a, source);
        } else {
            source.header = "deep_gemm/gemm_comm/fp8_blockwise_gemm_comm.cuh";
            source.kernel = "gemm_comm::Fp8BlockwiseAGGemm";
            const bool native_input = (a.operation.native_mma && p.packed_producer) ||
                                      (!p.inline_producer && use_ce_column_reuse(a)) ||
                                      (p.tile_packet && a.m / a.world % a.launch_info.block_m);
            const bool column_pipeline = a.k <= 512 && a.k % 128 == 0 && a.launch_info.block_k == 128 &&
                a.launch_info.num_stages == 2 && a.n % (a.launch_info.block_n * KernelAiuMultistageOnN::N_EXPAND) == 0;
            source.enable_n_stage = native_input || !column_pipeline;
            if (ce_column_expand(a) == 2)
                source.n_expand = "2";
            const bool bind_packet =
                late_panel || (!p.tile_packet && !a.operation.native_mma && !p.split_k && (p.packet || p.inline_producer));
            if (bind_packet && async_stripes)
                source.mainloop = fmt::format("deep_gemm::fp8_ag::PacketScaleMainloop<NativeCollectiveMainloop, {}, "
                                              "{}, AllGather::ScalePanelRows>",
                                              a.k, a.packet_padding);
            else if (bind_packet || a.launch_info.block_k == 512)
                source.mainloop =
                    "typename cutlass::gemm::collective::RebindFp8SlabMma<NativeCollectiveMainloop, "
                    "deep_gemm::fp8_ag::Fp8BlockwiseAGPolicy<AllGather>>::type";
            Fp8KernelComponents components;
            const auto g = geometry(a);
            if (a.operation.transport == Fp8GemmAGTransport::CopyEngine && a.operation.chunk_rows >= g.rank_rows() &&
                    Fp8GemmAGGeometry::wide_prefill(g.rank_rows(), g.n, g.block_m, g.block_n, g.sms))
                components.scheduler = "DeepGemmScheduler<kGemmType, SHAPE_N, SHAPE_K, BLOCK_M, BLOCK_N * N_EXPAND, "
                                       "NUM_GROUPS, ceil_div((uint32_t)SHAPE_N, (uint32_t)(BLOCK_N * N_EXPAND)), 3>";
            return Native::generate_impl(a, source, components);
        }
    }
    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, const Args& a) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, a.kernel_params));
    }
};

struct Fp8GemmAGLaunchGeometry {
    int rows, warps, padding, packet_tile_rows, tiles, quant_tasks, comm_ctas, resident_sms, math_tiles;
};

// Addresses and strides can change on every call, including hits in the plan cache.
inline void validate_fp8_gemm_ag(const std::pair<torch::Tensor, torch::Tensor>& a,
                                  const std::pair<torch::Tensor, torch::Tensor>& b, const torch::Tensor& out,
                                  const torch::Tensor& state, int m, int rank, bool channelwise,
                                  const Fp8GemmAGProtocol& protocol, const Fp8GemmAGLaunchGeometry& geometry) {
    TORCH_CHECK(a.first.dim() == 2 && b.first.dim() == 2 && out.dim() == 2, "FP8 AllGather operands must be matrices");
    const int64_t n = b.first.size(0), k = b.first.size(1);
    const int activation_rows = geometry.packet_tile_rows ? geometry.packet_tile_rows : geometry.rows;
    TORCH_CHECK(a.first.sizes() == std::vector<int64_t>({activation_rows, k}) &&
                    out.sizes() == std::vector<int64_t>({m, n}),
                "invalid FP8 AllGather shapes/group");
    const auto activation_type = protocol.quantize ? at::ScalarType::BFloat16 : at::ScalarType::Float8_e4m3fn;
    TORCH_CHECK(a.first.is_cuda() && a.first.device() == out.device() && a.first.scalar_type() == activation_type &&
                    (a.first.is_contiguous() || protocol.packet),
                "invalid AllGather activation dtype or layout");
    TORCH_CHECK(b.first.is_cuda() && b.first.device() == out.device() &&
                    b.first.scalar_type() == at::ScalarType::Float8_e4m3fn && b.first.is_contiguous(),
                "weight must be a contiguous E4M3FN matrix");
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kBFloat16 && out.is_contiguous(),
                "output must be contiguous BF16");
    const int groups = channelwise ? 1 : k / 128;
    TORCH_CHECK((protocol.quantize ||
                    a.second.sizes() == std::vector<int64_t>({activation_rows, groups})) &&
                    b.second.sizes() == std::vector<int64_t>({channelwise ? n : (n + 127) / 128, groups}),
                "invalid FP8 scale shapes");
    for (const auto& t : {a.second, b.second})
        TORCH_CHECK(t.is_cuda() && t.device() == out.device() && t.scalar_type() == torch::kFloat32,
                    "FP8 scales must be device FP32");
    TORCH_CHECK(b.second.is_contiguous() && a.second.stride(0) > 0 && a.second.stride(1) > 0,
                "weight scales must be contiguous; activation scale strides must be positive");
    if (protocol.packet) {
        const int64_t row_bytes = k + geometry.padding;
        TORCH_CHECK(a.first.stride(0) == row_bytes && a.first.stride(1) == 1 &&
                        a.second.stride(0) == row_bytes / 4 && a.second.stride(1) == 1 &&
                        reinterpret_cast<uintptr_t>(a.first.data_ptr()) % 128 == 0 &&
                        static_cast<const char *>(a.first.data_ptr()) + k == a.second.data_ptr(),
                    "FP8 AllGather packet requires aligned FP8 data followed by per-row scales");
    }
    if (protocol.tile_packet) {
        const int64_t row_bytes = k + groups * sizeof(float);
        const int64_t codes_bytes = int64_t(geometry.packet_tile_rows) * k;
        TORCH_CHECK(a.first.storage_offset() == int64_t(rank) * geometry.rows * row_bytes &&
                        reinterpret_cast<uintptr_t>(a.first.data_ptr()) % 128 == 0 &&
                        static_cast<const char*>(a.first.data_ptr()) + codes_bytes == a.second.data_ptr() &&
                        a.second.stride(0) == 1 && a.second.stride(1) == geometry.packet_tile_rows &&
                        a.first.storage().nbytes() >= m * row_bytes,
                    "invalid FP8 rank packet address or scale layout");
    }
    TORCH_CHECK(state.is_cuda() && state.device() == out.device() && state.scalar_type() == torch::kLong &&
                    state.is_contiguous() && state.numel() == (protocol.split_k ? 10 : 8),
                "invalid FP8 AllGather plan state");
}

inline Fp8GemmAGLaunchGeometry resolve_fp8_gemm_ag_launch(
        GemmCommShape shape, int world, bool channelwise, const GemmCommTileConfig& config,
        const Fp8GemmAGKernelConfig& operation, const Fp8GemmAGProtocol& protocol, int packet_padding) {
    const auto [m, n, k] = shape;
    validate_fp8_ag_shape(m, n, k, world);
    const int rows = m / world;
    TORCH_CHECK(!protocol.copy_engine || (!protocol.inline_producer && operation.producer_ctas == 0),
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
    TORCH_CHECK(!operation.native_mma || ((!channelwise || operation.prequantized) && protocol.packed_producer &&
                    m <= fp8_ag_native_mma_m_limit(world, k) && k >= 512),
                "native FP8 math requires a compatible packed producer within the fanout budget and K >= 512");
    const bool peer_channelwise_push = channelwise && protocol.per_peer;
    const bool valid_producer = protocol.per_peer ? operation.producer_ctas == world && k <= 8192
                                                  : (!channelwise || operation.prequantized) && protocol.packed;
    const int producer_m_limit = protocol.per_peer ? fp8_ag_peer_m_limit(world, k, channelwise) :
                                 operation.native_mma ? fp8_ag_native_mma_m_limit(world, k) :
                                 protocol.split_k ? 512 : 256;
    const bool valid_chunks = !protocol.split_k && protocol.row_chunks
        ? operation.chunk_rows % 4 == 0 && operation.chunk_rows < rows && world * ceil_div(rows, operation.chunk_rows) <= 32
        : operation.chunk_rows == 0;
    TORCH_CHECK(!protocol.inline_producer ||
                    (valid_producer && m <= producer_m_limit && k % 512 == 0 &&
                     operation.producer_ctas > 0 && valid_chunks && !operation.local_first),
                "invalid inline FP8 producer shape or transport");
    TORCH_CHECK(operation.producer_ctas >= 0 && operation.producer_ctas <= get_num_sms() * (operation.native_mma ? 8 : 1) &&
                    operation.chunk_rows >= 0 && (protocol.split_k || protocol.copy_engine || operation.chunk_rows <= m),
                "invalid FP8 AllGather row/copy plan");
    const bool channelwise_packet = channelwise && !protocol.inline_producer &&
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
    TORCH_CHECK(channelwise || protocol.inline_producer || warps >= 4 || protocol.packet || protocol.tile_packet,
                "two-warp blockwise tiles require the corrected input mainloop");
    int packet_tile_rows = 0;
    if (protocol.tile_packet) {
        const bool tail = !channelwise && rows % bm != 0;
        packet_tile_rows = tail ? rows : bm;
        const bool aligned_copy = tail ? operation.chunk_rows == rows && !operation.late_wait :
            operation.chunk_rows >= bm && operation.chunk_rows <= rows && operation.chunk_rows % bm == 0;
        TORCH_CHECK(!protocol.inline_producer && rows % 32 == 0 && rows <= 32768 && k <= 8192 &&
                        k % 512 == 0 && bm % 32 == 0 && aligned_copy,
                    "FP8 rank packet requires aligned rank-local activation tiles");
    }
    const int padding = protocol.packet ? packet_padding : 0;
    TORCH_CHECK(!protocol.packet || (k % 512 == 0 && k <= 8192 &&
                    (padding == 32 || padding == 64 || padding == 128 || padding == 256) &&
                    padding >= (channelwise ? 1 : k / 128) * sizeof(float)),
                "invalid FP8 packet padding");
    const int default_stripe_rows = default_packet_scale_rows(padding);
    const int stripe_rows = std::gcd(rows, default_stripe_rows);
    const bool stripe_chunk = rows < default_stripe_rows ? operation.chunk_rows == rows :
                              stripe_rows == default_stripe_rows && operation.chunk_rows % 32 == 0;
    TORCH_CHECK(!protocol.scale_stripes || (!channelwise && stripe_rows >= 4 && rows % stripe_rows == 0 &&
                    bm % stripe_rows == 0 && !protocol.inline_producer && warps >= 4 && bk % 128 == 0 &&
                    padding >= 128 && rows <= 32768 && operation.chunk_rows > 0 && operation.chunk_rows <= rows && stripe_chunk),
                "copy-engine scale stripes require complete aligned blockwise panels and native scale-producer warps");
    TORCH_CHECK(!protocol.row_packet ||
                    (padding == 128 && operation.chunk_rows > 0 && operation.chunk_rows <= rows && rows <= 32768),
                "copy-engine FP8 packets require 128-byte padding and valid chunk rows");
    const bool native_cw_wait = channelwise && operation.late_wait && operation.transport == Fp8GemmAGTransport::CopyEngine &&
                                m <= bm && m <= 128 && operation.chunk_rows == rows && operation.local_first;
    TORCH_CHECK(!operation.late_wait || native_cw_wait || protocol.scale_stripes || protocol.tile_packet ||
                    (!channelwise && operation.transport == Fp8GemmAGTransport::CopyEngine) ||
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
    return {rows, warps, padding, packet_tile_rows, tiles, quant_tasks, comm_ctas, resident_sms, math_tiles};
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
        int ready_chunks;
        const float* scales;
        int64_t scale_stride, group_stride;
    };
    static auto compile_key(const Args& a) {
        return std::make_tuple(a.k, a.padding, a.channelwise, a.world, a.rank_packet, a.packet_tile_rows,
                              a.rank_tail, a.scale_rows, a.num_sms, a.cta_per_row, a.pair_per_row, a.scales != nullptr);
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
extern "C" __global__ void ppu0015_fp8_quant_packet(const void *input, void *packet, int rows,
        const int64_t *state, int rank, int ready_chunks, const float *scales, int64_t scale_stride, int64_t group_stride) {{
    deep_gemm::fp8_ag::stage_packet<PacketStage, {11}>(input, packet, rows, state, rank, ready_chunks, scales, scale_stride, group_stride);
}}
)",
                           a.k, a.padding, a.world, a.num_sms, a.rank_packet ? std::max(1, a.packet_tile_rows) : 0,
                           a.scale_rows, int(a.channelwise), int(a.scale_rows > 0), int(a.rank_tail),
                           int(a.cta_per_row), int(a.pair_per_row), int(a.scales != nullptr));
    }
    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, const Args& a) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, a.input, a.packet, a.rows, a.epoch_state,
                                            a.rank, a.ready_chunks, a.scales, a.scale_stride, a.group_stride));
    }
};

inline void pack_fp8_gemm_ag(const GemmCommFp8Operand& source, const torch::Tensor& packet, bool channelwise,
                             const torch::Tensor& epoch_state, int world, int rank, bool rank_packet,
                             int packet_tile_rows, bool scale_stripes, bool launch, int ready_chunks) {
    const auto& [input, scales] = source;
    const bool prequantized = input.scalar_type() == torch::kFloat8_e4m3fn;
    const int max_k = !channelwise && !rank_packet && !scale_stripes ? 4096 : 8192;
    TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.dim() == 2 &&
                    (prequantized || input.scalar_type() == torch::kBFloat16) &&
                    input.size(0) > 0 && input.size(0) <= 32768 &&
                    input.size(1) > 0 && input.size(1) <= max_k && input.size(1) % 512 == 0,
                "invalid input for an FP8 AllGather packet");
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
    TORCH_CHECK(!scale_stripes || (!channelwise && !rank_packet && scale_rows >= 4 &&
                                  rows % scale_rows == 0 && padding >= 128),
                "FP8 scale stripes require complete blockwise row panels");
    TORCH_CHECK((world == 2 || world == 4 || world == 8) && rank >= 0 && rank < world && get_num_sms() > 0 &&
                    (padding == 128 || scale_stripes || packet_tile_rows > 0) && epoch_state.device() == input.device() &&
                    epoch_state.is_contiguous() && epoch_state.scalar_type() == torch::kLong && epoch_state.numel() == 5,
                "invalid epoch state for FP8 packet copy-engine preparation");
    // With a few long rows, assigning a CTA per row lets more warps and CUs pack them.
    const bool cta_per_row = channelwise && k >= 2048 &&
        (rows <= 4 || (k <= 4096 && rows <= get_num_sms()));
    // A pair per row fills more of the first CU wave for the CE pack
    // without launching one CTA for every row of a medium shard.
    const bool pair_per_row = channelwise && !cta_per_row &&
        k >= 2048 && k <= 4096 && rows <= 2 * get_num_sms();
    const int row_groups = channelwise ? (cta_per_row ? 4 : (pair_per_row || k > 4096 ? 2 : 1)) : k / 512;
    const int grid = ceil_div(rows * row_groups, 4) + 1;
    const Fp8GemmAGPacketRuntime::Args args{
        {dim3(grid), dim3(128), 0}, input.data_ptr(), packet.data_ptr(),
        epoch_state.data_ptr<int64_t>(),
        rows, k, padding, world, rank, packet_tile_rows, scale_rows, get_num_sms(),
        channelwise, rank_packet, packet_tile_rows > 0 && rows % packet_tile_rows != 0, cta_per_row, pair_per_row, ready_chunks,
        prequantized ? scales.data_ptr<float>() : nullptr, prequantized ? scales.stride(0) : 0,
        prequantized ? scales.stride(1) : 0};
    auto kernel = compiler->build_cached<Fp8GemmAGPacketRuntime>("ppu0015_fp8_quant_packet", args);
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
        return std::make_tuple(p.m, p.k, p.world, p.groups, a.bm, int(a.bulk_scales),
                               bool(p.bf16), a.defer_retirement, a.pair_rows, a.num_sms);
    }
    static std::string generate_impl(const Args& a) {
        const auto& p = a.kernel_params;
        return fmt::format(R"(
#include <deep_gemm/gemm_comm/all_gather.cuh>
struct NativeStage {{
    static constexpr int M = {0}, K = {1}, World = {2}, Groups = {3}, BM = {4}, NumSms = {5};
    static constexpr bool Quantize = {6}, BulkScales = {7}, DeferRetirement = {8}, PairRows = {9};
}};
extern "C" __global__ __launch_bounds__(128, 1)
void ppu0015_fp8_ag_ce_stage(deep_gemm::gemm_comm::Fp8GemmAGStageParams p) {{
    deep_gemm::fp8_ag::stage_native<NativeStage>(p);
}}
)",
                           p.m, p.k, p.world, p.groups, a.bm, a.num_sms,
                           int(bool(p.bf16)), int(a.bulk_scales), int(a.defer_retirement), int(a.pair_rows));
    }
    static void launch_impl(const KernelHandle& k, const LaunchConfigHandle& c, const Args& a) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(k, c, a.kernel_params));
    }
};
inline void stage_fp8_gemm_ag(const torch::Tensor& input, const torch::Tensor& scales, const torch::Tensor& state,
                            int world, int rank, int bm, bool bulk_scales, int num_sms,
                            const std::optional<torch::Tensor>& bf16, bool defer_retirement, bool pair_rows, bool launch = true) {
    TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.dim() == 2 &&
                    input.scalar_type() == at::ScalarType::Float8_e4m3fn && scales.is_cuda() &&
                    scales.device() == input.device() && scales.dim() == 2 && scales.scalar_type() == torch::kFloat32 &&
                    scales.size(0) == input.size(0) && state.is_cuda() && state.device() == input.device() &&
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
    const int64_t vectors = int64_t(lm) * k / 16;
    const int staging_blocks = lm % bm ? std::min<int64_t>(16, ceil_div<int64_t>(vectors, 128)) : 0;
    // Size the grid for every rank. An unaligned shard can start 31 rows
    // into a scale line and needs another 31 for rounding up to 32 rows.
    const int lines = (lm % 32 ? (lm + 62) / 32 : lm / 32) * groups;
    const int quant_blocks = groups == 1 ? ceil_div(lm, pair_rows ? 2 : k <= 2048 ? 4 : 1) :
                             dense_scale_bulk ? lines : ceil_div(lm * groups, 16);
    const int scale_blocks = groups == 1 ? ceil_div(lm, 32) : lines;
    const int tasks = bf16 ? quant_blocks : std::max(scale_blocks, staging_blocks);
    const int blocks = std::min(num_sms, tasks);
    Fp8GemmAGStageRuntime::Args a{{dim3(blocks), dim3(128), 0},
                                {state.data_ptr<int64_t>(), input.data_ptr(), scales.data_ptr<float>(),
                                 bf16 ? bf16->data_ptr() : nullptr, lm * world, k, world, rank, groups,
                                 scales.stride(0), scales.stride(1)},
                                bm,
                                num_sms,
                                bulk_scales,
                                defer_retirement,
                                pair_rows};
    const auto kernel = compiler->build_cached<Fp8GemmAGStageRuntime>("ppu0015_fp8_ag_ce_stage", a);
    if (bf16 || groups > 1) {
        a.launch_args.grid_dim.x = num_sms;
        a.launch_args.grid_dim.x = get_gemm_comm_grid(
            kernel, a.launch_args, std::min(num_sms * 4, tasks));
        TORCH_CHECK(a.launch_args.grid_dim.x > 0, "FP8 CE stage cannot reside");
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
    Fp8GemmAGProtocol protocol;
    Fp8GemmAGLaunchGeometry geometry;
    bool bulk_scales = false, warmed = false;

    const char* route_name() const {
        if (kind == Kind::Prequantized) return transport ? "native" : "peer";
        return kind == Kind::Packet ? "packet" : kind == Kind::Peer ? "peer" : "native";
    }

    template <class Kernel>
    GemmAGResources run(const std::pair<torch::Tensor, torch::Tensor> &a,
                        const std::pair<torch::Tensor, torch::Tensor> &b, const torch::Tensor &out, bool launch,
                        const Kernel &kernel) {
        // FP8 staging and blockwise quantization load uint4, channelwise quantization loads uint2.
        const int alignment = channelwise && a.first.scalar_type() == torch::kBFloat16 ? 8 : 16;
        TORCH_CHECK(reinterpret_cast<uintptr_t>(a.first.data_ptr()) % alignment == 0,
                    "FP8 AllGather activation requires ", alignment, "-byte alignment");
        if (!warmed) require_gemm_ag_warmup();
        const bool staged = kind == Kind::Packet || kind == Kind::Native;
        // Only prequantized Channelwise CE needs a separate epoch kernel after GEMM.
        const bool explicit_retirement = channelwise && kind == Kind::Prequantized;
        // Native CE reads the caller's scale strides at launch. Recorded peer
        // transfers use a compact local scale view and immutable peer metadata.
        const bool pack_scales = kind == Kind::Prequantized && !transport && !a.second.is_contiguous();
        const auto operand = std::make_pair(staged ? codes : a.first, staged || pack_scales ? scales : a.second);
        // Resolve validation, compilation and occupancy before a producer can
        // advance its epoch. A rejected call leaves the workspace reusable.
        validate_fp8_gemm_ag(operand, b, out, state, m, rank, channelwise, protocol, geometry);
        const auto consumer = kernel(operand, b, out, *this);
        if (launch && get_env<int>("show_log", 0))
            log_gemm_ag_tile(config);
        const bool native = kind == Kind::Native || (kind == Kind::Prequantized && transport);
        torch::Tensor bits;
        if (native)
            bits = operand.first.view(torch::kBFloat16).reshape({m / world, -1});
        if (launch && transport)
            transport->initialize_transport();
        std::optional<GemmAGTransport::Pending> pending;
        GemmAGResources result{};
        const auto run_consumer = [&] { result = inspect_or_launch_gemm_ag(consumer, launch); };
        if (kind == Kind::Packet) {
            pack_fp8_gemm_ag(a, packet, channelwise, transport->state, world, rank,
                             protocol.tile_packet, geometry.packet_tile_rows, protocol.scale_stripes, launch,
                             ceil_div(geometry.rows, operation.chunk_rows));
            if (launch)
                pending = transport->enqueue(send, 0, operation.chunk_rows / (protocol.tile_packet ? 32 : 1),
                                             true, run_consumer);
        } else if (native) {
            const bool bf16_input = kind == Kind::Native;
            const int bm = std::get<1>(config);
            // Ready Blockwise shards can copy partial local tiles on the caller
            // stream in parallel with CE reads of the same input.
            const int local_copy_tile = !bf16_input && !channelwise ? bm : 0;
            stage_fp8_gemm_ag(operand.first, operand.second, state, world, rank, explicit_retirement ? bm : m / world,
                              bf16_input && bulk_scales, num_sms,
                              bf16_input ? std::optional<torch::Tensor>(a.first) : std::nullopt,
                              !explicit_retirement, bf16_input && channelwise && k > 2048, launch);
            if (launch)
                pending = transport->enqueue(bits, local_copy_tile, operation.chunk_rows, true, run_consumer);
        }
        if (launch && pack_scales) scales.copy_(a.second);
        if (!pending) run_consumer();
        if (pending)
            transport->finish(*pending, !explicit_retirement, explicit_retirement);
        if (launch) warmed = true;
        return result;
    }
};

inline void GemmAGStorage::prepare_native(Fp8GemmAGWorkspace& p, int groups, int bm, bool quantize) {
    if (!native) {
        auto data = carrier(max_rows, k / 2);
        auto scales = allocate(align(max_rows, 32) * groups * sizeof(float), 0);
        auto transport = data.transport(rank);
        native.emplace(Native{std::move(data), scales.buffer.view(torch::kFloat32), scales.peers, transport});
    }
    auto& b = native->data;
    auto tickets = torch::zeros({num_sms * (quantize || groups > 1 ? 8 : 1) + 1}, b.peers.options());
    p.state = torch::tensor({ptr(b.peers), ptr(b.flag_peers), ptr(b.epochs), ptr(native->scale_peers),
                             int64_t(b.capacity), int64_t(bm), ptr(tickets), int64_t(num_sms)}, b.peers.options());
    retain({p.state}, {tickets});
    b.owner.attr("stage_tickets") = tickets;
    const int rows = p.m / world;
    const int64_t pitch = align(p.m, 32);
    p.codes = b.buffer.narrow(0, int64_t(rank) * rows * k, int64_t(rows) * k)
                  .view(torch::kFloat8_e4m3fn).view({rows, k});
    p.scales = native->scales.narrow(0, 0, groups * pitch).view({groups, pitch}).t().narrow(0, rank * rows, rows);
    p.transport = native->transport;
}

inline void GemmAGStorage::prepare_packet(Fp8GemmAGWorkspace& p, int groups, int padding, int tile) {
    const int unit = tile ? 32 : 1;
    const int width = k + padding, rows = p.m / world;
    auto& slot = tile ? tile_packet : row_packet;
    if (!slot) {
        const int capacity = std::min(max_rows / world, 32768) * world;
        auto data = carrier(capacity / unit, width / 2 * unit);
        auto transport = data.transport(rank);
        slot.emplace(Packet{std::move(data), std::move(transport)});
    }
    const auto& b = slot->data;
    p.packet = b.buffer.narrow(0, int64_t(rank) * rows * width, int64_t(rows) * width).view({rows, width});
    p.packet.zero_();
    if (tile) {
        auto data = p.packet.narrow(0, 0, tile).view({-1});
        p.codes = data.narrow(0, 0, tile * k).view(torch::kFloat8_e4m3fn).view({tile, k});
        p.scales = data.narrow(0, tile * k, tile * groups * 4).view(torch::kFloat32).view({groups, tile}).t();
    } else {
        p.codes = p.packet.view(torch::kFloat8_e4m3fn).narrow(1, 0, k);
        p.scales = p.packet.view(torch::kFloat32).narrow(1, k / 4, groups);
    }
    auto scales = b.peers + int64_t(tile ? tile : 1) * k;
    p.state = torch::tensor({ptr(b.peers), ptr(b.flag_peers), ptr(b.epochs), ptr(scales), int64_t(b.capacity),
                             int64_t{0}, int64_t{0}, int64_t(num_sms)}, b.peers.options());
    retain({scales, p.state});
    p.send = p.packet.view(torch::kBFloat16).view({-1, width / 2 * unit});
    p.transport = slot->transport;
}

inline Fp8GemmAGWorkspace prepare_fp8_gemm_ag(const Fp8GemmAGConfig& plan, GemmCommShape shape, int rank,
                                            int world, bool channelwise, bool quantize,
                                            GemmAGStorage& storage) {
    using Kind = Fp8GemmAGWorkspace::Kind;
    const auto [m, n, k] = shape;
    const int rows = m / world, groups = channelwise ? 1 : k / 128;
    const auto config = resolve_fp8_ag_tile(plan, shape, world, channelwise);
    const auto op = resolve_fp8_ag_protocol(plan, shape, world, channelwise, quantize);
    const Fp8GemmAGProtocol protocol(op, channelwise, k);
    // Ranks must agree on the accumulator policy even when it leaves the tile unchanged.
    storage.owner.attr("check_plan")(m, n, k, config, int(op.transport), int(op.producer), op.producer_ctas,
                                     op.chunk_rows, op.split_k_parts, op.warp_k, op.local_first,
                                     op.late_wait, op.local_wave, op.native_mma, plan.padding, plan.bulk_scales,
                                     channelwise && use_dense_fp8_promotion(k));
    TORCH_CHECK(storage.ce_available || !protocol.copy_engine,
                "FP8 AllGather plan requires asynchronous copies on every rank");
    const auto geometry = resolve_fp8_gemm_ag_launch(shape, world, channelwise, config, op, protocol, plan.padding);
    Fp8GemmAGWorkspace p{.m = m, .n = n, .k = k, .channelwise = channelwise, .rank = rank, .world = world,
                        .num_sms = get_num_sms(), .config = config, .operation = op, .protocol = protocol,
                        .geometry = geometry, .bulk_scales = plan.bulk_scales};
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    if (plan.family == Fp8GemmAGFamily::Peer) {
        if (quantize)
            p.kind = Kind::Peer;
        const int parts = op.split_k_parts;
        TORCH_CHECK(parts == 1 || (parts > 1 && n <= 4096 && bk == 128 && k % (bk * parts) == 0 &&
                        k / (bk * parts) >= stages), "split-K requires complete K tiles in each partition");
        std::tie(p.state, p.scales) = storage.peer(shape, groups, op.chunk_rows, parts,
                                                   protocol.split_k ? geometry.tiles : 0, protocol.per_peer,
                                                   protocol.inline_producer);
    } else {
        if (plan.family == Fp8GemmAGFamily::Packet) {
            p.kind = Kind::Packet;
            const int padding = plan.rank_packet ? 4 * groups : plan.padding;
            const int tile = geometry.packet_tile_rows;
            TORCH_CHECK(rows <= 32768 && padding >= 4 * groups && op.chunk_rows > 0 && op.chunk_rows <= rows &&
                            (!tile || (rows % 32 == 0 && tile % 32 == 0 && op.chunk_rows % tile == 0)),
                        "invalid FP8 packet geometry");
            storage.prepare_packet(p, groups, padding, tile);
        } else {
            if (quantize)
                p.kind = Kind::Native;
            storage.prepare_native(p, groups, bm, quantize);
        }
        p.transport->binary_ready = channelwise && op.transport == Fp8GemmAGTransport::RowPacket;
    }
    return p;
}

// For a fixed N, exchange buffers span the full row capacity. All M reuse the
// same streams and reader epochs, including graphs captured for different M.
struct Bf16GemmAGExchange {
    std::shared_ptr<GemmAGTransport> weights, outputs;
    torch::Tensor gathered_weights, matrix, send;
};

struct Bf16GemmAGWorkspace final {
    int rank = 0, world = 0;
    Bf16GemmAGConfig plan;
    bool warmed[2] = {false, false};
    torch::Tensor resident_state;
    std::optional<torch::Tensor> partials;
    std::shared_ptr<GemmAGTransport> transport;
    std::shared_ptr<Bf16GemmAGExchange> exchange;

    GemmAGResources run(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& out, bool launch);
};

using GemmAGWorkspace = std::variant<Bf16GemmAGWorkspace, Fp8GemmAGWorkspace>;
using GemmAGOptions = std::tuple<std::optional<GemmCommTileConfig>, int, bool>;
using GemmAGConfigCache = GemmCommConfigCache<GemmAGWorkspace, GemmAGOptions>;

struct GemmAGContext : GemmCommContext<GemmAGConfigCache> {
    static bool has_copy_engine() {
        return at::cuda::getCurrentDeviceProperties()->asyncEngineCount > 0;
    }

    GemmAGContext(int device, int rank, int world, int max_rows, int k, const std::string& precision,
                  int n, int compute_sms, const std::string& backend, pybind11::object storage,
                  const std::optional<GemmCommTileConfig>& tile, int chunk_rows)
        : GemmCommContext(device, rank, world, max_rows), kind(gemm_comm_kind(precision)),
          k(k), n(n), num_sms(get_num_sms()), compute_sms(compute_sms), backend(backend),
          recorded_tile(tile), recorded_chunk(chunk_rows),
          storage{std::move(storage), rank, world, max_rows, k, num_sms} {
        TORCH_CHECK((world == 2 || world == 4 || world == 8) && k > 0, "invalid AllGather context");
        if (n) {
            const int groups = channelwise() ? 1 : k / 128;
            TORCH_CHECK(int64_t(max_rows / world) * (k + 4LL * groups) <= INT_MAX,
                        "BF16-input FP8 requires int32 payload offsets");
            get({max_rows, n, k}, std::nullopt);
        }
    }

    bool channelwise() const { return kind == GemmCommKind::FP8Channelwise; }

    GemmCommShape validate(const torch::Tensor& input, const torch::Tensor& weight, const torch::Tensor& out,
                           bool b_n_major = false) const {
        validate_device(input);
        const auto weight_type = kind == GemmCommKind::BF16 ? torch::kBFloat16 : torch::kFloat8_e4m3fn;
        if (!input.is_cuda() || input.device() != weight.device() || input.device() != out.device() ||
            input.scalar_type() != (n ? torch::kBFloat16 : weight_type) || weight.scalar_type() != weight_type ||
            out.scalar_type() != torch::kBFloat16 || !input.is_contiguous() || !weight.is_contiguous() || !out.is_contiguous())
            throw pybind11::value_error("AllGather operand dtype, layout or workspace device mismatch");
        if (reinterpret_cast<uintptr_t>(out.data_ptr()) % 4)
            throw pybind11::value_error("AllGather GEMM requires a 4-byte-aligned output");
        TORCH_CHECK(get_num_sms() == num_sms, "set the SM budget before allocating the workspace");
        if (input.dim() != 2 || weight.dim() != 2 || out.dim() != 2 || input.size(0) <= 0 ||
            input.size(0) > max_rows / world || input.size(1) != k || weight.size(b_n_major ? 0 : 1) != k ||
            out.size(1) <= 0 || out.size(1) > std::numeric_limits<int>::max() || out.size(1) % 2 ||
            out.size(0) != input.size(0) * world || out.size(1) != weight.size(b_n_major ? 1 : 0) ||
            (n && (out.size(1) != n || out.size(0) != max_rows)))
            throw pybind11::value_error("invalid AllGather operand shapes or workspace capacity");
        return {int(out.size(0)), int(out.size(1)), k};
    }

    GemmAGWorkspace& get(GemmCommShape shape, const std::optional<GemmCommTileConfig>& tile,
                         int chunk_rows = 0, bool b_n_major = false) {
        return configs.get(kind, shape, world, {tile, chunk_rows, b_n_major}, [&]() -> GemmAGWorkspace {
            require_gemm_ag_warmup();
            auto selected = select_gemm_ag_config(kind, shape, world, recorded_tile ? recorded_tile : tile,
                                                  n != 0, storage.ce_available, backend, compute_sms,
                                                  recorded_chunk ? recorded_chunk : chunk_rows, b_n_major);
            if (auto* plan = std::get_if<Bf16GemmAGConfig>(&selected))
                return prepare_bf16(*plan, shape);
            return prepare_fp8_gemm_ag(std::get<Fp8GemmAGConfig>(selected), shape, rank, world, channelwise(),
                                       n != 0, storage);
        });
    }

    Bf16GemmAGWorkspace prepare_bf16(const Bf16GemmAGConfig& plan, GemmCommShape shape) {
        storage.owner.attr("check_plan")(shape.m, shape.n, shape.k, plan.b_n_major, plan.selected, plan.resident,
                                         int(plan.route), plan.block_k, plan.weight_stages, plan.chunk_rows,
                                         plan.warp_k, plan.vector_store, plan.persistent, plan.direct_local, plan.local_first);
        TORCH_CHECK(storage.ce_available || plan.route == Bf16GemmAGRoute::Resident,
                    "BF16 AllGather plan requires asynchronous copies on every rank");
        Bf16GemmAGWorkspace p;
        p.rank = rank;
        p.world = world;
        p.plan = plan;
        if (plan.route == Bf16GemmAGRoute::Resident) {
            p.resident_state = storage.resident(shape, plan);
            if (plan.block_k == kTinyBf16K && tiny_bf16_parts(shape.m) > 1) {
                p.partials = torch::empty({2, shape.m, shape.n}, p.resident_state.options().dtype(torch::kFloat32));
                storage.retain({*p.partials});
            }
        } else if (plan.route == Bf16GemmAGRoute::WeightExchange) {
            auto& exchange = exchanges[shape.n];
            if (!exchange) {
                auto weights = storage.carrier(int64_t(shape.n) * world, k);
                auto outputs = storage.carrier(max_rows, shape.n);
                auto value = std::make_shared<Bf16GemmAGExchange>();
                value->gathered_weights = weights.payloads[rank].narrow(0, 0, int64_t(shape.n) * world * k).view({-1, k});
                value->matrix = torch::empty({max_rows * shape.n}, weights.buffer.options().dtype(torch::kBFloat16));
                value->send = torch::empty_like(value->matrix);
                storage.retain({value->matrix, value->send});
                value->weights = weights.transport(rank);
                value->outputs = outputs.transport(rank, true);
                exchange = std::move(value);
            }
            p.exchange = exchange;
        } else {
            // Resident and weight-exchange plans need no capacity-sized activation buffer.
            if (!transport) {
                transport = storage.carrier(max_rows, k).transport(rank, backend == "auto");
                transport->binary_ready = transport->retire_during_prepare;
            }
            p.transport = transport;
        }
        return p;
    }

    const GemmCommKind kind;
    const int k, n, num_sms, compute_sms;
    const std::string backend;
    const std::optional<GemmCommTileConfig> recorded_tile;
    const int recorded_chunk;
    GemmAGStorage storage;
    std::shared_ptr<GemmAGTransport> transport;
    std::map<int, std::shared_ptr<Bf16GemmAGExchange>> exchanges;
};

inline GemmAGResources bf16_gemm_ag(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& out,
                                    GemmAGContext& ctx, GemmCommShape shape,
                                    const std::optional<GemmCommTileConfig>& configs, int chunk_rows, bool launch, bool b_n_major) {
    launch = launch && !is_compile_only();
    const auto [lhs, rhs, target] = prepare_bf16_comm_operands(a, b, out, launch);
    auto& p = std::get<Bf16GemmAGWorkspace>(ctx.get(shape, configs, chunk_rows, b_n_major));
    // Both epilogues share one collective allocation. Each must be warmed before capture.
    auto& warmed = p.warmed[reinterpret_cast<uintptr_t>(target.data_ptr()) % 16 == 0];
    if (!warmed) require_gemm_ag_warmup();
    auto resources = launch_gemm_ag(ctx, shape, launch, configs, chunk_rows, bf16_ag_route_name(p.plan.route),
                                    [&] { return p.run(lhs, rhs, target, launch); }, b_n_major);
    if (launch) {
        // Weight exchange already writes the result through ATen copy_.
        finish_bf16_comm_output(out, target, p.plan.route != Bf16GemmAGRoute::WeightExchange);
        warmed = true;
    }
    return resources;
}

template <class Kernel>
inline GemmAGResources fp8_gemm_ag(const torch::Tensor& a, const torch::Tensor& scale, const GemmCommFp8Operand& b,
                                   const torch::Tensor& out, GemmAGContext& ctx, GemmCommShape shape,
                                   const std::optional<GemmCommTileConfig>& configs, bool launch, const Kernel& kernel) {
    auto& p = std::get<Fp8GemmAGWorkspace>(ctx.get(shape, configs));
    const GemmCommFp8Operand operand{a, ctx.n ? p.scales : scale};
    launch = launch && !is_compile_only();
    return launch_gemm_ag(ctx, shape, launch, configs, 0, p.route_name(), [&] {
        return p.run(operand, b, out, launch, kernel);
    });
}

inline pybind11::dict fp8_gemm_ag_config_dict(const Fp8GemmAGConfig& plan, bool channelwise) {
    pybind11::dict options;
    options["config"] = plan.config ? pybind11::cast(*plan.config) : pybind11::none();
    options["family"] = plan.family == Fp8GemmAGFamily::Peer ? "peer" :
                         plan.family == Fp8GemmAGFamily::Native ? "native" : "packet";
    if (plan.family == Fp8GemmAGFamily::Peer) {
        options["producer"] = plan.producer == Fp8GemmAGProducer::Packed ? "packed" : "peer";
        if (plan.actors) options["actors"] = plan.actors;
        if (plan.chunk_rows) options["chunk_rows"] = plan.chunk_rows;
        if (plan.warp_k != 1) options["_cw_warp_k"] = plan.warp_k;
        if (plan.native_mma) options[channelwise ? "_cw_native_mma" : "_bw_native_mma"] = true;
        if (plan.split_k_parts > 1) options["_split_k_parts"] = plan.split_k_parts;
    } else if (plan.family == Fp8GemmAGFamily::Native) {
        options["chunk_rows"] = plan.chunk_rows;
        if (plan.bulk_scales) options["_bulk_scale_push"] = true;
        if (plan.late_wait) options["_ce_late_wait"] = true;
    } else {
        options["_ce_chunk_rows"] = plan.chunk_rows;
        if (plan.late_wait) options["_ce_late_wait"] = true;
        if (plan.rank_packet) options["_rank_packet"] = true;
        if (plan.warp_k != 1) options["_cw_ce_warp_k"] = plan.warp_k;
        if (plan.local_wave) options["_ce_local_wave"] = true;
        if (plan.padding != 128) options["_packet_padding"] = plan.padding;
        if (plan.scale_stripes) options["_scale_stripes"] = plan.scale_stripes;
    }
    return options;
}

inline pybind11::dict inspect_gemm_ag_config(const std::string& kind, int m, int n, int k, int world,
                                            const std::optional<GemmCommTileConfig>& configs, bool quantize) {
    const bool nn = kind == "bf16_nn";
    const auto type = nn ? GemmCommKind::BF16 : gemm_comm_kind(kind);
    const GemmCommShape shape{m, n, k};
    auto selected = select_gemm_ag_config(type, shape, world, configs, quantize,
                                          GemmAGContext::has_copy_engine(), "auto", 0, 0, nn);
    pybind11::dict result;
    if (auto* fp8 = std::get_if<Fp8GemmAGConfig>(&selected)) {
        if (quantize || type == GemmCommKind::FP8Blockwise || fp8->producer == Fp8GemmAGProducer::Packed ||
                fp8->family == Fp8GemmAGFamily::Packet) {
            result = fp8_gemm_ag_config_dict(*fp8, type == GemmCommKind::FP8Channelwise);
            if (!quantize && !fp8->config)
                result["config"] = resolve_fp8_ag_tile(*fp8, shape, world, type == GemmCommKind::FP8Channelwise);
        } else {
            result["config"] = *fp8->config;
        }
        if (type == GemmCommKind::FP8Channelwise && use_dense_fp8_promotion(k))
            result["_cw_promotion"] = true;
        return result;
    }
    const auto& p = std::get<Bf16GemmAGConfig>(selected);
    result["route"] = bf16_ag_route_name(p.route);
    result["selected"] = p.selected;
    result["native_selected"] = get_bf16_gemm_ag_native_config(m, n, k, configs, nn, m / world);
    result["resident"] = p.resident;
    result["block_k"] = p.block_k;
    result["warp_k"] = p.warp_k;
    result["persistent"] = p.persistent;
    result["weight_stages"] = p.weight_stages;
    result["chunk_rows"] = p.chunk_rows;
    result["vector_store"] = p.vector_store;
    result["direct_local"] = p.direct_local;
    return result;
}

} // namespace deep_gemm::gemm_comm
