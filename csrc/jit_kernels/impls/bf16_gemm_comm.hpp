#pragma once

#include "bf16_gemm.hpp"
#include "gemm_comm.hpp"
#include "../heuristics/common_bf16_gemm_comm.hpp"
#include <deep_gemm/gemm_comm/bf16_gemm_comm.cuh>

namespace deep_gemm::gemm_comm {
enum class Bf16GemmRSPhase { Fused, PeerShard, LocalShard };

template <class Native> class Bf16GemmRSRuntime final : public LaunchRuntime<Bf16GemmRSRuntime<Native>> {
  public:
    static constexpr const char* DataType = "bf16";
    static constexpr const char* QuantType = "non_quantized";
    struct Args : Native::Args {
        int m, n, k, rank, world;
        Bf16GemmRSKernelConfig plan{};
        Bf16GemmRSPhase phase = Bf16GemmRSPhase::Fused;
    };
    static auto compile_key(const Args &args) {
        if constexpr (std::is_same_v<Native, DenseBF16GemmCuteFreeRuntimeT<cutlass::bfloat16_t>>) {
            return std::make_tuple(Native::compile_key(args), args.m, args.n, args.k, args.rank, args.world, int(args.phase),
                                   args.launch_args.smem_size, is_ppu1v5_device(), args.plan.shared_packets, args.plan.compact_min_m);
        } else {
            // The old-generation native BF16 runtime has no compile_key.
            const auto &i = args.launch_info;
            const auto &shape = is_ppu1v5_device() ? args.kernel_params.no_tsm.problem_shape
                                                     : args.kernel_params.with_tsm.problem_shape;
            return std::make_tuple(i.block_m, i.block_n, i.block_k, i.warp_m, i.warp_n, i.num_groups, i.num_stages,
                                   i.gemm_type, i.kernel_strategy, i.kernel_name, i.enable_sbo_overlap,
                                   cute::get<1>(shape), cute::get<2>(shape), args.m, args.n, args.k, args.rank,
                                   args.world, args.launch_args.smem_size, is_ppu1v5_device(), args.plan.shared_packets, args.plan.compact_min_m);
        }
    }

    static std::string generate_impl(const Args &args) {
        const std::string phase = args.phase == Bf16GemmRSPhase::PeerShard ? "#define DG_BF16_RS_PEER_SHARD\n" :
            args.phase == Bf16GemmRSPhase::LocalShard ? "#define DG_BF16_RS_LOCAL_SHARD\n" : "";
        return phase + "#define DG_BF16_RS_SHARED_PACKETS " + std::to_string(args.plan.shared_packets) + "\n" +
               gemm_rs_defines(args, 0, args.plan.compact_min_m) +
               Native::generate_impl(args, "deep_gemm/gemm_comm/bf16_gemm_comm.cuh", "gemm_comm::Bf16GemmRS");
    }
    static void launch_impl(const KernelHandle &kernel, const LaunchConfigHandle &config, Args args) {
        if constexpr (std::is_same_v<Native, DenseBF16GemmCuteFreeRuntimeT<cutlass::bfloat16_t>>) {
            const auto& p = args.kernel_params;
            // Shapes and contiguous strides are compiled into the fused kernel.
            const Bf16GemmRSParams params{p.collective_mainloop_params.ptr_A, p.collective_mainloop_params.ptr_B,
                                          p.collective_epilogue_params.ptr_D, p.workspace};
            struct { Bf16GemmRSParams kernel_params; } launch{params};
            launch_cooperative_gemm_comm(kernel, config, launch);
        } else {
            launch_cooperative_gemm_comm(kernel, config, args);
        }
    }
};

// The split path resolves both grids before either kernel can run.
using Bf16GemmRSCuteFreeRuntime = Bf16GemmRSRuntime<DenseBF16GemmCuteFreeRuntimeT<cutlass::bfloat16_t>>;
struct Bf16GemmRSLaunchPlan {
    using Launch = GemmCommLaunchPlan<Bf16GemmRSCuteFreeRuntime>;
    Launch producer;
    std::optional<Launch> local;
};

inline Bf16GemmRSLaunchPlan resolve_bf16_gemm_rs_launch(Bf16GemmRSCuteFreeRuntime::Args producer) {
    using Runtime = Bf16GemmRSCuteFreeRuntime;
    const auto& plan = producer.plan;
    const int tiles = plan.launch.tiles;
    if (plan.split_owner_shards) {
        producer.phase = Bf16GemmRSPhase::PeerShard;
        auto local = producer;
        local.phase = Bf16GemmRSPhase::LocalShard;
        local.launch_info.kernel_name = "bf16_gemm_rs_local_gemm";
        auto local_plan = resolve_gemm_rs_launch<Runtime>(std::move(local), tiles);
        TORCH_CHECK(local_plan.args.launch_args.grid_dim.x > 0, "BF16 local GEMM cannot reside");
        return {resolve_gemm_rs_launch<Runtime>(std::move(producer), tiles), std::move(local_plan)};
    }
    auto launch = resolve_gemm_rs_launch<Runtime>(std::move(producer), tiles);
    TORCH_CHECK(!launch.args.plan.nonpersistent || launch.args.launch_args.grid_dim.x == tiles,
                "BF16 GEMM/RS one-tile grid exceeds resident capacity");
    return {std::move(launch), std::nullopt};
}

inline auto launch_bf16_gemm_rs(const torch::Tensor &a, const torch::Tensor &b, const torch::Tensor &out,
                                const torch::Tensor &state, GemmCommShape shape, int rank, int world,
                                const Bf16GemmRSConfig &selected, bool launch = true) {
    const auto [m, n, k] = shape;
    auto [config, wk] = selected;
    const auto [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    validate_bf16_gemm_rs_config(config);
    TORCH_CHECK(wk >= 64 && wk % 64 == 0 && bk % wk == 0 && (is_ppu1v5_device() || wk == bk), "invalid BF16 warp K");
    TORCH_CHECK(int64_t(bm / wm) * (bn / wn) * (bk / wk) * 32 <=
                    at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock,
                "BF16 GEMM/RS warp K exceeds block capacity");
    using Stride = cute::Stride<int64_t, cute::Int<1>, int64_t>;
    const auto sa = cutlass::make_cute_packed_stride(Stride{}, cute::make_shape(m, k, 1));
    const auto sb = cutlass::make_cute_packed_stride(Stride{}, cute::make_shape(n, k, 1));
    const auto sd = cutlass::make_cute_packed_stride(Stride{}, cute::make_shape(m, n, 1));
    auto *pa = reinterpret_cast<cutlass::bfloat16_t *>(a.data_ptr<at::BFloat16>());
    auto *pb = reinterpret_cast<cutlass::bfloat16_t *>(b.data_ptr<at::BFloat16>());
    auto *pd = reinterpret_cast<cutlass::bfloat16_t *>(out.data_ptr<at::BFloat16>());
    if (is_ppu1v5_device()) {
        using Native = DenseBF16GemmCuteFreeRuntimeT<cutlass::bfloat16_t>;
        const Native::GemmArguments ga{.mode = cutlass::gemm::GemmUniversalMode::kGemm,
                                       .problem_shape = {m, n, k, 1},
                                       .mainloopargs = {pa, sa, pb, sb},
                                       .epilogueargs = {{1, 0}, nullptr, sd, pd, sd},
                                       .hw_info = {0, sms},
                                       .scheduler = {(uint32_t)m, (uint32_t)n, (uint32_t)k, nullptr}};
        const auto plan = get_bf16_gemm_rs_kernel_config(selected, m, n, k, world);
        const Native::Args base{
            .launch_info = {bm, bn, bk, wm, wn, wk, true, stages, "Normal", "Default", "bf16_gemm_rs", false,
                            plan.input_overlap, plan.nonpersistent, plan.b_cache_policy},
            .launch_args = {dim3(sms), dim3(plan.launch.threads), plan.launch.smem_size},
            .kernel_params = Native::to_underlying_arguments_rtc(ga, state.data_ptr())};
        using Runtime = Bf16GemmRSCuteFreeRuntime;
        const auto launch_plan = resolve_bf16_gemm_rs_launch({base, m, n, k, rank, world, plan});
        // Record the operation once, including when it launches two kernels.
        const auto& producer = launch_plan.producer;
        return inspect_or_launch_gemm_rs<Runtime>(producer, launch, producer.args.plan.shared_packets, wk,
                                                  launch_plan.local ? &*launch_plan.local : nullptr);
    }
    using Native = BF16GemmCutlass3RuntimeT<cutlass::bfloat16_t>;
    const Native::GemmArguments ga{.mode = cutlass::gemm::GemmUniversalMode::kGemm,
                                   .problem_shape = {m, n, k, 1},
                                   .mainloopargs = {pa, sa, pb, sb},
                                   .epilogueargs = {{1, 0}, nullptr, sd, pd, sd},
                                   .hw_info = {0, sms},
                                   .scheduler = {(uint32_t)m, nullptr},
                                   .signal = nullptr};
    const auto [tiles, threads, smem_size] = gemm_rs_tile_resources(config).launch_geometry(m, n);
    const Native::Args base{.launch_info = {bm, bn, bk, wm, wn, 1, stages, "Normal", "Default", "bf16_gemm_rs", false},
                            .launch_args = {dim3(sms), dim3(threads), smem_size},
                            .kernel_params = Native::to_underlying_arguments_rtc(ga, state.data_ptr())};
    using Runtime = Bf16GemmRSRuntime<Native>;
    const auto plan = resolve_gemm_rs_launch<Runtime>({base, m, n, k, rank, world}, tiles);
    return inspect_or_launch_gemm_rs<Runtime>(plan, launch, 0, wk);
}

inline void bf16_gemm_rs(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& out,
                         const torch::Tensor& state, GemmCommShape shape, int rank, int world, GemmRSConfigCache& configs) {
    if (world == 1) {
        const auto [m, n, k] = shape;
        bf16_gemm(a, b, out, m, n, k);
        return;
    }
    launch_bf16_gemm_rs(a, b, out, state, shape, rank, world, get_gemm_rs_config(configs, GemmCommKind::BF16, shape, world));
}


class Bf16GemmAGRuntime final : public LaunchRuntime<Bf16GemmAGRuntime> {
  public:
    struct Args {
        LaunchArgs launch_args;
        AgGemmParams kernel_params;
        GemmCommTileConfig config;
        int m, n, k, wk, world, chunk_rows;
        bool wait_data;
        bool local_first, deferred_retire, vector_store;
    };
    static auto compile_key(const Args& a) {
        return std::make_tuple(a.config, a.m, a.n, a.k, a.wk, a.world, a.chunk_rows,
                               a.wait_data, a.local_first, a.deferred_retire, a.vector_store);
    }
    static std::string kernel_name(const Args& a) {
        if (!a.wait_data)
            return "dma_all_gather_gemm_compute_only";
        // Complete tiles can reuse matrix operands without extending the
        // live ranges of masked loads and stores in the trailing tiles.
        const bool unmasked = a.m % std::get<1>(a.config) == 0 && a.n % std::get<2>(a.config) == 0 &&
                              a.k % std::get<3>(a.config) == 0;
        return unmasked ? "dma_all_gather_gemm_unmasked" : "dma_all_gather_gemm";
    }
    static std::string generate_impl(const Args& a) {
        const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = a.config;
        return fmt::format(R"(
#include <deep_gemm/gemm_comm/bf16_gemm_comm.cuh>
using Kernel=deep_gemm::gemm_comm::AgGemm<{0},{1},{2},{3},{4},{5},{6},{7},{8},{9},{10},{11},{12},{13},{14},{15},{17}>;
extern "C" __global__ __launch_bounds__(Kernel::MaxThreadsPerBlock,1)
void {16}(Kernel::Params p) {{ extern __shared__ char smem[]; Kernel{{}}(p,smem); }}
)", a.m, a.n, a.k, bm, bn, bk, wm, wn, a.wk, stages, a.world, a.chunk_rows,
            a.wait_data ? "true" : "false", a.local_first ? "true" : "false",
            a.deferred_retire ? "true" : "false", a.vector_store ? "true" : "false", kernel_name(a), sms);
    }
    static void launch_impl(const KernelHandle& k, const LaunchConfigHandle& c, const Args& a) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(k, c, a.kernel_params));
    }
};

class RankMajorBf16Runtime final : public LaunchRuntime<RankMajorBf16Runtime> {
  public:
    struct Params {
        const void* a;
        const void* b;
        void* out;
        int m, n, k, lda, ldb, ldd;
        const void* layout;
        uint32_t schedule_m, schedule_n, schedule_k;
    };
    struct Args {
        LaunchArgs launch_args;
        Params params;
        int shard_columns, block_columns, stages;
    };

    static auto compile_key(const Args& a) { return std::make_tuple(a.shard_columns, a.block_columns, a.stages); }

    static std::string generate_impl(const Args& a) {
        return fmt::format(R"(
#include <deep_gemm/gemm_comm/bf16_gemm_comm.cuh>
using Kernel = deep_gemm::gemm_comm::RankMajorBf16Gemm<{}, 256, {}, 64, {}>::Kernel;
static_assert(sizeof(Kernel::Params) == {});
extern "C" __global__ __launch_bounds__(Kernel::MaxThreadsPerBlock, 1)
void bf16_rank_major_gemm(Kernel::Params p) {{
    extern __shared__ __align__(128) char smem[];
    Kernel{{}}(p, smem);
}}
)", a.shard_columns, a.block_columns, a.stages, sizeof(Params));
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, const Args& a) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, a.params));
    }
};

inline auto prepare_rank_major_bf16_gemm_nt(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& out) {
    TORCH_CHECK(is_ppu1v5_device() && a.dim() == 2 && b.dim() == 2 && out.dim() == 3,
                "rank-major BF16 GEMM requires PPU0015 and two input matrices");
    const auto world = out.size(0), m = a.size(0), n = b.size(0), k = a.size(1), cols = out.size(2);
    TORCH_CHECK((world == 2 || world == 4 || world == 8) && m > 0 && m <= 32768 && k > 0 &&
                    k <= INT_MAX && k % 128 == 0 && cols > 0 && cols <= 256 && cols % 64 == 0 &&
                    out.size(1) == m && n == world * cols && b.size(1) == k,
                "invalid rank-major BF16 GEMM shape");
    for (const auto& t : {a, b, out})
        TORCH_CHECK(t.is_hggc() && t.device() == a.device() && t.scalar_type() == torch::kBFloat16 &&
                        t.is_contiguous() && reinterpret_cast<uintptr_t>(t.data_ptr()) % 128 == 0,
                    "rank-major BF16 GEMM requires aligned contiguous BF16 tensors on one device");
    const int sms = get_num_sms();
    const int rank_tiles = int(ceil_div(m, int64_t(256)) * world);
    // Split the N tiles when the rank-wide tiles would leave most of a wave vacant.
    const int block_columns = bf16_ag_weight_columns(rank_tiles, int(cols), sms);
    const bool finer_columns = block_columns < cols;
    const int stages = finer_columns ? 4 : 3;
    const int grid = std::min(sms, rank_tiles * int(cols / block_columns));
    const int shared = 2 * (256 + block_columns) * 64 * stages;
    RankMajorBf16Runtime::Args args{
        {dim3(grid), dim3(512), shared},
        {a.data_ptr(), b.data_ptr(), out.data_ptr(), int(m), int(n), int(k), int(k), int(k), int(n),
         nullptr, uint32_t(m), uint32_t(n), uint32_t(k)},
        int(cols), block_columns, stages
    };
    auto kernel = compiler->build_cached<RankMajorBf16Runtime>("bf16_rank_major_gemm", args);
    return GemmCommLaunchPlan<RankMajorBf16Runtime>{std::move(args), std::move(kernel), sms};
}

inline auto prepare_bf16_gemm_ag_kernel(const torch::Tensor& input, const torch::Tensor& weight, const torch::Tensor& out,
                                   const torch::Tensor& state, int rank, int world,
                                   const std::pair<GemmCommTileConfig, int>& selected, int chunk_rows,
                                   bool wait_data = true, bool local_first = false, bool deferred_retire = false,
                                   bool vector_store = false) {
    TORCH_CHECK(input.dim() == 2 && weight.dim() == 2 && out.dim() == 2 && input.size(0) > 0 && chunk_rows > 0 &&
                    (world == 2 || world == 4 || world == 8) && rank >= 0 && rank < world,
                "invalid AllGather GEMM arguments");
    const int64_t m64 = input.size(0) * world, n64 = weight.size(0), k64 = input.size(1);
    TORCH_CHECK(m64 <= INT_MAX && n64 > 0 && n64 <= INT_MAX && n64 % 2 == 0 && k64 > 0 && k64 <= INT_MAX &&
                    k64 % 64 == 0 && weight.size(1) == k64 && out.sizes() == std::vector<int64_t>({m64, n64}),
                "invalid AllGather GEMM shapes");
    for (const auto& t : {input, weight, out})
        TORCH_CHECK(t.is_hggc() && t.device() == input.device() && t.is_contiguous() &&
                        t.scalar_type() == torch::kBFloat16,
                    "AllGather GEMM requires contiguous BF16 operands on one device");
    TORCH_CHECK(state.device() == input.device() && state.scalar_type() == torch::kLong && state.is_contiguous() &&
                    state.numel() == 5,
                "invalid AllGather GEMM state");
    const int m = m64, n = n64, k = k64;
    const auto& [config, wk] = selected;
    const auto& [sms, bm, bn, bk, wm, wn, stages, smem] = config;
    TORCH_CHECK(sms > 0 && sms <= get_num_sms() && bm > 0 && bn > 0 && bk > 0 && wm > 0 && wn > 0 && wk > 0 &&
                    bm % wm == 0 && bn % wn == 0 && wm % 16 == 0 && wn % 16 == 0 &&
                    bk % 32 == 0 && wk % 32 == 0 && bk % wk == 0 && stages >= 2 && std::get<0>(smem) > 0 &&
                    std::get<0>(smem) <= gemm_comm_smem_capacity(),
                "invalid selected AllGather GEMM configuration");
    const int threads = (bm / wm) * (bn / wn) * (bk / wk) * 32;
    TORCH_CHECK(threads > 0 && threads <= at::hggc::getCurrentDeviceProperties()->maxThreadsPerBlock,
                "AllGather GEMM tile exceeds thread capacity");
    const int64_t tiles = int64_t((m + int64_t(bm) - 1) / bm) * ((n + int64_t(bn) - 1) / bn);
    TORCH_CHECK(tiles <= INT_MAX, "AllGather GEMM scheduler exceeds int32 capacity");
    const bool aligned_output = (reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0;
    // Preserve the planner's owner-wave choice; other tiles pack output in
    // registers. Each bounded store contains eight aligned BF16 elements.
    const bool planned_vector_store = vector_store && wait_data && bk == wk && aligned_output && n % 8 == 0 &&
        std::get<0>(smem) + 512 * (threads / 32) <= gemm_comm_smem_capacity();
    const bool owner_wave = wait_data && deferred_retire &&
        Bf16AgWaveLayout(m, n, k, world, sms, bm, bn, bk, wm, wn, wk, stages, planned_vector_store).enabled;
    const bool use_vector_store = wait_data && bk == wk && aligned_output && n % 8 == 0 && !owner_wave;
    const int dynamic_shared = std::get<0>(smem);
    TORCH_CHECK(dynamic_shared <= gemm_comm_smem_capacity(), "AllGather GEMM output scratch exceeds capacity");
    Bf16GemmAGRuntime::Args a{{dim3(sms), dim3(threads), dynamic_shared},
                          {input.data_ptr(), weight.data_ptr(), out.data_ptr(), state.data_ptr<int64_t>(), rank},
                          config,
                          m,
                          n,
                          k,
                          wk,
                          world,
                          chunk_rows,
                          wait_data,
                          local_first,
                          deferred_retire,
                          use_vector_store};
    auto kernel = compiler->build_cached<Bf16GemmAGRuntime>(Bf16GemmAGRuntime::kernel_name(a), a);
    // Geometry belongs to the resource planner. Compiler occupancy determines
    // the launch grid without a second, hidden tile-selection policy.
    const auto& actual = a.config;
    const int actual_bm = std::get<1>(actual), actual_bn = std::get<2>(actual);
    const bool local_wave = wait_data && deferred_retire &&
        Bf16AgWaveLayout(m, n, k, world, sms, actual_bm, actual_bn, bk, std::get<4>(actual),
                        std::get<5>(actual), wk, stages, a.vector_store).enabled;
    const int work = ceil_div(m, actual_bm) * ceil_div(n, actual_bn);
    a.launch_args.grid_dim.x = get_gemm_comm_grid(kernel, a.launch_args, local_wave ? std::max(work, sms) : work);
    TORCH_CHECK(a.launch_args.grid_dim.x > 0, "AllGather GEMM cannot reside");
    return GemmCommLaunchPlan<Bf16GemmAGRuntime>{std::move(a), std::move(kernel), sms};
}

class Bf16GemmAGResidentRuntime final : public LaunchRuntime<Bf16GemmAGResidentRuntime> {
  public:
    struct Args {
        LaunchArgs launch_args;
        ResidentBf16Params kernel_params;
        int m, n, k, world;
        ResidentTile tile;
        int weight_stages, block_k;
        bool vector_store;
        int persistent_grid;
        int num_sms;
        int warp_k;
    };

    static auto compile_key(const Args& args) {
        return std::tuple_cat(std::make_tuple(args.m, args.n, args.k, args.world), args.tile,
                              std::make_tuple(args.weight_stages, args.block_k, args.vector_store, args.persistent_grid, args.num_sms, args.warp_k));
    }

    static std::string generate_impl(const Args& args) {
        const auto& [bm, bn, wm, wn, stages, copies] = args.tile;
        return fmt::format(R"(
#include <deep_gemm/gemm_comm/bf16_gemm_comm.cuh>
using Kernel = deep_gemm::gemm_comm::ResidentSerialAgGemm<{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}{}>;
extern "C" __global__ __launch_bounds__(Kernel::Threads, 1)
void resident_serial_all_gather_gemm(deep_gemm::gemm_comm::ResidentBf16Params p) {{
    extern __shared__ __align__(128) char smem[];
    Kernel{{}}(p.gemm, smem, p.partials);
}}
)", args.m, args.n, args.k, args.world, bm, bn, wm, wn, stages, copies, args.weight_stages, args.num_sms, args.block_k, args.vector_store ? "true" : "false", args.persistent_grid,
            args.warp_k ? fmt::format(", {}", args.warp_k) : std::string{});
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, const Args& args) {
        launch_cooperative_gemm_comm(kernel, config, args);
    }
};

inline GemmAGResources launch_bf16_resident_gemm_ag(
        const torch::Tensor& input, const torch::Tensor& weight, const torch::Tensor& out,
        const torch::Tensor& state, int rank, bool launch, int world, const std::optional<ResidentTile>& tile,
        int weight_stages, int block_k, const std::optional<torch::Tensor>& partials, bool persistent, int warp_k) {
    const int sms = get_num_sms();
    TORCH_CHECK(is_ppu1v5_device() && sms > 0 && (world == 2 || world == 4 || world == 8) &&
                    rank >= 0 && rank < world,
                "resident AllGather GEMM requires TP2/4/8 on PPU0015");
    TORCH_CHECK(input.dim() == 2 && weight.dim() == 2 && out.dim() == 2,
                "resident serial AllGather GEMM requires matrices");
    const int64_t m = input.size(0) * world, n = weight.size(0), k = input.size(1);
    TORCH_CHECK(m > 0 && m <= INT_MAX && (persistent || m <= kBf16AgSingleWaveRows) && n > 0 && n % 2 == 0 && k > 0 && k % 64 == 0 && k <= 8192 &&
                    (input.size(0) * k) % 256 == 0 && weight.size(1) == k && out.size(0) == m && out.size(1) == n,
                "invalid resident AllGather GEMM shape or shard alignment");
    TORCH_CHECK(tile.has_value(), "resident AllGather GEMM requires a resource-selected tile");
    const auto& [bm, bn, wm, wn, stages, copies] = *tile;
    const bool tiny = block_k == kTinyBf16K;
    TORCH_CHECK((tiny || block_k == 64 || ((block_k == 128 || block_k == 256 || block_k == 512) && copies <= 32)) && k % block_k == 0,
                "invalid resident AllGather GEMM K tile");
    TORCH_CHECK(!persistent || (!tiny && k >= 512 && input.numel() * 2 <= bf16_ag_persistent_input_budget()),
                "persistent resident math requires a bounded activation shard");
    const int max_bn = persistent ? 512 : 384;
    TORCH_CHECK(bm > 0 && bm <= 512 && bn > 0 && bn <= max_bn &&
                    wm > 0 && wn > 0 && wm % 16 == 0 && wn % 16 == 0 && bm % wm == 0 && (tiny || bn % wn == 0) &&
                    stages >= 2 && stages <= 5 && copies > 0 &&
                    weight_stages >= 0 && weight_stages <= stages && weight_stages * block_k <= k,
                "invalid resident AllGather GEMM tile");
    const int math_tiles = ceil_div(int(m), bm) * ceil_div(int(n), bn);
    const int parts = tiny ? tiny_bf16_parts(int(m)) : 1;
    if (tiny)
        TORCH_CHECK((0 < m && m <= 16) && bn == tiny_bf16_rows(int(m)) && n % bn == 0 && k % 128 == 0 &&
                        tiny_bf16_counters_fit(m, n) && weight_stages == 0 && copies <= 32,
                    "invalid tiny BF16 AllGather GEMM tile");
    TORCH_CHECK((parts == 2) == partials.has_value(), "invalid resident BF16 split-K scratch");
    if (partials)
        TORCH_CHECK(partials->is_hggc() && partials->device() == input.device() && partials->is_contiguous() &&
                        partials->scalar_type() == torch::kFloat && partials->numel() == parts * m * n,
                    "invalid resident BF16 split-K scratch");
    const int persistent_grid = persistent ? std::min(sms, math_tiles) : 0;
    const int grid = persistent ? persistent_grid : math_tiles * parts + (tiny ? copies : 0);
    TORCH_CHECK(!persistent || copies <= grid, "persistent producer count exceeds admitted grid");
    const int wk = warp_k ? warp_k : resident_bf16_warp_k((bm / wm) * (bn / wn), block_k, wm, wn);
    TORCH_CHECK((tiny && !warp_k) || (!tiny && wk >= 64 && wk % 64 == 0 && block_k % wk == 0),
                "invalid resident AllGather warp K partition");
    const int threads = tiny ? 32 * kTinyBf16Warps : (bm / wm) * (bn / wn) * (block_k / wk) * 32;
    for (const auto& tensor : {input, weight, out})
        TORCH_CHECK(tensor.is_hggc() && tensor.device() == input.device() &&
                        tensor.is_contiguous() && tensor.scalar_type() == torch::kBFloat16,
                    "resident serial AllGather GEMM requires contiguous BF16 operands");
    TORCH_CHECK(state.is_hggc() && state.device() == input.device() && state.scalar_type() == torch::kLong &&
                    state.is_contiguous() && state.numel() == 5,
                "invalid resident serial AllGather GEMM state");
    const int math_shared = tiny ? tiny_bf16_shared_bytes(int(m), int(k)) : 2 * stages * (bm + bn) * block_k;
    // Register packing needs no output shared storage. The epilogue masks
    // both axes and only the reduced warp-K leader writes each rectangle.
    const bool vector_store = !tiny && n % 8 == 0 &&
        (reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0;
    const int shared = math_shared;
    const int64_t reduction_shared = tiny ? 0 : int64_t(block_k / wk - 1) * bm * bn * sizeof(float);
    TORCH_CHECK(copies <= math_tiles && grid <= sms && shared <= gemm_comm_smem_capacity() &&
                    reduction_shared <= math_shared &&
                    threads <= at::hggc::getCurrentDeviceProperties()->maxThreadsPerBlock,
                "resident serial AllGather GEMM resources unavailable");
    Bf16GemmAGResidentRuntime::Args args{
        {dim3(grid), dim3(threads), shared},
        {{input.data_ptr(), weight.data_ptr(), out.data_ptr(), state.data_ptr<int64_t>(), rank},
         partials ? partials->data_ptr<float>() : nullptr},
        int(m), int(n), int(k), world, *tile, weight_stages, block_k, vector_store, persistent_grid, sms, warp_k};
    const auto kernel =
        compiler->build_cached<Bf16GemmAGResidentRuntime>("resident_serial_all_gather_gemm", args);
    auto resource_query = args.launch_args;
    resource_query.grid_dim.x = sms;
    // The producer and reader protocols depend on the planned grid. Check
    // cooperative residency without changing the schedule after compilation.
    TORCH_CHECK(get_gemm_comm_grid(kernel, resource_query, grid) == grid,
                "BF16 AllGather cooperative grid exceeds kernel residency");
    return inspect_or_launch_gemm_ag<Bf16GemmAGResidentRuntime>(kernel, args, launch);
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
    bool local_first = false;
    bool warmed[2] = {false, false};
    torch::Tensor resident_state;
    std::optional<torch::Tensor> partials;
    std::shared_ptr<GemmAGTransport> transport;
    std::shared_ptr<Bf16GemmAGExchange> exchange;

    GemmAGResources run(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& out, bool launch) {
        const int sms = get_num_sms();
        if (launch && get_env<int>("show_log", 0)) {
            if (plan.resident) {
                const auto& [bm, bn, wm, wn, stages, copies] = *plan.resident;
                log_gemm_ag_tile({sms, bm, bn, plan.block_k, wm, wn, stages, {}});
            } else if (plan.route == Bf16GemmAGRoute::CopyEngine) {
                log_gemm_ag_tile(plan.selected.first);
            }
        }
        if (plan.route == Bf16GemmAGRoute::Resident)
            return launch_bf16_resident_gemm_ag(a, b, out, resident_state, rank, launch, world, plan.resident,
                                                plan.weight_stages, plan.block_k, partials, plan.persistent, plan.warp_k);
        if (plan.route == Bf16GemmAGRoute::WeightExchange) {
            auto& [weights, outputs, gathered_weights, matrix, send] = *exchange;
            const int rows = a.size(0), n = b.size(0), weight_chunk = n / 2, output_chunk = rows / 2;
            const int output_chunks = ceil_div(rows, output_chunk);
            const bool aligned = reinterpret_cast<uintptr_t>(a.data_ptr()) % 128 == 0 && rows <= 32768;
            auto packed = send.narrow(0, 0, out.numel()).view({world, rows, n});
            std::optional<GemmCommLaunchPlan<RankMajorBf16Runtime>> consumer;
            if (aligned)
                consumer = prepare_rank_major_bf16_gemm_nt(a, gathered_weights, packed);
            if (launch && consumer && get_env<int>("show_log", 0))
                printf("ThreadblockShape[256, %d, 64], num_stages:%d\n",
                       consumer->args.block_columns, consumer->args.stages);
            if (!launch) {
                weights->prepare(false);
                all_gather_wait_peer(weights->state, rank, n, false, weight_chunk, world, false);
                all_gather_epoch(weights->state, rank, world, sms, true, false);
                outputs->prepare(false);
                all_gather_wait_peer(outputs->state, rank, output_chunks, false, 1, world, false);
                if (consumer) inspect_or_launch_gemm_ag(*consumer, false);
                return {0, 0, 0, 0};
            }
            weights->initialize_transport();
            outputs->initialize_transport();
            auto weight_pending = weights->enqueue(b, 0, weight_chunk);
            gathered_weights.narrow(0, rank * n, n).copy_(b, true);
            outputs->prepare(true);
            all_gather_wait_peer(weights->state, rank, n, true, weight_chunk, world, false);
            if (consumer) {
                inspect_or_launch_gemm_ag(*consumer, true);
            } else {
                auto product = matrix.narrow(0, 0, out.numel()).view({rows, world * n});
                at::mm_out(product, a, gathered_weights.transpose(0, 1));
                packed.copy_(product.view({rows, world, n}).transpose(0, 1));
            }
            weights->finish(weight_pending);
            auto output_pending = outputs->enqueue(packed, 0, output_chunk, true);
            auto result = outputs->payloads[rank].narrow(0, 0, out.numel()).view_as(out);
            result.narrow(0, rank * rows, rows).copy_(packed.select(0, rank));
            all_gather_wait_peer(outputs->state, rank, output_chunks, true, 1, world, false);
            out.copy_(result);
            outputs->finish(output_pending, true);
            return {0, 0, 0, 0};
        }
        TORCH_CHECK(transport, "BF16 CE execution requires initialized transport");
        const auto consumer = prepare_bf16_gemm_ag_kernel(a, b, out, transport->state, rank, world, plan.selected,
                                                        plan.chunk_rows, true, local_first,
                                                        transport->retire_during_prepare, plan.vector_store);
        std::optional<GemmAGTransport::Pending> pending;
        GemmAGResources result{};
        const auto run_consumer = [&] { result = inspect_or_launch_gemm_ag(consumer, launch); };
        if (launch) {
            pending = transport->enqueue(a, plan.direct_local ? 0 : std::get<1>(plan.selected.first), plan.chunk_rows,
                                         false, run_consumer);
        } else {
            transport->prepare(false);
            run_consumer();
        }
        if (pending) transport->finish(*pending, transport->retire_during_prepare);
        else if (transport->finish_kernel)
            all_gather_epoch(transport->state, rank, world, sms, true, false);
        return result;
    }
};

inline Bf16GemmAGWorkspace prepare_bf16_gemm_ag(const Bf16GemmAGConfig& plan, GemmCommShape shape,
                                               int rank, int world, bool automatic, const pybind11::object& storage,
                                               const std::shared_ptr<GemmAGTransport>& transport,
                                               std::map<int, std::shared_ptr<Bf16GemmAGExchange>>& exchanges) {
    Bf16GemmAGWorkspace p;
    p.rank = rank;
    p.world = world;
    p.plan = plan;
    p.local_first = automatic;
    if (plan.route == Bf16GemmAGRoute::Resident) {
        auto buffers = storage.attr("resident")(shape.m, shape.n, plan.block_k == 16 && shape.m > 8);
        std::tie(p.resident_state, p.partials) =
            buffers.cast<std::pair<torch::Tensor, std::optional<torch::Tensor>>>();
    } else if (plan.route == Bf16GemmAGRoute::WeightExchange) {
        auto& exchange = exchanges[shape.n];
        if (!exchange) {
            auto buffers = storage.attr("exchange")(shape.n);
            auto value = std::make_shared<Bf16GemmAGExchange>();
            pybind11::object weights, outputs;
            std::tie(weights, outputs, value->gathered_weights, value->matrix, value->send) =
                buffers.cast<std::tuple<pybind11::object, pybind11::object, torch::Tensor, torch::Tensor, torch::Tensor>>();
            value->weights = make_gemm_ag_transport(weights, rank, world);
            value->outputs = make_gemm_ag_transport(outputs, rank, world, true);
            exchange = std::move(value);
        }
        p.exchange = exchange;
    } else {
        p.transport = transport;
    }
    return p;
}

} // namespace deep_gemm::gemm_comm
