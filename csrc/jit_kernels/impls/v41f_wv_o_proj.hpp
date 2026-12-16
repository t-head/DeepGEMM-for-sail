#pragma once

#include <string_view>
#include <torch/extension.h>
#include <deep_gemm/common/profiling_interface.cuh>

#include "compiler_options.hpp"
#include "../heuristics/v41f_wv_o_proj.hpp"

namespace deep_gemm::v41f_projection {

struct ProjectionArgs {
    ProjectionPlan plan;
    LaunchArgs launch_args;
    int m;
    const void* x;
    const float* x_scale;
    const void* wv_weight;
    const float* wv_scale;
    const void* o_weight;
    const float* o_scale;
    void* wv_workspace;
    void* mid_fp8;
    float* mid_scale;
    void* y;
};

class Runtime final : public LaunchRuntime<Runtime> {
public:
    using Args = ProjectionArgs;

    static auto compile_key(const Args& args) {
        const auto& p = args.plan;
        const auto& wide = p.o_wide;
        const bool overlap = p.o_schedule == OSchedule::OverlapRows;
        // M224 uses a literal launch argument. Only the overlap kernel takes a fixed row template argument.
        const std::string_view rows = p.fixed_rows == 224 ? "224" : "m";
        return std::tuple_cat(p.wv.key(), p.o.key(), std::make_tuple(
            p.threads, p.wv_group_rows, p.o_group_rows, p.split_wv_tail, p.split_o_tail, p.prefetch_mask,
            p.row_fringe, p.group_o_columns, p.quant_row_threads, p.packed_amax,
            wide.n, wide.warp_m, wide.warp_n, wide.stride, wide.single_row, p.register_wv,
            overlap ? p.fixed_rows : 0, overlap, p.wv.extra_weight_stage(), wide.block_m, wide.at_end,
            p.o_schedule == OSchedule::Staggered, p.o_schedule == OSchedule::RegisterPrefetch,
            p.o_schedule == OSchedule::SplitRows, rows));
    }

    static std::string generate_impl(const Args& args) {
        return std::apply([](auto... config) {
            return fmt::format(R"(
#include <deep_gemm/impls/v41f_wv_o_proj.cuh>
extern "C" __global__ __launch_bounds__({12})
void v41f_wv_o_proj(int m, const void* x, const float* x_scale,
                   const void* wv, const float* wv_scale, const void* wo, const float* wo_scale,
                   void* mid_bf16, void* mid_fp8, float* mid_scale, void* y) {{
    extern __shared__ __align__(128) char smem[];
    deep_gemm::v41f_projection::run<{0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}, {9}, {10}, {11}, {12}, {13}, {14}, {15}, {16}, {17}, {18}, {19}, {20}, {21}, {22}, {23}, {24}, {25}, {26}, {27}, {28}, {29}, {30}, {31}, {32}, {33}, {34}, {35}>(
        {36}, x, x_scale, wv, wv_scale, wo, wo_scale, mid_bf16, mid_fp8, mid_scale, y, smem);
}}
)", config...);
        }, compile_key(args));
    }

    static int resident_blocks_per_cu(const CompiledKernel& kernel, const LaunchArgs& args) {
        kernel->set_shared_memory(args.smem_size);
        return kernel->max_active_blocks(args.block_dim.x, args.smem_size);
    }

    static void launch(const CompiledKernel& kernel, const Args& args, std::optional<hggcStream_t> stream = {}) {
        if (is_compile_only()) return;
        auto options = args.launch_args.options(stream);
        options.cooperative = true;
        jit->launch(kernel, options, args.m, args.x, args.x_scale,
            args.wv_weight, args.wv_scale, args.o_weight, args.o_scale,
            args.wv_workspace, args.mid_fp8, args.mid_scale, args.y);
    }
};

inline void launch_projection(ProjectionArgs& args, int cus) {
    const auto kernel = compile_cached<Runtime>("v41f_wv_o_proj", args);
    if (!kernel) return;
    const int resident = Runtime::resident_blocks_per_cu(kernel, args.launch_args);
    TORCH_CHECK(resident > 0, "v41f_wv_o_proj: cooperative grid has no resident blocks");
    const auto& plan = args.plan;
    // A cooperative grid must fit on the device without waiting for another CTA.
    args.launch_args.grid_dim = dim3(std::min(cus * resident, plan.tile_count));
    if (get_env<int>("show_log", 0)) {
        const auto tile = [](const Tile& t) {
            return fmt::format("{}x{}x{} warp={}x{} stages={}", t.m, t.n, t.k, t.warp_m, t.warp_n, t.stages);
        };
        fmt::print("[DeepGemm] v41f_wv_o_proj M={} path=cooperative plan={} Wv=[{}] O=[{}] "
                   "grid={} threads={} smem={} resident_blocks_per_cu={} CUs={} "
                   "row_groups={}/{} prefetch_mask={} split_tail={}/{} row_fringe={} "
                   "balanced_o={} O_wide=[{}x{} warp={}x{} at_end={}] grouped_o_columns={} quant_row_threads={} packed_amax={} register_wv={} overlap_rows={} extra_wv_weight_stage={} stagger_o={} prefetch_register_o={} split_o_rows={}\n",
                   args.m, plan.tuned ? "tuned" : "general", tile(plan.wv), tile(plan.o),
                   args.launch_args.grid_dim.x, plan.threads, plan.smem, resident, cus,
                   plan.wv_group_rows, plan.o_group_rows, plan.prefetch_mask,
                   plan.split_wv_tail, plan.split_o_tail, plan.row_fringe, plan.o_wide.n != 0,
                   plan.o_wide.block_m != 0 ? plan.o_wide.block_m : plan.o.m,
                   plan.o_wide.n, plan.o_wide.warp_m, plan.o_wide.warp_n, plan.o_wide.at_end,
                   plan.group_o_columns, plan.quant_row_threads, plan.packed_amax, plan.register_wv,
                   plan.o_schedule == OSchedule::OverlapRows, plan.wv.extra_weight_stage(),
                   plan.o_schedule == OSchedule::Staggered, plan.o_schedule == OSchedule::RegisterPrefetch,
                   plan.o_schedule == OSchedule::SplitRows);
    }
    DgProfParam profile;
    if (profiling_enabled()) {
        profile = DgProfParam("V41fWvOProj", "fp8");
        profile.add_params("quant_type", "channel");
        profile.add_params("m", args.m);
    }
    auto profiling_guard = show_gemm_ut(profile);
    Runtime::launch(kernel, args);
}

inline void run_projection(const ProjectionPlan& plan, int m, int cus,
        const std::pair<torch::Tensor, torch::Tensor>& x,
        const std::pair<torch::Tensor, torch::Tensor>& wv_weight,
        const std::pair<torch::Tensor, torch::Tensor>& o_weight, const torch::Tensor& y) {
    const int workspace_columns = plan.register_wv ? 8192 / plan.wv.n : 8192;
    const auto workspace = at::empty({m, workspace_columns}, x.first.options().dtype(torch::kBFloat16));
    const auto mid_fp8 = at::empty({m, 8192}, x.first.options());
    // The row-overlap kernel keeps its progress counters after the output scales.
    const int scale_rows = plan.o_schedule == OSchedule::OverlapRows ? ((m + 31) & ~31) + 32 : m;
    const auto mid_scale = at::empty({scale_rows, 1}, x.first.options().dtype(torch::kFloat32));
    ProjectionArgs args{plan, {dim3(cus), dim3(plan.threads), plan.smem}, m,
        x.first.data_ptr(), x.second.data_ptr<float>(),
        wv_weight.first.data_ptr(), wv_weight.second.data_ptr<float>(),
        o_weight.first.data_ptr(), o_weight.second.data_ptr<float>(), workspace.data_ptr(),
        mid_fp8.data_ptr(), mid_scale.data_ptr<float>(), y.data_ptr()};
    launch_projection(args, cus);
}

} // namespace deep_gemm::v41f_projection
