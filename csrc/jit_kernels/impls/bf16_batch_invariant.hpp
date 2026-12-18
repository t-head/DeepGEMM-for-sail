#pragma once

#include "bf16_gemm.hpp"
#include "../heuristics/bf16_batch_invariant.hpp"

namespace deep_gemm::batch_invariant {

// Reuse the dense kernel and JIT cache without entering the general NT dispatcher.
static void launch_bf16_nt(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& out,
                           int m, int n, int k) {
    namespace bf16 = deep_gemm_bf16_common;
    using BF16 = cutlass::bfloat16_t;
    using Runtime = DenseBF16GemmCuteFreeRuntimeT<BF16>;

    const int num_sms = bf16::get_num_tensor_sms_810e();
    const auto [sms, bm, bn, bk, wm, wn, wk, stages] = bf16::select_batch_invariant_tile(m, n, k, num_sms);
    DG_HOST_ASSERT(bk == wk);
    const int smem = std::get<0>(bf16::get_smem_config(stages, k, bm, bn, bk));
    const int blocks_per_cu = std::max(1, deep_gemm_adaptive::SMEM_SIZE / smem);
    const int tiles_m = ceil_div(m, bm), tiles_n = ceil_div(n, bn);
    const int64_t tiles = int64_t(tiles_m) * tiles_n;
    const int capacity = sms * blocks_per_cu;
    const bool overlap = tiles > 3LL * capacity && k <= 2048;
    const auto policy = bf16::memory_policies_enabled()
        ? bf16::get_memory_execution_policy(m, n, bm, bn, sms, blocks_per_cu, num_sms,
                                      device_runtime->get_prop()->multiProcessorCount)
        : bf16::MemoryExecutionPolicy{};
    DG_HOST_ASSERT(!policy.nonpersistent || !overlap);
    const dim3 grid(policy.nonpersistent ? tiles : capacity);
    const dim3 block((bm / wm) * (bn / wn) * 32);
    const char* name = overlap ? "bf16_deep_gemm_cute_free_ovlp" : "bf16_deep_gemm_cute_free";

    auto* dst = static_cast<BF16*>(out.data_ptr());
    // The dense JIT key needs the actual N and output pointer for store alignment.
    Runtime::Args args{};
    args.launch_info = {bm, bn, bk, wm, wn, wk, true, stages, "Normal", "Default",
                        name, false, overlap, policy.nonpersistent, policy.b_cache_policy};
    args.launch_args = {grid, block, smem};
    args.kernel_params.problem_shape = {m, n, k, 1};
    args.kernel_params.collective_epilogue_params.ptr_D = dst;
    auto runtime = compiler->build_cached<Runtime>(name, args);
    if (is_compile_only()) return;

    kernel::DenseGemmParams<BF16, BF16> params{
        static_cast<const BF16*>(a.data_ptr()), static_cast<const BF16*>(b.data_ptr()), dst,
        m, n, k, k, k, n, {uint32_t(m), uint32_t(n), uint32_t(k), nullptr}};
    const auto stream = current_stream();
    auto config = construct_launch_config(runtime->kernel, stream, smem, grid, block);
    DgProfParam profiling;
    if (profiling_enabled()) {
        profiling.set_params(GemmType::Normal, false, "bf16", 1, m, n, k, 0, nullptr, stream);
        profiling.add_params("batch_invariant", 1);
    }
    {
        auto guard = show_gemm_ut(profiling);
        DG_HGGC_UNIFIED_CHECK(launch_kernel(runtime->kernel, config, params));
    }
    if (const auto log = std::getenv("show_log"); log && isdigit(*log)) {
        printf("[DenseGemm_BF16_BatchInvariant:] problem:[%d, %d, %d], grid:%u, threads:%u\n",
               m, n, k, grid.x, block.x);
        printf("ThreadblockShape[%d, %d, %d], WarpShape[%d, %d, %d], num_stages:%d\n",
               bm, bn, bk, wm, wn, wk, stages);
        printf("b_cache_policy:%d, nonpersistent:%d, overlap_on:%d, SMSIZE:%d\n",
               policy.b_cache_policy, int(policy.nonpersistent), int(overlap), smem);
    }
}

} // namespace deep_gemm::batch_invariant
