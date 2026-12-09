#pragma once

#include "../jit_kernels/impls/bf16_gemm.hpp"
#include "../jit_kernels/impls/dense_fused.hpp"

#include "../jit_kernels/impls/bf16xfp32_gemm.hpp"

namespace deep_gemm::dense_fused {

static void bf16_gemm_nt_with_swiglu_n5632_k1024(const Tensor& a, const Tensor& b, const Tensor& d) {
    constexpr int n = 5632, k = 1024;
    check_board(a);
    TORCH_CHECK(a.dim() == 2 && a.size(1) == k && b.sizes() == at::IntArrayRef({n, k}),
                "Invalid projection shape");
    const auto m = a.size(0);
    TORCH_CHECK(m <= INT_MAX/11 && d.sizes() == at::IntArrayRef({m, n/2}),
                "Invalid output shape");
    auto check_input = [&](const Tensor& t) {
        TORCH_CHECK(t.device() == a.device() && t.scalar_type() == torch::kBFloat16 && t.is_contiguous(),
                    "Projection tensors must be contiguous BF16 on the current device");
    };
    for (const auto& t : {a, b, d}) check_input(t);
    TORCH_CHECK(!overlaps(d, a) && !overlaps(d, b), "Output overlaps a projection operand");
    if (!m) return;
    const char* kind = "swiglu";
    DgProfParam prof;
    if (profiling_enabled()) prof.set_dense_fused_params(kind, m, n, k, current_stream());
    auto guard = show_gemm_ut(prof);
    const auto aligned = [](const Tensor& t, unsigned bytes) {
        return reinterpret_cast<uintptr_t>(t.data_ptr()) % bytes == 0;
    };
    constexpr int bm = 128, bn = 128, bk = 64, wm = 64, wn = 32, stages = 2;
    const auto projection_config = [=](int sms) {
        return ConfigTuple{sms, bm, bn, bk, wm, wn, stages, {0, 0, 0}};
    };
    // Fixed K order and the same row reduction across prefixes and storage offsets.
    if (heuristics_runtime->get_deterministic_algorithms()) {
        const auto cfg = projection_config(get_num_sms());
        const auto lhs = aligned(a, 16) ? a : a.clone();
        const auto rhs = aligned(b, 16) ? b : b.clone();
        auto out = aligned(d, 4) ? d : torch::empty_like(d);
        bf16xfp32_gemm_cute_free_impl<cutlass::bfloat16_t>(
            lhs, rhs.narrow(0, 0, n/2), rhs.narrow(0, n/2, n/2), out, 0.0, int(m), n/2, k, cfg, true);
        if (out.data_ptr() != d.data_ptr()) d.copy_(out);
        return;
    }
    // The dual-B pipeline loads A once for paired gate/up tiles and writes
    // SiLU(gate)*up directly from its two FP32 accumulator fragments.
    if (m >= 16 && reinterpret_cast<uintptr_t>(a.data_ptr())%16 == 0 &&
        reinterpret_cast<uintptr_t>(b.data_ptr())%16 == 0 && reinterpret_cast<uintptr_t>(d.data_ptr())%4 == 0) {
        // The two-stage tile stages A and both B panels in 96 KiB. Amortize
        // persistent-grid startup over two full waves of shared-memory slots.
        constexpr int tile_smem = dual_b::shared_storage_bytes(bm, bn, bk, wm, wn, bk, stages, false, 1, false);
        const int slots_per_cu = device_runtime->get_prop()->sharedMemPerMultiprocessor / tile_smem;
        const int sms = get_num_sms();
        const int64_t full_tiles = (m / bm) * ((n / 2) / bn);
        std::optional<ConfigTuple> cfg;
        if (slots_per_cu >= 2 && full_tiles >= 2LL * slots_per_cu * sms)
            cfg = projection_config(sms);
        bf16xfp32_gemm_cute_free_impl<cutlass::bfloat16_t>(
            a, b.narrow(0, 0, n/2), b.narrow(0, n/2, n/2), d, 0.0, int(m), n/2, k, cfg, true);
        return;
    }
    auto z = torch::empty({m, n}, a.options().dtype(torch::kFloat));
    // Shapes, dtype, device, layout and disjoint output have been checked above.
    bf16_gemm(a, b, z, int(m), n, k);
    RowArgs args{z.data_ptr<float>(), nullptr, nullptr, nullptr, d.data_ptr()};
    if (aligned(d, 8)) {
        const unsigned blocks_per_row = m < 32 ? 11 : 2;
        DenseRuntime<RowArgs>::run({{dim3(m, blocks_per_row), dim3(m < 32 ? 64 : 128), 0}, kind, "vector_swiglu", args});
        return;
    }
    DenseRuntime<RowArgs>::run({{dim3(m*11), dim3(256), 0}, kind, "swiglu", args});
}

}  // namespace deep_gemm::dense_fused
