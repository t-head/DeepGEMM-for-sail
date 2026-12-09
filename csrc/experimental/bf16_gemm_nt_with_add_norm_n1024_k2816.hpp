#pragma once

#include "../jit_kernels/impls/bf16_gemm.hpp"
#include "../jit_kernels/impls/dense_fused.hpp"

namespace deep_gemm::dense_fused {

static void norm_project(const Tensor& a, const Tensor& b, const Tensor& d,
                         const Tensor& residual, const Tensor& gamma, const Addend& bias) {
    constexpr int n = 1024;
    const int k = bias ? 1024 : 2816;
    check_board(a);
    TORCH_CHECK(a.dim() == 2 && a.size(1) == k && b.sizes() == at::IntArrayRef({n, k}),
                "Invalid projection shape");
    const auto m = a.size(0);
    TORCH_CHECK(m <= INT_MAX/11 && d.sizes() == at::IntArrayRef({m, n}),
                "Invalid output shape");
    auto check_input = [&](const Tensor& t) {
        TORCH_CHECK(t.device() == a.device() && t.scalar_type() == torch::kBFloat16 && t.is_contiguous(),
                    "Projection tensors must be contiguous BF16 on the current device");
    };
    for (const auto& t : {a, b, d}) check_input(t);
    TORCH_CHECK(!overlaps(d, a) && !overlaps(d, b), "Output overlaps a projection operand");
    {
        check_input(residual);
        check_input(gamma);
        TORCH_CHECK(residual.sizes() == d.sizes() && gamma.numel() == n, "Invalid residual or gamma shape");
        TORCH_CHECK(!overlaps(residual, d) && !overlaps(residual, a) && !overlaps(residual, b) &&
                    !overlaps(residual, gamma) && !overlaps(d, gamma), "Overlapping norm buffers");
        if (bias) {
            check_input(*bias);
            TORCH_CHECK(bias->numel() == n && !overlaps(*bias, d) && !overlaps(*bias, residual),
                        "Invalid or overlapping norm bias");
        }
    }
    if (!m) return;
    const char* kind = bias ? "bias_add_norm" : "add_norm";
    DgProfParam prof;
    if (profiling_enabled()) prof.set_dense_fused_params(kind, m, n, k, current_stream());
    auto guard = show_gemm_ut(prof);
    const auto aligned = [](const Tensor& t, unsigned bytes) {
        return reinterpret_cast<uintptr_t>(t.data_ptr()) % bytes == 0;
    };
    const bool vector_norm = aligned(residual, 8) && aligned(gamma, 8) && aligned(d, 8);
    constexpr int bm = 128, bn = 128, bk = 64, wm = 64, wn = 32, stages = 2;
    const auto projection_config = [=](int sms) {
        return ConfigTuple{sms, bm, bn, bk, wm, wn, stages, {0, 0, 0}};
    };
    // Fixed K order and the same row reduction across prefixes and storage offsets.
    if (heuristics_runtime->get_deterministic_algorithms()) {
        const auto cfg = projection_config(get_num_sms());
        const auto lhs = aligned(a, 16) ? a : a.clone();
        const auto rhs = aligned(b, 16) ? b : b.clone();
        auto product = torch::empty({m, n}, a.options().dtype(torch::kFloat));
        bf16_gemm_impl<float>(lhs, rhs, product, int(m), n, k, cfg);
        RowArgs args{product.data_ptr<float>(), bias ? bias->data_ptr() : nullptr,
                     gamma.data_ptr(), residual.data_ptr(), d.data_ptr()};
        const bool vector_io = vector_norm && (!bias || aligned(*bias, 8));
        const auto fn = fmt::format("normalize_row<true, {}, {}>", bias.has_value(), vector_io);
        DenseRuntime<RowArgs>::run({{dim3(m), dim3(256), 0}, kind, fn, args});
        return;
    }
    // For prefill, keeping the GEMM's store minimal leaves more
    // room for its mainloop. The row CTA consumes the FP32 projection in vectors.
    const bool separate_norm = vector_norm && m >= 16 && (!bias || aligned(*bias, 8));
    if (vector_norm && !separate_norm) {
        const void* column_bias = bias ? bias->data_ptr() : nullptr;
        const bool decoded = m == 1 &&
            device_runtime->get_num_simt_sms() == device_runtime->get_prop()->multiProcessorCount &&
            gemv_dense_bf16(a, b, residual, 1, n, k, false, column_bias, true);
        if (m > 2 || decoded) {
            if (!decoded) bf16_gemm_impl<cutlass::bfloat16_t>(a, b, residual, int(m), n, k, std::nullopt, column_bias, true);
            RowArgs args{nullptr, nullptr, gamma.data_ptr(), residual.data_ptr(), d.data_ptr()};
            DenseRuntime<RowArgs>::run({{dim3(m), dim3(128), 0}, kind, "normalize_row<false,false>", args});
            return;
        }
    }
    auto z = torch::empty({m, n}, a.options().dtype(torch::kFloat));
    // Shapes, dtype, device, layout and disjoint output have been checked above.
    bf16_gemm(a, b, z, int(m), n, k);
    RowArgs args{z.data_ptr<float>(), bias ? bias->data_ptr() : nullptr, gamma.data_ptr(),
                 residual.data_ptr(), d.data_ptr()};
    if (separate_norm) {
        DenseRuntime<RowArgs>::run({{dim3(m), dim3(256), 0}, kind,
            bias ? "normalize_row<true,true>" : "normalize_row<true,false>", args});
        return;
    }
    DenseRuntime<RowArgs>::run({{dim3(m), dim3(256), 0}, kind,
        bias ? "add_norm<true>" : "add_norm<false>", args});
}

static void bf16_gemm_nt_with_add_norm_n1024_k2816(const Tensor& a, const Tensor& b,
                                                     const Tensor& gamma, const Tensor& residual, const Tensor& d) {
    norm_project(a, b, d, residual, gamma, std::nullopt);
}
}  // namespace deep_gemm::dense_fused
