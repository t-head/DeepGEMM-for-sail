#pragma once

#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "../jit_kernels/impls/bf16_batch_invariant.hpp"

namespace deep_gemm::batch_invariant {

static void bf16_gemm_nt(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& out) {
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && out.dim() == 2,
                "Batch-invariant NT requires rank-2 tensors");
    const auto m = a.size(0), n = b.size(0), k = a.size(1);
    TORCH_CHECK(b.size(1) == k && out.size(0) == m && out.size(1) == n,
                "Expected a[M,K], b[N,K] and out[M,N]");
    TORCH_CHECK(m <= INT_MAX - 511 && deep_gemm_bf16_common::supports_batch_invariant_nt_shape(n, k),
                "Batch-invariant NT requires dimensions within the dense index limits "
                "and positive N and K divisible by 8");
    int device;
    DG_HGGC_RUNTIME_CHECK(hggcGetDevice(&device));
    for (const auto* tensor : {&a, &b, &out}) {
        TORCH_CHECK(tensor->scalar_type() == torch::kBFloat16 && tensor->is_contiguous(),
                    "Batch-invariant NT requires contiguous BF16 tensors");
        TORCH_CHECK(tensor->device() == a.device() && tensor->get_device() == device,
                    "GEMM tensors must be on the current accelerator");
    }
    TORCH_CHECK(is_contiguous_output_disjoint(out, a) && is_contiguous_output_disjoint(out, b),
                "GEMM output must not overlap an input");
    TORCH_CHECK(is_ppu1v5_device() && std::strcmp(device_runtime->get_prop()->name, "ZW-M890P") == 0,
                "Batch-invariant BF16 NT is supported only on M890");
    if (m > 0)
        launch_bf16_nt(a, b, out, int(m), int(n), int(k));
}

static void register_apis(pybind11::module_& m) {
    namespace py = pybind11;
    m.def("bf16_gemm_nt_batch_invariant", &bf16_gemm_nt,
          py::arg("a"), py::arg("b"), py::arg("out"));
    m.def("supports_batch_invariant_nt_shape", &deep_gemm_bf16_common::supports_batch_invariant_nt_shape,
          py::arg("n"), py::arg("k"));
}

} // namespace deep_gemm::batch_invariant
