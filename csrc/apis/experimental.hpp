#pragma once

#include <pybind11/pybind11.h>

#include "../experimental/bf16_gemm_nt_with_add_norm_n1024_k2816.hpp"
#include "../experimental/bf16_gemm_nt_with_bias_add_norm_n1024_k1024.hpp"
#include "../experimental/bf16_gemm_nt_with_swiglu_n5632_k1024.hpp"
#include "../experimental/fp8_gemm_nt_segmented_k256.hpp"
#include "../experimental/v41f_qkv_lora.hpp"
#include "../experimental/v41f_wv_o_proj.hpp"

namespace deep_gemm::experimental {

static void register_apis(pybind11::module_& m) {
    namespace py = pybind11;
    auto sub = m.def_submodule("experimental", "Experimental kernels without stability guarantees");
    sub.def("bf16_gemm_nt_with_add_norm_n1024_k2816", &dense_fused::bf16_gemm_nt_with_add_norm_n1024_k2816,
            py::arg("a"), py::arg("b"), py::arg("gamma"), py::arg("residual"), py::arg("d"));
    sub.def("bf16_gemm_nt_with_bias_add_norm_n1024_k1024", &dense_fused::bf16_gemm_nt_with_bias_add_norm_n1024_k1024,
            py::arg("a"), py::arg("b"), py::arg("bias"), py::arg("gamma"), py::arg("residual"), py::arg("d"));
    sub.def("bf16_gemm_nt_with_swiglu_n5632_k1024", &dense_fused::bf16_gemm_nt_with_swiglu_n5632_k1024,
            py::arg("a"), py::arg("b"), py::arg("d"));
    sub.def("fp8_gemm_nt_segmented_k256", &dense_fused::fp8_gemm_nt_segmented_k256,
            py::arg("a"), py::arg("b"), py::arg("d"));
    sub.def("v41f_qkv_lora", &v41f_qkv_lora,
            py::arg("x"), py::arg("qkv_weight"), py::arg("q_b_weight"), py::arg("q_norm_weight"),
            py::arg("kv_norm_weight"), py::arg("positions"), py::arg("cos_sin"), py::arg("slots"),
            py::arg("q"), py::arg("cache"), py::arg("eps"));
    sub.def("v41f_wv_o_proj", &v41f_wv_o_proj,
            py::arg("x"), py::arg("wv_weight"), py::arg("o_weight"), py::arg("y"));
}

} // namespace deep_gemm::experimental
