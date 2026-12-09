#pragma once

#include <pybind11/pybind11.h>

#include "../experimental/v41f_qkv_lora.hpp"
#include "../experimental/v41f_wv_o_proj.hpp"

namespace deep_gemm::experimental {

static void register_apis(pybind11::module_& m) {
    namespace py = pybind11;
    auto sub = m.def_submodule("experimental", "Experimental kernels without stability guarantees");
    sub.def("v41f_qkv_lora", &v41f_qkv_lora,
            py::arg("x"), py::arg("qkv_weight"), py::arg("q_b_weight"), py::arg("q_norm_weight"),
            py::arg("kv_norm_weight"), py::arg("positions"), py::arg("cos_sin"), py::arg("slots"),
            py::arg("q"), py::arg("cache"), py::arg("eps"));
    sub.def("v41f_wv_o_proj", &v41f_wv_o_proj,
            py::arg("x"), py::arg("wv_weight"), py::arg("o_weight"), py::arg("y"));
    sub.def("v41f_qkv_lora_uniform_fp8", &v41f_qkv_lora_impl<true>,
            py::arg("x"), py::arg("qkv_weight"), py::arg("q_b_weight"), py::arg("q_norm_weight"),
            py::arg("kv_norm_weight"), py::arg("positions"), py::arg("cos_sin"), py::arg("slots"),
            py::arg("q"), py::arg("cache"), py::arg("eps"), py::arg("skip_slot_zero") = false,
            py::arg("index_q") = std::nullopt);
    sub.def("v41f_qkv_lora_uniform_fp8_packet_q_b", &v41f_qkv_lora_impl<true, true>,
            "Write uniform-FP8 SWA slots and project packet Q-B weights directly to BF16 MegaAttention order.",
            py::arg("x"), py::arg("qkv_weight"), py::arg("q_b_weight"), py::arg("q_norm_weight"),
            py::arg("kv_norm_weight"), py::arg("positions"), py::arg("cos_sin"), py::arg("slots"),
            py::arg("q"), py::arg("cache"), py::arg("eps"), py::arg("skip_slot_zero") = false,
            py::arg("index_q") = std::nullopt);
}

} // namespace deep_gemm::experimental
