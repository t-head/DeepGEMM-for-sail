#pragma once

#include <pybind11/pybind11.h>

#include "../experimental/v41f_qkv_lora.hpp"

namespace deep_gemm::experimental {

static void register_apis(pybind11::module_& m) {
    namespace py = pybind11;
    auto sub = m.def_submodule("experimental", "Experimental kernels without stability guarantees");
    sub.def("v41f_qkv_lora", &v41f_qkv_lora,
            py::arg("x"), py::arg("qkv_weight"), py::arg("q_b_weight"), py::arg("q_norm_weight"),
            py::arg("kv_norm_weight"), py::arg("positions"), py::arg("cos_sin"), py::arg("slots"),
            py::arg("q"), py::arg("cache"), py::arg("eps"));
}

} // namespace deep_gemm::experimental
