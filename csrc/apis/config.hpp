#pragma once

#include <variant>

#include "../utils/compatibility.hpp"

#include "../runtime/runtime.hpp"
#include "../jit_kernels/heuristics/runtime.hpp"

namespace deep_gemm::config {

static void register_apis(pybind11::module_& m) {
    // This PPU port currently applies the deterministic split policy to Mega Gate.
    m.def("use_deterministic_algorithms", [](bool enabled) { heuristics_runtime->use_deterministic_algorithms(enabled); });
    m.def("set_num_sms", [&](const int& new_num_sms) {
        deep_gemm::runtime->set_num_sms(new_num_sms);
    });
    m.def("get_num_sms", [&]() {
       return deep_gemm::runtime->get_num_sms();
    });
    m.def("set_tc_util", [&](const int& new_tc_util) {
        deep_gemm::runtime->set_tc_util(new_tc_util);
    });
    m.def("get_tc_util", [&]() {
        return deep_gemm::runtime->get_tc_util();
    });
    m.def("set_pdl", [&](const bool& new_enable_pdl) {
        deep_gemm::runtime->set_pdl(new_enable_pdl);
    });
    m.def("get_pdl", [&]() {
        return deep_gemm::runtime->get_pdl();
    });
    m.def("set_ignore_compile_dims", [&](const bool& new_value) {
        heuristics_runtime->set_ignore_compile_dims(new_value);
    });
    m.def("set_block_size_multiple_of", [&](const std::variant<int, std::tuple<int, int>>& new_value) {
        if (std::holds_alternative<int>(new_value)) {
            auto x = std::get<int>(new_value);
            heuristics_runtime->set_block_size_multiple_of(x, x);
        } else {
            auto [x, y] = std::get<std::tuple<int, int>>(new_value);
            heuristics_runtime->set_block_size_multiple_of(x, y);
        }
    });

    // Compile mode: ONLY_COMPILE = 1 compiles and caches kernels but skips launch.
    m.def("set_compile_mode", [](const int& mode) {
        set_compile_mode(mode);
    });
    m.def("get_compile_mode", []() {
        return get_compile_mode();
    });

    m.def("init", [](const std::string& library_root_path) {
        init_jit(library_root_path);
    });
    // Legacy Sail callers can still select a specific PPU SDK.
    m.def("init", [](const std::string& library_root_path, const std::string& sdk_home_path) {
        init_jit(library_root_path, sdk_home_path);
    });
}

} // namespace deep_gemm::config
