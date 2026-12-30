#pragma once

#include <pybind11/pybind11.h>

#include "../experimental/bf16_gemm_nt_with_add_norm.hpp"
#include "../experimental/bf16_gemm_nt_with_bias_add_norm.hpp"
#include "../experimental/bf16_gemm_nt_with_swiglu.hpp"
#include "../experimental/fp8_gemm_nt_segmented_k.hpp"
#include "../experimental/v41f_qkv_lora.hpp"
#include "../experimental/v41f_wv_o_proj.hpp"

namespace deep_gemm::experimental {

static void register_apis(pybind11::module_& m) {
    namespace py = pybind11;
    auto sub = m.def_submodule("experimental", "Experimental kernels without stability guarantees");
    sub.def("bf16_gemm_nt_with_add_norm", &dense_fused::bf16_gemm_nt_with_add_norm,
            R"doc(Adds a BF16 projection to the residual and applies RMSNorm.

Args:
    a: Contiguous BF16 activations [M, 2816].
    b: Contiguous BF16 weights [1024, 2816].
    gamma: 1024 BF16 channel weights for RMSNorm.
    residual: BF16 [M, 1024] buffer updated in place before normalization.
    d: Disjoint BF16 [M, 1024] buffer overwritten with the normalized result.)doc",
            py::arg("a"), py::arg("b"), py::arg("gamma"), py::arg("residual"), py::arg("d"));
    sub.def("bf16_gemm_nt_with_bias_add_norm", &dense_fused::bf16_gemm_nt_with_bias_add_norm,
            R"doc(Adds a biased BF16 projection to the residual and applies RMSNorm.

Args:
    a: Contiguous BF16 activations [M, 1024].
    b: Contiguous BF16 weights [1024, 1024].
    bias: 1024 BF16 values broadcast across projection rows.
    gamma: 1024 BF16 channel weights for RMSNorm.
    residual: BF16 [M, 1024] buffer updated in place before normalization.
    d: Disjoint BF16 [M, 1024] buffer overwritten with the normalized result.)doc",
            py::arg("a"), py::arg("b"), py::arg("bias"), py::arg("gamma"), py::arg("residual"), py::arg("d"));
    sub.def("bf16_gemm_nt_with_swiglu", &dense_fused::bf16_gemm_nt_with_swiglu,
            R"doc(Writes SiLU(gate) times up from a single BF16 projection.

Args:
    a: Contiguous BF16 activations [M, 1024].
    b: Contiguous BF16 weights [5632, 1024], with gate rows before up rows.
    d: Disjoint, contiguous BF16 [M, 2816] output buffer.)doc",
            py::arg("a"), py::arg("b"), py::arg("d"));
    sub.def("fp8_gemm_nt_segmented_k", &dense_fused::fp8_gemm_nt_segmented_k,
            R"doc(Computes an FP8 NT product with K = 256 * S, S > 0.

Args:
    a: E4M3FN values [M, S, 256] at strides (S * 384, 384, 1) and scales.
    b: K-major E4M3FN weights [N, K] with the same scale scheme as A.
    d: Preallocated row-major BF16 [M, N] output.

Both scales use FP32 block-wise K128 or FP32 channel-wise scaling.)doc",
            py::arg("a"), py::arg("b"), py::arg("d"));
    sub.attr("fp8_gemm_nt_segmented_k256") = sub.attr("fp8_gemm_nt_segmented_k");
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
