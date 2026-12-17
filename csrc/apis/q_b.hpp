#pragma once

#include <c10/core/DeviceGuard.h>
#include <limits>
#include "../jit_kernels/impls/ppu0015/fp8_q_b_gemm.hpp"

namespace deep_gemm::q_b {

inline void fp8_gemm_nt_q_b(const std::pair<torch::Tensor, torch::Tensor>& a,
                          const std::pair<torch::Tensor, torch::Tensor>& b,
                          const torch::Tensor& out,
                          const std::optional<torch::Tensor>& positions,
                          const std::optional<torch::Tensor>& angles,
                          const std::optional<ConfigTuple>& configs) {
    const auto& [aq, as] = a;
    const auto& [bq, bs] = b;
    TORCH_CHECK(aq.dim() == 2 && aq.size(1) == 1280, "Q_B input must have shape [M,1280]");
    const int64_t m = aq.size(0);
    TORCH_CHECK(m <= std::numeric_limits<int>::max(), "Q_B M exceeds int32 range");
    TORCH_CHECK(bq.sizes() == std::vector<int64_t>({32768, 1280}), "Q_B weights must have shape [32768,1280]");
    TORCH_CHECK(as.sizes() == std::vector<int64_t>({m, 1}) &&
                bs.sizes() == std::vector<int64_t>({32768, 1}), "Q_B requires per-token/per-channel scales");
    TORCH_CHECK(out.sizes() == std::vector<int64_t>({m, 32768}), "Q_B output must have shape [M,32768]");
    TORCH_CHECK(aq.scalar_type() == torch::kFloat8_e4m3fn && bq.scalar_type() == torch::kFloat8_e4m3fn,
                "Q_B inputs and weights must be FP8 E4M3FN");
    TORCH_CHECK(as.scalar_type() == torch::kFloat && bs.scalar_type() == torch::kFloat,
                "Q_B scales must be float32");
    bool native = out.scalar_type() == torch::kFloat8_e4m3fn;
    TORCH_CHECK(native || out.scalar_type() == torch::kBFloat16, "Q_B output must be BF16 or FP8 E4M3FN");
    for (const auto* tensor : {&aq, &as, &bq, &bs, &out}) {
        TORCH_CHECK(tensor->is_cuda() && tensor->device() == aq.device(), "Q_B tensors must be on one CUDA/PPU device");
        TORCH_CHECK(tensor->is_contiguous(), "Q_B tensors must be contiguous");
    }
    for (const auto* tensor : {&aq, &bq, &out})
        TORCH_CHECK(reinterpret_cast<uintptr_t>(tensor->data_ptr()) % 16 == 0,
                    "Q_B input, weight and output pointers must be 16-byte aligned");
    const c10::DeviceGuard guard(aq.device());
    TORCH_CHECK(is_ppu1v5_device(), "fp8_gemm_nt_q_b requires PPU0015");
    if (m == 0) return;
    const int32_t* pos = nullptr;
    const float* cache = nullptr;
    if (native) {
        TORCH_CHECK(positions && angles, "Native Q8 requires positions and cos_sin_cache");
        const auto& p = positions.value(); const auto& c = angles.value();
        TORCH_CHECK(p.scalar_type() == torch::kInt && p.sizes() == std::vector<int64_t>({m}),
                    "Q_B positions must be int32[M]");
        TORCH_CHECK(c.scalar_type() == torch::kFloat && c.dim() == 2 && c.size(0) > 0 && c.size(1) == 64,
                    "Q_B cos_sin_cache must be float32[num_positions,64]");
        TORCH_CHECK(p.device() == aq.device() && c.device() == aq.device() && p.is_contiguous() && c.is_contiguous(),
                    "Q_B RoPE inputs must be contiguous on the input device");
        pos = p.data_ptr<int32_t>(); cache = c.data_ptr<float>();
    }
    launch_fp8_q_b(aq, as, bq, bs, out, pos, cache, native, configs);
}

inline void register_apis(pybind11::module_& m) {
    m.def("fp8_gemm_nt_q_b", &fp8_gemm_nt_q_b, pybind11::arg("a"), pybind11::arg("b"),
          pybind11::arg("out"), pybind11::arg("positions") = std::nullopt,
          pybind11::arg("cos_sin_cache") = std::nullopt,
          pybind11::arg("configs") = std::nullopt);
}
} // namespace deep_gemm::q_b
