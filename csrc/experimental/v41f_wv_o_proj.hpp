#pragma once

#include <cstdint>
#include <limits>
#include <utility>
#include <ATen/cuda/CUDAContext.h>
#include <torch/python.h>

#include "../jit_kernels/impls/v41f_wv_o_proj.hpp"

namespace deep_gemm::experimental {

static void v41f_wv_o_proj(const std::pair<torch::Tensor, torch::Tensor>& x,
                           const std::pair<torch::Tensor, torch::Tensor>& wv_weight,
                           const std::pair<torch::Tensor, torch::Tensor>& o_weight,
                           const torch::Tensor& y) {
    constexpr auto fp8 = torch::kFloat8_e4m3fn;
    constexpr auto bf16 = torch::kBFloat16;
    constexpr auto fp32 = torch::kFloat32;
    const auto device = x.first.device();
    TORCH_CHECK(x.first.is_cuda() && x.first.dim() == 3, "v41f_wv_o_proj: expected a device context tensor");
    TORCH_CHECK(device.index() == at::cuda::current_device(),
                "v41f_wv_o_proj: operands must be on the current device");
    const auto m = x.first.size(0);
    TORCH_CHECK(m <= std::numeric_limits<int>::max() / 8192, "v41f_wv_o_proj: too many tokens");
    const auto check_operand = [&device](const torch::Tensor& tensor, at::IntArrayRef shape,
                                         torch::ScalarType dtype, const char* name) {
        TORCH_CHECK(tensor.device() == device && tensor.scalar_type() == dtype && tensor.sizes() == shape &&
                    tensor.is_contiguous(), "v41f_wv_o_proj: invalid ", name, " shape, dtype, device or layout");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0,
                    "v41f_wv_o_proj: ", name, " must be 16-byte aligned");
    };
    check_operand(x.first, {m, 8, 4096}, fp8, "x data");
    check_operand(x.second, {m, 8, 1}, fp32, "x scale");
    check_operand(wv_weight.first, {8, 1024, 4096}, fp8, "Wv data");
    check_operand(wv_weight.second, {8, 1024, 1}, fp32, "Wv scale");
    check_operand(o_weight.first, {5120, 8192}, fp8, "O data");
    check_operand(o_weight.second, {5120, 1}, fp32, "O scale");
    check_operand(y, {m, 5120}, bf16, "y");
    if (m == 0)
        return;

    TORCH_CHECK(get_ppu_arch() == AC_PPU0015 && deep_gemm::runtime->get_prop()->cooperativeLaunch,
                "v41f_wv_o_proj requires a PPU1.5 device with cooperative launch");
    const int cus = deep_gemm::runtime->get_num_sms();
    const auto plan = v41f_projection::select_plan(
        static_cast<int>(m), cus, !get_env<int>("DG_V41F_WV_O_GENERAL", 0));
    v41f_projection::run_projection(plan, static_cast<int>(m), cus, x, wv_weight, o_weight, y);
}

} // namespace deep_gemm::experimental
