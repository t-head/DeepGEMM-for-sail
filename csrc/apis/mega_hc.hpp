#pragma once

#include <torch/python.h>
#include <array>
#include <cmath>
#include <optional>
#include <tuple>
#include "../utils/layout.hpp"
#include "../jit_kernels/impls/ppu0015/mega_hc.hpp"

namespace deep_gemm::mega_hc {

using torch::Tensor;
using Weights = std::tuple<Tensor, Tensor, Tensor, Tensor>;

static void check(const Tensor& t, torch::Device device, at::IntArrayRef shape,
                  torch::ScalarType dtype = torch::kBFloat16) {
    DG_HOST_ASSERT(t.device() == device && t.scalar_type() == dtype && t.sizes() == shape);
    DG_HOST_ASSERT(t.is_contiguous() && is_bf16x8_aligned(t.data_ptr()));
}

static void check_weights(const Weights& weights, torch::Device device, int h) {
    const auto& [norm, projection, decode_up, prefill_up] = weights;
    const int rank = h / 8;
    check(norm, device, {4 * h});
    check(projection, device, {rank + 16, 4 * h});
    for (const auto* up : {&decode_up, &prefill_up})
        check(*up, device, {h / 32, 2, 4, 2, 4, 2, rank});
}

static void check_outputs(const std::array<const Tensor*, 4>& outputs,
                          std::initializer_list<const Tensor*> inputs) {
    const auto check_disjoint = [](const Tensor& a, const Tensor& b) {
        TORCH_CHECK(is_contiguous_output_disjoint(a, b), "mega_hc: overlapping output buffers");
    };
    for (size_t i = 0; i < outputs.size(); ++i) {
        for (size_t j = 0; j < i; ++j) check_disjoint(*outputs[i], *outputs[j]);
        for (const auto* input : inputs) check_disjoint(*outputs[i], *input);
    }
}

static Weights pack_mega_hc_weights(const Tensor& norm, const Tensor& down, const Tensor& gate,
                                    const Tensor& up, const std::optional<Weights>& out) {
    const int64_t k = norm.numel(), h = k / 4, rank = h / 8;
    const auto device = norm.device();
    DG_HOST_ASSERT((device.is_cuda() || device.is_cpu()) && (h == 2048 || h == 2560) && k == 4 * h);
    check(norm, device, {k});
    check(down, device, {rank, k});
    check(gate, device, {4, k});
    check(up, device, {k, rank});
    TORCH_CHECK(!device.is_cuda() || device.index() == c10::cuda::current_device(),
                "pack_mega_hc_weights: select the weight device before packing");
    DgProfParam params("MegaHC", "bf16");
    if (profiling_enabled())
        params.add_params("case", std::string("pack")).add_params("hidden", h)
              .add_params("cpu", device.is_cpu()).add_params("refresh", out.has_value());
    const auto profiling_guard = show_gemm_ut(params);
    // Own every packed tensor so a refresh never overwrites the original model.
    torch::NoGradGuard no_grad;
    Weights weights;
    if (out) {
        check_weights(*out, device, h);
        const auto& [n, p, d, u] = *out;
        check_outputs({&n, &p, &d, &u}, {&norm, &down, &gate, &up});
        weights = *out;
    } else {
        // Gate reads a 16-row panel. Store prefill Up immediately after it.
        auto packed = torch::empty({2 * rank + 16, k}, down.options());
        auto prefill = packed.narrow(0, rank + 16, rank).view({h / 32, 2, 4, 2, 4, 2, rank});
        weights = {torch::empty_like(norm), packed.narrow(0, 0, rank + 16),
                   torch::empty_like(prefill), prefill};
    }
    auto& [packed_norm, projection, decode_up, prefill_up] = weights;
    packed_norm.copy_(norm);
    projection.narrow(0, 0, rank).copy_(down);
    projection.narrow(0, rank, 4).copy_(gate);
    projection.narrow(0, rank + 4, 12).zero_();
    auto raw = up.view({2, 2, h / 32, 4, 4, 2, rank});
    decode_up.copy_(raw.permute({2, 0, 3, 5, 4, 1, 6}));
    prefill_up.copy_(raw.permute({2, 0, 4, 5, 3, 1, 6}));
    return weights;
}

static void mega_hc(const Tensor& x, const Tensor& residual, const Tensor& gate,
                    const Weights& weights, const Tensor& new_residual, const Tensor& new_normed,
                    const Tensor& new_gate, const Tensor& y_bf16, float rmsnorm_eps) {
    DG_HOST_ASSERT(x.is_cuda() && x.dim() == 2);
    DG_HOST_ASSERT(x.size(0) <= 32768 && (x.size(1) == 2048 || x.size(1) == 2560));
    TORCH_CHECK(std::isfinite(rmsnorm_eps) && rmsnorm_eps > 0, "mega_hc: rmsnorm_eps must be finite and positive");
    const int m = x.size(0), h = x.size(1), k = 4 * h, rank = h / 8;
    const auto device = x.device();
    TORCH_CHECK(device.index() == c10::cuda::current_device(),
                "mega_hc: select the input device before calling");
    DG_HOST_ASSERT(get_ppu_arch() == AC_PPU0015);
    check(x, device, {m, h});
    if (residual.dim() == 3) check(residual, device, {m, 4, h});
    else check(residual, device, {m, k});
    check(gate, device, {m, 4}, torch::kFloat);
    check_weights(weights, device, h);
    check(new_residual, device, residual.sizes());
    check(new_normed, device, residual.sizes());
    check(new_gate, device, {m, 4}, torch::kFloat);
    check(y_bf16, device, {m, h});
    DgProfParam params("MegaHC", "bf16");
    if (profiling_enabled()) {
        params.add_params("m", m).add_params("hidden", h).add_params("flat", residual.dim() == 2)
              .add_params("rmsnorm_eps", fmt::format("{:.9g}", rmsnorm_eps))
              .add_params("num_sms", device_runtime->get_num_simt_sms());
    }
    const auto profiling_guard = show_gemm_ut(params);
    if (!m) return;
    const auto& [norm, down, decode_up, prefill_up] = weights;
    check_outputs({&new_residual, &new_normed, &new_gate, &y_bf16},
                  {&x, &residual, &gate, &norm, &down, &decode_up, &prefill_up});
    const auto ptr = [](const Tensor& t) { return static_cast<hc::BF*>(t.data_ptr()); };
    hc::Args args{};
    args.input = ptr(x);
    args.residual = ptr(residual);
    args.norm_weight = ptr(norm);
    args.down_weight = ptr(down);
    args.gate_weight = args.down_weight + rank * k;
    args.gate = gate.data_ptr<float>();
    args.updated = ptr(new_residual);
    args.normed = ptr(new_normed);
    args.next_gate = new_gate.data_ptr<float>();
    args.y = ptr(y_bf16);
    args.m = m;
    args.eps = rmsnorm_eps;
    hc::run_mega_hc(args, h, ptr(decode_up), ptr(prefill_up), x.options());
}

static void register_apis(pybind11::module_& m) {
    m.def("pack_mega_hc_weights", &pack_mega_hc_weights,
          py::arg("norm_weight"), py::arg("down_weight"), py::arg("gate_weight"), py::arg("up_weight"),
          py::kw_only(), py::arg("out") = std::nullopt);
    m.def("mega_hc", &mega_hc, py::arg("x"), py::arg("residual"), py::arg("gate"), py::arg("weights"),
          py::arg("new_residual"), py::arg("new_normed"), py::arg("new_gate"), py::arg("y_bf16"),
          py::kw_only(), py::arg("rmsnorm_eps") = 1e-6);
}

} // namespace deep_gemm::mega_hc
