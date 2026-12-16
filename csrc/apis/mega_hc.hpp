#pragma once

#include <torch/python.h>
#include <ATen/MemoryOverlap.h>
#include "../jit_kernels/impls/mega_hc.hpp"

namespace deep_gemm::mega_hc {

using torch::Tensor;
using Weights = std::tuple<Tensor, Tensor, Tensor, Tensor>;

static void check(const Tensor& t, torch::Device device, at::IntArrayRef shape,
                  torch::ScalarType dtype = torch::kBFloat16) {
    DG_HOST_ASSERT(t.device() == device && t.scalar_type() == dtype && t.sizes() == shape);
    DG_HOST_ASSERT(t.is_contiguous() && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0);
}

static Weights pack_mega_hc_weights(const Tensor& norm, const Tensor& down, const Tensor& gate,
                                    const Tensor& up) {
    const int64_t k = norm.numel(), h = k / 4, rank = h / 8;
    DG_HOST_ASSERT(norm.is_cuda() && (h == 2048 || h == 2560) && k == 4 * h);
    check(norm, norm.device(), {k});
    check(down, norm.device(), {rank, k});
    check(gate, norm.device(), {4, k});
    check(up, norm.device(), {k, rank});
    const c10::cuda::CUDAGuard guard(norm.device());
    // Gate reads a 16-row panel. Store the prefill Up layout after this panel.
    auto packed = torch::empty({2 * rank + 16, k}, down.options());
    auto projection = packed.narrow(0, 0, rank + 16);
    projection.narrow(0, 0, rank).copy_(down);
    projection.narrow(0, rank, 4).copy_(gate);
    projection.narrow(0, rank + 4, 12).zero_();
    // Decode and prefill consume different MMA fragment orders.
    auto raw = up.view({2, 2, h / 32, 4, 4, 2, rank});
    auto prefill = packed.narrow(0, rank + 16, rank).view({h / 32, 2, 4, 2, 4, 2, rank});
    prefill.copy_(raw.permute({2, 0, 4, 5, 3, 1, 6}));
    return {norm, projection, raw.permute({2, 0, 3, 5, 4, 1, 6}).contiguous(), prefill};
}

static void mega_hc(const Tensor& x, const Tensor& residual, const Tensor& gate,
                    const Weights& weights, const Tensor& updated, const Tensor& normed,
                    const Tensor& y, const Tensor& next_gate) {
    DG_HOST_ASSERT(x.is_cuda() && x.dim() == 2);
    DG_HOST_ASSERT(x.size(0) <= 32768 && (x.size(1) == 2048 || x.size(1) == 2560));
    const int m = x.size(0), h = x.size(1), k = 4 * h, rank = h / 8;
    const auto device = x.device();
    const c10::cuda::CUDAGuard guard(device);
    DG_HOST_ASSERT(get_ppu_arch() == AC_PPU0015);
    const auto& [norm, down, decode_up, prefill_up] = weights;
    check(x, device, {m, h});
    check(gate, device, {m, 4}, torch::kFloat);
    check(norm, device, {k});
    check(down, device, {rank + 16, k});
    // The layouts have identical extents but different permutations.
    for (const auto* up : {&decode_up, &prefill_up})
        check(*up, device, {h / 32, 2, 4, 2, 4, 2, rank});
    if (residual.dim() == 3) check(residual, device, {m, 4, h});
    else check(residual, device, {m, k});
    check(updated, device, residual.sizes());
    check(normed, device, residual.sizes());
    check(y, device, {m, h});
    check(next_gate, device, {m, 4}, torch::kFloat);
    if (!m) return;
    const Tensor* outputs[] = {&updated, &normed, &y, &next_gate};
    const Tensor* inputs[] = {&x, &residual, &gate, &norm, &down, &decode_up, &prefill_up};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < i; ++j) at::assert_no_overlap(*outputs[i], *outputs[j]);
        for (auto input : inputs) at::assert_no_overlap(*outputs[i], *input);
    }
    const auto ptr = [](const Tensor& t) { return static_cast<hc::BF*>(t.data_ptr()); };
    hc::Args args{ptr(x), ptr(residual), ptr(norm), ptr(down), ptr(down) + rank * k,
                  ptr(m <= hc::kMaxDecodeRows ? decode_up : prefill_up), gate.data_ptr<float>(),
                  ptr(updated), ptr(normed), nullptr, ptr(y), nullptr, next_gate.data_ptr<float>(),
                  nullptr, m, 0};
    hc::run(args, h, x.options());
}

static void register_apis(pybind11::module_& m) {
    m.def("pack_mega_hc_weights", &pack_mega_hc_weights,
          py::arg("norm_weight"), py::arg("down_weight"), py::arg("gate_weight"), py::arg("up_weight"));
    m.def("mega_hc", &mega_hc, py::arg("x"), py::arg("residual"), py::arg("gate"), py::arg("weights"),
          py::arg("updated"), py::arg("normed"), py::arg("y"), py::arg("next_gate"));
}

} // namespace deep_gemm::mega_hc
