#pragma once

#include "../utils/compatibility.hpp"
#include "../utils/layout.hpp"
#include <torch/extension.h>
#include <variant>
#include "../jit_kernels/impls/einsum.hpp"
#include "gemm.hpp"

namespace deep_gemm::einsum {
using ConfigTuple = std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>;

extern "C" {

void int8_bmm(const torch::Tensor& a, const torch::Tensor& sfa,
              const torch::Tensor& b, const torch::Tensor& sfb,
              const torch::Tensor& d,
              const std::optional<torch::Tensor>& c,
              std::optional<std::tuple<int, int, int>> recipe,
              const std::string& compiled_dims = "",
              const std::shared_ptr<EpilogueClass>& epilogue_class = nullptr,
              std::optional<ConfigTuple> configs = std::nullopt,
              const std::string& expr = "") {
    const auto sfd = epilogue_class != nullptr ? epilogue_class->output_sfd() : std::nullopt;
    // Shape must be `[B, M, K] @ [B, N, K].T`
    DG_HOST_ASSERT(a.stride(-1) == 1 or a.stride(-2) == 1);
    DG_HOST_ASSERT(b.stride(-1) == 1 or b.stride(-2) == 1);
    DG_HOST_ASSERT(d.stride(-1) == 1);
    const auto& [batch_size, m, k] = get_shape<3>(a);
    const auto& [batch_size_, n, k_] = get_shape<3>(b);
    const auto& [batch_size__, m_, n_] = get_shape<3>(d);

    // Type and shape checks
    DG_HOST_ASSERT(batch_size == batch_size_ && batch_size_ == batch_size__);
    DG_HOST_ASSERT(m == m_ && n == n_ && k == k_);
    DG_HOST_ASSERT(a.scalar_type() == torch::kInt8 || a.scalar_type() == torch::kFloat8_e4m3fn);
    DG_HOST_ASSERT(b.scalar_type() == torch::kInt8 || b.scalar_type() == torch::kFloat8_e4m3fn);
    DG_HOST_ASSERT(a.scalar_type() == b.scalar_type());
    DG_HOST_ASSERT(sfd.has_value() ? d.scalar_type() == a.scalar_type() :
                   d.scalar_type() == torch::kBFloat16 or d.scalar_type() == torch::kFloat);

    DG_HOST_ASSERT(not c.has_value());
    // Early return for trivial cases
    const bool int8_output = sfd.has_value() && d.scalar_type() == torch::kInt8;
    if (int8_output) {
        if (d.numel() == 0 or k == 0) {
            d.zero_();
            // FP32 scale for a zero row from the SGLang PPU quantizer.
            sfd->fill_(1e-10f * (1.f / 127.f));
            return;
        }
    } else if (batch_size == 0 or gemm::early_return(m, n, k, d, c, sfd)) {
        return;
    }
    // Channelwise scales cover the full K dimension.
    check_sf_layout(sfa, m, k, 1, k, batch_size, false, false, torch::kFloat32);
    check_sf_layout(sfb, n, k, 1, k, batch_size, false, false, torch::kFloat32);

    if (int8_output)
        int8_bmm_impl<int8_t>(a, sfa, b, sfb, d, c, configs, expr, epilogue_class);
    else if (sfd.has_value())
        int8_bmm_impl<cutlass::float_e4m3_t>(a, sfa, b, sfb, d, c, configs, expr, epilogue_class);
    else
        int8_bmm_impl(a, sfa, b, sfb, d, c, configs, expr);
}

void fp8_bmm(const torch::Tensor& a, const torch::Tensor& sfa,
             const torch::Tensor& b, const torch::Tensor& sfb,
             const std::variant<torch::Tensor, std::pair<torch::Tensor, torch::Tensor>>& d,
             const std::optional<torch::Tensor>& c,
             std::optional<std::tuple<int, int, int>> recipe,
             const std::string& compiled_dims,
             const std::shared_ptr<EpilogueClass>& epilogue_class,
             std::optional<ConfigTuple> configs = std::nullopt,
             const std::string& expr = "") {
    const auto d_fp8 = std::get_if<std::pair<torch::Tensor, torch::Tensor>>(&d);
    const auto d_tensor = d_fp8 != nullptr ? d_fp8->first : std::get<torch::Tensor>(d);
    DG_HOST_ASSERT(d_fp8 == nullptr or epilogue_class == nullptr and
                   "The FP8 output pair supports no other epilogue");
    auto merged_epilogue_class = epilogue_class;
    const std::optional<torch::Tensor> sfd = d_fp8 != nullptr ? std::make_optional(d_fp8->second) :
        (epilogue_class != nullptr ? epilogue_class->output_sfd() : std::nullopt);
    // Shape must be `[B, M, K] @ [B, N, K].T`
    DG_HOST_ASSERT(a.stride(-1) == 1 or a.stride(-2) == 1);
    DG_HOST_ASSERT(b.stride(-1) == 1 or b.stride(-2) == 1);
    DG_HOST_ASSERT(d_tensor.stride(-1) == 1);
    const auto& [batch_size, m, k] = get_shape<3>(a);
    const auto& [batch_size_, n, k_] = get_shape<3>(b);
    const auto& [batch_size__, m_, n_] = get_shape<3>(d_tensor);
    DG_HOST_ASSERT(batch_size == batch_size_ && batch_size_ == batch_size__);
    DG_HOST_ASSERT(m == m_ && n == n_ && k == k_);
    DG_HOST_ASSERT(a.scalar_type() == torch::kFloat8_e4m3fn);
    DG_HOST_ASSERT(b.scalar_type() == torch::kFloat8_e4m3fn);

    const bool channelwise = sfa.sizes() == std::vector<int64_t>{batch_size, m, 1} &&
                             sfb.sizes() == std::vector<int64_t>{batch_size_, n, 1};
    if (d_fp8 != nullptr) {
        if (channelwise)
            merged_epilogue_class = std::make_shared<FP8PerTokenCastEpilogue>(*sfd);
        else
            merged_epilogue_class = std::make_shared<FP8CastWithClampEpilogue>(*sfd);
    }
    if (merged_epilogue_class != nullptr) {
        DG_HOST_ASSERT(expr == "bhr,hdr->bhd");
        DG_HOST_ASSERT(merged_epilogue_class->is_per_token() == channelwise);
        merged_epilogue_class->check(c, d_tensor);
    }
    if (sfd.has_value()) {
        DG_HOST_ASSERT(is_ppu1v5_device());
        if (channelwise) {
            DG_HOST_ASSERT(d_tensor.device() == a.device());
            if (d_tensor.numel() == 0 or k == 0) {
                d_tensor.zero_();
                sfd->zero_();
                return;
            }
        } else {
            DG_HOST_ASSERT(d_tensor.stride(0) == n and n % 128 == 0);
            // PPU packs four output bytes into each global store.
            DG_HOST_ASSERT(reinterpret_cast<uintptr_t>(d_tensor.data_ptr()) % 4 == 0 and d_tensor.stride(1) % 4 == 0);
            check_sf_layout(sfd.value(), m, batch_size * n, 1, 32, std::nullopt, true, false, torch::kInt);
        }
    }

    // Per-channel scale fallback
    if (channelwise) {
        return int8_bmm(a, sfa, b, sfb, d_tensor, c, recipe, compiled_dims, merged_epilogue_class, configs, expr);
    }

    DG_HOST_ASSERT(sfa.scalar_type() == torch::kFloat32);
    DG_HOST_ASSERT(sfb.scalar_type() == torch::kFloat32);
    DG_HOST_ASSERT(sfd.has_value() or d_tensor.scalar_type() == torch::kBFloat16 or d_tensor.scalar_type() == torch::kFloat);

    DG_HOST_ASSERT(not c.has_value());
    // Early return for trivial cases
    if (batch_size == 0 or gemm::early_return(m, n, k, d_tensor, c, sfd))
        return;

    // The PPU blockwise kernel uses a fixed (1, 128, 128) scale recipe.
    DG_HOST_ASSERT(recipe == std::make_tuple(1, 128, 128));
    const auto [gran_m, gran_n, gran_k] = recipe.value();
    check_sf_layout(sfa, m, k, gran_m, gran_k, batch_size, false, false, torch::kFloat32);
    check_sf_layout(sfb, n, k, gran_n, gran_k, batch_size, false, false, torch::kFloat32);
    if (sfd.has_value()) {
        fp8_bmm_impl<true>(a, sfa, b, sfb, d_tensor, c, configs, expr, merged_epilogue_class);
    } else
        fp8_bmm_impl(a, sfa, b, sfb, d_tensor, c, configs, expr);
}

void int8_einsum(const std::string& expr,
                 const std::pair<torch::Tensor, torch::Tensor>& a,
                 const std::pair<torch::Tensor, torch::Tensor>& b,
                 const std::variant<torch::Tensor, std::pair<torch::Tensor, torch::Tensor>>& d,
                 const std::optional<torch::Tensor>& c,
                 const std::tuple<int, int, int>& recipe) {
    const auto d_int8 = std::get_if<std::pair<torch::Tensor, torch::Tensor>>(&d);
    const auto& out = d_int8 != nullptr ? d_int8->first : std::get<torch::Tensor>(d);
    if (d_int8 != nullptr) {
        DG_HOST_ASSERT(expr == "bhr,hdr->bhd" and is_ppu1v5_device());
        DG_HOST_ASSERT(out.device() == a.first.device());
        DG_HOST_ASSERT(a.first.scalar_type() == torch::kInt8);
    }
    if (expr == "bhr,hdr->bhd") {
        // Permute dims to satisfy the order of (batch_size, m, n, k)
        // (batch_size, m, n, k): (h, b, d, r)
        const auto perm_a = a.first.permute({1, 0, 2});
        const auto perm_sfa = a.second.permute({1, 0, 2});
        const auto perm_d = out.permute({1, 0, 2});
        const auto perm_c = c.has_value() ? std::make_optional(c.value().permute({1, 0, 2})) : std::nullopt;
        std::shared_ptr<EpilogueClass> epilogue_class;
        if (d_int8 != nullptr) {
            epilogue_class = std::make_shared<INT8PerTokenCastEpilogue>(d_int8->second);
            epilogue_class->check(perm_c, perm_d);
        }
        int8_bmm(perm_a, perm_sfa, b.first, b.second, perm_d, perm_c, recipe, "nk", epilogue_class, std::nullopt, expr);
    } else if (expr == "bhr,hdr->hbd") {
        const auto perm_a = a.first.permute({1, 0, 2});
        const auto perm_sfa = a.second.permute({1, 0, 2});
        int8_bmm(perm_a, perm_sfa, b.first, b.second, out, c, recipe, "nk", nullptr, std::nullopt, expr);
    } else if (expr == "bhd,hdr->bhr") {
        throw std::runtime_error("bhd,hdr->bhr is not yet supported in PPU int8_einsum.");
    } else if (expr == "bhd,bhr->hdr") {
        throw std::runtime_error("bhd,bhr->hdr is not yet supported in PPU int8_einsum.");
    } else {
        throw std::runtime_error("unsupported expr expression: " + expr);
    }
}

void fp8_einsum(const std::string& expr,
                const std::pair<torch::Tensor, torch::Tensor>& a,
                const std::pair<torch::Tensor, torch::Tensor>& b,
                const std::variant<torch::Tensor, std::pair<torch::Tensor, torch::Tensor>>& d,
                const std::optional<torch::Tensor>& c,
                const std::tuple<int, int, int>& recipe,
                const std::shared_ptr<EpilogueClass>& epilogue_class) {
    // Some hardcoded Einstein sum kernels
    // const auto arch_major = device_runtime->get_arch_major();
    if (expr == "bhr,hdr->bhd") {
        // Permute dims to satisfy the order of (batch_size, m, n, k)
        // (batch_size, m, n, k): (h, b, d, r)
        const auto perm_a = a.first.permute({1, 0, 2});
        const auto perm_sfa = a.second.permute({1, 0, 2});
        // Packed output scales flatten (H, D), and are invariant under the data permute.
        auto perm_d = d;
        if (auto* d_fp8 = std::get_if<std::pair<torch::Tensor, torch::Tensor>>(&perm_d))
            d_fp8->first = d_fp8->first.permute({1, 0, 2});
        else
            std::get<torch::Tensor>(perm_d) = std::get<torch::Tensor>(perm_d).permute({1, 0, 2});
        const auto perm_c = c.has_value() ? std::make_optional(c.value().permute({1, 0, 2})) : std::nullopt;
        fp8_bmm(perm_a, perm_sfa, b.first, b.second, perm_d, perm_c, recipe, "nk", epilogue_class, std::nullopt, expr);
    } else if (expr == "bhr,hdr->hbd") {
        DG_HOST_ASSERT(std::holds_alternative<torch::Tensor>(d));
        const auto perm_a = a.first.permute({1, 0, 2});
        const auto perm_sfa = a.second.permute({1, 0, 2});
        fp8_bmm(perm_a, perm_sfa, b.first, b.second, d, c, recipe, "nk", epilogue_class, std::nullopt, expr);
    } else if (expr == "bhd,hdr->bhr") {
        throw std::runtime_error("bhd,hdr->bhr is not yet supported in PPU fp8_einsum.");
    } else if (expr == "bhd,bhr->hdr") {
        throw std::runtime_error("bhd,bhr->hdr is not yet supported in PPU fp8_einsum.");
    } else {
        throw std::runtime_error("unsupported expr expression: " + expr);
    }
}

}

static void register_apis(pybind11::module_& m) {
    m.def("fp8_einsum", &fp8_einsum, py::arg("expr"), py::arg("a"), py::arg("b"),
          py::arg("d"), py::arg("c") = std::nullopt, py::arg("recipe") = std::make_tuple(1, 128, 128),
          py::arg("epilogue") = nullptr);
    m.def("int8_einsum", &int8_einsum, py::arg("expr"), py::arg("a"), py::arg("b"),
          py::arg("d"), py::arg("c") = std::nullopt, py::arg("recipe") = std::make_tuple(1, 1, 128));
}

} // namespace deep_gemm::einsum
