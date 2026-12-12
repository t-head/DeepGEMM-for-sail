#pragma once

#include <tuple>

#include "../jit_kernels/impls/bf16_gemm_comm.hpp"
#include "../jit_kernels/impls/fp8_blockwise_gemm_comm.hpp"
#include "../jit_kernels/impls/fp8_channelwise_gemm_comm.hpp"

namespace deep_gemm::gemm_comm {

struct GemmRSContext {
    GemmRSContext(int device, int rank, int world, int64_t max_rows, int64_t max_cols,
                  std::optional<torch::Tensor> buffer, std::optional<torch::Tensor> state)
        : device(device), rank(rank), world(world), max_rows(max_rows), max_cols(max_cols),
          buffer(buffer.value_or(torch::Tensor{})), state(state.value_or(torch::Tensor{})) {}

    void validate(const GemmRSShape& shape, const torch::Tensor& input, bool launch = true) const {
        TORCH_CHECK(input.get_device() == device && at::cuda::current_device() == device,
                    "GEMM/RS requires the workspace device to be current");
        TORCH_CHECK(shape.m <= max_rows && shape.n <= max_cols, "operand shape exceeds GEMM/RS workspace capacity");
        if (world > 1) {
            TORCH_CHECK(!launch || buffer.defined(), "GEMM/RS launch requires allocated workspace storage");
            validate_gemm_rs_state(state, input, rank, world);
        }
    }

    const int device, rank, world;
    const int64_t max_rows, max_cols;
    const torch::Tensor buffer, state;

    GemmRSConfigCache configs;
};

inline void fp8_gemm_nt_reduce_scatter(const GemmRSFp8Operand& a, const GemmRSFp8Operand& b, const torch::Tensor& out,
                                      GemmRSContext& ctx) {
    const auto shape = validate_gemm_rs_operands(a.first, b.first, out, ctx.world, torch::kFloat8_e4m3fn);
    const bool channelwise = validate_gemm_rs_scales(a, b, shape);
    ctx.validate(shape, a.first);
    validate_gemm_rs_output_storage(out, {&a.first, &a.second, &b.first, &b.second, &ctx.state}, ctx.buffer);
    TORCH_CHECK(ctx.world != 1 || device_runtime->get_arch_major() == 8, "unsupported architecture for FP8 GEMM/RS");
    if (channelwise)
        fp8_channelwise_gemm_rs(a, b, out, ctx.state, shape, ctx.rank, ctx.world, ctx.configs);
    else
        fp8_blockwise_gemm_rs(a, b, out, ctx.state, shape, ctx.rank, ctx.world, ctx.configs);
}

inline void bf16_gemm_nt_reduce_scatter(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& out,
                                       GemmRSContext& ctx) {
    const auto shape = validate_gemm_rs_operands(a, b, out, ctx.world, torch::kBFloat16);
    ctx.validate(shape, a);
    validate_gemm_rs_output_storage(out, {&a, &b, &ctx.state}, ctx.buffer);
    if (ctx.world == 1 && device_runtime->get_arch_major() != 8)
        DG_HOST_UNREACHABLE("Unsupported architecture");
    bf16_gemm_rs(a, b, out, ctx.state, shape, ctx.rank, ctx.world, ctx.configs);
}

// Compile-only inspection and replay can supply the recorded kernel configuration.
template <GemmRSKind Kind, typename Operand, typename Config>
inline std::tuple<int, int, int, int> launch_recorded_gemm_rs(const Operand& a, const Operand& b,
                                                              const torch::Tensor& out, const GemmRSContext& ctx,
                                                              int m, const Config& config, bool launch) {
    const auto& state = ctx.state;
    const int rank = ctx.rank, world = ctx.world;
    TORCH_CHECK(world > 1, "GEMM/RS configured replay requires TP2/4/8");
    if constexpr (Kind == GemmRSKind::BF16) {
        const auto shape = validate_gemm_rs_operands(a, b, out, world, torch::kBFloat16);
        TORCH_CHECK(shape.m == m, "GEMM/RS replay M differs from the operands");
        ctx.validate(shape, a, launch);
        validate_gemm_rs_output_storage(out, {&a, &b, &state}, ctx.buffer);
        return launch_bf16_gemm_rs(a, b, out, state, shape, rank, world, config, launch);
    } else {
        const auto shape = validate_gemm_rs_operands(a.first, b.first, out, world, torch::kFloat8_e4m3fn);
        constexpr bool channelwise = Kind == GemmRSKind::FP8Channelwise;
        TORCH_CHECK(validate_gemm_rs_scales(a, b, shape) == channelwise && shape.m == m,
                    "GEMM/RS replay layout or M differs from the operands");
        ctx.validate(shape, a.first, launch);
        validate_gemm_rs_output_storage(out, {&a.first, &a.second, &b.first, &b.second, &state}, ctx.buffer);
        if constexpr (channelwise)
            return launch_channelwise_gemm_rs(a, b, out, state, shape, rank, world, config, launch);
        else
            return launch_blockwise_gemm_rs(a, b, out, state, shape, rank, world, config, launch);
    }
}

inline pybind11::object inspect_gemm_rs_config(const std::string& kind, int m, int n, int k, int world,
                                               const std::optional<GemmCommTileConfig>& configs) {
    TORCH_CHECK(kind == "bf16" || kind == "fp8_blockwise" || kind == "fp8_channelwise", "invalid GEMM/RS config kind");
    const auto type = kind == "bf16" ? GemmRSKind::BF16 :
        (kind == "fp8_blockwise" ? GemmRSKind::FP8Blockwise : GemmRSKind::FP8Channelwise);
    const auto selected = select_gemm_rs_config(type, {m, n, k}, world, configs);
    return type == GemmRSKind::BF16 ? pybind11::cast(selected) : pybind11::cast(selected.first);
}

inline void register_apis(pybind11::module_& m) {
    namespace py = pybind11;
    py::class_<GemmRSContext>(m, "_GemmRSContext")
        .def(py::init<int, int, int, int64_t, int64_t, std::optional<torch::Tensor>, std::optional<torch::Tensor>>());
    m.def("_get_gemm_rs_workspace_size", &get_gemm_rs_workspace_size);
    m.def("_init_gemm_rs_workspace", &init_gemm_rs_workspace);
    m.def("_fp8_gemm_nt_reduce_scatter", &fp8_gemm_nt_reduce_scatter);
    m.def("_bf16_gemm_nt_reduce_scatter", &bf16_gemm_nt_reduce_scatter);
    m.def("_gemm_comm_gemm_rs_config", &inspect_gemm_rs_config, py::arg("kind"), py::arg("m"), py::arg("n"),
          py::arg("k"), py::arg("world"), py::arg("configs") = std::nullopt);
    const auto register_recorded = [&](const char* name, auto kernel) {
        m.def(name, kernel, py::arg("a"), py::arg("b"), py::arg("out"), py::arg("workspace"),
              py::arg("m"), py::arg("config"), py::arg("launch") = true);
    };
    register_recorded("_gemm_comm_bf16_gemm_rs", &launch_recorded_gemm_rs<GemmRSKind::BF16, torch::Tensor, Bf16GemmRSConfig>);
    register_recorded("_gemm_comm_fp8_blockwise_gemm_rs",
                      &launch_recorded_gemm_rs<GemmRSKind::FP8Blockwise, GemmRSFp8Operand, Fp8GemmRSConfig>);
    register_recorded("_gemm_comm_fp8_channelwise_gemm_rs",
                      &launch_recorded_gemm_rs<GemmRSKind::FP8Channelwise, GemmRSFp8Operand, Fp8GemmRSConfig>);

    m.def("_gemm_comm_bf16_gemm_ag_config", &get_bf16_gemm_ag_config, pybind11::arg("m"), pybind11::arg("n"),
          pybind11::arg("k"), pybind11::arg("world"), pybind11::arg("configs") = std::nullopt);
    m.def("_gemm_comm_bf16_gemm_ag", &launch_bf16_gemm_ag, pybind11::arg("a"), pybind11::arg("b"),
          pybind11::arg("out"), pybind11::arg("workspace"), pybind11::arg("launch") = true);
    m.def("_gemm_comm_fp8_blockwise_gemm_ag_config", &get_blockwise_gemm_ag_config, pybind11::arg("m"), pybind11::arg("n"),
          pybind11::arg("k"), pybind11::arg("world"), pybind11::arg("configs") = std::nullopt,
          pybind11::arg("quantize") = false);
    m.def("_gemm_comm_fp8_blockwise_gemm_ag", &launch_blockwise_gemm_ag, pybind11::arg("a"), pybind11::arg("b"),
          pybind11::arg("out"), pybind11::arg("workspace"), pybind11::arg("launch") = true);
    m.def("_gemm_comm_fp8_channelwise_gemm_ag_config", &get_channelwise_gemm_ag_config, pybind11::arg("m"), pybind11::arg("n"),
          pybind11::arg("k"), pybind11::arg("world"), pybind11::arg("configs") = std::nullopt,
          pybind11::arg("quantize") = false);
    m.def("_gemm_comm_fp8_channelwise_gemm_ag", &launch_channelwise_gemm_ag, pybind11::arg("a"), pybind11::arg("b"),
          pybind11::arg("out"), pybind11::arg("workspace"), pybind11::arg("launch") = true);
}
} // namespace deep_gemm::gemm_comm
