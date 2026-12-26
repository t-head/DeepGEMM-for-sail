#pragma once

#include <tuple>

#include "../jit_kernels/impls/ppu0010/bf16_gemm_comm.hpp"
#include "../jit_kernels/impls/ppu0015/fp8_blockwise_gemm_comm.hpp"
#include "../jit_kernels/impls/ppu0015/fp8_channelwise_gemm_comm.hpp"

namespace deep_gemm::gemm_comm {

inline void fp8_gemm_nt_reduce_scatter(const GemmCommFp8Operand& a, const GemmCommFp8Operand& b, const torch::Tensor& out,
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

template <bool BMajorN>
inline void bf16_gemm_reduce_scatter(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& out,
                                    GemmRSContext& ctx) {
    const auto shape = validate_gemm_rs_operands(a, b, out, ctx.world, torch::kBFloat16, BMajorN);
    ctx.validate(shape, a);
    validate_gemm_rs_output_storage(out, {&a, &b, &ctx.state}, ctx.buffer);
    if (ctx.world == 1 && device_runtime->get_arch_major() != 8)
        DG_HOST_UNREACHABLE("Unsupported architecture");
    const auto [lhs, rhs, target] = prepare_bf16_comm_operands(a, b, out, !is_compile_only());
    bf16_gemm_rs(lhs, rhs, target, ctx.state, shape, ctx.rank, ctx.world, ctx.configs, BMajorN);
    finish_bf16_comm_output(out, target);
}

// Compile-only inspection and replay can supply the recorded kernel configuration.
template <GemmCommKind Kind, typename Operand, typename Config, bool BMajorN = false>
inline std::tuple<int, int, int, int> launch_recorded_gemm_rs(const Operand& a, const Operand& b,
                                                              const torch::Tensor& out, const GemmRSContext& ctx,
                                                              int m, const Config& config, bool launch) {
    const auto& state = ctx.state;
    const int rank = ctx.rank, world = ctx.world;
    TORCH_CHECK(world > 1, "GEMM/RS configured replay requires TP2/4/8");
    if constexpr (Kind == GemmCommKind::BF16) {
        const auto shape = validate_gemm_rs_operands(a, b, out, world, torch::kBFloat16, BMajorN);
        TORCH_CHECK(shape.m == m, "GEMM/RS replay M differs from the operands");
        ctx.validate(shape, a, launch);
        validate_gemm_rs_output_storage(out, {&a, &b, &state}, ctx.buffer);
        const auto [lhs, rhs, target] = prepare_bf16_comm_operands(a, b, out, launch && !is_compile_only());
        const auto result = launch_bf16_gemm_rs(lhs, rhs, target, state, shape, rank, world, config, launch, BMajorN);
        if (launch) finish_bf16_comm_output(out, target);
        return result;
    } else {
        const auto shape = validate_gemm_rs_operands(a.first, b.first, out, world, torch::kFloat8_e4m3fn);
        constexpr bool channelwise = Kind == GemmCommKind::FP8Channelwise;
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
    const bool nn = kind == "bf16_nn";
    const auto type = nn ? GemmCommKind::BF16 : gemm_comm_kind(kind);
    const auto selected = select_gemm_rs_config(type, {m, n, k}, world, configs, nn);
    return type == GemmCommKind::BF16 ? pybind11::cast(selected) : pybind11::cast(selected.first);
}

template <bool BMajorN>
inline GemmAGResources bf16_all_gather_gemm(const torch::Tensor& a, const torch::Tensor& b,
                                           const torch::Tensor& out, GemmAGContext& ctx,
                                           const std::optional<GemmCommTileConfig>& configs,
                                           int chunk_rows, bool launch) {
    TORCH_CHECK(ctx.kind == GemmCommKind::BF16 && chunk_rows >= 0, "invalid BF16 AllGather workspace or chunk size");
    const auto shape = ctx.validate(a, b, out, BMajorN);
    return bf16_gemm_ag(a, b, out, ctx, shape, configs, chunk_rows, launch, BMajorN);
}

inline GemmAGResources fp8_all_gather_gemm_nt(const std::variant<torch::Tensor, GemmCommFp8Operand>& lhs,
                                             const GemmCommFp8Operand& b, const torch::Tensor& out,
                                             GemmAGContext& ctx, const std::optional<GemmCommTileConfig>& configs,
                                             bool launch) {
    const bool raw = std::holds_alternative<torch::Tensor>(lhs);
    TORCH_CHECK(ctx.kind != GemmCommKind::BF16 && raw == (ctx.n != 0), "invalid FP8 AllGather workspace");
    TORCH_CHECK(!raw || !configs, "BF16-input FP8 requires automatic configs; omit configs");
    const auto& a = raw ? std::get<torch::Tensor>(lhs) : std::get<GemmCommFp8Operand>(lhs).first;
    const auto shape = ctx.validate(a, b.first, out);
    const auto& scale = raw ? torch::Tensor{} : std::get<GemmCommFp8Operand>(lhs).second;
    const int groups = ctx.channelwise() ? 1 : shape.k / 128;
    if (b.second.device() != a.device() || b.second.scalar_type() != torch::kFloat32 ||
        (!raw && (scale.device() != a.device() || scale.scalar_type() != torch::kFloat32)))
        throw pybind11::value_error("AllGather scale dtype or workspace device mismatch");
    if ((!raw && (scale.dim() != 2 || scale.size(0) != a.size(0) || scale.size(1) != groups ||
                  scale.stride(0) <= 0 || scale.stride(1) <= 0)) ||
        b.second.dim() != 2 || b.second.size(0) != (ctx.channelwise() ? shape.n : ceil_div(shape.n, 128)) ||
        b.second.size(1) != groups || !b.second.is_contiguous())
        throw pybind11::value_error("invalid FP8 scales");
    if (ctx.channelwise())
        return fp8_gemm_ag(a, scale, b, out, ctx, shape, configs, launch, prepare_channelwise_gemm_ag_kernel);
    return fp8_gemm_ag(a, scale, b, out, ctx, shape, configs, launch, prepare_blockwise_gemm_ag_kernel);
}

inline void register_apis(pybind11::module_& m) {
    namespace py = pybind11;
    py::class_<GemmRSContext>(m, "_GemmRSContext")
        .def(py::init<int, int, int, int64_t, int64_t, std::optional<torch::Tensor>, std::optional<torch::Tensor>>());
    m.def("_get_gemm_rs_workspace_size", &get_gemm_rs_workspace_size);
    m.def("_init_gemm_rs_workspace", &init_gemm_rs_workspace);
    m.def("_fp8_gemm_nt_reduce_scatter", &fp8_gemm_nt_reduce_scatter);
    m.def("_bf16_gemm_nt_reduce_scatter", &bf16_gemm_reduce_scatter<false>);
    m.def("_bf16_gemm_nn_reduce_scatter", &bf16_gemm_reduce_scatter<true>);
    m.def("_bf16_gemm_nt_all_gather", &bf16_gemm_comm<false>);
    m.def("_bf16_reduce_scatter_gemm_nn", &bf16_gemm_comm<true>);
    m.def("_gemm_comm_gemm_rs_config", &inspect_gemm_rs_config, py::arg("kind"), py::arg("m"), py::arg("n"),
          py::arg("k"), py::arg("world"), py::arg("configs") = std::nullopt);
    const auto register_recorded = [&](const char* name, auto kernel) {
        m.def(name, kernel, py::arg("a"), py::arg("b"), py::arg("out"), py::arg("workspace"),
              py::arg("m"), py::arg("config"), py::arg("launch") = true);
    };
    register_recorded("_gemm_comm_bf16_gemm_rs", &launch_recorded_gemm_rs<GemmCommKind::BF16, torch::Tensor, Bf16GemmRSConfig>);
    register_recorded("_gemm_comm_bf16_nn_gemm_rs", &launch_recorded_gemm_rs<GemmCommKind::BF16, torch::Tensor, Bf16GemmRSConfig, true>);
    register_recorded("_gemm_comm_fp8_blockwise_gemm_rs",
                      &launch_recorded_gemm_rs<GemmCommKind::FP8Blockwise, GemmCommFp8Operand, Fp8GemmRSConfig>);
    register_recorded("_gemm_comm_fp8_channelwise_gemm_rs",
                      &launch_recorded_gemm_rs<GemmCommKind::FP8Channelwise, GemmCommFp8Operand, Fp8GemmRSConfig>);

    py::class_<GemmAGContext>(m, "_GemmAGContext")
        .def_static("has_copy_engine", &HggcCopyEngine::available)
        .def(py::init<int, int, int, int, int, const std::string&, int, int, const std::string&, py::object,
                      const std::optional<GemmCommTileConfig>&, int>(),
             py::arg("device"), py::arg("rank"), py::arg("world"), py::arg("max_rows"), py::arg("k"),
             py::arg("precision"), py::arg("n"), py::arg("compute_sms"), py::arg("backend"), py::arg("storage"),
             py::arg("tile") = std::nullopt, py::arg("chunk_rows") = 0);
    m.def("_bf16_all_gather_gemm_nt", &bf16_all_gather_gemm<false>, py::arg("a"), py::arg("b"), py::arg("out"),
          py::arg("workspace"), py::arg("configs") = std::nullopt, py::arg("chunk_rows") = 0, py::arg("launch") = true);
    m.def("_bf16_all_gather_gemm_nn", &bf16_all_gather_gemm<true>, py::arg("a"), py::arg("b"), py::arg("out"),
          py::arg("workspace"), py::arg("configs") = std::nullopt, py::arg("chunk_rows") = 0, py::arg("launch") = true);
    m.def("_fp8_all_gather_gemm_nt", &fp8_all_gather_gemm_nt, py::arg("a"), py::arg("b"), py::arg("out"),
          py::arg("workspace"), py::arg("configs") = std::nullopt, py::arg("launch") = true);
    m.def("_gemm_comm_gemm_ag_config", &inspect_gemm_ag_config, py::arg("kind"), py::arg("m"), py::arg("n"),
          py::arg("k"), py::arg("world"), py::arg("configs") = std::nullopt, py::arg("quantize") = false);
}
} // namespace deep_gemm::gemm_comm
