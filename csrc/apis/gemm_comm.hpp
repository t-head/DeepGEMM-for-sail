#pragma once

#include <tuple>

#include "../jit_kernels/impls/bf16_gemm_comm.hpp"
#include "../jit_kernels/impls/fp8_blockwise_gemm_comm.hpp"
#include "../jit_kernels/impls/fp8_channelwise_gemm_comm.hpp"

namespace deep_gemm::gemm_comm {

inline GemmCommKind gemm_comm_kind(const std::string& kind) {
    if (kind == "bf16") return GemmCommKind::BF16;
    if (kind == "fp8_channelwise") return GemmCommKind::FP8Channelwise;
    TORCH_CHECK(kind == "fp8_blockwise", "invalid GEMM communication precision");
    return GemmCommKind::FP8Blockwise;
}

template <class Cache>
struct GemmCommContext {
    GemmCommContext(int device, int rank, int world, int64_t max_rows)
        : device(device), rank(rank), world(world), max_rows(max_rows) {
        TORCH_CHECK(rank >= 0 && rank < world && max_rows > 0, "invalid GEMM communication context");
    }

    void validate_device(const torch::Tensor& input) const {
        TORCH_CHECK(input.get_device() == device && at::cuda::current_device() == device,
                    "GEMM communication requires the workspace device to be current");
    }

    const int device, rank, world;
    const int64_t max_rows;
    Cache configs;
};

struct GemmRSContext : GemmCommContext<GemmRSConfigCache> {
    GemmRSContext(int device, int rank, int world, int64_t max_rows, int64_t max_cols,
                  std::optional<torch::Tensor> buffer, std::optional<torch::Tensor> state)
        : GemmCommContext(device, rank, world, max_rows), max_cols(max_cols),
          buffer(buffer.value_or(torch::Tensor{})), state(state.value_or(torch::Tensor{})) {}

    void validate(const GemmCommShape& shape, const torch::Tensor& input, bool launch = true) const {
        validate_device(input);
        TORCH_CHECK(shape.m <= max_rows && shape.n <= max_cols, "operand shape exceeds GEMM/RS workspace capacity");
        if (world > 1) {
            TORCH_CHECK(!launch || buffer.defined(), "GEMM/RS launch requires allocated workspace storage");
            validate_gemm_rs_state(state, input, rank, world);
        }
    }

    const int64_t max_cols;
    const torch::Tensor buffer, state;
};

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
template <GemmCommKind Kind, typename Operand, typename Config>
inline std::tuple<int, int, int, int> launch_recorded_gemm_rs(const Operand& a, const Operand& b,
                                                              const torch::Tensor& out, const GemmRSContext& ctx,
                                                              int m, const Config& config, bool launch) {
    const auto& state = ctx.state;
    const int rank = ctx.rank, world = ctx.world;
    TORCH_CHECK(world > 1, "GEMM/RS configured replay requires TP2/4/8");
    if constexpr (Kind == GemmCommKind::BF16) {
        const auto shape = validate_gemm_rs_operands(a, b, out, world, torch::kBFloat16);
        TORCH_CHECK(shape.m == m, "GEMM/RS replay M differs from the operands");
        ctx.validate(shape, a, launch);
        validate_gemm_rs_output_storage(out, {&a, &b, &state}, ctx.buffer);
        return launch_bf16_gemm_rs(a, b, out, state, shape, rank, world, config, launch);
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
    const auto type = gemm_comm_kind(kind);
    const auto selected = select_gemm_rs_config(type, {m, n, k}, world, configs);
    return type == GemmCommKind::BF16 ? pybind11::cast(selected) : pybind11::cast(selected.first);
}

using GemmAGWorkspace = std::variant<Bf16GemmAGWorkspace, Fp8GemmAGWorkspace>;
using GemmAGOptions = std::tuple<std::optional<GemmCommTileConfig>, int, int64_t, int64_t>;
using GemmAGConfigCache = GemmCommConfigCache<GemmAGWorkspace, GemmAGOptions>;
constexpr auto fp8_ag_promote = &DenseINT8GemmCutlass3Runtime::constrain_fp8_promotion_config<GemmCommTileConfig>;

struct GemmAGContext : GemmCommContext<GemmAGConfigCache> {
    GemmAGContext(int device, int rank, int world, int max_rows, int k, const std::string& precision,
                  int n, int compute_sms, const std::string& backend, pybind11::object storage,
                  const std::optional<GemmCommTileConfig>& tile, int chunk_rows)
        : GemmCommContext(device, rank, world, max_rows), kind(gemm_comm_kind(precision)),
          k(k), n(n), num_sms(get_num_sms()), compute_sms(compute_sms), automatic(backend == "auto" && !compute_sms),
          storage(std::move(storage)) {
        TORCH_CHECK((world == 2 || world == 4 || world == 8) && k > 0, "invalid AllGather context");
        if (kind == GemmCommKind::BF16) {
            transport = make_gemm_ag_transport(this->storage.attr("base"), rank, world, backend == "auto");
            transport->binary_ready = transport->retire_during_prepare;
        } else if (n) {
            // Fixed BF16-input FP8 shapes rendezvous at construction. Replay uses
            // the same validation and storage path as automatic selection.
            if (!automatic) {
                TORCH_CHECK(backend == "native" || backend == "packet", "invalid recorded FP8 transport");
                TORCH_CHECK(chunk_rows > 0 && chunk_rows <= max_rows / world, "invalid recorded FP8 chunk size");
                recorded = backend == "packet" ? Fp8GemmAGConfig::packet(tile, chunk_rows)
                                                : Fp8GemmAGConfig::native(tile, chunk_rows, !channelwise());
                recorded->rank_packet = backend == "packet";
            }
            get({max_rows, n, k}, std::nullopt);
        } else if (backend == "peer") {
            TORCH_CHECK(chunk_rows > 0, "recorded peer transfer requires a positive chunk size");
            peer_chunk_rows = chunk_rows;
        }
    }

    bool channelwise() const { return kind == GemmCommKind::FP8Channelwise; }

    GemmCommShape validate(const torch::Tensor& input, const torch::Tensor& weight, const torch::Tensor& out) const {
        validate_device(input);
        const auto weight_type = kind == GemmCommKind::BF16 ? torch::kBFloat16 : torch::kFloat8_e4m3fn;
        if (!input.is_hggc() || input.device() != weight.device() || input.device() != out.device() ||
            input.scalar_type() != (n ? torch::kBFloat16 : weight_type) || weight.scalar_type() != weight_type ||
            out.scalar_type() != torch::kBFloat16 || !input.is_contiguous() || !weight.is_contiguous() || !out.is_contiguous())
            throw pybind11::value_error("AllGather operand dtype, layout or workspace device mismatch");
        TORCH_CHECK(get_num_sms() == num_sms, "set the SM budget before allocating the workspace");
        if (input.dim() != 2 || weight.dim() != 2 || out.dim() != 2 || input.size(0) <= 0 ||
            input.size(0) > max_rows / world || input.size(1) != k || weight.size(1) != k ||
            weight.size(0) <= 0 || weight.size(0) > std::numeric_limits<int>::max() || weight.size(0) % 2 ||
            out.size(0) != input.size(0) * world || out.size(1) != weight.size(0) ||
            (n && (weight.size(0) != n || out.size(0) != max_rows)))
            throw pybind11::value_error("invalid AllGather operand shapes or workspace capacity");
        return {int(out.size(0)), int(out.size(1)), k};
    }

    GemmAGWorkspace& get(GemmCommShape shape, const std::optional<GemmCommTileConfig>& tile,
                         int chunk_rows = 0, int64_t stride_m = 0, int64_t stride_k = 0) {
        return configs.get(kind, shape, world, {tile, chunk_rows, stride_m, stride_k}, [&]() -> GemmAGWorkspace {
            require_gemm_ag_warmup();
            const bool use_auto = automatic && !tile && !chunk_rows;
            auto selected = recorded ? GemmAGConfig{*recorded}
                                     : select_gemm_ag_config(kind, shape, world, tile, n != 0, fp8_ag_promote, !use_auto);
            if (auto* plan = std::get_if<Bf16GemmAGConfig>(&selected)) {
                if (compute_sms) std::get<0>(plan->selected.first) = compute_sms;
                if (chunk_rows) plan->chunk_rows = chunk_rows;
                return prepare_bf16_gemm_ag(*plan, shape, rank, world, use_auto, storage, transport, exchanges);
            }
            auto& plan = std::get<Fp8GemmAGConfig>(selected);
            if (peer_chunk_rows) {
                plan.family = Fp8GemmAGFamily::Peer;
                plan.chunk_rows = peer_chunk_rows;
            }
            return prepare_fp8_gemm_ag(plan, shape, rank, world, channelwise(), n != 0, fp8_ag_promote,
                                       storage, stride_m, stride_k);
        });
    }

    std::map<int, std::shared_ptr<Bf16GemmAGExchange>> exchanges;
    const GemmCommKind kind;
    const int k, n, num_sms, compute_sms;
    const bool automatic;
    pybind11::object storage;
    std::shared_ptr<GemmAGTransport> transport;
    int peer_chunk_rows = 0;
    std::optional<Fp8GemmAGConfig> recorded;
};

inline GemmAGResources bf16_all_gather_gemm_nt(const torch::Tensor& a, const torch::Tensor& b,
                                              const torch::Tensor& out, GemmAGContext& ctx,
                                              const std::optional<GemmCommTileConfig>& configs,
                                              int chunk_rows, bool launch) {
    TORCH_CHECK(ctx.kind == GemmCommKind::BF16 && chunk_rows >= 0, "invalid BF16 AllGather workspace or chunk size");
    const auto shape = ctx.validate(a, b, out);
    if (reinterpret_cast<uintptr_t>(out.data_ptr()) % 4)
        throw pybind11::value_error("BF16 fusion requires a 4-byte-aligned output");
    auto& p = std::get<Bf16GemmAGWorkspace>(ctx.get(shape, configs, chunk_rows));
    // Both epilogues share one collective allocation. Each must be warmed before capture.
    auto& warmed = p.warmed[reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0];
    if (!warmed) require_gemm_ag_warmup();
    launch = launch && !is_compile_only();
    auto resources = launch_gemm_ag(ctx, shape, launch, configs, chunk_rows, bf16_ag_route_name(p.plan.route),
                                    [&] { return p.run(a, b, out, launch); });
    if (launch) warmed = true;
    return resources;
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
    auto& p = std::get<Fp8GemmAGWorkspace>(ctx.get(shape, configs, 0, raw ? 0 : scale.stride(0),
                                                  raw ? 0 : scale.stride(1)));
    const GemmCommFp8Operand operand{a, raw ? p.scales : scale};
    launch = launch && !is_compile_only();
    return launch_gemm_ag(ctx, shape, launch, configs, 0, p.route_name(), [&] {
        if (ctx.channelwise())
            return p.run(operand, b, out, launch, prepare_channelwise_gemm_ag_kernel);
        return p.run(operand, b, out, launch, prepare_blockwise_gemm_ag_kernel);
    });
}

inline pybind11::dict fp8_gemm_ag_config_dict(const Fp8GemmAGConfig& plan) {
    pybind11::dict options;
    options["config"] = plan.config ? pybind11::cast(*plan.config) : pybind11::none();
    options["family"] = plan.family == Fp8GemmAGFamily::Peer ? "peer" :
                         plan.family == Fp8GemmAGFamily::Native ? "native" : "packet";
    if (plan.family == Fp8GemmAGFamily::Peer) {
        options["producer"] = plan.producer == Fp8GemmAGProducer::Packed ? "packed" : "peer";
        if (plan.actors) options["actors"] = plan.actors;
        if (plan.chunk_rows) options["chunk_rows"] = plan.chunk_rows;
        if (plan.warp_k != 1) options["_cw_warp_k"] = plan.warp_k;
        if (plan.promotion) options["_cw_tile_promotion"] = plan.promotion;
        if (plan.native_mma) options["_bw_native_mma"] = true;
        if (plan.split_k_parts > 1) options["_split_k_parts"] = plan.split_k_parts;
    } else if (plan.family == Fp8GemmAGFamily::Native) {
        options["chunk_rows"] = plan.chunk_rows;
        if (plan.bulk_scales) options["_bulk_scale_push"] = true;
    } else {
        options["_ce_chunk_rows"] = plan.chunk_rows;
        if (plan.late_wait) options["_ce_late_wait"] = true;
        if (plan.rank_packet) options["_rank_packet"] = true;
        if (plan.warp_k != 1) options["_cw_ce_warp_k"] = plan.warp_k;
        if (plan.promotion) options["_cw_tile_promotion"] = plan.promotion;
        if (plan.local_wave) options["_ce_local_wave"] = true;
        if (plan.padding != 128) options["_packet_padding"] = plan.padding;
        if (plan.scale_stripes) options["_scale_stripes"] = plan.scale_stripes;
    }
    return options;
}

inline pybind11::dict inspect_gemm_ag_config(const std::string& kind, int m, int n, int k, int world,
                                            const std::optional<GemmCommTileConfig>& configs, bool quantize) {
    const auto type = gemm_comm_kind(kind);
    const GemmCommShape shape{m, n, k};
    auto selected = select_gemm_ag_config(type, shape, world, configs, quantize, fp8_ag_promote);
    pybind11::dict result;
    if (auto* fp8 = std::get_if<Fp8GemmAGConfig>(&selected)) {
        if (quantize) return fp8_gemm_ag_config_dict(*fp8);
        result["config"] = *fp8->config;
        return result;
    }
    const auto& p = std::get<Bf16GemmAGConfig>(selected);
    result["route"] = bf16_ag_route_name(p.route);
    result["selected"] = p.selected;
    result["native_selected"] = get_bf16_gemm_ag_native_config(m, n, k, configs);
    result["resident"] = p.resident;
    result["block_k"] = p.block_k;
    result["warp_k"] = p.warp_k;
    result["persistent"] = p.persistent;
    result["weight_stages"] = p.weight_stages;
    result["chunk_rows"] = p.chunk_rows;
    result["vector_store"] = p.vector_store;
    result["direct_local"] = p.direct_local;
    return result;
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
    register_recorded("_gemm_comm_bf16_gemm_rs", &launch_recorded_gemm_rs<GemmCommKind::BF16, torch::Tensor, Bf16GemmRSConfig>);
    register_recorded("_gemm_comm_fp8_blockwise_gemm_rs",
                      &launch_recorded_gemm_rs<GemmCommKind::FP8Blockwise, GemmCommFp8Operand, Fp8GemmRSConfig>);
    register_recorded("_gemm_comm_fp8_channelwise_gemm_rs",
                      &launch_recorded_gemm_rs<GemmCommKind::FP8Channelwise, GemmCommFp8Operand, Fp8GemmRSConfig>);

    py::class_<GemmAGContext>(m, "_GemmAGContext")
        .def(py::init<int, int, int, int, int, const std::string&, int, int, const std::string&, py::object,
                      const std::optional<GemmCommTileConfig>&, int>(),
             py::arg("device"), py::arg("rank"), py::arg("world"), py::arg("max_rows"), py::arg("k"),
             py::arg("precision"), py::arg("n"), py::arg("compute_sms"), py::arg("backend"), py::arg("storage"),
             py::arg("tile") = std::nullopt, py::arg("chunk_rows") = 0);
    m.def("_bf16_all_gather_gemm_nt", &bf16_all_gather_gemm_nt, py::arg("a"), py::arg("b"), py::arg("out"),
          py::arg("workspace"), py::arg("configs") = std::nullopt, py::arg("chunk_rows") = 0, py::arg("launch") = true);
    m.def("_fp8_all_gather_gemm_nt", &fp8_all_gather_gemm_nt, py::arg("a"), py::arg("b"), py::arg("out"),
          py::arg("workspace"), py::arg("configs") = std::nullopt, py::arg("launch") = true);
    m.def("_gemm_comm_gemm_ag_config", &inspect_gemm_ag_config, py::arg("kind"), py::arg("m"), py::arg("n"),
          py::arg("k"), py::arg("world"), py::arg("configs") = std::nullopt, py::arg("quantize") = false);
}
} // namespace deep_gemm::gemm_comm
