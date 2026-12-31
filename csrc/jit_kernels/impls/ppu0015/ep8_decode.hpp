#pragma once

#include "../ppu0010/mega_moe_runtime.hpp"

namespace deep_gemm::mega {

// The workspace belongs to the caller. Only the four compiled handles and
// geometry survive here, never tensor addresses or the capture stream.
class EP8DecodePlan final : public LaunchRuntime<EP8DecodePlan> {
    struct Stage {
        std::shared_ptr<KernelRuntime> runtime;
        int grid, threads;

        template <class... Args> void launch(Args... args) const {
            const auto config =
                construct_launch_config(runtime->kernel, current_stream(), 0, dim3(grid), dim3(threads));
            DG_HGGC_UNIFIED_CHECK(launch_kernel(runtime->kernel, config, args...));
        }
    };
    Stage route, up, down, combine;
    int rows, ordinal, topk, hidden, intermediate, local, packet, stage_bytes;

    static Stage build(const std::string &name, const std::string &symbol, int blocks, int threads,
                       bool cooperative = false) {
        const auto runtime = compiler->build("ppu0015_ep8_decode_" + name, generate(symbol));
        const int resident =
            device_runtime->get_prop()->multiProcessorCount * get_kernel_occupancy(runtime, threads);
        TORCH_CHECK(!cooperative || blocks <= resident, "EP8 dispatch must be fully resident");
        return {runtime, blocks ? blocks : resident, threads};
    }

  public:
    static std::string generate_impl(const std::string &symbol) {
        return "#include <deep_gemm/impls/ep8_decode/kernels.cuh>\n"
               "static void __instantiate_kernel(){auto "
               "ptr=reinterpret_cast<void*>(&deep_gemm::ep8_decode::" +
               symbol + ");}\n";
    }

    static constexpr int version = 4;

    explicit EP8DecodePlan(int bucket, int k) : rows(bucket), ordinal(at::cuda::current_device()), topk(k) {
        TORCH_CHECK(get_ppu_arch() == AC_PPU0015, "EP8 MXFP4 decode requires PPU0015");
        TORCH_CHECK(bucket >= 32 && bucket <= 128 && bucket % 32 == 0, "invalid EP8 decode bucket");
        TORCH_CHECK(k == 6 || k == 8 || k == 10, "unsupported EP8 layout");
        hidden = k == 8 ? 6144 : k == 6 ? 4096 : 2560;
        intermediate = k == 10 ? 640 : 2048;
        local = k == 10 ? 64 : 32;
        packet = k == 8 ? 3328 : k == 6 ? 2304 : 1408;
        stage_bytes = k == 8 ? 3584 : k == 6 ? 2560 : 1536;
        const auto suffix = ", " + std::to_string(k) + ">";
        route = build("route", "route<" + std::to_string(rows) + suffix, rows, 256, true);
        up = build("gate_up", "expert<true" + suffix, 0, 64);
        down = build("down_return", "expert<false" + suffix, 0, k == 10 ? 32 : 64);
        const int segments = k == 8 ? 2 : (hidden + 1023) / 1024;
        combine = build("combine", "combine<" + std::to_string(k) + ">", segments * rows, k == 8 ? 384 : 128);
    }

    void run(const std::vector<torch::Tensor> &buffers, const torch::Tensor &x, const torch::Tensor &ids,
             const torch::Tensor &weights, const std::pair<torch::Tensor, torch::Tensor> &w1,
             const std::pair<torch::Tensor, torch::Tensor> &w2, const torch::Tensor &out, int rank,
             float scale) const {
        TORCH_CHECK(ordinal == at::cuda::current_device() && rank >= 0 && rank < 8,
                    "invalid EP8 rank or device");
        const auto n = x.size(0);
        TORCH_CHECK(n > 0 && n <= rows && buffers.size() == 16, "invalid input or workspace");
        auto check = [&](const auto &t, at::ScalarType type, at::IntArrayRef shape, bool contiguous = true) {
            TORCH_CHECK(t.is_cuda() && t.get_device() == ordinal && t.scalar_type() == type &&
                            t.sizes() == shape && (!contiguous || t.is_contiguous()) &&
                            reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                        "invalid EP8 decode tensor, expected ", type, shape);
        };
        check(x, torch::kBFloat16, {n, hidden});
        const bool narrow = topk != 8 && ids.scalar_type() == torch::kInt32;
        check(ids, narrow ? torch::kInt32 : torch::kInt64, {n, topk});
        check(weights, torch::kFloat32, {n, topk});
        check(out, torch::kBFloat16, {n, hidden});
        auto check_bank = [&](const auto &pair, int width, int k) {
            check(pair.first, torch::kUInt8, {local, width, k / 2});
            check(pair.second, torch::kUInt16, {local, width, k / 64}, false);
            TORCH_CHECK(pair.second.strides() == at::IntArrayRef({width * (k / 64), 1, width}),
                        "expected N-major scales");
        };
        check_bank(w1, 2 * intermediate, hidden);
        check_bank(w2, hidden, intermediate);
        const auto &b = buffers;
        check(b[0], torch::kUInt8, {local, 1024, hidden / 2});
        check(b[1], torch::kUInt16, {local, hidden / 64, 1024});
        check(b[2], torch::kInt32, {local, 1024});
        check(b[3], torch::kInt32, {local});
        check(b[4], torch::kUInt8, {8 * rows * packet});
        check(b[5], torch::kInt32, {8 * 8 * local});
        check(b[6], torch::kUInt8, {rows, stage_bytes});
        check(b[7], torch::kInt32, {32});
        check(b[8], torch::kInt32, {1});
        check(b[9], torch::kInt64, {8});
        check(b[10], torch::kUInt8, {local, 1024, intermediate / 2});
        check(b[11], torch::kUInt16, {local, intermediate / 64, 1024});
        check(b[12], torch::kUInt8, {2 * topk * 128 * hidden * 2 + 8 * 128});
        check(b[13], torch::kInt64, {14});
        check(b[14], torch::kInt64, {rows, topk});
        check(b[15], torch::kFloat32, {rows, topk});
        TORCH_CHECK(topk != 8 || scale == 1.0f, "GLM expects pre-scaled routing weights");
        if (is_compile_only())
            return;
        // Shape metadata only. Never inspect device routing data during capture.
        DgProfParam params;
        if (profiling_enabled()) {
            params = DgProfParam("EP8Decode", "bf16");
            params.add_params("tokens", int(n)).add_params("bucket", rows).add_params("topk", topk);
        }
        const auto profiling_guard = show_gemm_ut(params);
        // Same ABI as the device DispatchArgs (15 addresses, three u32 scalars and a float).
        struct {
            void *ptr[15];
            uint32_t tokens, rank, narrow;
            float scale;
        } args{};
        for (int i = 0; i < 10; ++i)
            args.ptr[i] = b[i].data_ptr();
        args.ptr[10] = x.data_ptr();
        args.ptr[11] = ids.data_ptr();
        args.ptr[12] = weights.data_ptr();
        args.ptr[13] = b[14].data_ptr();
        args.ptr[14] = b[15].data_ptr();
        args.scale = scale;
        args.tokens = n;
        args.rank = rank;
        args.narrow = narrow;
        route.launch(args);
        up.launch(b[0].data_ptr(), b[1].data_ptr(), b[3].data_ptr(), w1.first.data_ptr(), w1.second.data_ptr(),
                  b[10].data_ptr(), b[11].data_ptr(), b[13].data_ptr());
        down.launch(b[10].data_ptr(), b[11].data_ptr(), b[3].data_ptr(), w2.first.data_ptr(),
                    w2.second.data_ptr(), b[10].data_ptr(), b[11].data_ptr(), b[13].data_ptr());
        combine.launch(b[12].data_ptr(), b[13].data_ptr(), b[8].data_ptr(), rank,
                       topk == 8 ? ids.data_ptr() : b[14].data_ptr(),
                       topk == 8 ? weights.data_ptr() : b[15].data_ptr(), out.data_ptr(), int(n));
    }
};
} // namespace deep_gemm::mega
