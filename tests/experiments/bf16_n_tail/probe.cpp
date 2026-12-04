#include <numeric>
#include <torch/python.h>
#include "jit_kernels/impls/bf16_gemm.hpp"

namespace deep_gemm::experiment {
template <typename Output, bool Checked, bool Direct>
struct Runtime : LaunchRuntime<Runtime<Output, Checked, Direct>> {
    using Production =
        std::conditional_t<Direct, BF16GemmDirectRuntime810ET<Output>, DenseBF16GemmCuteFreeRuntimeT<Output>>;
    using Base = BF16GemmCutlass3RuntimeT<Output>;
    using Args = typename Production::Args;
    using CF = DenseBF16GemmCuteFreeRuntimeT<Output>;
    using GemmArguments = typename CF::GemmArguments;
    using GemmKernelParams = typename CF::GemmKernelParams;
    static GemmKernelParams to_underlying_arguments_rtc(GemmArguments args, void *workspace) {
        return CF::to_underlying_arguments_rtc(args, workspace);
    }

    static int width(const Args &args) {
        constexpr int maximum = 16 / sizeof(Output);
        if constexpr (Checked)
            return maximum;
        if constexpr (Direct)
            return std::gcd(maximum, int(cute::get<1>(args.kernel_params.with_tsm.problem_shape)));
        else
            return std::gcd(maximum, int(cute::get<1>(args.kernel_params.problem_shape)));
    }
    static auto compile_key(const Args &args) {
        return std::make_tuple(Production::compile_key(args), width(args));
    }
    static std::string generate_impl(const Args &args) {
        const char *type = std::is_same_v<Output, float> ? "float" : "cutlass::bfloat16_t";
        const char *checked = Checked ? "true" : "false";
        const auto suffix =
            Direct
                ? fmt::format(", deep_gemm::experiment::NTailStore<{}, {}, {}>", type, width(args), checked)
                : fmt::format(", deep_gemm::experiment::NTailStoreTC02<{}, {}, {}, {}, {}>", type,
                              width(args), checked, args.launch_info.warp_m, args.launch_info.warp_n);
        return "#include <deep_gemm/epilogue/experimental_n_tail.cuh>\n" +
               Production::generate_impl(args, suffix);
    }
    static void launch_impl(const KernelHandle &kernel, const LaunchConfigHandle &config, Args args) {
        Production::launch_impl(kernel, config, args);
    }
};

// An explicit tile and splits=1 keep GEMV, split-K, tuning and heuristic route
// changes out of all three arms, including N=1. Only the store policy varies.
template <typename Output, int Mode>
void run(torch::Tensor a, torch::Tensor b, torch::Tensor d, int bm, int bn, int bk, int wm, int wn) {
    if (is_810e_device()) {
        using Direct = std::conditional_t<Mode == 0, BF16GemmDirectRuntime810ET<Output>,
                                          Runtime<Output, Mode == 1, true>>;
        bf16_gemm_direct_810e<Output, Direct>(a, b, d, bm, bn, bk, wm, wn, 2, 1);
    } else {
        TORCH_CHECK(is_ppu1v5_device(), "Expected 810E or PPU 1.5");
        using CuteFree = std::conditional_t<Mode == 0, DenseBF16GemmCuteFreeRuntimeT<Output>,
                                            Runtime<Output, Mode == 1, false>>;
        ConfigTuple config{get_num_sms(), bm, bn, bk, wm, wn, 2, {0, 0, 0}};
        bf16_gemm_impl<Output, CuteFree>(a, b, d, a.size(0), b.size(0), a.size(1), config);
    }
}

void gemm(torch::Tensor a, torch::Tensor b, torch::Tensor d, int mode, int bm, int bn, int bk, int wm,
          int wn) {
    TORCH_CHECK(a.is_cuda() && a.device() == b.device() && a.device() == d.device() && a.is_contiguous() &&
                    b.is_contiguous() && d.is_contiguous() && a.dim() == 2 && b.dim() == 2 && d.dim() == 2 &&
                    a.scalar_type() == torch::kBFloat16 && b.scalar_type() == torch::kBFloat16 &&
                    a.size(1) == b.size(1) && d.size(0) == a.size(0) && d.size(1) == b.size(0) &&
                    a.size(0) > 0 && b.size(0) > 0 && a.size(1) >= 2 * bk && a.size(1) % bk == 0 &&
                    (reinterpret_cast<uintptr_t>(d.data_ptr()) % 16) == 0,
                "Invalid experiment input/layout");
    TORCH_CHECK(mode >= 0 && mode <= 2 && bm == 64 && bn == 128 && bk == 64 && wm == 32 && wn == 32,
                "Unknown policy/tile");
    auto launch = [&](auto value) {
        using Output = decltype(value);
        if (mode == 0)
            run<Output, 0>(a, b, d, bm, bn, bk, wm, wn);
        if (mode == 1)
            run<Output, 1>(a, b, d, bm, bn, bk, wm, wn);
        if (mode == 2)
            run<Output, 2>(a, b, d, bm, bn, bk, wm, wn);
    };
    if (d.scalar_type() == torch::kFloat)
        launch(float{});
    else {
        TORCH_CHECK(d.scalar_type() == torch::kBFloat16);
        launch(cutlass::bfloat16_t{});
    }
}

void initialize(const std::string &package, const std::string &sdk) {
    Compiler::prepare_init(package, sdk);
    KernelRuntime::prepare_init(sdk);
    IncludeParser::prepare_init(package);
}
} // namespace deep_gemm::experiment

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("initialize", &deep_gemm::experiment::initialize);
    m.def("gemm", &deep_gemm::experiment::gemm);
}
