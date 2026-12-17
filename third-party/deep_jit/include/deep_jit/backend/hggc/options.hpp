#pragma once

#include <algorithm>
#include <optional>
#include <deep_jit/backend/hggc/device.hpp>
#include <deep_jit/runtime/config.hpp>
#include <deep_jit/utils/hash.hpp>

namespace deep_jit::hggc {

struct CompilerOptions {
    std::string tag;
    std::optional<bool> use_hgrtc;
    std::optional<bool> with_line_info;
    std::optional<bool> ptxas_verbose;
    std::optional<bool> check_no_local_memory;
    std::optional<bool> disable_pch;
    std::optional<int> cpp_standard;
    std::vector<std::string> tuning_flags;

    // Device and SDK inputs are fixed for the lifetime of a Runtime.
    bool v15 = false;
    std::vector<std::string> rtc_includes;

    static CompilerOptions default_options(const Env& env, const Device& device,
                                           const std::filesystem::path& sdk = sdk_root()) {
        CompilerOptions out;
        out.v15 = device.is_v15();
        out.use_hgrtc = env.get<bool>("JIT_USE_HGRTC", false);
        out.with_line_info = env.get<bool>("JIT_WITH_LINEINFO", false);
        out.ptxas_verbose = env.get<bool>("JIT_DEBUG", false) || env.get<bool>("JIT_PTXAS_VERBOSE", false);
        out.check_no_local_memory = env.get<bool>("JIT_PTXAS_CHECK", false);
        out.disable_pch = env.get<bool>("JIT_DISABLE_PCH", false);
        out.cpp_standard = env.get<int>("JIT_CPP_STANDARD", 17);
        if (out.use_hgrtc.value()) {
            namespace fs = std::filesystem;
            auto& rtc_includes = out.rtc_includes;
#ifdef __aarch64__
            const auto target = sdk / "targets/aarch64-linux/include";
#else
            const auto target = sdk / "targets/x86_64-linux/include";
#endif
            for (const auto& root : {target, sdk / "include"}) {
                for (auto suffix : {"", "cccl", "hggc/std", "cccl/hggc/std", "thrust/system/hggc"}) {
                    if (!fs::is_directory(root / suffix)) continue;
                    auto path = "--include-path=" + fs::canonical(root / suffix).string();
                    if (std::find(rtc_includes.begin(), rtc_includes.end(), path) == rtc_includes.end())
                        rtc_includes.push_back(std::move(path));
                }
            }
        }
        return out;
    }

    [[nodiscard]] CompilerOptions override_with(const CompilerOptions& other) const {
        CompilerOptions out = *this;
        if (!other.tag.empty()) out.tag = other.tag;
        if (other.use_hgrtc) out.use_hgrtc = other.use_hgrtc;
        if (other.with_line_info) out.with_line_info = other.with_line_info;
        if (other.ptxas_verbose) out.ptxas_verbose = other.ptxas_verbose;
        if (other.check_no_local_memory) out.check_no_local_memory = other.check_no_local_memory;
        if (other.disable_pch) out.disable_pch = other.disable_pch;
        if (other.cpp_standard) out.cpp_standard = other.cpp_standard;
        DJ_HOST_ASSERT(!out.use_hgrtc.value_or(false) || use_hgrtc.value_or(false),
                       "enable HGRTC at runtime initialization first");
        out.tuning_flags.insert(out.tuning_flags.end(), other.tuning_flags.begin(), other.tuning_flags.end());
        return out;
    }

    [[nodiscard]] std::vector<std::string> get_flags() const {
        const bool online = use_hgrtc.value_or(false);
        const bool line_info = with_line_info.value_or(false);
        const bool verbose = ptxas_verbose.value_or(false) || check_no_local_memory.value_or(false);
        std::vector<std::string> args;
        if (online) {
            args = {"--device-as-default-execution-space", "-DHGGC_COMPILER_WRAPPER_MODE", "-DUSE_HGGC"};
            args.insert(args.end(), rtc_includes.begin(), rtc_includes.end());
            args.insert(args.end(), {"-DNDEBUG", "-DUSE_CLANG", "-no-cache", "--diag-suppress=39,174,177,940",
                                     v15 ? "--ppu-arch=ppu0015" : "--ppu-arch=ppu001", "--std=c++17"});
#ifdef DJ_PPU_SUPPORT_PCH
            if (!disable_pch.value_or(false)) args.emplace_back("-pch");
#endif
            if (line_info) args.emplace_back("--generate-line-info");
            if (verbose) args.emplace_back("--ptxas-options=--verbose,--warn-on-local-memory-usage");
        } else {
            args = {"-std=c++" + std::to_string(cpp_standard.value_or(17)), "-DNDEBUG", "-DUSE_HGGC", "-DUSE_CLANG",
                    "-DUSE_ACWRAPPER", v15 ? "-arch=ppu_15" : "-arch=ppu_10", "-O3",
                    "--compiler-options=-fPIC,-Wno-deprecated-declarations,-Wno-abi", "-ftemplate-depth=8192",
                    "--expt-relaxed-constexpr", "--expt-extended-lambda", "-x", "hg"};
            if (v15) args.insert(args.end(), {"-dopt", "3"});
            if (line_info) args.insert(args.end(), {"-Xcompiler", "-rdynamic", "-lineinfo"});
            if (verbose)
                args.insert(args.end(), {"--resource-usage", "-Xllvm", "-ppu-warn-lmem-usage"});
        }
        for (const auto& flag : tuning_flags) {
            if (online) args.push_back("--ppu-tuning-options=" + flag);
            else args.insert(args.end(), {"-Xllvm", flag});
        }
        return args;
    }

    std::string get_post_hook_hash(const Config&) const { return {}; }
    void update_hash(hash::FNV1a& digest) const {
        digest.update("ppu-entry-v1").update(tag).update(use_hgrtc.value_or(false) ? "hgrtc" : "hgcc");
        for (const auto& arg : get_flags()) digest.update(arg);
    }
};

// Unset fields inherit independently. Explicit zero, false and null handles
// override the defaults just like any other value.
struct LaunchOptions {
    std::optional<dim3> grid_dim;
    std::optional<dim3> block_dim;
    std::optional<int> num_smem_bytes;
    std::optional<hggcStream_t> stream;
    std::optional<bool> cooperative;
    std::optional<hggcEvent_t> completion_event;

    static LaunchOptions default_options(const Env&) {
        return {.num_smem_bytes = 0, .cooperative = false, .completion_event = nullptr};
    }

    [[nodiscard]] LaunchOptions override_with(const LaunchOptions& other) const {
        auto result = *this;
        if (other.grid_dim) result.grid_dim = other.grid_dim;
        if (other.block_dim) result.block_dim = other.block_dim;
        if (other.num_smem_bytes) result.num_smem_bytes = other.num_smem_bytes;
        if (other.stream) result.stream = other.stream;
        if (other.cooperative) result.cooperative = other.cooperative;
        if (other.completion_event) result.completion_event = other.completion_event;
        return result;
    }
};

}  // namespace deep_jit::hggc
