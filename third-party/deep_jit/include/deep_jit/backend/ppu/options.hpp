#pragma once

#include <algorithm>
#include <optional>
#include <deep_jit/backend/ppu/device.hpp>
#include <deep_jit/runtime/config.hpp>
#include <deep_jit/utils/hash.hpp>

namespace deep_jit::ppu {

struct CompilerOptions {
    std::string tag;
    std::optional<bool> use_hgrtc;
    std::vector<std::string> tuning_flags;

    // Prepared once per device. An individual op can force offline compilation.
    bool rtc = false, check_local = false, verbose = false;
    std::vector<std::string> argv;
    std::vector<std::string> offline_argv;

    static std::vector<std::string> flags(const Env& env, bool v15, bool online, bool verbose, bool check_local,
                                          const std::filesystem::path& sdk = sdk_root()) {
        std::vector<std::string> args;
        namespace fs = std::filesystem;
        const bool line_info = env.get<bool>("JIT_WITH_LINEINFO", false);
        const int standard = env.get<int>("JIT_CPP_STANDARD", 17);
        if (online) {
            args = {"--device-as-default-execution-space", "-DHGGC_COMPILER_WRAPPER_MODE", "-DUSE_HGGC"};
            std::vector<std::string> rtc_includes;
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
            args.insert(args.end(), rtc_includes.begin(), rtc_includes.end());
            args.insert(args.end(), {"-DNDEBUG", "-DUSE_CLANG", "-no-cache", "--diag-suppress=39,174,177,940",
                                     v15 ? "--ppu-arch=ppu0015" : "--ppu-arch=ppu001", "--std=c++17"});
#ifdef DJ_PPU_SUPPORT_PCH
            if (!env.get<bool>("JIT_DISABLE_PCH", false)) args.emplace_back("-pch");
#endif
            if (line_info) args.emplace_back("--generate-line-info");
            if (verbose || check_local) args.emplace_back("--ptxas-options=--verbose,--warn-on-local-memory-usage");
        } else {
            args = {"-std=c++" + std::to_string(standard), "-DNDEBUG", "-DUSE_HGGC", "-DUSE_CLANG",
                    "-DUSE_ACWRAPPER", v15 ? "-arch=ppu_15" : "-arch=ppu_10", "-O3",
                    "--compiler-options=-fPIC,-Wno-deprecated-declarations,-Wno-abi", "-ftemplate-depth=8192",
                    "--expt-relaxed-constexpr", "--expt-extended-lambda", "-x", "hg"};
            if (v15) args.insert(args.end(), {"-dopt", "3"});
            if (line_info) args.insert(args.end(), {"-Xcompiler", "-rdynamic", "-lineinfo"});
            if (verbose || check_local)
                args.insert(args.end(), {"--resource-usage", "-Xllvm", "-ppu-warn-lmem-usage"});
        }
        return args;
    }

    static CompilerOptions default_options(const Env& env, const Device& device,
                                           const std::filesystem::path& sdk = sdk_root()) {
        CompilerOptions out;
        out.rtc = env.get<bool>("JIT_USE_HGRTC", false);
        out.verbose = env.get<bool>("JIT_DEBUG", false) || env.get<bool>("JIT_PTXAS_VERBOSE", false);
        out.check_local = env.get<bool>("JIT_PTXAS_CHECK", false);
        out.argv = flags(env, device.is_v15(), out.rtc, out.verbose, out.check_local, sdk);
        if (out.rtc) out.offline_argv = flags(env, device.is_v15(), false, out.verbose, out.check_local, sdk);
        return out;
    }

    CompilerOptions override_with(const CompilerOptions& requested) const {
        CompilerOptions out;
        out.tag = requested.tag;
        out.rtc = requested.use_hgrtc.value_or(rtc);
        out.verbose = verbose;
        out.check_local = check_local;
        DJ_HOST_ASSERT(!out.rtc || rtc, "enable HGRTC at runtime initialization first");
        out.argv = rtc == out.rtc ? argv : offline_argv;
        for (auto& flag : requested.tuning_flags) {
            if (out.rtc) out.argv.push_back("--ppu-tuning-options=" + flag);
            else out.argv.insert(out.argv.end(), {"-Xllvm", flag});
        }
        return out;
    }

    std::string get_post_hook_hash(const Config&) const { return {}; }
    void update_hash(hash::FNV1a& digest) const {
        digest.update("ppu-entry-v1").update(tag).update(rtc ? "hgrtc" : "hgcc");
        for (const auto& arg : argv) digest.update(arg);
    }
};

struct LaunchOptions {
    dim3 grid_dim{1};
    dim3 block_dim{1};
    int num_smem_bytes = 0;
    std::optional<hggcStream_t> stream;
    bool cooperative = false;
    hggcEvent_t completion_event = nullptr;
    static LaunchOptions default_options(const Env&) { return {}; }
    LaunchOptions override_with(const LaunchOptions& other) const {
        auto out = other;
        if (!out.stream) out.stream = stream;
        return out;
    }
};

}  // namespace deep_jit::ppu
