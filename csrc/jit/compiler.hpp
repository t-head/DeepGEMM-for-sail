#pragma once

#include <hggc_runtime_api.h>
#include <hggc.h>
#include <algorithm>
#include <chrono>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <hgrtc.h>
#include <map>
#include <regex>
#include <string>
#include <tuple>

#include "../utils/exception.hpp"
#include "../utils/format.hpp"
#include "../utils/hash.hpp"
#include "../utils/lazy_init.hpp"
#include "../utils/system.hpp"
#include "../utils/utils.hpp"
#include "cache.hpp"
#include "device_runtime.hpp"
#include "include_parser.hpp"
#include "acarch.h"

namespace deep_gemm {

class Compiler {
public:
    static std::filesystem::path library_root_path;
    static std::filesystem::path library_include_path;
    static std::filesystem::path sdk_home;
    static std::filesystem::path hgobjdump_path;

    // Single source of truth for the actlize include search paths, shared by
    // the offline (HGCC) and runtime (HGRTC) compilers.
    static std::vector<std::string> actlize_include_paths() {
        const auto root = library_include_path / "actlize_v1.0.0";
        return {root.string(), library_include_path.string()};
    }

    static std::vector<std::string> sdk_include_paths() {
        std::vector<std::string> paths;
        std::vector<std::filesystem::path> roots;
#if defined(__aarch64__)
        roots.push_back(sdk_home / "targets/aarch64-linux/include");
#else
        roots.push_back(sdk_home / "targets/x86_64-linux/include");
#endif
        roots.push_back(sdk_home / "include");
        auto add_directory = [&](const std::filesystem::path& path) {
            if (std::filesystem::is_directory(path)) {
                const auto canonical = std::filesystem::canonical(path).string();
                if (std::find(paths.begin(), paths.end(), canonical) == paths.end())
                    paths.push_back(canonical);
            }
        };
        for (const auto& root: roots) {
            add_directory(root);
            add_directory(root / "cccl");
            add_directory(root / "hggc/std");
            add_directory(root / "cccl/hggc/std");
            add_directory(root / "thrust/system/hggc");
        }
        return paths;
    }

    static void prepare_init(const std::string& library_root_path,
                             const std::string& sdk_home_path) {
        Compiler::library_root_path = library_root_path;
        Compiler::library_include_path = Compiler::library_root_path / "include";
        Compiler::sdk_home = sdk_home_path;
        Compiler::hgobjdump_path = "hgobjdump";
    }

    std::string signature, flags;
    std::filesystem::path cache_dir_path;

    Compiler() {
        // Check `prepare_init`
        DG_HOST_ASSERT(not library_root_path.empty());
        DG_HOST_ASSERT(not library_include_path.empty());
        DG_HOST_ASSERT(not sdk_home.empty());
        DG_HOST_ASSERT(not hgobjdump_path.empty());

        // Cache settings
        cache_dir_path = std::filesystem::path(get_env<std::string>("HOME")) / ".deep_gemm";
        if (const auto env_cache_dir_path = get_env<std::string>("DG_JIT_CACHE_DIR"); not env_cache_dir_path.empty())
            cache_dir_path = env_cache_dir_path;

        // The compiler flags applied to all derived compilers.
        // Offline diagnostics are selected by the debug options below.
        signature = "unknown-compiler";
        flags = fmt::format(" -std=c++{}",
                            get_env<int>("DG_JIT_CPP_STANDARD", 17));
        if (get_env("DG_JIT_WITH_LINEINFO", 0))
            flags += " -Xcompiler -rdynamic -lineinfo";
        flags += " -DNDEBUG";
    }

    virtual ~Compiler() = default;

    std::filesystem::path make_tmp_dir() const {
        return make_dirs(cache_dir_path / "tmp");
    }

    static void fsync_path(const std::filesystem::path& path) {
        const auto fd = ::open(path.c_str(), O_RDONLY);
        if (fd >= 0) {
            ::fsync(fd);
            ::close(fd);
        }
    }

    // Recursively fsync a directory: files and subdirectories first (bottom-up), then the directory itself
    // NOTES: ensures data and directory entries are visible on other nodes in distributed filesystems
    static void fsync_dir(const std::filesystem::path& dir_path) { // NOLINT(*-no-recursion)
        for (const auto& entry: std::filesystem::directory_iterator(dir_path)) {
            if (entry.is_directory())
                fsync_dir(entry.path());
            else if (entry.is_regular_file())
                fsync_path(entry.path());
        }
        fsync_path(dir_path);
    }

    static void put(const std::filesystem::path& path, const std::string& data) {
        std::ofstream out(path, std::ios::binary);
        DG_HOST_ASSERT(out.write(data.data(), data.size()));
        out.close();

        // NOTES: fsync to ensure the data is visible to other processes (e.g., HGCC)
        // on distributed filesystems, where `close()` alone does not guarantee persistence
        fsync_path(path);
    }

    // Runtime::compile_key must describe every input read by generate_impl. Cache only
    // the loaded kernel: tensor addresses, launch arguments and streams remain per-call.
    // Compiler instances, their flags and each runtime's include hash are process-stable.
    template <typename Runtime, typename Args>
    std::shared_ptr<KernelRuntime> build_cached(const std::string& name, const Args& args) const {
        if (get_env<int>("DG_JIT_DEBUG") or get_env<int>("DG_JIT_DISABLE_SHORTCUT_CACHE"))
            return build(name, Runtime::generate(args));

        using Key = std::tuple<const Compiler*, std::string, decltype(Runtime::compile_key(args))>;
        // Each calling thread owns its lookup table; hits need no shared-map mutation.
        // The underlying runtime cache already retains every loaded kernel for its lifetime.
        static thread_local std::map<Key, std::shared_ptr<KernelRuntime>> cache;
        const auto key = std::make_tuple(this, name, Runtime::compile_key(args));
        if (const auto it = cache.find(key); it != cache.end())
            return it->second;

        const auto runtime = build(name, Runtime::generate(args));
        cache.emplace(key, runtime);
        return runtime;
    }

    static std::string bf16_gemm_rs_mma_reuse_flag(const std::string& name) {
        return get_ppu_arch() == AC_PPU0015 && name == "ppu0015_bf16_gemm_rs" ? "-ppu-pref-mma-reuse=true" : "";
    }

    static bool is_fp4_mqa_wide_dsa(const std::string& name) {
        return name == "ppu0015_attention_mqa_logits_fp4_dsa";
    }

    static bool is_mega_moe_staged_kernel(const std::string& name) {
        return name == "mega_moe_staged_l1" || name == "mega_moe_staged_l2" ||
               name == "mega_moe_staged_reduce" || name == "mega_moe_staged_reduce_shared";
    }

    std::shared_ptr<KernelRuntime> build(const std::string& name, const std::string& code) const {
        auto kernel_signature = fmt::format("{}$${}$${}$${}", name, signature, flags, code);
        // Include the applied fused BF16 policy so older cubins cannot bypass it.
        if (const auto option = bf16_gemm_rs_mma_reuse_flag(name); !option.empty())
            kernel_signature += "$$" + option;
        if (is_mega_moe_staged_kernel(name))
            kernel_signature += "$$mega_moe_staged_v1";
        const auto dir_path = cache_dir_path / "cache" / fmt::format("kernel.{}.{}", name, get_hex_digest(kernel_signature));

        // Hit the runtime cache
        if (const auto runtime = kernel_runtime_cache->get(dir_path); runtime != nullptr)
            return runtime;

        // Compile into a temporary directory, then atomically rename the whole directory
        // NOTES: renaming a directory is atomic on both local and distributed filesystems,
        // avoiding the stale inode issue that occurs when renaming individual files
        const auto tmp_dir_path = make_tmp_dir() / get_uuid();
        make_dirs(tmp_dir_path);

        // Compile into a temporary HGBIN
        const auto tmp_hgbin_path = tmp_dir_path / "kernel.hgbin";
        compile(code, tmp_dir_path, tmp_hgbin_path, name);

        // Disassemble if needed
        if (get_env<int>("DG_JIT_DUMP_ASM") or get_env<int>("DG_JIT_DUMP_SASS")) {
            const auto tmp_sass_path = tmp_dir_path / "kernel.sass";
            disassemble(tmp_hgbin_path, tmp_sass_path);
        }

        // Fsync before rename to ensure visibility on distributed filesystems
        fsync_dir(tmp_dir_path);

        // Atomically rename the temporary directory to the final cache path
        // NOTES: if another rank already created dir_path, rename will fail — that's fine
        make_dirs(dir_path.parent_path());
        std::error_code error_code;
        std::filesystem::rename(tmp_dir_path, dir_path, error_code);
        if (error_code) {
            // Another rank beat us, then clean up our dir and use the existing one
            // NOTES: avoid `std::filesystem::remove_all` here — it can segfault on
            // distributed filesystems, when concurrent processes operate
            // on the same parent directory, causing stale directory entries
            safe_remove_all(tmp_dir_path);
        }

        // Put into the runtime cache
        const auto runtime = kernel_runtime_cache->get(dir_path);
        DG_HOST_ASSERT(runtime != nullptr);
        return runtime;
    }

    static void disassemble(const std::filesystem::path& hgbin_path, const std::filesystem::path& sass_path) {
        const auto command = fmt::format("{} --dump-isa {} > {}", hgobjdump_path.c_str(), hgbin_path.c_str(), sass_path.c_str());
        if (get_env("DG_JIT_DEBUG", 0) or get_env("DG_JIT_PRINT_COMPILER_COMMAND", 0))
            printf("Running hgobjdump command: %s\n", command.c_str());
        const auto [return_code, output] = call_external_command(command);
        if (return_code != 0) {
            printf("hgobjdump failed: %s\n", output.c_str());
            DG_HOST_ASSERT(false and "hgobjdump failed");
        }
    }

    virtual void compile(const std::string &code, const std::filesystem::path& dir_path, const std::filesystem::path &hgbin_path, const std::string& name) const = 0;
};

DG_DECLARE_STATIC_VAR_IN_CLASS(Compiler, library_root_path);
DG_DECLARE_STATIC_VAR_IN_CLASS(Compiler, library_include_path);
DG_DECLARE_STATIC_VAR_IN_CLASS(Compiler, sdk_home);
DG_DECLARE_STATIC_VAR_IN_CLASS(Compiler, hgobjdump_path);

class HGCCCompiler final: public Compiler {
    std::filesystem::path hgcc_path;

    // Compiler drivers report either a release or a version number.
    std::string get_hgcc_version() const {
        DG_HOST_ASSERT(std::filesystem::exists(hgcc_path) and "hgcc compiler not found");

        // Call the version command
        const auto command = std::string(hgcc_path) + " --version";
        const auto [return_code, output] = call_external_command(command);
        DG_HOST_ASSERT(return_code == 0 and "Failed to query hgcc --version");

        std::smatch match;
        if (std::regex_search(output, match, std::regex(R"((?:release|version)\s+(\d+\.\d+(?:\.\d+)?))", std::regex::icase)))
            return match[1].str();
        return "unknown";
    }

public:
    HGCCCompiler() {
        // Locate the offline compiler binary
        hgcc_path = sdk_home / "bin" / "hgcc";
        if (const auto env_hgcc_path = get_env<std::string>("DG_JIT_HGCC_COMPILER"); not env_hgcc_path.empty())
            hgcc_path = env_hgcc_path;
        else if (const auto env_hgcc_path = get_env<std::string>("DG_HGCC_COMPILER"); not env_hgcc_path.empty())
            hgcc_path = env_hgcc_path;
        signature = fmt::format("HGCC{}", get_hgcc_version());

        flags += " -DUSE_HGGC -DUSE_CLANG -DUSE_ACWRAPPER";

        if (get_env("DG_JIT_DEBUG", 0) or get_env("DG_JIT_PTXAS_VERBOSE", 0) or get_env("DG_JIT_PTXAS_CHECK", 0))
            flags += " --resource-usage -Xllvm -ppu-warn-lmem-usage";

        // --- Architecture ---
        const auto arch = get_ppu_arch();
        if (arch == AC_PPU0015) {
            flags += " -arch=ppu_15 -dopt 3";
        } else if (arch == AC_PPU0010) {
            flags += " -arch=ppu_10";
        } else {
            DG_HOST_UNREACHABLE("Unknown PPU architecture");
        }

        // --- Optimization & host compiler flags ---
        flags += " -O3 --compiler-options=-fPIC,-Wno-deprecated-declarations,-Wno-abi";
        flags += " -ftemplate-depth=8192 --expt-relaxed-constexpr --expt-extended-lambda";

        flags += " -x hg";
    }

    void compile(const std::string &code, const std::filesystem::path& dir_path, const std::filesystem::path &hgbin_path, const std::string& name) const override {
        // Write the code into the cache directory
        const auto code_path = dir_path / "kernel.cu";
        put(code_path, code);

        // Per-kernel scheduling options.
        std::string per_kernel_flags;
        if (get_ppu_arch() == AC_PPU0015) {
            per_kernel_flags = " -Xllvm -ppu-patch-fence-ppu=false -Xllvm -wno-loop-miss-transform"
                               " -Xllvm -ppu-cg-to-kp1=true -Xllvm -ppu-fix-uninit=true";
            const bool is_blockwise_scatter = name.find("fp8_blockwise_mega_moe_scatter") != std::string::npos;
            const bool use_warp_interleaving =
                (name.find("fp8_grouped_deep_gemm") != std::string::npos) ||
                (name.find("fp8_deep_gemm") != std::string::npos) ||
                (name == "ppu0015_fp8_blockwise_gemm_rs") ||
                (name.find("fp8_blockwise_mega_moe_dispatch_gemm1") != std::string::npos) ||
                is_blockwise_scatter ||
                (name.find("mqa_logits") != std::string::npos &&
                 name.find("paged") == std::string::npos);
            if (!use_warp_interleaving) {
                per_kernel_flags += " -Xllvm -ppu-simt-branch=false";
                const bool is_bf16_cute_free = name.find("bf16_deep_gemm_cute_free") != std::string::npos;
                if (is_bf16_cute_free) {
                    per_kernel_flags += " -Xllvm -ppu-pref-mma-reuse=true";
                } else if (const auto option = bf16_gemm_rs_mma_reuse_flag(name); !option.empty()) {
                    per_kernel_flags += " -Xllvm " + option;
                }
            } else {
                const bool is_wide_dsa = is_fp4_mqa_wide_dsa(name);
                per_kernel_flags += " -Xllvm -ppu-blksync-nb-schedule-boundary=true"
                                    " -Xllvm -ppu-simt-branch=false";
                if (!is_wide_dsa)
                    per_kernel_flags += " -Xllvm -ppu-adjust-tsm-valu-war=13";
                if (!is_blockwise_scatter)
                    per_kernel_flags += " -Xllvm -ppu-reassign-subregs=true";
                per_kernel_flags += " -Xllvm -ppu-pref-fma-reuse=true";
                // Re-enable for FP4 prefill once the SDK fixes the MMA reuse crash.
                if (name != "ppu0015_attention_mqa_logits_fp4" && !is_wide_dsa)
                    per_kernel_flags += " -Xllvm -ppu-pref-mma-reuse=true";
            }
            if (name == "ppu0015_attention_mqa_logits_fp4" || name == "ppu0015_attention_sparse_mqa_logits_fp4" ||
                name == "ppu0015_attention_paged_mqa_logits_fp4_grouped") {
                per_kernel_flags += " -Xllvm -ppu-force-vregrr=true";
            }
            if (name.find("w4a16") != std::string::npos || name.find("w4a8_nvfp4") != std::string::npos) {
                per_kernel_flags += " -Xllvm -sort-copy-before-coalesce";
            }
        } else if (get_ppu_arch() == AC_PPU0010) {
            if (name.rfind("ppu0010_megamoe_int8_", 0) == 0 or name == "ppu0010_bf16_mega_gate")
                per_kernel_flags += " -Xllvm -ppu-simt-branch=false";
        }
        if (name.rfind("ppu0015_mega_hc_", 0) == 0) {
            // Keep the cooperative launch scheduling flags for Decode. Prefill
            // uses the SDK scheduler for the independent Norm and GEMM streams.
            if (name != "ppu0015_mega_hc_decode") per_kernel_flags.clear();
            per_kernel_flags += " --fmad=false --prec-div=false --prec-sqrt=false"
                                " -Xllvm -ppu-pref-mma-reuse=true -Xllvm -ppu-blksync-schedule-boundary=false"
                                " -Xllvm -ppu-enable-rewrite-partial-reg-uses=true"
                                " -Xllvm -enable-threadIdx-x-div32-always-uniform=true -Xllvm -disable-expensive-opts=true";
        }
        if (name == "ppu0015_mega_mhc_single")
            per_kernel_flags += " -Xllvm -ppu-reassign-subregs=true"
                                " -Xllvm -ppu-pref-fma-reuse=true"
                                " -Xllvm -ppu-pref-mma-reuse=true";
        if (name == "mega_moe_staged_l1" || name == "mega_moe_staged_l2") {
            per_kernel_flags += " -Xllvm -ppu-blksync-nb-schedule-boundary=true"
                                " -Xllvm -ppu-reassign-subregs=true"
                                " -Xllvm -ppu-pref-fma-reuse=true"
                                " -Xllvm -ppu-pref-mma-reuse=true"
                                " -Xllvm -sort-copy-before-coalesce"
                                " -Xllvm -ppu-max-vreg-count=256"
                                " -Xllvm -ppu-force-warpage=true"
                                " -Xllvm -ppu-force-vregrr=true"
                                " --use_fast_math";
        } else if (name == "mega_moe_staged_reduce" || name == "mega_moe_staged_reduce_shared") {
            per_kernel_flags += " -Xllvm -ppu-blksync-nb-schedule-boundary=true"
                                " -Xllvm -ppu-reassign-subregs=true"
                                " -Xllvm -ppu-pref-fma-reuse=true"
                                " -Xllvm -ppu-pref-mma-reuse=true"
                                " -Xllvm -sort-copy-before-coalesce"
                                " -Xllvm -ppu-max-vreg-count=256"
                                " --use_fast_math";
        }
        // Include paths for actlize and DeepGEMM headers
        std::string include_flags;
        for (const auto& path: actlize_include_paths())
            include_flags += fmt::format(" -I{}", path);

        // Compile
        // Avoid cwd files shadowing C++ standard library headers
        const auto compile_dir = make_tmp_dir();
        const auto command = fmt::format("cd {} && {} {} -hgbin -o {} {}{}{}",
            compile_dir.c_str(), hgcc_path.c_str(), code_path.c_str(), hgbin_path.c_str(),
            include_flags, flags, per_kernel_flags);
        if (get_env("DG_JIT_DEBUG", 0) or get_env("DG_JIT_PRINT_COMPILER_COMMAND", 0))
            printf("Running HGCC command: %s\n", command.c_str());
        const auto [return_code, output] = call_external_command(command);
        if (return_code != 0) {
            printf("HGCC compilation failed: %s\n", output.c_str());
            DG_HOST_ASSERT(false and "HGCC compilation failed");
        }

        // Check local memory usage
        if (get_env("DG_JIT_PTXAS_CHECK", 0))
            DG_HOST_ASSERT(not std::regex_search(output, std::regex(R"(Local memory (?:is )?used)")));

        // Print PTXAS log
        if (get_env("DG_JIT_DEBUG", 0) or get_env("DG_JIT_PTXAS_VERBOSE", 0))
            printf("%s", output.c_str());
    }
};

class HGRTCCompiler final: public Compiler {
public:
    class RtcOptions {
        public:
        RtcOptions() = delete;
        RtcOptions(acArch_t arch, const std::string& name = "") {
            opts = {
            "--device-as-default-execution-space",
            "-DHGGC_COMPILER_WRAPPER_MODE",
            // "-U__linux__",
            "-DUSE_HGGC",
            };
            auto opts_insert = [this](const std::vector<std::string> & vb) {
                opts.insert(opts.end(), vb.begin(), vb.end());
            };
            auto includes_insert = [this](const std::vector<std::string> & paths) {
            for (auto & path: paths) {
                opts.emplace_back("--include-path=" + path);
            }
            };
            includes_insert(Compiler::sdk_include_paths());
            // Include paths for actlize and DeepGEMM headers
            includes_insert(Compiler::actlize_include_paths());
            opts_insert({
                "-DNDEBUG",
                "-DUSE_CLANG",
                "-no-cache",
                "--diag-suppress=39,174,177,940",
                // "--ptxas-options=--register-usage-level=10", // not supported
            });

#ifdef DG_HGGC_SUPPORT_PCH
            if (!get_env<int>("DG_JIT_DISABLE_PCH", 0)) {
                opts_insert({"-pch"});
            }
#endif

            if (arch == AC_PPU0010) {
                opts_insert({
                    "--ppu-arch=ppu001",
                });
                if (name.find("ppu0010_megamoe_int8_") == 0 or name == "ppu0010_bf16_mega_gate")
                    opts_insert({"--ppu-tuning-options=-ppu-simt-branch=false"});
            } else if (arch == AC_PPU0015) {
                opts_insert({
                    "--ppu-arch=ppu0015",
                });
            } else {
                DG_HOST_UNREACHABLE("Unknown PPU architecture");
            }
            if (get_ppu_arch() == AC_PPU0015) {
                opts_insert({
                    "--ppu-tuning-options=-ppu-patch-fence-ppu=false",
                    "--ppu-tuning-options=-wno-loop-miss-transform",
                    "--ppu-tuning-options=-ppu-cg-to-kp1=true",
                    "--ppu-tuning-options=-ppu-fix-uninit=true",
                });

                const bool is_blockwise_scatter = name.find("fp8_blockwise_mega_moe_scatter") != std::string::npos;
                const bool use_warp_interleaving =
                    (name.find("fp8_grouped_deep_gemm") != std::string::npos) ||
                    (name.find("fp8_deep_gemm") != std::string::npos) ||
                    (name == "ppu0015_fp8_blockwise_gemm_rs") ||
                    (name.find("fp8_blockwise_mega_moe_dispatch_gemm1") != std::string::npos) ||
                    is_blockwise_scatter ||
                    (name.find("mqa_logits") != std::string::npos &&
                     name.find("paged") == std::string::npos);
                if (!use_warp_interleaving) {
                    opts_insert({
                        "--ppu-tuning-options=-ppu-simt-branch=false",
                    });
                    if (const auto option = bf16_gemm_rs_mma_reuse_flag(name); !option.empty())
                        opts_insert({"--ppu-tuning-options=" + option});
                } else {
                    const bool is_wide_dsa = is_fp4_mqa_wide_dsa(name);
                    opts_insert({
                        "--ppu-tuning-options=-ppu-blksync-nb-schedule-boundary=true",
                        "--ppu-tuning-options=-ppu-simt-branch=false",
                    });
                    if (!is_wide_dsa)
                        opts_insert({"--ppu-tuning-options=-ppu-adjust-tsm-valu-war=13"});
                    if (!is_blockwise_scatter)
                        opts_insert({"--ppu-tuning-options=-ppu-reassign-subregs=true"});
                    opts_insert({"--ppu-tuning-options=-ppu-pref-fma-reuse=true"});
                    // Re-enable for FP4 prefill once the SDK fixes the MMA reuse crash.
                    if (name != "ppu0015_attention_mqa_logits_fp4" && !is_wide_dsa)
                        opts_insert({"--ppu-tuning-options=-ppu-pref-mma-reuse=true"});
                }
                if (name == "ppu0015_attention_mqa_logits_fp4") {
                    opts_insert({"--ppu-tuning-options=-ppu-force-vregrr=true"});
                }
                if (name.find("w4a16") != std::string::npos || name.find("w4a8_nvfp4") != std::string::npos) {
                    opts_insert({
                        "--ppu-tuning-options=-sort-copy-before-coalesce",
                    });
                }
                if (name == "mega_moe_staged_l1" || name == "mega_moe_staged_l2") {
                    opts_insert({
                        "--ppu-tuning-options=-ppu-blksync-nb-schedule-boundary=true",
                        "--ppu-tuning-options=-ppu-reassign-subregs=true",
                        "--ppu-tuning-options=-ppu-pref-fma-reuse=true",
                        "--ppu-tuning-options=-ppu-pref-mma-reuse=true",
                        "--ppu-tuning-options=-sort-copy-before-coalesce",
                        "--ppu-tuning-options=-ppu-max-vreg-count=256",
                        "--ppu-tuning-options=-ppu-force-warpage=true",
                        "--ppu-tuning-options=-ppu-force-vregrr=true",
                        "--use_fast_math",
                    });
                } else if (name == "mega_moe_staged_reduce" ||
                           name == "mega_moe_staged_reduce_shared") {
                    opts_insert({
                        "--ppu-tuning-options=-ppu-blksync-nb-schedule-boundary=true",
                        "--ppu-tuning-options=-ppu-reassign-subregs=true",
                        "--ppu-tuning-options=-ppu-pref-fma-reuse=true",
                        "--ppu-tuning-options=-ppu-pref-mma-reuse=true",
                        "--ppu-tuning-options=-sort-copy-before-coalesce",
                        "--ppu-tuning-options=-ppu-max-vreg-count=256",
                        "--use_fast_math",
                    });
                }
            }
            if (get_env<int>("DG_JIT_DEBUG", 0) || get_env<int>("DG_JIT_PTXAS_VERBOSE", 0) || get_env<int>("DG_JIT_PTXAS_CHECK", 0)) {
                opts_insert({"--ptxas-options=--verbose,--warn-on-local-memory-usage"});
            }
            if (get_env<int>("DG_JIT_WITH_LINEINFO", 0)) {
                opts_insert({"--generate-line-info"});
            }
            std::string standard = "--std=c++17";
            opts.emplace_back(standard);

            opts_char.resize(opts.size());
            std::transform(opts.begin(), opts.end(), opts_char.begin(), [](const std::string& s) { return s.c_str(); });
        }

        size_t size() {
            return opts_char.size();
        }

        const char* const* data() {
            return opts_char.data();
        }
        private:
        std::vector<std::string> opts;
        std::vector<const char*> opts_char;
    };

    HGRTCCompiler() {
        // Override the compiler signature
        int major, minor;
        DG_HGRTC_CHECK(hgrtcVersion(&major, &minor));
        signature = fmt::format("RTC{}.{}", major, minor);
    }

    void compile(const std::string &code, const std::filesystem::path& dir_path, const std::filesystem::path &hgbin_path, const std::string& name) const override {
        // Write the code into the cache directory
        const auto code_path = dir_path / "kernel.cu";
        put(code_path, code);
        acArch_t arch = get_ppu_arch();
        RtcOptions opts(arch, name);
        // Print HGRTC compile options
        if (get_env<int>("DG_JIT_DEBUG", 0)) {
            printf("HGRTC compile options (%zu):\n", opts.size());
            for (size_t i = 0; i < opts.size(); ++i) {
                printf("  [%zu] %s\n", i, opts.data()[i]);
            }
        }
        // Create HGRTC program and compile
        hgrtcProgram program;
        DG_HGRTC_CHECK(hgrtcCreateProgram(&program, code.c_str(), "kernel.cu", 0, nullptr, nullptr));
        const auto compile_result = hgrtcCompileProgram(program, opts.size(), opts.data());

        // Get and print compiler log
        size_t log_size;
        DG_HGRTC_CHECK(hgrtcGetProgramLogSize(program, &log_size));
        if (get_env<int>("DG_JIT_DEBUG", 0) or compile_result != HGRTC_SUCCESS) {
            if (compile_result != HGRTC_SUCCESS)
                DG_HOST_ASSERT(log_size > 1);
            if (log_size > 1) {
                std::string compilation_log(log_size, '\0');
                DG_HGRTC_CHECK(hgrtcGetProgramLog(program, compilation_log.data()));
                printf("HGGCRTC log: %s\n", compilation_log.c_str());
            }
        }

        // Get HGBIN size and data
        size_t hgbin_size;
        DG_HGRTC_CHECK(hgrtcGetHGBINSize(program, &hgbin_size));
        std::string hgbin_data(hgbin_size, '\0');
        DG_HGRTC_CHECK(hgrtcGetHGBIN(program, hgbin_data.data()));

        // Write into the file system
        put(hgbin_path, hgbin_data);
        // Cleanup
        DG_HGRTC_CHECK(hgrtcDestroyProgram(&program));
    }
};

static auto compiler = LazyInit<Compiler>([]() -> std::shared_ptr<Compiler> {
    if (get_env<int>("DG_JIT_USE_HGRTC", 0)) {
        return std::make_shared<HGRTCCompiler>();
    } else {
        return std::make_shared<HGCCCompiler>();
    }
});

} // namespace deep_gemm
