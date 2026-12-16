#pragma once

#include <deep_jit/backend/ppu/kernel.hpp>
#include <deep_jit/runtime/runtime.hpp>
#include <deep_jit/utils/command.hpp>
#include <deep_jit/utils/executor.hpp>
#include <deep_jit/utils/filesystem.hpp>
#include <deep_jit/utils/json.hpp>
#include <sstream>

namespace deep_jit {
namespace ppu {

// Discover the entry once, while the artifact is still private. A disk hit
// (including a first call inside graph capture) needs no symbol-dump subprocess.
inline std::string entry_name(const std::string& dump) {
    std::istringstream lines(dump);
    std::string line, entry;
    while (std::getline(lines, line)) {
        std::istringstream fields(line);
        std::string address, binding, kind, section, token, symbol;
        if (!(fields >> address >> binding >> kind >> section) ||
            (binding != "g" && binding != "w") || kind != "F") continue;
        while (fields >> token) symbol = token;
        if (section != ".text.kernel." + symbol) continue;
        if (symbol.find("vprintf") != std::string::npos || symbol.find("__instantiate_kernel") != std::string::npos ||
            symbol.find("__internal") != std::string::npos || symbol.find("__assertfail") != std::string::npos) continue;
        DJ_HOST_ASSERT(entry.empty(), "multiple PPU entries: {} and {}", entry, symbol);
        entry = symbol;
    }
    DJ_HOST_ASSERT(!entry.empty(), "no exported PPU entry in {}", dump);
    return entry;
}

inline std::string compile_online(const std::string& source, const CompilerOptions& options) {
    struct Program {
        hgrtcProgram handle{};
        ~Program() { if (handle) hgrtcDestroyProgram(&handle); }
    } program;
    DJ_HGRTC(hgrtcCreateProgram(&program.handle, source.c_str(), "kernel.cu", 0, nullptr, nullptr));
    std::vector<const char*> argv;
    for (const auto& arg : options.argv) argv.push_back(arg.c_str());
    auto status = hgrtcCompileProgram(program.handle, static_cast<int>(argv.size()), argv.data());
    if (status != HGRTC_SUCCESS || options.verbose || options.check_local) {
        size_t bytes = 0;
        DJ_HGRTC(hgrtcGetProgramLogSize(program.handle, &bytes));
        std::string log(bytes, '\0');
        if (bytes) DJ_HGRTC(hgrtcGetProgramLog(program.handle, log.data()));
        DJ_HOST_ASSERT(status == HGRTC_SUCCESS, "HGRTC {}: {}\n{}", options.tag, hgrtcGetErrorString(status), log);
        if (options.verbose) std::fputs(log.c_str(), stderr);
        if (options.check_local)
            DJ_HOST_ASSERT(log.find("Local memory used") == std::string::npos &&
                           log.find("Local memory is used") == std::string::npos, "{}", log);
    }
    size_t bytes = 0;
    DJ_HGRTC(hgrtcGetHGBINSize(program.handle, &bytes));
    DJ_HOST_ASSERT(bytes, "HGRTC produced an empty binary for {}", options.tag);
    std::string image(bytes, '\0');
    DJ_HGRTC(hgrtcGetHGBIN(program.handle, image.data()));
    return image;
}

} // namespace ppu

struct PPU {
    using Device = ppu::Device;
    using Kernel = ppu::Kernel;
    using CompilerOptions = ppu::CompilerOptions;
    using LaunchOptions = ppu::LaunchOptions;

    struct Toolchain {
        std::string compiler, version, rtc;
        std::string get_hash() const {
            return deep_jit::hash::FNV1a().update(compiler).update(version).update(rtc).get_hex_digest();
        }
    } compiler_info;

    std::string objdump;

    explicit PPU(const Env& env, const std::filesystem::path& sdk = ppu::sdk_root()) {
        auto path = env.get<std::string>("JIT_HGCC_COMPILER", env.get<std::string>("HGCC_COMPILER", ""));
        if (path.empty()) path = (sdk / "bin/hgcc").string();
        DJ_HOST_ASSERT(deep_jit::is_executable(path), "HGCC is not executable: {}", path);
        compiler_info.compiler = std::filesystem::absolute(path).string();
        compiler_info.version = deep_jit::call_external_command(shell_quote(compiler_info.compiler) + " --version");
        int major, minor;
        DJ_HGRTC(hgrtcVersion(&major, &minor));
        compiler_info.rtc = std::format("{}.{}", major, minor);
        objdump = deep_jit::is_executable(sdk / "bin/hgobjdump") ? (sdk / "bin/hgobjdump").string() : "hgobjdump";
    }

    void compile(const std::string& source, const std::filesystem::path& dir, const deep_jit::Env& env,
                 const deep_jit::Config& config, CompilerOptions options) const {
        for (const auto& path : config.include_dirs)
            options.argv.emplace_back((options.rtc ? "--include-path=" : "-I") + path.string());
        const bool trace = env.get<bool>("JIT_PRINT_COMPILER_COMMAND", false) || env.get<bool>("JIT_DEBUG", false);
        const auto binary = dir / "kernel.hgbin";
        // A timed-out worker may outlive the compiler call and its arguments.
        run_in_iothread([dir, source] { write_file_sync(dir / "kernel.cu", source); });
        std::string flags;
        for (const auto& arg : options.argv) flags += " " + shell_quote(arg);
        if (options.rtc) {
            if (trace) std::fprintf(stderr, "HGRTC %s%s\n", options.tag.c_str(), flags.c_str());
            run_in_iothread([binary, image = ppu::compile_online(source, options)] {
                write_file_sync(binary, image);
            });
        } else {
            // Run in the private build directory so local files cannot shadow standard headers.
            auto cmd = "cd " + shell_quote(dir.string()) + " && " + shell_quote(compiler_info.compiler) +
                       " kernel.cu -hgbin -o kernel.hgbin" + flags;
            auto log = deep_jit::call_external_command(cmd, trace, std::chrono::minutes(30));
            if (options.verbose) std::fputs(log.c_str(), stderr);
            if (options.check_local)
                DJ_HOST_ASSERT(log.find("Local memory used") == std::string::npos &&
                               log.find("Local memory is used") == std::string::npos, "{}", log);
        }
        const auto tool = shell_quote(objdump);
        const auto image = shell_quote(binary.string());
        auto entry = ppu::entry_name(deep_jit::call_external_command(tool + " --dump-elf-symbols=0 " + image, trace));
        if (env.get<bool>("JIT_DUMP_ASM", false) || env.get<bool>("JIT_DUMP_SASS", false))
            deep_jit::call_external_command(tool + " --dump-isa " + image + " > " + shell_quote((dir / "kernel.sass").string()), trace);
        const deep_jit::json meta = deep_jit::json::object_t{
            {"config", config.to_json()}, {"entry", entry}, {"tag", options.tag}, {"argv", options.argv},
            {"compiler", options.rtc ? "HGRTC" : compiler_info.compiler},
            {"version", options.rtc ? compiler_info.rtc : compiler_info.version}};
        run_in_iothread([dir, entry = std::move(entry), metadata = meta.dump()] {
            write_file_sync(dir / "entry", entry);
            write_file_sync(dir / "meta.json", metadata);
        });
    }

    static std::shared_ptr<Kernel> load(const std::filesystem::path& dir, const deep_jit::Env& env) {
        auto start = std::chrono::steady_clock::now();
        auto result = std::make_shared<Kernel>();
        auto symbol = run_in_iothread([dir] { return deep_jit::read(dir / "entry"); });
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
        const auto status = hggcLibraryLoadFromFile(&result->library, (dir / "kernel.hgbin").c_str(),
                                                    nullptr, nullptr, 0, nullptr, nullptr, 0);
        if (status == hggcSuccess) {
            DJ_HOST_ASSERT(hggcLibraryGetKernel(&result->runtime_kernel, result->library, symbol.c_str()) == hggcSuccess,
                           "PPU kernel lookup failed: {}", symbol);
            DJ_HG(hgKernelGetFunction(&result->kernel, result->runtime_kernel));
        } else {
            // SDK 2.2 exports the library API but returns hggcErrorNotImplemented.
            DJ_HOST_ASSERT(status == hggcErrorNotImplemented || status == hggcErrorNotSupported,
                           "PPU library load failed: {}", hggcGetErrorString(status));
            hggcGetLastError();
        }
#endif
        if (!result->kernel) {
            DJ_HG(hgModuleLoad(&result->owner, (dir / "kernel.hgbin").c_str()));
            DJ_HG(hgModuleGetFunction(&result->kernel, result->owner, symbol.c_str()));
        }
        if (env.get<bool>("JIT_PRINT_LOAD_TIME", false) || env.get<bool>("JIT_DEBUG", false)) {
            std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
            std::fprintf(stderr, "Load time (%s): %.2f ms\n", dir.c_str(), elapsed.count());
        }
        return result;
    }
};

} // namespace deep_jit
