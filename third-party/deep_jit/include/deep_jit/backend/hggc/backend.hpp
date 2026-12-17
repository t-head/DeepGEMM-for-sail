#pragma once

#include <deep_jit/backend/hggc/kernel.hpp>
#include <deep_jit/runtime/runtime.hpp>
#include <deep_jit/utils/command.hpp>
#include <deep_jit/utils/executor.hpp>
#include <deep_jit/utils/filesystem.hpp>
#include <deep_jit/utils/json.hpp>
#include <sstream>

namespace deep_jit {
namespace hggc {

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

inline std::string compile_online(const std::string& source, const CompilerOptions& options,
                                  const std::vector<std::string>& args) {
    struct Program {
        hgrtcProgram handle{};
        ~Program() { if (handle) hgrtcDestroyProgram(&handle); }
    } program;
    DJ_HGRTC(hgrtcCreateProgram(&program.handle, source.c_str(), "kernel.cu", 0, nullptr, nullptr));
    std::vector<const char*> argv;
    for (const auto& arg : args) argv.push_back(arg.c_str());
    auto status = hgrtcCompileProgram(program.handle, static_cast<int>(argv.size()), argv.data());
    if (status != HGRTC_SUCCESS || options.ptxas_verbose.value_or(false) || options.check_no_local_memory.value_or(false)) {
        size_t bytes = 0;
        DJ_HGRTC(hgrtcGetProgramLogSize(program.handle, &bytes));
        std::string log(bytes, '\0');
        if (bytes) DJ_HGRTC(hgrtcGetProgramLog(program.handle, log.data()));
        DJ_HOST_ASSERT(status == HGRTC_SUCCESS, "HGRTC {}: {}\n{}", options.tag, hgrtcGetErrorString(status), log);
        if (options.ptxas_verbose.value_or(false)) std::fputs(log.c_str(), stderr);
        if (options.check_no_local_memory.value_or(false))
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

} // namespace hggc

struct HGGC {
    using Device = hggc::Device;
    using Kernel = hggc::Kernel;
    using CompilerOptions = hggc::CompilerOptions;
    using LaunchOptions = hggc::LaunchOptions;

    struct Toolchain {
        std::string compiler, version, rtc;
        std::string get_hash() const {
            return deep_jit::hash::FNV1a().update(compiler).update(version).update(rtc).get_hex_digest();
        }
    } compiler_info;

    std::string objdump;

    explicit HGGC(const Env& env, const std::filesystem::path& sdk = hggc::sdk_root()) {
        // Standalone runtimes bypass LazyInit and may have no current context.
        // Initialize it once, before loading any compiled module.
        DJ_HOST_ASSERT(hggcFree(nullptr) == hggcSuccess, "cannot initialize PPU context");
        auto path = env.get<std::string>("JIT_HGCC_COMPILER", env.get<std::string>("HGCC_COMPILER", ""));
        if (path.empty()) path = (sdk / "bin/hgcc").string();
        const bool available = deep_jit::is_executable(path);
        DJ_HOST_ASSERT(available || env.get<bool>("JIT_USE_HGRTC", false), "HGCC is not executable: {}", path);
        compiler_info.compiler = std::filesystem::absolute(path).string();
        if (available)
            compiler_info.version = deep_jit::call_external_command(shell_quote(compiler_info.compiler) + " --version");
        int major, minor;
        DJ_HGRTC(hgrtcVersion(&major, &minor));
        compiler_info.rtc = std::format("{}.{}", major, minor);
        objdump = deep_jit::is_executable(sdk / "bin/hgobjdump") ? (sdk / "bin/hgobjdump").string() : "hgobjdump";
    }

    void compile(const std::string& source, const std::filesystem::path& dir, const deep_jit::Env& env,
                 const deep_jit::Config& config, const CompilerOptions& options) const {
        const bool online = options.use_hgrtc.value_or(false);
        auto args = options.get_flags();
        for (const auto& path : config.include_dirs)
            args.emplace_back((online ? "--include-path=" : "-I") + path.string());
        const bool trace = env.get<bool>("JIT_PRINT_COMPILER_COMMAND", false) || env.get<bool>("JIT_DEBUG", false);
        const auto binary = dir / "kernel.hgbin";
        // A timed-out worker may outlive the compiler call and its arguments.
        run_in_iothread([dir, source] { write_file_sync(dir / "kernel.cu", source); });
        std::string flags;
        for (const auto& arg : args) flags += " " + shell_quote(arg);
        if (online) {
            if (trace) std::fprintf(stderr, "HGRTC %s%s\n", options.tag.c_str(), flags.c_str());
            run_in_iothread([binary, image = hggc::compile_online(source, options, args)] {
                write_file_sync(binary, image);
            });
        } else {
            DJ_HOST_ASSERT(!compiler_info.version.empty(), "HGCC is not executable: {}", compiler_info.compiler);
            // Run in the private build directory so local files cannot shadow standard headers.
            auto cmd = "cd " + shell_quote(dir.string()) + " && " + shell_quote(compiler_info.compiler) +
                       " kernel.cu -hgbin -o kernel.hgbin" + flags;
            auto log = deep_jit::call_external_command(cmd, trace, std::chrono::minutes(30));
            if (options.ptxas_verbose.value_or(false)) std::fputs(log.c_str(), stderr);
            if (options.check_no_local_memory.value_or(false))
                DJ_HOST_ASSERT(log.find("Local memory used") == std::string::npos &&
                               log.find("Local memory is used") == std::string::npos, "{}", log);
        }
        const auto tool = shell_quote(objdump);
        const auto image = shell_quote(binary.string());
        auto entry = hggc::entry_name(deep_jit::call_external_command(tool + " --dump-elf-symbols=0 " + image, trace));
        if (env.get<bool>("JIT_DUMP_ASM", false) || env.get<bool>("JIT_DUMP_SASS", false))
            deep_jit::call_external_command(tool + " --dump-isa " + image + " > " + shell_quote((dir / "kernel.sass").string()), trace);
        const deep_jit::json meta = deep_jit::json::object_t{
            {"config", config.to_json()}, {"entry", entry}, {"tag", options.tag}, {"argv", args},
            {"compiler", online ? "HGRTC" : compiler_info.compiler},
            {"version", online ? compiler_info.rtc : compiler_info.version}};
        run_in_iothread([dir, entry = std::move(entry), metadata = meta.dump()] {
            write_file_sync(dir / "entry", entry);
            write_file_sync(dir / "meta.json", metadata);
        });
    }

    static bool is_warming_up() {
        const char* warm = std::getenv("HGGC_WARM_UP");
        return warm && *warm;
    }

    static void validate_artifacts(const std::filesystem::path& dir) {
        for (const char* file : {"kernel.hgbin", "entry"}) {
            const auto path = dir / file;
            DJ_HOST_ASSERT(std::filesystem::is_regular_file(path) && std::filesystem::file_size(path) > 0,
                           "incomplete HGGC cache entry: {}", path.string());
        }
    }

    static std::shared_ptr<Kernel> load(const std::filesystem::path& dir, const deep_jit::Env& env) {
        return Kernel::load(dir, env);
    }
};

} // namespace deep_jit
