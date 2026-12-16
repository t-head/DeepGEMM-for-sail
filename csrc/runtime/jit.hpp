#pragma once

#include <atomic>
#include <filesystem>
#include <mutex>
#include <deep_jit/backend/ppu/backend.hpp>

#ifndef DG_ACTLIZE_REV
#define DG_ACTLIZE_REV unknown
#endif
#define DG_ACTLIZE_STRING(revision) DJ_STRINGIFY(revision)

namespace deep_gemm {

using Jit = deep_jit::Runtime<deep_jit::PPU>;
using CompiledKernel = std::shared_ptr<Jit::Kernel>;
using JitContext = deep_jit::ppu::ContextKey;
using LazyJit = deep_jit::LazyInit<Jit, JitContext>;
inline LazyJit jit(nullptr);

inline void init_jit(const std::string& library_root_path, std::filesystem::path sdk = {}) {
    const auto root = std::filesystem::absolute(library_root_path);
    const auto include = root / "include";
    const auto config = deep_jit::Config(root, "DG", "actlize-" DG_ACTLIZE_STRING(DG_ACTLIZE_REV),
        {include / "actlize_v1.0.0", include}, {"deep_gemm/"});

    // Resolve relative paths before lazy initialization, without changing the process environment.
    if (!sdk.empty()) sdk = std::filesystem::absolute(sdk);
    jit = LazyJit([config, sdk] {
        if (!sdk.empty()) return std::make_shared<Jit>(config, sdk);
        return std::make_shared<Jit>(config);
    }, deep_jit::ppu::current_context_key);
}

// The submitter may need to reacquire the GIL after a cold compilation.
// Never wait for its mutex with the GIL held. Keep the uncontended path cheap.
inline std::unique_lock<std::mutex> lock_for_submission(std::mutex& mutex) {
    std::unique_lock lock(mutex, std::try_to_lock);
    if (!lock) {
        [[maybe_unused]] deep_jit::GilScopedRelease release;
        lock.lock();
    }
    return lock;
}

#undef DG_ACTLIZE_STRING

inline std::atomic<int> compile_mode{0};
inline void set_compile_mode(int mode) { compile_mode.store(mode); }
inline int get_compile_mode() { return compile_mode.load(); }

inline bool is_compile_only() {
    const char* warm = std::getenv("HGGC_WARM_UP");
    return get_compile_mode() == 1 || (warm && *warm) || jit->is_precompiling();
}

using deep_jit::ppu::driver::lazy_hgFuncGetAttribute;
using deep_jit::ppu::driver::lazy_hgFuncSetAttribute;
#if HGGC_VERSION >= 12010
using deep_jit::ppu::driver::lazy_hgTensorMapEncodeTiled;
#endif

// Preserve Sail's generate / generate_impl API. DeepJIT hashes the includes.
template <typename Derived>
struct LaunchRuntime {
    template <typename Args>
    static std::string generate(const Args& args) {
        return Derived::generate_impl(args);
    }
};

struct LaunchArgs {
    dim3 grid_dim, block_dim;
    int smem_size;

    Jit::LaunchOptions options(std::optional<hggcStream_t> stream = {}) const {
        return {grid_dim, block_dim, smem_size, stream};
    }
};

}  // namespace deep_gemm
