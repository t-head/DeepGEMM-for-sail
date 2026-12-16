#pragma once

#include <filesystem>
#include <mutex>
#if defined(DG_JIT_USE_RUNTIME_API) && !defined(DJ_JIT_USE_RUNTIME_API)
#define DJ_JIT_USE_RUNTIME_API
#endif
#include <deep_jit/backend/hggc/backend.hpp>

#ifndef DG_ACTLIZE_REV
#define DG_ACTLIZE_REV unknown
#endif
#define DG_ACTLIZE_STRING(revision) DJ_STRINGIFY(revision)

namespace deep_gemm {

using Jit = deep_jit::Runtime<deep_jit::HGGC>;
using CompiledKernel = std::shared_ptr<Jit::Kernel>;
using JitContext = deep_jit::hggc::ContextKey;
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
    }, deep_jit::hggc::current_context_key);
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

inline void set_compile_mode(int mode) { Jit::set_compile_mode(mode); }
inline int get_compile_mode() { return Jit::get_compile_mode(); }

// Only needed for host-side work that depends on results of a launch.
inline bool is_compile_only() { return jit->is_compile_only(); }

using deep_jit::hggc::driver::lazy_hgFuncGetAttribute;
using deep_jit::hggc::driver::lazy_hgFuncSetAttribute;
#if HGGC_VERSION >= 12010
using deep_jit::hggc::driver::lazy_hgTensorMapEncodeTiled;
#endif

}  // namespace deep_gemm
