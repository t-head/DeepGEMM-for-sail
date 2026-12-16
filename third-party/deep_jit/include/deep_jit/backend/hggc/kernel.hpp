#pragma once

#include <array>
#include <chrono>
#include <deep_jit/utils/executor.hpp>
#include <deep_jit/utils/filesystem.hpp>
#include <deep_jit/backend/hggc/options.hpp>
#include <deep_jit/backend/hggc/stable_torch_utils.h>
#include <deep_jit/utils/no_ref_ptr.hpp>

namespace deep_jit::hggc {

struct Kernel {
#if HGGCRT_VERSION >= 12080 && defined(DJ_JIT_USE_RUNTIME_API)
    hggcLibrary_t library = nullptr;
    hggcKernel_t runtime_kernel = nullptr;
#endif
    HGmodule owner = nullptr;
    ~Kernel() {
#if HGGCRT_VERSION >= 12080 && defined(DJ_JIT_USE_RUNTIME_API)
        if (library) hggcLibraryUnload(library);
#endif
        if (owner) driver::lazy_hgModuleUnload(owner);
    }
    HGfunction kernel = nullptr;
    Kernel() = default;
    Kernel(const Kernel&) = delete;
    Kernel& operator=(const Kernel&) = delete;

    static std::shared_ptr<Kernel> load(const std::filesystem::path& dir, const deep_jit::Env& env) {
        auto start = std::chrono::steady_clock::now();
        auto result = std::make_shared<Kernel>();
        auto symbol = run_in_iothread([dir] { return deep_jit::read(dir / "entry"); });
#if HGGCRT_VERSION >= 12080 && defined(DJ_JIT_USE_RUNTIME_API)
        const auto status = hggcLibraryLoadFromFile(&result->library, (dir / "kernel.hgbin").c_str(),
                                                    nullptr, nullptr, 0, nullptr, nullptr, 0);
        if (status == hggcSuccess) {
            DJ_HOST_ASSERT(hggcLibraryGetKernel(&result->runtime_kernel, result->library, symbol.c_str()) == hggcSuccess,
                           "PPU kernel lookup failed: {}", symbol);
            DJ_HG(driver::lazy_hgKernelGetFunction(&result->kernel, result->runtime_kernel));
        } else {
            // SDK 2.2 exports the library API but returns hggcErrorNotImplemented.
            DJ_HOST_ASSERT(status == hggcErrorNotImplemented || status == hggcErrorNotSupported,
                           "PPU library load failed: {}", hggcGetErrorString(status));
            hggcGetLastError();
        }
#endif
        if (!result->kernel) {
            DJ_HG(driver::lazy_hgModuleLoad(&result->owner, (dir / "kernel.hgbin").c_str()));
            DJ_HG(driver::lazy_hgModuleGetFunction(&result->kernel, result->owner, symbol.c_str()));
        }
        if (env.get<bool>("JIT_PRINT_LOAD_TIME", false) || env.get<bool>("JIT_DEBUG", false)) {
            std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
            std::fprintf(stderr, "Load time (%s): %.2f ms\n", dir.c_str(), elapsed.count());
        }
        return result;
    }

    // SDKs with the library API may still load through the module fallback.
    // Use the handle that was actually loaded for both queries and launches.
    void set_shared_memory(int bytes) const {
        if (!bytes) return;
#if HGGCRT_VERSION >= 12080 && defined(DJ_JIT_USE_RUNTIME_API)
        if (runtime_kernel) {
            const auto status = hggcFuncSetAttribute(
                runtime_kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes);
            DJ_HOST_ASSERT(status == hggcSuccess, "hggcFuncSetAttribute: {}", hggcGetErrorString(status));
            return;
        }
#endif
        DJ_HG(driver::lazy_hgFuncSetAttribute(kernel, HG_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes));
    }

    struct Resources {
        int registers, local_bytes, shared_bytes;
    };

    Resources resources() const {
#if HGGCRT_VERSION >= 12080 && defined(DJ_JIT_USE_RUNTIME_API)
        if (runtime_kernel) {
            hggcFuncAttributes attr{};
            const auto status = hggcFuncGetAttributes(&attr, runtime_kernel);
            DJ_HOST_ASSERT(status == hggcSuccess, "hggcFuncGetAttributes: {}", hggcGetErrorString(status));
            return {attr.numRegs, static_cast<int>(attr.localSizeBytes), static_cast<int>(attr.sharedSizeBytes)};
        }
#endif
        Resources result{};
        DJ_HG(driver::lazy_hgFuncGetAttribute(&result.registers, HG_FUNC_ATTRIBUTE_NUM_REGS, kernel));
        DJ_HG(driver::lazy_hgFuncGetAttribute(&result.local_bytes, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel));
        DJ_HG(driver::lazy_hgFuncGetAttribute(&result.shared_bytes, HG_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, kernel));
        return result;
    }

    HGlaunchConfig config_for(const LaunchOptions& l) const {
        DJ_HOST_ASSERT(l.grid_dim && l.block_dim && l.grid_dim->x && l.grid_dim->y && l.grid_dim->z &&
                       l.block_dim->x && l.block_dim->y && l.block_dim->z && l.num_smem_bytes.value_or(0) >= 0,
                       "invalid PPU launch geometry");
        set_shared_memory(l.num_smem_bytes.value_or(0));
        HGlaunchConfig c{};
        c.gridDimX = l.grid_dim->x;
        c.gridDimY = l.grid_dim->y;
        c.gridDimZ = l.grid_dim->z;
        c.blockDimX = l.block_dim->x;
        c.blockDimY = l.block_dim->y;
        c.blockDimZ = l.block_dim->z;
        c.sharedMemBytes = l.num_smem_bytes.value_or(0);
        c.hStream = l.stream ? *l.stream : current_stream();
        return c;
    }

    static int occupancy(HGfunction kernel, int threads, int shared_bytes) {
        int blocks = 0;
        DJ_HG(driver::lazy_hgOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, shared_bytes));
        return blocks;
    }

    int max_active_blocks(int threads, int shared_bytes) const {
#if HGGCRT_VERSION >= 12080 && defined(DJ_JIT_USE_RUNTIME_API)
        if (runtime_kernel) {
            int blocks = 0;
            const auto status = hggcOccupancyMaxActiveBlocksPerMultiprocessor(
                &blocks, runtime_kernel, threads, shared_bytes);
            DJ_HOST_ASSERT(status == hggcSuccess, "hggcOccupancyMaxActiveBlocksPerMultiprocessor: {}",
                           hggcGetErrorString(status));
            return blocks;
        }
#endif
        return occupancy(kernel, threads, shared_bytes);
    }

    template <class T>
    static void* address(const T& arg) {
        if constexpr (std::is_base_of_v<NoRefPtr, T>) return arg.ptr;
        else return const_cast<void*>(static_cast<const void*>(&arg));
    }

    template <class... Args>
    void launch(const LaunchOptions& l, const Args&... args) const {
        auto config = config_for(l);
        std::array<void*, sizeof...(Args)> ptrs{address(args)...};
#if HGGCRT_VERSION >= 12080 && defined(DJ_JIT_USE_RUNTIME_API)
        if (runtime_kernel) {
            hggcLaunchConfig_t native{};
            native.gridDim = *l.grid_dim;
            native.blockDim = *l.block_dim;
            native.dynamicSmemBytes = l.num_smem_bytes.value_or(0);
            native.stream = config.hStream;
            hggcLaunchAttribute attributes[2]{};
            native.attrs = attributes;
            if (l.cooperative.value_or(false)) {
                auto& attr = attributes[native.numAttrs++];
                attr.id = hggcLaunchAttributeCooperative;
                attr.val.cooperative = 1;
            }
            if (l.completion_event.value_or(nullptr)) {
                auto& attr = attributes[native.numAttrs++];
                attr.id = hggcLaunchAttributeLaunchCompletionEvent;
                attr.val.launchCompletionEvent.event = *l.completion_event;
            }
            DJ_HOST_ASSERT(hggcLaunchKernelExC(&native, runtime_kernel, ptrs.data()) == hggcSuccess,
                           "PPU runtime launch failed");
            return;
        }
#endif
        HGlaunchAttribute attributes[2]{};
        config.attrs = attributes;
        if (l.cooperative.value_or(false)) {
            auto& attr = attributes[config.numAttrs++];
            attr.id = HG_LAUNCH_ATTRIBUTE_COOPERATIVE;
            attr.value.cooperative = 1;
        }
        if (l.completion_event.value_or(nullptr)) {
            auto& attr = attributes[config.numAttrs++];
            attr.id = HG_LAUNCH_ATTRIBUTE_LAUNCH_COMPLETION_EVENT;
            attr.value.launchCompletionEvent.event = reinterpret_cast<HGevent>(*l.completion_event);
        }
        DJ_HG(driver::lazy_hgLaunchKernelEx(&config, kernel, ptrs.data(), nullptr));
    }
};

}  // namespace deep_jit::hggc
