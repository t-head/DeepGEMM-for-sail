#pragma once

#include <array>
#include <deep_jit/backend/ppu/options.hpp>
#include <deep_jit/backend/ppu/stable_torch_utils.h>
#include <deep_jit/utils/no_ref_ptr.hpp>

namespace deep_jit::ppu {

struct Kernel {
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
    hggcLibrary_t library = nullptr;
    hggcKernel_t runtime_kernel = nullptr;
#endif
    HGmodule owner = nullptr;
    ~Kernel() {
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
        if (library) hggcLibraryUnload(library);
#endif
        if (owner) hgModuleUnload(owner);
    }
    HGfunction kernel = nullptr;
    Kernel() = default;
    Kernel(const Kernel&) = delete;
    Kernel& operator=(const Kernel&) = delete;

    // SDKs with the library API may still load through the module fallback.
    // Use the handle that was actually loaded for both queries and launches.
    void set_shared_memory(int bytes) const {
        if (!bytes) return;
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
        if (runtime_kernel) {
            const auto status = hggcFuncSetAttribute(
                runtime_kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, bytes);
            DJ_HOST_ASSERT(status == hggcSuccess, "hggcFuncSetAttribute: {}", hggcGetErrorString(status));
            return;
        }
#endif
        DJ_HG(hgFuncSetAttribute(kernel, HG_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes));
    }

    struct Resources {
        int registers, local_bytes, shared_bytes;
    };

    Resources resources() const {
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
        if (runtime_kernel) {
            hggcFuncAttributes attr{};
            const auto status = hggcFuncGetAttributes(&attr, runtime_kernel);
            DJ_HOST_ASSERT(status == hggcSuccess, "hggcFuncGetAttributes: {}", hggcGetErrorString(status));
            return {attr.numRegs, static_cast<int>(attr.localSizeBytes), static_cast<int>(attr.sharedSizeBytes)};
        }
#endif
        Resources result{};
        DJ_HG(hgFuncGetAttribute(&result.registers, HG_FUNC_ATTRIBUTE_NUM_REGS, kernel));
        DJ_HG(hgFuncGetAttribute(&result.local_bytes, HG_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel));
        DJ_HG(hgFuncGetAttribute(&result.shared_bytes, HG_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, kernel));
        return result;
    }

    HGlaunchConfig config_for(const LaunchOptions& l) const {
        DJ_HOST_ASSERT(l.grid_dim.x && l.grid_dim.y && l.grid_dim.z &&
                       l.block_dim.x && l.block_dim.y && l.block_dim.z && l.num_smem_bytes >= 0,
                       "invalid PPU launch geometry");
        set_shared_memory(l.num_smem_bytes);
        HGlaunchConfig c{};
        c.gridDimX = l.grid_dim.x;
        c.gridDimY = l.grid_dim.y;
        c.gridDimZ = l.grid_dim.z;
        c.blockDimX = l.block_dim.x;
        c.blockDimY = l.block_dim.y;
        c.blockDimZ = l.block_dim.z;
        c.sharedMemBytes = l.num_smem_bytes;
        c.hStream = l.stream ? *l.stream : current_stream();
        return c;
    }

    static int occupancy(HGfunction kernel, int threads, int shared_bytes) {
        int blocks = 0;
        DJ_HG(hgOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, shared_bytes));
        return blocks;
    }

    int max_active_blocks(int threads, int shared_bytes) const {
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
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
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
        if (runtime_kernel) {
            hggcLaunchConfig_t native{};
            native.gridDim = l.grid_dim;
            native.blockDim = l.block_dim;
            native.dynamicSmemBytes = l.num_smem_bytes;
            native.stream = config.hStream;
            hggcLaunchAttribute attributes[2]{};
            native.attrs = attributes;
            if (l.cooperative) {
                auto& attr = attributes[native.numAttrs++];
                attr.id = hggcLaunchAttributeCooperative;
                attr.val.cooperative = 1;
            }
            if (l.completion_event) {
                auto& attr = attributes[native.numAttrs++];
                attr.id = hggcLaunchAttributeLaunchCompletionEvent;
                attr.val.launchCompletionEvent.event = l.completion_event;
            }
            DJ_HOST_ASSERT(hggcLaunchKernelExC(&native, runtime_kernel, ptrs.data()) == hggcSuccess,
                           "PPU runtime launch failed");
            return;
        }
#endif
        HGlaunchAttribute attributes[2]{};
        config.attrs = attributes;
        if (l.cooperative) {
            auto& attr = attributes[config.numAttrs++];
            attr.id = HG_LAUNCH_ATTRIBUTE_COOPERATIVE;
            attr.value.cooperative = 1;
        }
        if (l.completion_event) {
            auto& attr = attributes[config.numAttrs++];
            attr.id = HG_LAUNCH_ATTRIBUTE_LAUNCH_COMPLETION_EVENT;
            attr.value.launchCompletionEvent.event = reinterpret_cast<HGevent>(l.completion_event);
        }
        DJ_HG(hgLaunchKernelEx(&config, kernel, ptrs.data(), nullptr));
    }
};

}  // namespace deep_jit::ppu
