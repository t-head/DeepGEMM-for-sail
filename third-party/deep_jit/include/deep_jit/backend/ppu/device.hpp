#pragma once

#include <utility>
#include <deep_jit/backend/ppu/driver.hpp>
#include <deep_jit/utils/env.hpp>
#include <deep_jit/utils/filesystem.hpp>
#include <deep_jit/utils/command.hpp>

namespace deep_jit::ppu {

inline std::filesystem::path sdk_root() {
    auto path = get_env<std::string>("PPU_SDK", get_env<std::string>("PPU_HOME", "/usr/local/PPU_SDK"));
    if (!is_executable(std::filesystem::path(path) / "bin/hgcc")) {
        auto compiler = call_external_command("command -v hgcc");
        compiler.resize(compiler.find_last_not_of("\r\n") + 1);
        return std::filesystem::canonical(compiler).parent_path().parent_path();
    }
    return std::filesystem::absolute(path);
}

inline int current_device() {
    int index;
    DJ_HOST_ASSERT(hggcGetDevice(&index) == hggcSuccess, "cannot query current PPU");
    return index;
}

// The driver may reuse a context pointer after destruction. Its ID identifies
// the lifetime of the context, including switches on the same physical device.
using ContextKey = std::pair<int, unsigned long long>;

inline ContextKey current_context_key() {
    const int device = current_device();
    HGcontext ctx = nullptr;
    DJ_HG(hgCtxGetCurrent(&ctx));
    if (!ctx) {
        DJ_HOST_ASSERT(hggcFree(nullptr) == hggcSuccess, "cannot initialize PPU context");
        DJ_HG(hgCtxGetCurrent(&ctx));
    }
    unsigned long long id;
    DJ_HG(hgCtxGetId(ctx, &id));
    return {device, id};
}

struct Device {
    int index{};
    hggcDeviceProp properties{};
    Device() {
        // A standalone caller may not have allocated any tensors yet.
        DJ_HOST_ASSERT(hggcFree(nullptr) == hggcSuccess, "cannot initialize PPU context");
        DJ_HOST_ASSERT(hggcGetDevice(&index) == hggcSuccess &&
                       hggcGetDeviceProperties(&properties, index) == hggcSuccess, "cannot query PPU");
    }
    int get_arch_major() const { return properties.major; }
    int get_arch_minor() const { return properties.minor; }
    int get_num_sms() const { return properties.multiProcessorCount; }
    bool is_v15() const {
        DJ_HOST_ASSERT(properties.major == 8 && (properties.minor == 9 || properties.minor == 0),
                       "unsupported PPU {}.{}", properties.major, properties.minor);
        return properties.minor == 9;
    }
};

}  // namespace deep_jit::ppu
