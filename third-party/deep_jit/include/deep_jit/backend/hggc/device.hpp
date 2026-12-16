#pragma once

#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <deep_jit/backend/hggc/driver.hpp>
#include <deep_jit/utils/env.hpp>
#include <deep_jit/utils/filesystem.hpp>
#include <deep_jit/utils/command.hpp>

namespace deep_jit::hggc {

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
    DJ_HG(driver::lazy_hgCtxGetCurrent(&ctx));
    if (!ctx) {
        DJ_HOST_ASSERT(hggcFree(nullptr) == hggcSuccess, "cannot initialize PPU context");
        DJ_HG(driver::lazy_hgCtxGetCurrent(&ctx));
    }
    unsigned long long id;
    DJ_HG(driver::lazy_hgCtxGetId(ctx, &id));
    return {device, id};
}

struct Device {
    struct Properties : hggcDeviceProp {
        int tensor_cus = 0;
        explicit Properties(int index) : hggcDeviceProp{} {
            DJ_HOST_ASSERT(hggcGetDeviceProperties(this, index) == hggcSuccess, "cannot query PPU {}", index);
            tensor_cus = multiProcessorCount;
            const std::string_view model(name);
            if (model.find("ZW810E") != model.npos || model.find("ZW610E") != model.npos) {
                HGdevice device;
                DJ_HG(driver::lazy_hgDeviceGet(&device, index));
                DJ_HG(driver::lazy_hgDeviceGetAttributeAD(&tensor_cus, HGAD_DEVICE_ATTRIBUTE_TENSOR_MULTIPROCESSOR_COUNT, device));
            }
            DJ_HOST_ASSERT(tensor_cus > 0 && tensor_cus <= multiProcessorCount, "invalid Tensor CU count");
        }
    };

    // Device properties are immutable across contexts and JIT resets. Querying
    // a scheduling limit alone must not initialize the compiler or disk cache.
    static const Properties& query(int index) {
        static std::mutex mutex;
        static std::map<int, Properties> devices;
        const std::lock_guard lock(mutex);
        return devices.try_emplace(index, index).first->second;
    }

    int index = current_device();
    const Properties& properties = query(index);
    int get_tensor_cu_count() const { return properties.tensor_cus; }
    int get_arch_major() const { return properties.major; }
    int get_arch_minor() const { return properties.minor; }
    int get_num_sms() const { return properties.multiProcessorCount; }
    bool is_v15() const {
        DJ_HOST_ASSERT(properties.major == 8 && (properties.minor == 9 || properties.minor == 0),
                       "unsupported PPU {}.{}", properties.major, properties.minor);
        return properties.minor == 9;
    }
};

}  // namespace deep_jit::hggc
