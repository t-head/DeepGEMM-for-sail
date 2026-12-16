#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <map>
#include <mutex>
#include <optional>
#include <utility>
#include <dlfcn.h>

#include <deep_jit/utils/exception.hpp>

#define DJ_DECLARE_STATIC_VAR_IN_CLASS(cls, name) decltype(cls::name) cls::name

namespace deep_jit {

template <typename T, typename Key = int>
class LazyInit {
    std::mutex mutex;
    std::shared_ptr<T> ptr;
    std::optional<Key> active;
    Key (*current_key)() = nullptr;
    std::map<Key, std::shared_ptr<T>> instances;
    std::function<std::shared_ptr<T>()> factory;

public:
    explicit LazyInit(std::nullptr_t) {}

    explicit LazyInit(std::function<std::shared_ptr<T>()> factory, Key (*key)() = nullptr)
        : current_key(key), factory(std::move(factory)) {}

    LazyInit(LazyInit&& other) : LazyInit(nullptr) {
        *this = std::move(other);
    }

    LazyInit& operator=(LazyInit&& other) {
        if (this == &other) return *this;
        // Retire the old instances with the temporary, outside both locks.
        const std::scoped_lock lock(mutex, other.mutex);
        ptr.swap(other.ptr);
        active.swap(other.active);
        std::swap(current_key, other.current_key);
        instances.swap(other.instances);
        factory.swap(other.factory);
        return *this;
    }

    // Pin the selected instance until the full jit->compile(...) expression
    // ends, including time spent outside the GIL during a concurrent reset.
    std::shared_ptr<T> operator->() { return get(); }

    std::shared_ptr<T> get() {
        const std::lock_guard lock(mutex);
        DJ_HOST_ASSERT(factory != nullptr, "lazy object must be initialized before use");
        if (current_key) {
            const auto id = current_key();
            if (id != active) {
                auto& instance = instances[id];
                if (!instance) instance = factory();
                ptr = instance;
                active = id;
            }
        } else if (ptr == nullptr) {
            ptr = factory();
        }
        DJ_HOST_ASSERT(ptr != nullptr, "lazy factory must not return nullptr");
        return ptr;
    }
};

}  // namespace deep_jit

#define DJ_DECL_LAZY_DL_HANDLE(handle_func_name, lib)                                         \
    inline void* handle_func_name() {                                                         \
        static void* handle = [] {                                                            \
            ::dlerror();                                                                      \
            void* value = dlopen(lib, RTLD_LAZY | RTLD_LOCAL);                                \
            if (value == nullptr) {                                                           \
                const char* error = ::dlerror();                                              \
                DJ_PANIC("failed to load {}: {}", lib, error == nullptr ? "unknown" : error); \
            }                                                                                 \
            return value;                                                                     \
        }();                                                                                  \
        return handle;                                                                        \
    }

#define DJ_STRINGIFY(name) #name

#define DJ_DECL_LAZY_DL_FUNCTION(handle_func_name, name)                                                                   \
    template <typename... Args>                                                                                            \
    static auto lazy_##name(Args&&... args) {                                                                              \
        static const auto func = []() {                                                                                    \
            void* symbol = ::dlsym(handle_func_name(), DJ_STRINGIFY(name));                                                \
            if (symbol == nullptr) {                                                                                       \
                const char* error = ::dlerror();                                                                           \
                DJ_PANIC("failed to load {} from {}: {}", DJ_STRINGIFY(name),                                              \
                         #handle_func_name, error == nullptr ? "unknown" : error);                                         \
            }                                                                                                              \
            return reinterpret_cast<decltype(&name)>(symbol);                                                              \
        }();                                                                                                               \
        return func(std::forward<Args>(args)...);                                                                          \
    }
