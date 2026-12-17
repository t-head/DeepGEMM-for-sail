#pragma once

#include <memory>
#include <mutex>
#include <unordered_map>

namespace deep_jit {

// In-memory cache keyed by value type.
template <typename Key, typename Value>
class MemCache {
    std::mutex mutex;

public:
    std::unordered_map<Key, std::shared_ptr<Value>> cache;

    template <typename Factory>
    std::shared_ptr<Value> get_or_create(const Key& key, Factory&& factory) {
        {
            const std::lock_guard lock(mutex);
            if (const auto iterator = cache.find(key); iterator != cache.end())
                return iterator->second;
        }
        // Compilation can release the GIL. Never hold the cache lock across it.
        auto value = factory();
        const std::lock_guard lock(mutex);
        return cache.try_emplace(key, value).first->second;
    }
};

}  // namespace deep_jit
