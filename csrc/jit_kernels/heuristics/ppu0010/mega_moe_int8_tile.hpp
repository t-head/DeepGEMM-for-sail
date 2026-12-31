#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cstdlib>

namespace deep_gemm::mega {

inline bool int8_mega_moe_heuristic_tuned_tile(const char* device_name) {
    if (!device_name)
        return false;
    const std::string name(device_name);
    return name.find("ZW810") != std::string::npos;
}

inline int int8_mega_moe_heuristic_block_n_limit(int max_block_n, bool tuned_tile) {
    return tuned_tile ? std::min(max_block_n, 128) : max_block_n;
}

inline int int8_mega_moe_heuristic_block_n_start(int max_block_n, int k) {
    int bit_length = 0;
    for (int value = max_block_n; value > 0; value >>= 1)
        ++bit_length;
    return k > 384 ? bit_length - 1 : bit_length - 2;
}

inline bool int8_mega_moe_heuristic_block_n_allowed(
        int block_n, int max_block_n, int min_block_n, bool tuned_tile) {
    return block_n >= min_block_n &&
        block_n <= int8_mega_moe_heuristic_block_n_limit(max_block_n, tuned_tile);
}

inline int int8_mega_moe_heuristic_warp_n(int block_n, int warp_n, bool tuned_tile) {
    return tuned_tile && block_n == 128 ? 32 : warp_n;
}

struct Int8MegaMoETileResources {
    int64_t smem_per_sm;
    int threads_per_sm;
    int threads_per_block;
    int execution_units_per_sm;
};

template <class Config>
inline int int8_mega_moe_tile_threads(const Config& c) {
    if (c.warp_m <= 0 || c.warp_n <= 0 || c.block_m <= 0 || c.block_n <= 0 ||
        c.block_m % c.warp_m != 0 || c.block_n % c.warp_n != 0)
        return 0;
    const int64_t threads = int64_t(c.block_m / c.warp_m) * (c.block_n / c.warp_n) * 32;
    return threads <= 1024 ? static_cast<int>(threads) : 0;
}

template <class Config>
inline int64_t int8_mega_moe_tile_smem(const Config& c, bool scatter) {
    const int64_t mainloop = int64_t(c.num_stages) * (c.block_m + c.block_n) * c.block_k;
    const int64_t epilogue = scatter
        ? int64_t(2) * (c.block_m / c.warp_m) * 16 * c.block_n * sizeof(float)
        : int64_t(2) * c.block_m * c.block_n;
    return std::max(mainloop, epilogue);
}

template <class Config>
inline bool int8_mega_moe_tile_fits(const Config& c, int k, bool scatter,
                                  const Int8MegaMoETileResources& resources) {
    const auto power_of_two = [](int value) { return value > 0 && (value & (value - 1)) == 0; };
    if (!power_of_two(c.block_m) || c.block_m < 16 || c.block_m > 256 ||
        !power_of_two(c.block_n) || c.block_n < 32 || c.block_n > 256 ||
        !power_of_two(c.block_k) || c.block_k < 64 || c.block_k > 256 ||
        !power_of_two(c.warp_m) || c.warp_m < 16 || c.warp_m > 128 ||
        !power_of_two(c.warp_n) || c.warp_n < 16 || c.warp_n > 128 ||
        c.num_stages < 2 || c.num_stages > 8 || k <= 0 || k % c.block_k != 0)
        return false;
    const int threads = int8_mega_moe_tile_threads(c);
    if (threads < 64 || threads > resources.threads_per_block || resources.threads_per_sm < threads ||
        resources.execution_units_per_sm <= 0)
        return false;
    if (scatter) {
        if (c.block_n != 128 && c.block_n != 256)
            return false;
        const int rows = (c.block_m / c.warp_m) * 16;
        const int warps = threads / 32;
        if (rows % warps != 0 || (rows / warps) % 2 != 0)
            return false;
    }
    return int8_mega_moe_tile_smem(c, scatter) <= std::min<int64_t>(resources.smem_per_sm, 256 * 1024);
}

template <class Config>
inline bool apply_int8_mega_moe_tile_override(Config& config, const char* value) {
    if (!value)
        return false;
    std::array<int, 6> tile{};
    for (size_t i = 0; i < tile.size(); ++i) {
        while (std::isspace(static_cast<unsigned char>(*value))) ++value;
        char* end = nullptr;
        errno = 0;
        const long field = std::strtol(value, &end, 10);
        if (end == value || errno == ERANGE || field < 0 || field > INT_MAX)
            return false;
        tile[i] = static_cast<int>(field);
        value = end;
        while (std::isspace(static_cast<unsigned char>(*value))) ++value;
        if (i + 1 < tile.size()) {
            if (*value != ',') return false;
            ++value;
        } else if (*value != '\0') {
            return false;
        }
    }
    const std::array<int*, 6> fields{&config.block_m, &config.block_n, &config.block_k,
                                   &config.warp_m, &config.warp_n, &config.num_stages};
    for (std::size_t i = 0; i < tile.size(); ++i)
        if (tile[i] != 0) *fields[i] = tile[i];
    return true;
}

}
