#pragma once

#include <cstdint>

namespace deep_gemm::sched {

// The launch tile is fixed. Only the work assigned to a ticket depends on
// the expert row count, which can change between graph replays.
struct Fp4L1Rows {
    static constexpr uint32_t kCompact = 128;
    static constexpr uint32_t kTail = 32;

    enum class Work { Independent, Pair, Covered };
#if defined(__HGGC__)
    __host__ __device__
#endif
    static constexpr Work work(uint32_t block, uint32_t rows) {
        const uint32_t left = rows - block * kCompact;
        if (block != 0 && left <= kTail) return Work::Covered;
        if (left > kCompact && left <= kCompact + kTail) return Work::Pair;
        return Work::Independent;
    }
};

}  // namespace deep_gemm::sched
