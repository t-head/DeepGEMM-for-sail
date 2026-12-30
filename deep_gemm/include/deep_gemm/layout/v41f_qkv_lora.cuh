#pragma once

#include <cstdint>

namespace deep_gemm::experimental {

inline constexpr int kV41Hidden = 5120;
inline constexpr int kV41QRank = 1280;
inline constexpr int kV41KVRank = 512;
inline constexpr int kV41SlotBytes = 528;

struct V41fProjectionArgs {
    const void* a;
    const void* b;
    const float* a_scale;
    const float* b_scale;
    void* output;
    int32_t m;
    void* index_output;
};

struct V41fQkvRowsArgs {
    const void* projected;
    const void* q_norm_weight;
    const void* kv_norm_weight;
    const int32_t* positions;
    const float* cos_sin;
    const int32_t* slots;
    uint8_t* q_a;
    float* q_a_scale;
    uint8_t* cache;
    int64_t total_slots, slots_per_page, page_stride;
    int m;
    float eps;
    uint32_t page_divisor_reciprocal;
    bool skip_slot_zero;
};

} // namespace deep_gemm::experimental
