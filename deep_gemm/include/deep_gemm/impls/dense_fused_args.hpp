#pragma once
#include <stdint.h>

namespace deep_gemm::dense_fused {
struct RowArgs {
    const float* product;
    const void* bias;
    const void* gamma;
    void* residual;
    void* out;
};

struct Scales {
    const void* data;
    int64_t row_stride, k_stride;
    int gran_rows, gran_k;
    bool packed;
};

struct BlockArgs {
    const uint8_t* a;
    const uint8_t* b;
    Scales sa, sb;
    const void* addend;
    void* out;
    int64_t pitch_a, pitch_b, pitch_c, pitch_d;
    int m, n, k;
    const uint8_t* unsafe_a = nullptr;
    const uint8_t* unsafe_b = nullptr;
};

// A queue contains unique 64x64 output-tile IDs plus one current count.
// Scratch belongs to this invocation; every count is overwritten on replay.
struct RepairQueueArgs {
    BlockArgs original;
    int32_t* tasks;
    int capacity;
};

// FP32 partials and compatibility flags belong to one invocation. Every
// producer writes both arrays on every replay before the ordered reduction.
struct SegmentedSplitArgs {
    BlockArgs original;
    float* partials;
    uint8_t* unsafe;
    int chunk, parts;
};

struct OperandArgs {
    const uint8_t* data;
    Scales sf;
    void* output;
    uint8_t* unsafe_rows;
    int64_t pitch;
    int rows, k;
};
struct PrepareArgs {
    OperandArgs a, b;
    int blocks_a;
};

// Only packed scale metadata is expanded; FP8 operands retain their storage.
struct K32ScalesArgs {
    Scales sa, sb;
    float* scale_a;
    float* scale_b;
    int m, n, k, aligned_m;
};

// One operand of K32 -> K128 FP8 normalization. The source scales remain
// packed UE8M0; output A scales are MN-major and output B scales N128/K128.
struct ReblockOperandArgs {
    const uint8_t* input;
    const int32_t* scales;
    uint8_t* output;
    float* output_scales;
    uint8_t* unsafe_rows;
    int rows, k, scale_pitch, output_scale_pitch;
};

struct ReblockPairArgs { ReblockOperandArgs a, b; };

struct RepackArgs {
    const uint8_t* input;
    uint8_t* output;
    int rows, k;
};
}  // namespace deep_gemm::dense_fused
