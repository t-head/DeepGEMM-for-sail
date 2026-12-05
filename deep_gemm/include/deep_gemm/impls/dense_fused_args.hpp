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

struct RepackArgs {
    const uint8_t* input;
    uint8_t* output;
    int rows, k;
};
}  // namespace deep_gemm::dense_fused
