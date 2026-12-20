#pragma once
#include <cstdint>
namespace deep_gemm {
// Plain host/device ABI; shared pointers never change the routed kernel arguments.
struct SharedFP8Params {
    const uint8_t* a = nullptr;
    const uint8_t* b = nullptr;
    const float* scale_a = nullptr;
    const float* scale_b = nullptr;
    void* output = nullptr;
    uint8_t* quantized = nullptr;
    float* output_scale = nullptr;
    uint32_t rows = 0;
    const int32_t* valid_rows = nullptr;
    float clamp = 0, alpha = 0, beta = 0, linear_beta = 0;
};
}
