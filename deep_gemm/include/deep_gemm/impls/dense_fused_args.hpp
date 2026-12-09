/***************************************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD. All rights reserved.
 * SPDX-License-Identifier: MIT
 **************************************************************************************************/

#pragma once
#include <stdint.h>

namespace deep_gemm::dense_fused {
namespace add_norm_config {
inline constexpr int kOutputWidth = 1024;
inline constexpr int kElementsPerVector = 4;
inline constexpr unsigned kBf16VectorAlignmentBytes = kElementsPerVector * sizeof(uint16_t);
inline constexpr int kTileRows = 16;
inline constexpr int kTileColumns = 128;
inline constexpr int kTileK = 64;
inline constexpr int kStages = 2;
inline constexpr int kThreads = kOutputWidth / kElementsPerVector;
inline constexpr int kPipelineBytes = kStages * (kTileRows + kTileColumns) * kTileK * sizeof(uint16_t);
inline constexpr int kSharedBytes = kPipelineBytes + kTileRows * kOutputWidth * sizeof(uint16_t);
inline constexpr float kRmsNormEpsilon = 1e-6f;

inline constexpr int kRowPartialWarpThreads = 32;
inline constexpr int kRowPartialTileM = 64;
inline constexpr int kRowPartialTileN = 512;
inline constexpr int kRowPartialTileK = 64;
inline constexpr int kRowPartialWarpM = 32;
inline constexpr int kRowPartialWarpN = 64;
inline constexpr int kRowPartialStages = 2;
inline constexpr int kRowPartialCtas = kOutputWidth / kRowPartialTileN;
inline constexpr int kRowPartialThreads = (kRowPartialTileM / kRowPartialWarpM) *
                                         (kRowPartialTileN / kRowPartialWarpN) * kRowPartialWarpThreads;
inline constexpr int kRowPartialSharedBytes =
    kRowPartialStages * (kRowPartialTileM + kRowPartialTileN) * kRowPartialTileK * sizeof(uint16_t);
}  // namespace add_norm_config

struct AddNormArgs {
    const void* a;
    const void* b;
    const void* bias;
    const void* gamma;
    void* residual;
    void* out;
    int rows, k;
    uint32_t* group_arrivals = nullptr;
    float* row_partials = nullptr;
};

namespace swiglu_config {
enum class Store {
    kDirect,
    kBuffered,
    kWriteThrough,
    kPingPong,
};

enum class Prefetch {
    kNone,
    kNextTile,
    kNextTileAndWeights,
};

inline constexpr int kOutputWidth = 2816;
inline constexpr int kProjectionK = 1024;
inline constexpr int kWarpsPerBlock = 4;
inline constexpr int kMmaRows = 16;
inline constexpr int kMmaColumns = 16;
inline constexpr int kWarpThreads = 32;
}  // namespace swiglu_config

struct SwiGLUArgs {
    const void* a;
    const void* b;
    void* out;
    int rows;
};

}  // namespace deep_gemm::dense_fused
