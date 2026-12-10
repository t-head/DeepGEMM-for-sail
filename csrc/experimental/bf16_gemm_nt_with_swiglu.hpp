#pragma once

#include "../jit_kernels/impls/dense_fused.hpp"

#include "../jit_kernels/impls/bf16xfp32_gemm.hpp"

namespace deep_gemm::dense_fused {

static void bf16_gemm_nt_with_swiglu(const Tensor& a, const Tensor& b, const Tensor& d) {
    using namespace swiglu_config;
    constexpr int kWeightRows = 2 * kOutputWidth;
    constexpr unsigned kGemmInputAlignmentBytes = 16;
    constexpr unsigned kPackedStoreAlignmentBytes = 2 * sizeof(uint16_t);
    check_board(a);
    TORCH_CHECK(a.dim() == 2 && a.size(1) == kProjectionK && b.sizes() == at::IntArrayRef({kWeightRows, kProjectionK}),
                "Invalid projection shape");
    const auto m = a.size(0);
    TORCH_CHECK(d.sizes() == at::IntArrayRef({m, kOutputWidth}), "Invalid output shape");
    constexpr int kDualBGemmTileRows = 128;
    TORCH_CHECK(m <= INT_MAX - kDualBGemmTileRows, "Projection row count exceeds the int32 index range");
    auto check_input = [&](const Tensor& t) {
        TORCH_CHECK(t.device() == a.device() && t.scalar_type() == torch::kBFloat16 && t.is_contiguous(),
                    "Projection tensors must be contiguous BF16 on the current device");
    };
    for (const auto& t : {a, b, d}) check_input(t);
    TORCH_CHECK(!overlaps(d, a) && !overlaps(d, b), "Output overlaps a projection operand");
    if (!m) return;
    const auto profile_guard = [&] {
        if (!profiling_enabled()) return HgtxRangeGuard();
        DgProfParam profile;
        profile.set_dense_fused_params("swiglu", m, kWeightRows, kProjectionK, current_stream());
        return show_gemm_ut(profile);
    }();
    const auto aligned = [](const Tensor& t, unsigned bytes) {
        return reinterpret_cast<uintptr_t>(t.data_ptr()) % bytes == 0;
    };
    if (!aligned(a, kGemmInputAlignmentBytes) || !aligned(b, kGemmInputAlignmentBytes) ||
        !aligned(d, kPackedStoreAlignmentBytes)) {
        constexpr int kColumnsPerBlock = kWarpsPerBlock * kMmaColumns;
        constexpr int kColumnTiles = kOutputWidth / kColumnsPerBlock;
        const auto row_tiles = ceil_div(m, int64_t(kMmaRows));
        TORCH_CHECK(row_tiles <= device_runtime->get_prop()->maxGridSize[0], "SwiGLU exceeds the device grid.x limit");
        DenseRuntime<SwiGLUArgs>::run({{dim3(row_tiles, kColumnTiles), dim3(kWarpsPerBlock * kWarpThreads), 0},
            "bf16_swiglu_unaligned", "gemm_swiglu_unaligned", {a.data_ptr(), b.data_ptr(), d.data_ptr(), static_cast<int>(m)}});
        return;
    }

    // The dual-B pipeline shares A between the two FP32 projections and
    // applies SwiGLU to the accumulator fragments before storing BF16.
    constexpr int kTileColumns = 128;
    constexpr int kTileK = 64;
    constexpr int kWarpRows = 64;
    constexpr int kWarpColumns = 32;
    constexpr int kStages = 2;
    constexpr int kMinResidentBlocks = 2;
    constexpr int kMinFullWaves = 2;
    constexpr int kTileSharedBytes = dual_b::shared_storage_bytes(kDualBGemmTileRows, kTileColumns,
        kTileK, kWarpRows, kWarpColumns, kTileK, kStages, false, 1, false);
    const int sms = get_num_sms();
    const int slots_per_cu = device_runtime->get_prop()->sharedMemPerMultiprocessor / kTileSharedBytes;
    const int64_t full_tiles = (m / kDualBGemmTileRows) * (kOutputWidth / kTileColumns);
    std::optional<ConfigTuple> cfg;
    if (heuristics_runtime->get_deterministic_algorithms() ||
        (slots_per_cu >= kMinResidentBlocks && full_tiles >= int64_t(kMinFullWaves) * slots_per_cu * sms))
        cfg = ConfigTuple{sms, kDualBGemmTileRows, kTileColumns, kTileK, kWarpRows, kWarpColumns, kStages,
                          std::tuple<int, int, int>{}};
    bf16xfp32_gemm_cute_free_impl<cutlass::bfloat16_t>(
        a, b.narrow(0, 0, kOutputWidth), b.narrow(0, kOutputWidth, kOutputWidth),
        d, 0.0, static_cast<int>(m), kOutputWidth, kProjectionK, cfg, true);
}

}  // namespace deep_gemm::dense_fused
