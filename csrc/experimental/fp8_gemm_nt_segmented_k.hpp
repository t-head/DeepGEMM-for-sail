#pragma once

#include "../apis/gemm.hpp"

namespace deep_gemm::dense_fused {

// Writes the scaled NT product of `a` and `b` into contiguous BF16 `d[M, N]` on
// the current M890P. Each pair holds E4M3FN values and FP32 scales. A has shape
// [M, 1, 256] and strides (384, 384, 1); B is contiguous [N, 256]. Both inputs
// must use the same block-wise or channel-wise scale scheme.
static void fp8_gemm_nt_segmented_k(const Pair& a, const Pair& b, const Tensor& d) {
    using namespace segmented_fp8_config;
    check_board(a.first);
    TORCH_CHECK(a.first.dim() == 3 && b.first.dim() == 2 && d.dim() == 2,
                "Expected segmented A [M, 1, 256], B [N, 256], and D [M, N]");
    const auto m = a.first.size(0);
    const auto n = b.first.size(0), k = b.first.size(1);
    TORCH_CHECK(k == kSegmentK, "Expected K = 256, got ", k);
    TORCH_CHECK(a.first.size(1) == 1 && a.first.size(2) == k &&
                a.first.strides() == at::IntArrayRef({kSegmentStrideBytes, kSegmentStrideBytes, 1}),
                "Expected A [M, 1, 256] with strides (384, 384, 1)");
    TORCH_CHECK(a.first.scalar_type() == torch::kFloat8_e4m3fn &&
                b.first.scalar_type() == torch::kFloat8_e4m3fn && b.first.is_contiguous(),
                "Expected E4M3FN operands and a contiguous B");
    TORCH_CHECK(d.sizes() == at::IntArrayRef({m, n}) && d.scalar_type() == torch::kBFloat16 && d.is_contiguous(),
                "Expected contiguous BF16 output D [M, N]");
    for (const auto& t : {a.second, b.first, b.second, d})
        TORCH_CHECK(t.device() == a.first.device(), "GEMM tensors must share a device");
    for (const auto& t : {a.first, a.second, b.first, b.second})
        TORCH_CHECK(!overlaps(d, t), "Output overlaps an input");

    // Match the dense FP8 contracts. Channel-wise scales span all of K.
    // Block-wise scales use one A row, 128 B rows, and 128 K elements.
    TORCH_CHECK(a.second.scalar_type() == torch::kFloat32 && b.second.scalar_type() == torch::kFloat32,
                "Segmented FP8 expects FP32 block-wise or channel-wise scales");
    const bool channel_wise = a.second.sizes() == at::IntArrayRef({m, 1}) &&
                              b.second.sizes() == at::IntArrayRef({n, 1});
    const bool block_wise = a.second.sizes() == at::IntArrayRef({m, k / kBlockScaleK}) &&
                            b.second.sizes() == at::IntArrayRef({ceil_div(n, int64_t(kBRowsPerBlockScale)), k / kBlockScaleK});
    TORCH_CHECK(channel_wise || block_wise, "Invalid block-wise or channel-wise FP8 scale shape");
    TORCH_CHECK((!channel_wise || a.second.is_contiguous()) && b.second.is_contiguous(),
                "Expected contiguous channel-wise scales or contiguous block-wise B scales");
    if (m == 0 || n == 0) return;

    TORCH_CHECK(m <= INT_MAX - kMmaRows && n <= INT_MAX - kTileColumns,
                "Segmented GEMM dimensions exceed the int32 tile range");
    const auto aligned = [](const Tensor& t, unsigned bytes) {
        return reinterpret_cast<uintptr_t>(t.data_ptr()) % bytes == 0;
    };
    constexpr unsigned kAiuLineBytes = 128;
    constexpr unsigned kVectorBytes = 16;
    const bool vectors = aligned(b.first, kVectorBytes) && aligned(d, kVectorBytes) &&
                         n % (kVectorBytes / sizeof(uint16_t)) == 0;
    const bool k_major_scales = a.second.is_contiguous();
    const bool mn_major_scales = a.second.stride(0) == 1 && a.second.stride(1) == m;
    const bool native = aligned(a.first, kAiuLineBytes) && vectors &&
                        (channel_wise || k_major_scales || mn_major_scales);
    const auto profile_guard = [&] {
        if (!profiling_enabled()) return HgtxRangeGuard();
        DgProfParam profile;
        profile.set_dense_fused_params(channel_wise ? "segmented_k256_channelwise" : "segmented_k256_blockwise",
                                       m, n, k, current_stream());
        if (!aligned(a.first, kAiuLineBytes) || !aligned(b.first, kVectorBytes) || !aligned(d, kVectorBytes) ||
            (!channel_wise && !k_major_scales))
            profile.add_params("replayable", 0);
        return show_gemm_ut(profile);
    }();

    // Aligned single-segment rows use the existing dense FP8 pipeline with
    // the physical A pitch. B and the scales retain their logical K strides.
    if (native) {
        const auto row_stride = a.first.stride(0);
        if (channel_wise)
            gemm_a8w8_per_channel_nt(a.first, a.second, b.first, b.second, d, m, n, k, std::nullopt, row_stride);
        else if (k_major_scales)
            fp8_gemm<true>(a.first, a.second, b.first, b.second, d, m, n, k, std::nullopt, row_stride);
        else
            fp8_gemm(a.first, a.second, b.first, b.second, d, m, n, k, std::nullopt, row_stride);
        return;
    }

    // Use the logical bytes and scales directly when the tile cannot use AIU.
    const int scale_k = channel_wise ? kSegmentK : kBlockScaleK;
    const Scales sa{a.second.data_ptr(), a.second.stride(0), a.second.stride(1), 1, scale_k, false};
    const Scales sb{b.second.data_ptr(), b.second.stride(0), b.second.stride(1),
                    channel_wise ? 1 : kBRowsPerBlockScale, scale_k, false};
    const SegmentedFp8Args args{static_cast<const uint8_t*>(a.first.data_ptr()),
                                static_cast<const uint8_t*>(b.first.data_ptr()), sa, sb, d.data_ptr(),
                                a.first.stride(0), b.first.stride(0), d.stride(0),
                                static_cast<int>(m), static_cast<int>(n), static_cast<int>(k)};
    const auto grid_rows = std::min(ceil_div(m, int64_t(kMmaRows)),
                                   int64_t(device_runtime->get_prop()->maxGridSize[1]));
    DenseRuntime<SegmentedFp8Args>::run({{dim3(ceil_div(n, int64_t(kTileColumns)), grid_rows), dim3(kThreads), 0},
        "segmented_fp8_gemm", fmt::format("segmented_fp8_gemm<{}>", channel_wise), args});
}

}  // namespace deep_gemm::dense_fused
