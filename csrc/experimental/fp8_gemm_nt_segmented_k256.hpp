#pragma once

#include "../apis/gemm.hpp"

namespace deep_gemm::dense_fused {

// a and b are (FP8 E4M3FN data, FP32 scales) pairs. A is [M, S, 256] with
// a 384-byte segment stride, B is contiguous [N, K], and K = 256 * S.
// d is the preallocated contiguous BF16 [M, N] output for scaled A * B^T.
static void fp8_gemm_nt_segmented_k256(const Pair& a, const Pair& b, const Tensor& d) {
    using namespace segmented_fp8_config;
    check_board(a.first);
    TORCH_CHECK(a.first.dim() == 3 && b.first.dim() == 2 && d.dim() == 2,
                "Expected segmented A [M,S,256], B [N,K], and D [M,N]");
    const auto m = a.first.size(0), segments = a.first.size(1);
    const auto n = b.first.size(0), k = b.first.size(1);
    TORCH_CHECK(k > 0 && k % kSegmentK == 0 && segments == k / kSegmentK && a.first.size(2) == kSegmentK &&
                a.first.strides() == at::IntArrayRef({segments * kSegmentStrideBytes, kSegmentStrideBytes, 1}),
                "Expected K256 segments with a 384-byte segment stride");
    TORCH_CHECK(a.first.scalar_type() == torch::kFloat8_e4m3fn &&
                b.first.scalar_type() == torch::kFloat8_e4m3fn && b.first.is_contiguous(),
                "Expected E4M3FN operands and a contiguous B");
    TORCH_CHECK(d.sizes() == at::IntArrayRef({m, n}) && d.scalar_type() == torch::kBFloat16 && d.is_contiguous(),
                "Expected contiguous BF16 output D [M,N]");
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

    TORCH_CHECK(m <= INT_MAX && n <= INT_MAX && k <= INT_MAX, "Segmented GEMM exceeds the int32 dimension range");
    const auto aligned = [](const Tensor& t, unsigned alignment) {
        return reinterpret_cast<uintptr_t>(t.data_ptr()) % alignment == 0;
    };
    constexpr unsigned kAIULineBytes = 128;
    constexpr unsigned kVectorBytes = 16;
    if (a.first.stride(0) <= INT_MAX && aligned(a.first, kAIULineBytes) &&
        aligned(b.first, kVectorBytes) && aligned(d, kVectorBytes) &&
        n % (kVectorBytes / sizeof(uint16_t)) == 0) {
        const bool launched = channel_wise
            ? gemm_a8w8_per_channel_nt(a.first, a.second, b.first, b.second, d, m, n, k, std::nullopt, true)
            : fp8_gemm(a.first, a.second, b.first, b.second, d, m, n, k, std::nullopt, true);
        if (launched) return;
    }

    // The warp kernel reads each logical K group directly from its physical
    // segment and applies one scale product per block, or once over all K.
    const int scale_k = channel_wise ? static_cast<int>(k) : kBlockScaleK;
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
