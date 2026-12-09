#pragma once

#include "../apis/gemm.hpp"

namespace deep_gemm::dense_fused {

static Tensor compact_segmented_fp8_a(const Tensor& input, int64_t m, int64_t k) {
    if (input.is_contiguous() || reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 != 0 ||
        m > INT_MAX || k > INT_MAX)
        return input.contiguous().view({m, k});

    auto output = torch::empty({m, k}, input.options());
    constexpr int threads = 128, bytes_per_thread = 16;
    const auto blocks = ceil_div(input.numel(), int64_t(threads * bytes_per_thread));
    const auto resident_blocks = device_runtime->get_prop()->maxThreadsPerMultiProcessor / threads;
    const auto grid = std::min(blocks, int64_t(2) * resident_blocks * get_num_sms());
    DenseRuntime<RepackArgs, true>::run({{dim3(grid), dim3(threads), 0},
        "compact_segmented_fp8", "compact_segmented_fp8",
        {static_cast<const uint8_t*>(input.data_ptr()), static_cast<uint8_t*>(output.data_ptr()),
         static_cast<int>(m), static_cast<int>(k)}});
    return output;
}

// a and b are (FP8 E4M3FN data, FP32 scales) pairs. A is [M, S, 256] with
// a 384-byte segment stride, B is contiguous [N, K], and K = 256 * S.
// d is the preallocated contiguous BF16 [M, N] output for scaled A * B^T.
static void fp8_gemm_nt_segmented_k256(const Pair& a, const Pair& b, const Tensor& d) {
    check_board(a.first);
    TORCH_CHECK(a.first.dim() == 3 && b.first.dim() == 2 && d.dim() == 2,
                "Expected segmented A [M,S,256], B [N,K], and D [M,N]");
    const auto m = a.first.size(0), segments = a.first.size(1);
    const auto n = b.first.size(0), k = b.first.size(1);
    TORCH_CHECK(k > 0 && k % 256 == 0 && segments == k / 256 && a.first.size(2) == 256 &&
                a.first.strides() == at::IntArrayRef({segments * 384, 384, 1}),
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
    const bool block_wise = a.second.sizes() == at::IntArrayRef({m, k / 128}) &&
                            b.second.sizes() == at::IntArrayRef({ceil_div(n, int64_t(128)), k / 128});
    TORCH_CHECK(channel_wise || block_wise, "Invalid block-wise or channel-wise FP8 scale shape");
    TORCH_CHECK((!channel_wise || a.second.is_contiguous()) && b.second.is_contiguous(),
                "Expected contiguous channel-wise scales or contiguous block-wise B scales");
    if (m == 0 || n == 0) return;

    // AIU loads use complete 128-byte lines of the physical segment.
    if (!a.first.is_contiguous() && reinterpret_cast<uintptr_t>(a.first.data_ptr()) % 128 == 0 &&
        a.first.stride(0) <= INT_MAX && m <= INT_MAX && n <= INT_MAX) {
        const bool launched = channel_wise
            ? gemm_a8w8_per_channel_nt(a.first, a.second, b.first, b.second, d, m, n, k, std::nullopt, true)
            : fp8_gemm(a.first, a.second, b.first, b.second, d, m, n, k, std::nullopt, true);
        if (launched) return;
    }

    // Compact the logical FP8 bytes before dispatching the standard FP8 GEMM.
    const auto lhs = compact_segmented_fp8_a(a.first, m, k);
    gemm::fp8_gemm_nt({lhs, a.second}, b, d, std::nullopt, std::nullopt,
                      std::nullopt, std::nullopt, "nk", false);
}

}  // namespace deep_gemm::dense_fused
