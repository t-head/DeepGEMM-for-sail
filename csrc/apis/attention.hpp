#pragma once

#include "../utils/compatibility.hpp"
#include <torch/extension.h>
#include <ATen/MemoryOverlap.h>
#include <c10/core/DeviceGuard.h>

#include <limits>
#include <mutex>
#include <set>
#include <string>

#include "../jit_kernels/impls/ppu0010/mqa_logits.hpp"
#include "../jit_kernels/impls/ppu0010/paged_mqa_logits.hpp"
#include "../jit_kernels/impls/ppu0010/sparse_mqa_logits.hpp"
#include "../jit_kernels/impls/ppu0015/paged_mqa_moba_logits.hpp"
#include "../jit_kernels/impls/ppu0015/fp8_split_mqa_moba.hpp"

namespace deep_gemm::attention {

// actlize 810E TSM loads do not normalize whole-tile row coordinates
// across the 32-row cubes assembled from page32. Reject this layout until
// actlize provides a validated cross-cube copy implementation.
static void check_paged_mqa_page_size(int page_kv) {
    // A 64-row compute tile must fit within a page; page32 uses two copies; page16 uses four copies.
    TORCH_CHECK(page_kv == 16 or page_kv == 32 or (page_kv > 0 and page_kv % 64 == 0),
                "page_kv must be 16, 32 or a positive multiple of 64");
    TORCH_CHECK(page_kv != 32 or get_ppu_arch() != AC_PPU0010,
                "page_kv=32 is unsupported on 810E due to an actlize TSM cross-cube addressing issue; use a positive multiple of 64");
}

// Format support is device-specific: an int8 container may hold INT8 or MXFP4.
static void check_indexer_arch(torch::ScalarType qk_dtype, bool is_fp4) {
    const auto arch = get_ppu_arch();
    if (is_fp4) {
        TORCH_CHECK(arch == AC_PPU0015, "MXFP4 indexer is supported only on M890 (PPU0015)");
    } else if (qk_dtype == torch::kFloat8_e4m3fn) {
        TORCH_CHECK(arch == AC_PPU0015, "FP8 indexer is supported only on M890 (PPU0015)");
    } else {
        TORCH_CHECK(qk_dtype == torch::kInt8, "indexer supports only FP8, INT8 or packed MXFP4 Q/K");
        TORCH_CHECK(arch == AC_PPU0010, "INT8 indexer is supported only on 810E (PPU0010)");
    }
}

// Q/K tensors use the physical storage dimension; FP4 packs two values per byte.
static void check_indexer_head_dim(int storage_head_dim, bool is_fp4) {
    if (is_fp4) {
        TORCH_CHECK(storage_head_dim == 64,
                    "MXFP4 indexer requires logical head_dim=128 (packed tensor dimension=64)");
    } else {
        TORCH_CHECK(storage_head_dim == 64 or storage_head_dim == 128,
                    "FP8/INT8 indexer requires logical head_dim=64 or 128");
    }
}

// Shared head-count policy for nonpaged and paged compute entry points.
static void check_indexer_num_heads(int num_heads, torch::ScalarType qk_dtype, bool is_avg) {
    if (not is_avg) {
        TORCH_CHECK(num_heads == 32 or num_heads == 64 or
                    (num_heads == 8 and qk_dtype == torch::kFloat8_e4m3fn),
                    "DSA indexer requires num_heads=32/64, or FP8 num_heads=8");
    } else if (qk_dtype == torch::kFloat8_e4m3fn) {
        TORCH_CHECK(num_heads == 4, "FP8 AVG requires num_heads=4");
    } else {
        TORCH_CHECK(num_heads == 4 or num_heads == 8, "AVG requires num_heads=4 or 8");
    }
}

// Keep public dtype/layout policies separate from the shared launch path.
static torch::Tensor checked_weights(const torch::Tensor& weights, const torch::Tensor& q,
                                      torch::ScalarType dtype) {
    TORCH_CHECK(weights.dim() == 2 and weights.numel() > 0 and weights.scalar_type() == dtype,
                "weights must be a 2D tensor with dtype ", dtype);
    TORCH_CHECK(weights.device() == q.device() and weights.stride(1) == 1,
                "weights must share Q's device and have unit column stride");
    TORCH_CHECK((weights.stride(0) * weights.element_size()) % 16 == 0,
                "weights row stride must be 16-byte aligned");
    // Existing PPU kernels address packed weights. Accept padded public views
    // by packing here, rather than ignoring their row stride in the kernel.
    return weights.contiguous();
}

static void check_row_indices(const std::optional<torch::Tensor>& indices,
                              const torch::Tensor& context_lens) {
    if (not indices.has_value()) return;
    TORCH_CHECK(context_lens.dim() == 2 and context_lens.size(1) == 1,
                "request indices require next_n == 1");
    TORCH_CHECK(indices->dim() == 1 and indices->size(0) == context_lens.size(0) and
                indices->scalar_type() == torch::kInt32 and indices->is_contiguous() and
                indices->device() == context_lens.device(),
                "indices must be contiguous int32 [Q] on context_lens.device");
    // Consecutive equal IDs share a logical-to-physical page mapping.
    // Weighted MXFP4 also requires the run's maximum length in its last row.
}

// Compatibility stub: dense PPU logits do not use scheduling metadata.
static pybind11::none get_mqa_logits_metadata(const torch::Tensor&, const torch::Tensor&,
                                              int, int) {
    return pybind11::none();
}

// INT8 quantization scales are per Q/head, distinct from AVG's optional row multiplier.
static void check_int8_avg_q(const torch::Tensor& q, const torch::Tensor& scales,
                             torch::ScalarType logits_dtype) {
    TORCH_CHECK(logits_dtype == torch::kBFloat16, "INT8 AVG supports bfloat16 output only");
    TORCH_CHECK(q.size(-1) == 128, "INT8 AVG requires head_dim=128");
    auto shape = q.sizes().vec();
    shape.pop_back();
    TORCH_CHECK(scales.sizes() == shape, "INT8 AVG q_scale shape must equal q.shape[:-1]");
    TORCH_CHECK(scales.scalar_type() == torch::kFloat32 and scales.is_contiguous(),
                "INT8 AVG q_scale must be contiguous float32");
    TORCH_CHECK(scales.device() == q.device(), "INT8 AVG q_scale must be on the same device as q");
}

// MQA logits (non-paged) for FP8/INT8/FP4.
//
// Allocates the logits tensor (its row stride must be 1024-byte aligned), launches the kernel and
// leaves out-of-range entries unspecified. Returns the (sliced) logits.
//
// Args:
//   q:        Q tensor.
//             FP8/INT8: [seq_len_q, num_heads, head_dim], dtype = float8_e4m3fn/int8
//             FP4:           [seq_len_q, num_heads, head_dim_packed], dtype = int8,
//                            where head_dim_packed = original_head_dim / 2 = 64
//   k:        K tensor.
//             FP8/INT8: [seq_len_k, head_dim], dtype = same as q
//             FP4:           [seq_len_k, head_dim_packed], dtype = int8
//   k_scales: per-token KV scale factor.
//             FP8/INT8: float32 [seq_len_k]
//             FP4:      empty tensor (unused, `k_sf` is used instead)
//   weights:   DSA gates, or INT8 AVG FP32 Q scales [seq_len_q, num_heads]; unused for FP8/FP4 AVG.
//   cu_seq_len_k_start: int32 [seq_len_q]
//   cu_seq_len_k_end:   int32 [seq_len_q]
//   clean_logits: compatibility parameter; True is rejected
//   max_seqlen_k: 0 for non-compressed, >0 for compressed mode (required for FP4 AVG)
//   logits_dtype: output logits dtype, float32 or bfloat16
//   q_sf:     UE8M0 scale for Q (FP4 only), int32 [seq_len_q, num_heads].
//             Packed from uint8 e8m0 (4x uint8 per int32). `nullopt` for FP8/INT8.
//   k_sf:     UE8M0 scale for K (FP4 only), int32 [seq_len_k]. Same packing as `q_sf`.
//   q_scale:  Optional float32 scalar or [seq_len_q] multiplier for FP8/FP4 AVG.
//   is_avg:   Explicit reduction mode; INT8 AVG passes its Q scales through weights.
static torch::Tensor mqa_logits_common(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& k_scales,
                                       const torch::Tensor& weights, const torch::Tensor& cu_seq_len_k_start,
                                       const torch::Tensor& cu_seq_len_k_end, bool clean_logits, int max_seqlen_k,
                                       torch::ScalarType logits_dtype, bool is_avg = false,
                                       const std::optional<torch::Tensor>& q_sf = std::nullopt,
                                       const std::optional<torch::Tensor>& k_sf = std::nullopt,
                                       const std::optional<torch::Tensor>& q_scale = std::nullopt) {
    TORCH_CHECK(not clean_logits, "clean_logits=True is not supported on PPU");
    TORCH_CHECK(max_seqlen_k >= 0, "max_seqlen_k must be nonnegative");
    const bool is_fp4 = q_sf.has_value();
    check_indexer_arch(q.scalar_type(), is_fp4);
    // Shape extraction & validation
    const auto& [seq_len_q, num_heads, head_dim] = get_shape<3>(q);
    const auto& [seq_len_k, head_dim_] = get_shape<2>(k);
    TORCH_CHECK(head_dim == head_dim_, "Q and K head_dim must match");
    check_indexer_head_dim(head_dim, is_fp4);

    const bool is_int8_avg = is_avg and not is_fp4 and q.scalar_type() == torch::kInt8;
    check_indexer_num_heads(num_heads, q.scalar_type(), is_avg);
    if (is_avg) {
        TORCH_CHECK(logits_dtype == torch::kFloat32 || logits_dtype == torch::kBFloat16,
                    "avg variant supports float32 or bfloat16 logits");
        if (is_fp4)
            TORCH_CHECK(logits_dtype == torch::kBFloat16, "FP4 AVG requires bfloat16 logits");
        if (is_fp4)
            TORCH_CHECK(max_seqlen_k > 0, "FP4 AVG requires compressed logits (max_seqlen_k > 0)");
        if (is_int8_avg) {
            check_int8_avg_q(q, weights, logits_dtype);
            TORCH_CHECK(k_scales.numel() == seq_len_k,
                        "INT8 AVG requires one K scale per KV token");
            TORCH_CHECK(cu_seq_len_k_start.dim() == 1 and cu_seq_len_k_end.dim() == 1,
                        "INT8 AVG start/end must be 1D [seq_len_q] tensors");
            TORCH_CHECK(k.device() == q.device() and k_scales.device() == q.device() and
                        cu_seq_len_k_start.device() == q.device() and cu_seq_len_k_end.device() == q.device(),
                        "INT8 AVG inputs must be on the same device as q");
        } else if (q_scale.has_value()) {
            TORCH_CHECK(q_scale->scalar_type() == torch::kFloat32, "q_scale must be float32");
            TORCH_CHECK(q_scale->is_contiguous(), "q_scale must be contiguous");
            TORCH_CHECK(q_scale->device() == q.device(), "q_scale must be on the same device as q");
            TORCH_CHECK(q_scale->numel() == 1 or (q_scale->dim() == 1 and q_scale->numel() == seq_len_q),
                        "q_scale must be a scalar or a [seq_len_q] vector");
        }
    } else {
        const auto& [seq_len_, num_heads_] = get_shape<2>(weights);
        DG_HOST_ASSERT(seq_len_q == seq_len_);
        DG_HOST_ASSERT(num_heads == num_heads_);
        TORCH_CHECK(weights.is_contiguous(), "internal weights must be contiguous");
        DG_HOST_ASSERT(weights.scalar_type() == torch::kFloat32 or
                       (logits_dtype == torch::kBFloat16 and weights.scalar_type() == torch::kBFloat16));
        if (logits_dtype == torch::kFloat32)
            TORCH_CHECK(weights.scalar_type() == torch::kFloat32, "fp32 logits requires fp32 weights");
    }
    DG_HOST_ASSERT(cu_seq_len_k_start.size(0) == seq_len_q);
    DG_HOST_ASSERT(cu_seq_len_k_end.size(0) == seq_len_q);
    TORCH_CHECK(q.is_contiguous() and k.is_contiguous(), "q and k must be contiguous");
    TORCH_CHECK(cu_seq_len_k_start.is_contiguous(), "cu_seq_len_k_start must be contiguous");
    TORCH_CHECK(cu_seq_len_k_end.is_contiguous(), "cu_seq_len_k_end must be contiguous");
    DG_HOST_ASSERT(logits_dtype == torch::kFloat32 or logits_dtype == torch::kBFloat16);
    DG_HOST_ASSERT(cu_seq_len_k_start.scalar_type() == torch::kInt32);
    DG_HOST_ASSERT(cu_seq_len_k_end.scalar_type() == torch::kInt32);

    const auto& qk_dtype = q.scalar_type();
    if (is_fp4) {
        DG_HOST_ASSERT(k_sf.has_value());
        TORCH_CHECK(q_sf->dim() == 2 and q_sf->size(0) == seq_len_q and q_sf->size(1) == num_heads,
                    "q_sf must have shape [seq_len_q, num_heads]");
        TORCH_CHECK(k_sf->dim() == 1 and k_sf->size(0) == seq_len_k,
                    "k_sf must have shape [seq_len_k]");
        TORCH_CHECK(q_sf->device() == q.device() and k_sf->device() == q.device(),
                    "q_sf and k_sf must be on the same device as q");
        TORCH_CHECK(q_sf->is_contiguous() and k_sf->is_contiguous(), "q_sf and k_sf must be contiguous");
        DG_HOST_ASSERT(qk_dtype == torch::kInt8 and k.scalar_type() == torch::kInt8);
        DG_HOST_ASSERT(q_sf->scalar_type() == torch::kInt32 and k_sf->scalar_type() == torch::kInt32);
    } else {
        DG_HOST_ASSERT(qk_dtype == torch::kFloat8_e4m3fn or qk_dtype == torch::kInt8);
        DG_HOST_ASSERT(qk_dtype == k.scalar_type());
        DG_HOST_ASSERT(k_scales.size(0) == seq_len_k);
        TORCH_CHECK(k_scales.is_contiguous(), "k_scales must be contiguous");
        DG_HOST_ASSERT(k_scales.scalar_type() == torch::kFloat32);
    }

    return mqa_logits(q, k, k_scales, weights, cu_seq_len_k_start, cu_seq_len_k_end, seq_len_q, seq_len_k, num_heads,
                      head_dim, clean_logits, max_seqlen_k, logits_dtype, is_avg, q_sf, k_sf, q_scale);
}

// Paged MQA logits for FP8/INT8/FP4.
//
// Args:
//   q:              Q tensor.
//                   FP8/INT8: [batch, next_n, num_heads, head_dim],
//                                  dtype = float8_e4m3fn/int8
//                   FP4:           [batch, next_n, num_heads, head_dim_packed], dtype = int8,
//                                  where head_dim_packed = original_head_dim / 2 = 64
//   fused_kv_cache: FP8/INT8: uint8 [num_kv_blocks, page_kv, 1, head_dim + 4]
//                   FP4:      uint8 [num_kv_blocks, page_kv, 1, head_dim_packed + 4]
//                   FP8 AVG:  float8_e4m3fn [num_kv_blocks, page_kv, 1, head_dim] (unscaled)
//                   Each scaled page stores all rows' values first, then all rows' scales:
//                     [page_kv * value_bytes][page_kv * 4 scale bytes].
//                   FP8/INT8 scales are float32; FP4 scales are packed UE8M0 (int32).
//                   The shape above is a storage view, not an interleaved per-row layout.
//                   Page strides may include padding; value/scale views use `as_strided`.
//   weights:        DSA gates [batch * next_n, heads], or INT8 AVG Q scales [batch, next_n, heads].
//                   Unused for FP8/FP4 AVG.
//   context_lens:   int32 [batch_size, next_n]
//   block_table:    int32 [batch_size, max_block_len]
//   schedule_meta:  opaque int32 metadata from `get_paged_mqa_logits_metadata`;
//                   two columns, one row per logical worker plus an end sentinel.
//   max_context_len: output capacity; caller guarantees every context_lens entry
//                    is in [0, max_context_len]
//   clean_logits:   whether to mask out-of-range logits with -inf (unsupported here, see below)
//   logits_dtype:   output logits dtype, float32 or bfloat16
//   q_sf:           UE8M0 scale for Q (FP4 only), int32 [batch, next_n, num_heads].
//                   Packed from uint8 e8m0 (4x uint8 per int32). `nullopt` for FP8/INT8.
//   is_avg:         Explicit reduction mode; INT8 AVG passes its Q scales through weights.
static torch::Tensor paged_mqa_logits_common(const torch::Tensor& q, const torch::Tensor& fused_kv_cache,
                                            const torch::Tensor& weights, const torch::Tensor& context_lens,
                                            const torch::Tensor& block_table, const torch::Tensor& schedule_meta,
                                            int max_context_len, bool clean_logits, torch::ScalarType logits_dtype, bool is_avg = false,
                                            const std::optional<torch::Tensor>& q_sf = std::nullopt,
                                            const std::optional<torch::Tensor>& indices = std::nullopt) {
    TORCH_CHECK(not clean_logits, "clean_logits=True is not supported on PPU");
    const bool is_fp4 = q_sf.has_value();
    check_indexer_arch(q.scalar_type(), is_fp4);
    TORCH_CHECK(max_context_len >= 0, "max_context_len must be nonnegative");
    const auto qk_dtype = q.scalar_type();
    const auto& [batch_size, next_n, num_heads, head_dim] = get_shape<4>(q);
    const bool is_int8_avg = is_avg and not is_fp4 and q.scalar_type() == torch::kInt8;
    check_indexer_num_heads(num_heads, qk_dtype, is_avg);
    check_indexer_head_dim(head_dim, is_fp4);
    const auto& [num_kv_blocks, page_kv, num_heads_kv, kv_last_dim] = get_shape<4>(fused_kv_cache);
    check_paged_mqa_page_size(page_kv);
    const auto& [schedule_meta_size, meta_info_size] = get_shape<2>(schedule_meta);

    // Shared request/page geometry and scheduler metadata.
    DG_HOST_ASSERT(context_lens.dim() == 2);
    DG_HOST_ASSERT(context_lens.size(1) == next_n);
    DG_HOST_ASSERT(batch_size == context_lens.size(0) and batch_size == block_table.size(0));
    DG_HOST_ASSERT(num_heads_kv == 1);
    DG_HOST_ASSERT((schedule_meta_size - 1) % get_num_sms() == 0 and meta_info_size == 2);
    if (is_avg) {
        TORCH_CHECK(1 <= next_n and next_n <= 6, "paged AVG requires next_n in [1, 6]");
    } else {
        TORCH_CHECK(next_n == 1, "paged DSA requires next_n == 1");
    }
    TORCH_CHECK(context_lens.is_contiguous(), "context_lens must be contiguous");
    DG_HOST_ASSERT(context_lens.scalar_type() == torch::kInt32);
    DG_HOST_ASSERT(block_table.stride(1) == 1);
    DG_HOST_ASSERT(block_table.scalar_type() == torch::kInt32);
    TORCH_CHECK(schedule_meta.is_contiguous(), "schedule_meta must be contiguous");
    DG_HOST_ASSERT(schedule_meta.scalar_type() == torch::kInt32);

    // Q and cache storage. A present q_sf selects packed FP4, not INT8 arithmetic.
    TORCH_CHECK(q.is_contiguous(), "q must be contiguous");
    DG_HOST_ASSERT(fused_kv_cache.stride(1) == kv_last_dim);
    DG_HOST_ASSERT(fused_kv_cache.stride(2) == kv_last_dim);
    DG_HOST_ASSERT(fused_kv_cache.stride(3) == 1);
    if (fused_kv_cache.scalar_type() == torch::kFloat8_e4m3fn) {
        TORCH_CHECK(not is_fp4 and is_avg and qk_dtype == torch::kFloat8_e4m3fn and kv_last_dim == head_dim,
                    "unscaled E4M3 cache requires FP8 AVG and shape [pages, page_kv, 1, head_dim]");
        TORCH_CHECK(fused_kv_cache.device() == q.device(), "KV cache must be on the same device as q");
        DG_HOST_ASSERT(fused_kv_cache.stride(0) % 4 == 0);
    } else if (is_fp4) {
        DG_HOST_ASSERT(head_dim == 64);
        DG_HOST_ASSERT(kv_last_dim - head_dim == 4);
        DG_HOST_ASSERT(qk_dtype == torch::kInt8);
        TORCH_CHECK(q_sf->is_contiguous(), "q_sf must be contiguous");
        TORCH_CHECK(q_sf->device() == q.device(), "q_sf must be on the same device as q");
        DG_HOST_ASSERT(q_sf->scalar_type() == torch::kInt32);
        DG_HOST_ASSERT((q_sf->sizes() == std::vector<int64_t>{batch_size, next_n, num_heads}));
        DG_HOST_ASSERT(fused_kv_cache.scalar_type() == torch::kUInt8);
        DG_HOST_ASSERT(fused_kv_cache.stride(0) % 4 == 0);
    } else {
        DG_HOST_ASSERT(head_dim == 64 or head_dim == 128);
        DG_HOST_ASSERT(kv_last_dim == head_dim + 4);
        DG_HOST_ASSERT(qk_dtype == torch::kFloat8_e4m3fn or qk_dtype == torch::kInt8);
        DG_HOST_ASSERT(fused_kv_cache.stride(0) % 4 == 0);
        DG_HOST_ASSERT(fused_kv_cache.scalar_type() == torch::kUInt8);
    }

    DG_HOST_ASSERT(logits_dtype == torch::kFloat32 or logits_dtype == torch::kBFloat16);
    if (is_avg) {
        if (is_int8_avg) {
            check_int8_avg_q(q, weights, logits_dtype);
            TORCH_CHECK(fused_kv_cache.device() == q.device() and context_lens.device() == q.device() and
                        block_table.device() == q.device() and schedule_meta.device() == q.device(),
                        "INT8 AVG inputs must be on the same device as q");
        }
        if (is_fp4)
            TORCH_CHECK(logits_dtype == torch::kBFloat16, "FP4 paged AVG requires bfloat16 logits");
    } else {
        const auto& [batch_size_next_n, num_heads_] = get_shape<2>(weights);
        DG_HOST_ASSERT(batch_size_next_n == batch_size * next_n);
        DG_HOST_ASSERT(num_heads == num_heads_);
        TORCH_CHECK(weights.is_contiguous(), "internal weights must be contiguous");
        DG_HOST_ASSERT(weights.scalar_type() == torch::kFloat32 or
                       (logits_dtype == torch::kBFloat16 and weights.scalar_type() == torch::kBFloat16));
        if (logits_dtype == torch::kFloat32)
            TORCH_CHECK(weights.scalar_type() == torch::kFloat32, "fp32 logits requires fp32 weights");
    }
    return paged_mqa_logits(q, fused_kv_cache, weights, context_lens, block_table, schedule_meta, batch_size, next_n,
                            num_heads, head_dim, num_kv_blocks, page_kv, schedule_meta_size, max_context_len,
                            logits_dtype, is_avg, q_sf, indices);
}

extern "C" {

// 810E AVG: dequantize per-head INT8 dot products, ReLU, sum heads, scale by 1/sqrt(D).
// q.second: nonnegative, contiguous float32 q.shape[:-1]; KV uses per-token float32 scales.
torch::Tensor int8_mqa_avg_logits(const std::pair<torch::Tensor, torch::Tensor>& q,
                                  const std::pair<torch::Tensor, torch::Tensor>& kv,
                                  const torch::Tensor& cu_seq_len_k_start, const torch::Tensor& cu_seq_len_k_end,
                                  int max_seqlen_k) {
    TORCH_CHECK(max_seqlen_k > 0, "INT8 AVG requires compressed logits (max_seqlen_k > 0)");
    TORCH_CHECK(q.first.scalar_type() == torch::kInt8, "INT8 AVG requires int8 Q");
    return mqa_logits_common(q.first, kv.first, kv.second, q.second, cu_seq_len_k_start, cu_seq_len_k_end,
                              false, max_seqlen_k, torch::kBFloat16, /*is_avg=*/true);
}

torch::Tensor int8_paged_mqa_avg_logits(const std::pair<torch::Tensor, torch::Tensor>& q,
                                        const torch::Tensor& fused_kv_cache, const torch::Tensor& context_lens,
                                        const torch::Tensor& block_table, const torch::Tensor& schedule_meta,
                                        int max_context_len) {
    TORCH_CHECK(q.first.scalar_type() == torch::kInt8, "INT8 AVG requires int8 Q");
    return paged_mqa_logits_common(q.first, fused_kv_cache, q.second, context_lens, block_table, schedule_meta,
                                   max_context_len, false, torch::kBFloat16, /*is_avg=*/true);
}

// Legacy FP8: ordinary per-token KV scale, FP32 gates and output.
torch::Tensor fp8_mqa_logits(const torch::Tensor& q, const std::pair<torch::Tensor, torch::Tensor>& kv,
                             const torch::Tensor& weights, const torch::Tensor& cu_seq_len_k_start,
                             const torch::Tensor& cu_seq_len_k_end, bool clean_logits = false, int max_seqlen_k = 0) {
    TORCH_CHECK(not clean_logits, "clean_logits=True is not supported on PPU");
    TORCH_CHECK(q.scalar_type() == torch::kFloat8_e4m3fn, "legacy FP8 requires e4m3 Q");
    return mqa_logits_common(q, kv.first, kv.second, checked_weights(weights, q, torch::kFloat32),
                             cu_seq_len_k_start, cu_seq_len_k_end, false, max_seqlen_k, torch::kFloat32);
}

// 810E legacy INT8 retains both output dtypes for its prefill top-k paths.
torch::Tensor int8_mqa_logits(const torch::Tensor& q, const std::pair<torch::Tensor, torch::Tensor>& kv,
                              const torch::Tensor& weights, const torch::Tensor& cu_seq_len_k_start,
                              const torch::Tensor& cu_seq_len_k_end, bool clean_logits = false, int max_seqlen_k = 0) {
    TORCH_CHECK(not clean_logits, "clean_logits=True is not supported on PPU");
    TORCH_CHECK(q.scalar_type() == torch::kInt8, "legacy INT8 requires int8 Q");
    const auto logits_dtype = weights.scalar_type();
    TORCH_CHECK(logits_dtype == torch::kFloat32 or logits_dtype == torch::kBFloat16,
                "INT8 weights must be float32 or bfloat16");
    return mqa_logits_common(q, kv.first, kv.second, checked_weights(weights, q, logits_dtype),
                             cu_seq_len_k_start, cu_seq_len_k_end, false, max_seqlen_k, logits_dtype);
}

// Upstream-compatible signature, MXFP4-only on PPU1.5. AVG is separate.
torch::Tensor fp8_fp4_mqa_logits(const std::pair<torch::Tensor, std::optional<torch::Tensor>>& q,
                                 const std::pair<torch::Tensor, torch::Tensor>& kv, const torch::Tensor& weights,
                                 const torch::Tensor& cu_seq_len_k_start, const torch::Tensor& cu_seq_len_k_end,
                                 int max_seqlen_k, const std::optional<torch::Tensor>& schedule_meta = std::nullopt) {
    TORCH_CHECK(q.second.has_value() and q.first.scalar_type() == torch::kInt8,
                "PPU fp8_fp4_mqa_logits supports MXFP4 only; use fp8_mqa_logits for ordinary FP8");
    TORCH_CHECK(max_seqlen_k > 0, "MXFP4 requires max_seqlen_k > 0");
    // schedule_meta is accepted for API compatibility and intentionally ignored.
    const auto empty = torch::empty({0}, q.first.options().dtype(torch::kFloat32));
    return mqa_logits_common(q.first, kv.first, empty, checked_weights(weights, q.first, torch::kBFloat16),
                             cu_seq_len_k_start, cu_seq_len_k_end, false, max_seqlen_k, torch::kBFloat16, /*is_avg=*/false, q.second, kv.second);
}

// Unified FP8/FP4 avg entry point (non-paged, FP8 H4 / FP4 H4 or H8), with the same q/kv tuples
// as the quantized inputs and no weights input. FP4 q_sf/k_sf are consumed by MMA;
// q_scale is an independent optional scalar or per-Q-row multiplier after reduction.
// Normalization uses the logical head dimension (128 for packed FP4), with no /num_heads.
// Fixed BF16 output. Use fp8_mqa_avg_logits for FP8 with selectable output dtype.
// All inputs require max_seqlen_k > 0; no cleaning parameter.
torch::Tensor fp8_fp4_mqa_avg_logits(const std::pair<torch::Tensor, std::optional<torch::Tensor>>& q,
                                     const std::pair<torch::Tensor, torch::Tensor>& kv,
                                     const torch::Tensor& cu_seq_len_k_start, const torch::Tensor& cu_seq_len_k_end,
                                     int max_seqlen_k,
                                     const std::optional<torch::Tensor>& q_scale = std::nullopt) {
    TORCH_CHECK(max_seqlen_k > 0, "AVG requires max_seqlen_k > 0");
    const auto& empty = torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat32).device(q.first.device()));
    if (q.second.has_value()) {
        DG_HOST_ASSERT(q.first.scalar_type() == torch::kInt8);
        return mqa_logits_common(q.first, kv.first, empty, empty, cu_seq_len_k_start, cu_seq_len_k_end, false,
                                 max_seqlen_k, torch::kBFloat16, /*is_avg=*/true, q.second, kv.second, q_scale);
    }
    DG_HOST_ASSERT(q.first.scalar_type() == torch::kFloat8_e4m3fn);
    return mqa_logits_common(q.first, kv.first, kv.second, empty, cu_seq_len_k_start, cu_seq_len_k_end, false,
                             max_seqlen_k, torch::kBFloat16, /*is_avg=*/true, std::nullopt, std::nullopt, q_scale);
}

// Backward-compatible FP8-only entry: sum_h(ReLU(dot(q_h, k))) * k_scale / sqrt(head_dim),
// with an optional q_scale (scalar broadcast or per-Q-row vector).
torch::Tensor fp8_mqa_avg_logits(const torch::Tensor& q, const std::pair<torch::Tensor, torch::Tensor>& kv_s,
                                 const torch::Tensor& cu_seq_len_k_start, const torch::Tensor& cu_seq_len_k_end,
                                 int max_seqlen_k,
                                 const std::optional<torch::Tensor>& q_scale = std::nullopt,
                                 torch::ScalarType logits_dtype = torch::kBFloat16) {
    TORCH_CHECK(q.scalar_type() == torch::kFloat8_e4m3fn, "FP8 AVG requires e4m3 Q");
    TORCH_CHECK(max_seqlen_k > 0, "AVG requires max_seqlen_k > 0");
    const auto empty = torch::empty({0}, q.options().dtype(torch::kFloat32));
    return mqa_logits_common(q, kv_s.first, kv_s.second, empty, cu_seq_len_k_start, cu_seq_len_k_end, false,
                             max_seqlen_k, logits_dtype, /*is_avg=*/true, std::nullopt, std::nullopt, q_scale);
}

// MXFP4-only paged AVG (4 or 8 heads, unity mode: no additional q_scale).
// FP4 uses packed head_dim = 64 (logical head_dim = 128) and mandatory q_sf;
// Ordinary FP8 uses the separate fp8_paged_mqa_avg_logits entry point.
// Fixed BF16 output.
// Build FP4 AVG metadata with metadata_extra=(next_n, num_heads, 128, torch::kInt8).
torch::Tensor fp8_fp4_paged_mqa_avg_logits(const std::pair<torch::Tensor, std::optional<torch::Tensor>>& q,
                                           const torch::Tensor& fused_kv_cache,
                                           const torch::Tensor& context_lens, const torch::Tensor& block_table,
                                           const torch::Tensor& schedule_meta, int max_context_len,
                                           const std::optional<torch::Tensor>& indices = std::nullopt) {
    TORCH_CHECK(q.second.has_value() and q.first.scalar_type() == torch::kInt8,
                "PPU fp8_fp4_paged_mqa_avg_logits supports MXFP4 only; use fp8_paged_mqa_avg_logits for ordinary FP8");
    TORCH_CHECK(not indices.has_value(), "AVG does not support request indices");
    const auto& empty = torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat32).device(q.first.device()));
    return paged_mqa_logits_common(q.first, fused_kv_cache, empty, context_lens, block_table, schedule_meta,
                                   max_context_len, false, torch::kBFloat16, /*is_avg=*/true, q.second);
}

// Backward-compatible FP8-only paged AVG entry.
torch::Tensor fp8_paged_mqa_avg_logits(const torch::Tensor& q, const torch::Tensor& fused_kv_cache,
                                       const torch::Tensor& context_lens, const torch::Tensor& block_table,
                                       const torch::Tensor& schedule_meta, int max_context_len,
                                       const std::optional<torch::Tensor>& indices = std::nullopt,
                                       torch::ScalarType logits_dtype = torch::kBFloat16) {
    TORCH_CHECK(q.scalar_type() == torch::kFloat8_e4m3fn, "FP8 AVG requires e4m3 Q");
    TORCH_CHECK(not indices.has_value(), "AVG does not support request indices");
    const auto empty = torch::empty({0}, q.options().dtype(torch::kFloat32));
    return paged_mqa_logits_common(q, fused_kv_cache, empty, context_lens, block_table,
                                   schedule_meta, max_context_len, false, logits_dtype, /*is_avg=*/true);
}

// metadata_extra = (next_n, num_heads, logical_head_dim, qk_dtype).
// torch::kInt8 means packed MXFP4 on M890, but true INT8 on 810E.
// FP8 uses torch::kFloat8_e4m3fn on M890. Derive packed storage internally.
// metadata_extra is mandatory on PPU0010/PPU0015; None is rejected.
// Pass metadata_extra by keyword; the fourth positional argument is indices.
torch::Tensor get_paged_mqa_logits_metadata(
    const torch::Tensor& context_lens, int page_kv, int num_sms, std::optional<torch::Tensor> indices = std::nullopt,
    std::optional<std::tuple<int, int, int, torch::ScalarType>> metadata_extra = std::nullopt) {
    check_paged_mqa_page_size(page_kv);
    check_row_indices(indices, context_lens);
    TORCH_CHECK(metadata_extra.has_value(),
                "metadata_extra=(next_n, num_heads, logical_head_dim, qk_dtype) is required on PPU0010/PPU0015; "
                "omitting it can cause severe scheduling performance degradation");
    DG_HOST_ASSERT(context_lens.dim() == 2);
    const int batch_size = context_lens.size(0);
    DG_HOST_ASSERT(context_lens.scalar_type() == torch::kInt32);
    TORCH_CHECK(context_lens.is_contiguous(), "context_lens must be contiguous");
    TORCH_CHECK(context_lens.size(1) >= 1 and context_lens.size(1) <= 6, "next_n must be in [1, 6]");
    TORCH_CHECK(num_sms > 0, "num_sms must be positive");
    const auto& [n, h, d, qk_dtype] = *metadata_extra;
    TORCH_CHECK(n == context_lens.size(1), "metadata_extra next_n must match context_lens");
    TORCH_CHECK(h == 4 or h == 8 or h == 32 or h == 64,
                "metadata_extra num_heads must be 4, 8, 32 or 64");
    const auto arch = get_ppu_arch();
    const bool is_avg = h == 4 or (h == 8 and qk_dtype == torch::kInt8);
    TORCH_CHECK(is_avg or n == 1, "weighted paged metadata requires next_n == 1");
    const bool is_fp4_weighted = arch == AC_PPU0015 and qk_dtype == torch::kInt8 and not is_avg;
    if (is_avg and arch == AC_PPU0010) {
        TORCH_CHECK(d == 128, "INT8 AVG metadata requires head_dim=128");
        TORCH_CHECK(not indices.has_value(), "INT8 AVG metadata does not support indices");
    }
    TORCH_CHECK((arch == AC_PPU0010 and qk_dtype == torch::kInt8) or
                (arch == AC_PPU0015 and (qk_dtype == torch::kInt8 or qk_dtype == torch::kFloat8_e4m3fn)),
                "metadata_extra qk_dtype: 810E supports torch.int8 (INT8); "
                "M890 supports torch.int8 (MXFP4) or torch.float8_e4m3fn (FP8)");
    TORCH_CHECK(d == 64 or d == 128,
                "metadata_extra requires logical head_dim=64 or 128");
    TORCH_CHECK(not (arch == AC_PPU0015 and qk_dtype == torch::kInt8) or d == 128,
                "M890 MXFP4 metadata_extra requires logical head_dim=128, not packed head_dim=64");
    TORCH_CHECK(not is_fp4_weighted or indices.has_value(),
                "MXFP4 paged metadata requires per-query request indices for weighted logits");
    // shared memory limit
    TORCH_CHECK(batch_size > 0 and batch_size <= 65536, "batch_size must be in [1, 65536]");

    return paged_mqa_logits_metadata(context_lens, batch_size, page_kv, num_sms, *metadata_extra, indices);
}

torch::Tensor fp8_paged_mqa_logits(const torch::Tensor& q, const torch::Tensor& kv_cache,
                                   const torch::Tensor& weights, const torch::Tensor& context_lens,
                                   const torch::Tensor& block_table, const torch::Tensor& schedule_meta,
                                   int max_context_len, bool clean_logits = false,
                                   const std::optional<torch::Tensor>& indices = std::nullopt) {
    TORCH_CHECK(not clean_logits, "clean_logits=True is not supported on PPU");
    TORCH_CHECK(q.scalar_type() == torch::kFloat8_e4m3fn, "legacy FP8 requires e4m3 Q");
    check_row_indices(indices, context_lens);
    return paged_mqa_logits_common(q, kv_cache, checked_weights(weights, q, torch::kFloat32),
                                   context_lens, block_table, schedule_meta, max_context_len, false,
                                   torch::kFloat32, /*is_avg=*/false, std::nullopt, indices);
}

torch::Tensor int8_paged_mqa_logits(const torch::Tensor& q, const torch::Tensor& kv_cache,
                                    const torch::Tensor& weights, const torch::Tensor& context_lens,
                                    const torch::Tensor& block_table, const torch::Tensor& schedule_meta,
                                    int max_context_len, bool clean_logits = false,
                                    const std::optional<torch::Tensor>& indices = std::nullopt) {
    TORCH_CHECK(not clean_logits, "clean_logits=True is not supported on PPU");
    check_row_indices(indices, context_lens);
    TORCH_CHECK(q.scalar_type() == torch::kInt8, "legacy INT8 requires int8 Q");
    const auto logits_dtype = weights.scalar_type();
    TORCH_CHECK(logits_dtype == torch::kFloat32 or logits_dtype == torch::kBFloat16,
                "INT8 weights must be float32 or bfloat16");
    return paged_mqa_logits_common(q, kv_cache, checked_weights(weights, q, logits_dtype),
                                   context_lens, block_table, schedule_meta, max_context_len, false, logits_dtype, /*is_avg=*/false, std::nullopt, indices);
}

torch::Tensor fp8_fp4_paged_mqa_logits(const std::pair<torch::Tensor, std::optional<torch::Tensor>>& q,
                                       const torch::Tensor& kv_cache, const torch::Tensor& weights,
                                       const torch::Tensor& context_lens, const torch::Tensor& block_table,
                                       const torch::Tensor& schedule_meta, int max_context_len,
                                       const std::optional<torch::Tensor>& indices = std::nullopt) {
    TORCH_CHECK(q.second.has_value() and q.first.scalar_type() == torch::kInt8,
                "PPU fp8_fp4_paged_mqa_logits supports MXFP4 only");
    TORCH_CHECK(indices.has_value(), "MXFP4 paged logits require per-query request indices");
    check_row_indices(indices, context_lens);
    return paged_mqa_logits_common(q.first, kv_cache, checked_weights(weights, q.first, torch::kBFloat16),
                                   context_lens, block_table, schedule_meta, max_context_len, false,
                                   torch::kBFloat16, /*is_avg=*/false, q.second, indices);
}

// ---- Sparse MQA logits (DeepSeek V4.1 DSA indexer; ported from open-source 26/09) ----
// MXFP4 and non-paged INT8 share the metadata layout and selected-block semantics.
//
// `sparse_kv_block_indices[num_q_tokens, num_max_sparse_blocks]` holds, per token, a
// strictly-increasing prefix of its selected absolute KV block ids (each block covers
// `sparse_block_kv` tokens anchored to the global token grid; with `use_unaligned_ks` the anchor
// carries a `ks % sparse_block_kv` offset). The valid count is inferred from the KV length:
// min(num_max_sparse_blocks, ceil_div(kv_end - kv_start, sparse_block_kv)); the tail padding is
// never read. Output logits are slot-compacted bf16: column = slot * sparse_block_kv + token_in_block.
static void check_sparse_metadata_arch() {
    const auto arch = get_ppu_arch();
    TORCH_CHECK(arch == AC_PPU0010 or arch == AC_PPU0015,
                "sparse metadata requires 810E (INT8) or M890 (MXFP4)");
}

torch::Tensor get_sparse_mqa_logits_metadata(const torch::Tensor& cu_seq_len_k_start,
                                             const torch::Tensor& cu_seq_len_k_end,
                                             int num_kv_tokens,
                                             const torch::Tensor& sparse_kv_block_indices,
                                             torch::ScalarType qk_dtype,
                                             int sparse_block_kv, bool use_unaligned_ks = false) {
    check_sparse_metadata_arch();
    const int num_q_tokens = static_cast<int>(cu_seq_len_k_start.size(0));
    DG_HOST_ASSERT(num_q_tokens > 0 and cu_seq_len_k_end.size(0) == num_q_tokens);
    DG_HOST_ASSERT(cu_seq_len_k_start.scalar_type() == torch::kInt32 and cu_seq_len_k_end.scalar_type() == torch::kInt32);
    DG_HOST_ASSERT(cu_seq_len_k_start.is_contiguous() and cu_seq_len_k_end.is_contiguous());
    DG_HOST_ASSERT(sparse_kv_block_indices.dim() == 2 and sparse_kv_block_indices.size(0) == num_q_tokens);
    DG_HOST_ASSERT(sparse_kv_block_indices.scalar_type() == torch::kInt32 and sparse_kv_block_indices.is_contiguous());
    DG_HOST_ASSERT(num_kv_tokens > 0);
    DG_HOST_ASSERT(sparse_block_kv == 8 or sparse_block_kv == 16);
    sparse_mqa_logits::get_sparse_split_kv(qk_dtype);  // Packed MXFP4 and INT8 both use torch.int8.
    const int num_max_sparse_blocks = static_cast<int>(sparse_kv_block_indices.size(1));
    const int64_t num_metadata_bytes = sparse_mqa_logits::get_num_sparse_metadata_bytes(
        num_q_tokens, num_max_sparse_blocks, sparse_block_kv, sparse_mqa_logits::get_num_sparse_slots());
    auto metadata = torch::empty({num_metadata_bytes},
                                 sparse_kv_block_indices.options().dtype(torch::kUInt8));
    auto& workspace = sparse_mqa_logits::get_sparse_workspace(metadata.options(), num_q_tokens);
    sparse_mqa_logits::launch_sparse_mqa_logits_metadata(
        metadata, workspace, static_cast<uint32_t>(num_q_tokens), static_cast<uint32_t>(num_kv_tokens),
        static_cast<uint32_t>(num_max_sparse_blocks), static_cast<uint32_t>(sparse_block_kv),
        reinterpret_cast<const uint32_t*>(cu_seq_len_k_start.data_ptr<int>()),
        reinterpret_cast<const uint32_t*>(cu_seq_len_k_end.data_ptr<int>()),
        reinterpret_cast<const uint32_t*>(sparse_kv_block_indices.data_ptr<int>()),
        use_unaligned_ks);
    return metadata;
}

// Shared host-only validation; never inspect device metadata or synchronize the stream.
static void check_sparse_mqa_alignment(const torch::Tensor& tensor, const char* name) {
    TORCH_CHECK(reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0,
                name, " base address must be 16-byte aligned");
}

static constexpr int64_t kSparseKVPageStrideAlignment = 128;

static void check_sparse_mqa_dimensions(int64_t num_q_tokens, int64_t num_max_sparse_blocks,
                                        int sparse_block_kv) {
    TORCH_CHECK(num_q_tokens > 0 and num_q_tokens <= (1 << 20),
                "num_q_tokens must be in [1, 1048576], matching the sparse metadata workspace");
    TORCH_CHECK(num_max_sparse_blocks > 0 and num_max_sparse_blocks % 4 == 0 and num_max_sparse_blocks <= 4096,
                "num_max_sparse_blocks must be a positive multiple of 4, at most 4096");
    TORCH_CHECK(sparse_block_kv == 8 or sparse_block_kv == 16, "sparse_block_kv must be 8 or 16");
}

static int check_int8_sparse_mqa_inputs(const torch::Tensor& q, const torch::Tensor& weights,
                                       const torch::Tensor& metadata, int num_max_sparse_blocks,
                                       int sparse_block_kv, bool is_paged) {
    TORCH_CHECK(q.is_cuda() and q.scalar_type() == torch::kInt8 and q.is_contiguous(),
                "q must be a contiguous INT8 device tensor");
    const bool valid_shape = is_paged
        ? q.dim() == 4 and q.size(1) == 1 and q.size(2) == sparse_mqa_logits::kNumHeads and
          q.size(3) == sparse_mqa_logits::kHeadDim
        : q.dim() == 3 and q.size(1) == sparse_mqa_logits::kNumHeads and
          q.size(2) == sparse_mqa_logits::kHeadDim;
    TORCH_CHECK(valid_shape, is_paged ? "q must have shape [num_q_tokens, 1, 32, 128]"
                                     : "q must have shape [num_q_tokens, 32, 128]");
    check_sparse_mqa_dimensions(q.size(0), num_max_sparse_blocks, sparse_block_kv);
    TORCH_CHECK(weights.scalar_type() == torch::kBFloat16 and weights.is_contiguous() and
                weights.dim() == 2 and weights.size(0) == q.size(0) and
                weights.size(1) == sparse_mqa_logits::kNumHeads,
                "weights must be contiguous bfloat16 with shape [num_q_tokens, 32]");
    TORCH_CHECK(metadata.scalar_type() == torch::kUInt8 and metadata.is_contiguous() and metadata.dim() == 1,
                "metadata must be a contiguous one-dimensional uint8 tensor");
    check_sparse_mqa_alignment(q, "q");
    check_sparse_mqa_alignment(weights, "weights");
    check_sparse_mqa_alignment(metadata, "metadata");
    return static_cast<int>(q.size(0));
}

// Uses the caller-selected current device. Capacity checks do not validate metadata contents.
static void check_int8_sparse_mqa_metadata(const torch::Tensor& metadata, int num_q_tokens,
                                          int num_max_sparse_blocks, int sparse_block_kv, bool is_paged) {
    const auto [arch_major, arch_minor] = device_runtime->get_arch_pair();
    TORCH_CHECK(arch_major == 8 and arch_minor == 0,
                "INT8 sparse MQA requires PPU0010 (device capability 8.0)");
    const int num_slots = sparse_mqa_logits::get_num_sparse_slots();
    TORCH_CHECK(num_slots > 0, "sparse metadata requires a positive schedule slot count");
    const int64_t num_metadata_bytes = sparse_mqa_logits::get_num_sparse_metadata_bytes(
        num_q_tokens, num_max_sparse_blocks, sparse_block_kv, num_slots, is_paged);
    TORCH_CHECK(metadata.numel() >= num_metadata_bytes,
                "metadata is smaller than the buffer produced for these sparse dimensions");
}

// Paged counterpart: KV windows are [0, context_lens[q]) per token; the physical location of a
// selected logical block resolves through `block_table` (one row per Q token). `indices[q]` is
// the request id of token q — Q blocks (kBlockQ = 2) only pair tokens of the same request. No
// unaligned-ks support (pages are whole sparse blocks by construction). Paired tokens must
// share the same page mapping; the merge resolves their blocks using the first token's row.
torch::Tensor get_paged_sparse_mqa_logits_metadata(const torch::Tensor& context_lens,
                                                   const torch::Tensor& block_table,
                                                   const torch::Tensor& indices, int page_kv,
                                                   const torch::Tensor& sparse_kv_block_indices,
                                                   torch::ScalarType qk_dtype, int sparse_block_kv) {
    TORCH_CHECK(context_lens.is_cuda() and context_lens.scalar_type() == torch::kInt32 and
                context_lens.is_contiguous() and
                (context_lens.dim() == 1 or (context_lens.dim() == 2 and context_lens.size(1) == 1)),
                "context_lens must be a contiguous int32 device tensor with shape [num_q_tokens] or [num_q_tokens, 1]");
    const int64_t num_q_tokens = context_lens.size(0);
    TORCH_CHECK(block_table.scalar_type() == torch::kInt32 and block_table.dim() == 2 and
                block_table.size(0) == num_q_tokens and block_table.size(1) > 0 and block_table.stride(1) == 1,
                "block_table must be int32 with shape [num_q_tokens, max_pages], max_pages > 0 and column stride 1");
    const int64_t block_table_width = block_table.size(1);
    const int64_t block_table_stride = block_table.stride(0);
    TORCH_CHECK(block_table_width <= std::numeric_limits<uint32_t>::max(), "block_table width must fit uint32");
    TORCH_CHECK(block_table_stride > 0 and block_table_stride <= std::numeric_limits<uint32_t>::max(),
                "block_table row stride must fit uint32");
    TORCH_CHECK(num_q_tokens <= 1 or block_table_stride >= block_table_width, "block_table rows must not overlap");
    TORCH_CHECK(indices.scalar_type() == torch::kInt32 and indices.is_contiguous() and
                indices.dim() == 1 and indices.size(0) == num_q_tokens,
                "indices must be contiguous int32 request IDs with shape [num_q_tokens]");
    TORCH_CHECK(sparse_kv_block_indices.scalar_type() == torch::kInt32 and
                sparse_kv_block_indices.is_contiguous() and sparse_kv_block_indices.dim() == 2 and
                sparse_kv_block_indices.size(0) == num_q_tokens,
                "sparse_kv_block_indices must be contiguous int32 with shape [num_q_tokens, max_sparse_blocks]");
    check_sparse_mqa_dimensions(num_q_tokens, sparse_kv_block_indices.size(1), sparse_block_kv);
    TORCH_CHECK(page_kv > 0 and page_kv % sparse_block_kv == 0,
                "page_kv must be positive and divisible by sparse_block_kv");
    TORCH_CHECK(qk_dtype == torch::kInt8, "paged sparse metadata requires torch.int8 for packed MXFP4 or INT8");
    check_sparse_metadata_arch();
    const int num_max_sparse_blocks = static_cast<int>(sparse_kv_block_indices.size(1));
    const int num_slots = sparse_mqa_logits::get_num_sparse_slots();
    TORCH_CHECK(num_slots > 0, "sparse metadata requires a positive schedule slot count");
    const int64_t num_metadata_bytes = sparse_mqa_logits::get_num_sparse_metadata_bytes(
        num_q_tokens, num_max_sparse_blocks, sparse_block_kv, num_slots,
        /*is_paged=*/true);
    auto metadata = torch::empty({num_metadata_bytes},
                                 sparse_kv_block_indices.options().dtype(torch::kUInt8));
    auto& workspace = sparse_mqa_logits::get_sparse_workspace(metadata.options(), num_q_tokens);
    sparse_mqa_logits::launch_sparse_mqa_logits_metadata(
        metadata, workspace, static_cast<uint32_t>(num_q_tokens), /*num_kv_tokens=*/1,
        static_cast<uint32_t>(num_max_sparse_blocks), static_cast<uint32_t>(sparse_block_kv),
        /*cu_seq_len_k_start=*/nullptr, /*cu_seq_len_k_end=*/nullptr,
        reinterpret_cast<const uint32_t*>(sparse_kv_block_indices.data_ptr<int>()),
        /*use_unaligned_ks=*/false,
        /*is_paged=*/true, static_cast<uint32_t>(page_kv),
        reinterpret_cast<const uint32_t*>(context_lens.data_ptr<int>()),
        reinterpret_cast<const uint32_t*>(block_table.data_ptr<int>()),
        static_cast<uint32_t>(block_table_width), static_cast<uint32_t>(block_table_stride),
        reinterpret_cast<const uint32_t*>(indices.data_ptr<int>()));
    return metadata;
}

// Computes logits only on the per-token selected KV blocks prebuilt in `metadata` (by
// `get_sparse_mqa_logits_metadata`). Layout constraints mirror the open-source 26/09 API:
// heads=32 / head_dim=128 are layout constants; weights must be bf16.
torch::Tensor fp8_fp4_sparse_mqa_logits(const std::pair<torch::Tensor, torch::Tensor>& q,
                                        const std::pair<torch::Tensor, torch::Tensor>& kv,
                                        const torch::Tensor& weights_input, const torch::Tensor& metadata,
                                        int num_max_sparse_blocks, int sparse_block_kv,
                                        bool use_unaligned_ks = false) {
    check_indexer_arch(torch::kInt8, true);
    DG_HOST_ASSERT(num_max_sparse_blocks > 0 and num_max_sparse_blocks % 4 == 0 and num_max_sparse_blocks <= 4096);
    DG_HOST_ASSERT(sparse_block_kv == 8 or sparse_block_kv == 16);
    const auto& q_fp = q.first;
    check_sparse_mqa_alignment(weights_input, "weights");
    const auto weights = checked_weights(weights_input, q_fp, torch::kBFloat16);
    const auto& q_sf = q.second;
    const auto& kv_fp = kv.first;
    const auto& kv_sf = kv.second;
    TORCH_CHECK(q_fp.dim() == 3 and kv_fp.dim() == 2, "sparse Q/K must have rank 3/2");
    TORCH_CHECK(q_fp.size(1) == sparse_mqa_logits::kNumHeads, "sparse indexer requires num_heads=32");
    check_indexer_head_dim(q_fp.size(2), true);
    check_indexer_head_dim(kv_fp.size(1), true);
    DG_HOST_ASSERT(q_fp.scalar_type() == torch::kInt8 and q_fp.is_contiguous());
    DG_HOST_ASSERT(kv_fp.scalar_type() == torch::kInt8 and kv_fp.is_contiguous());
    const auto q_shape = q_fp.sizes();  // [num_q_tokens, kNumHeads, kHeadDim / 2]
    const int num_q_tokens = static_cast<int>(q_shape[0]);
    DG_HOST_ASSERT(q_shape.size() == 3 and
                   q_shape[1] == static_cast<int64_t>(sparse_mqa_logits::kNumHeads) and
                   q_shape[2] == static_cast<int64_t>(sparse_mqa_logits::kHeadDim / 2));
    DG_HOST_ASSERT(q_sf.scalar_type() == torch::kInt32 and q_sf.is_contiguous() and
                   q_sf.dim() == 2 and q_sf.size(0) == num_q_tokens and
                   q_sf.size(1) == static_cast<int64_t>(sparse_mqa_logits::kNumHeads));
    DG_HOST_ASSERT(kv_fp.dim() == 2 and kv_fp.size(1) == sparse_mqa_logits::kHeadDim / 2);
    DG_HOST_ASSERT(kv_sf.scalar_type() == torch::kInt32 and kv_sf.is_contiguous() and kv_sf.numel() == kv_fp.size(0));
    DG_HOST_ASSERT(weights.scalar_type() == torch::kBFloat16 and weights.is_contiguous() and
                   weights.dim() == 2 and weights.size(0) == num_q_tokens and
                   weights.size(1) == static_cast<int64_t>(sparse_mqa_logits::kNumHeads));
    DG_HOST_ASSERT(metadata.scalar_type() == torch::kUInt8 and metadata.is_contiguous() and metadata.dim() == 1 and
                   // Skip full header validation to avoid synchronizing the stream
                   metadata.numel() >= static_cast<int64_t>(sizeof(sparse_mqa_logits::MetadataHeader)));
    check_sparse_mqa_alignment(q_fp, "q[0]");
    check_sparse_mqa_alignment(q_sf, "q[1]");
    check_sparse_mqa_alignment(kv_fp, "kv[0]");
    check_sparse_mqa_alignment(kv_sf, "kv[1]");
    check_sparse_mqa_alignment(metadata, "metadata");
    const int num_output_tokens = num_max_sparse_blocks * sparse_block_kv;
    const int logits_stride = align(num_output_tokens, 512);  // 1024B row alignment for bf16
    // The FP4 epilogue computes element offsets in uint32_t (not byte offsets).
    TORCH_CHECK(q_fp.size(0) <= (int64_t{1} << 32) / logits_stride,
                "MXFP4 sparse MQA requires Q * logits_stride <= 2^32 for uint32 output addressing; ",
                "got Q=", q_fp.size(0), ", logits_stride=", logits_stride);
    auto logits = torch::empty({align(num_q_tokens, static_cast<int>(sparse_mqa_logits::kBlockQ)), logits_stride},
                               q_fp.options().dtype(torch::kBFloat16));
    logits = logits.slice(0, 0, num_q_tokens);
    sparse_mqa_logits::launch_fp4_sparse_mqa_logits(
        q_fp, q_sf, kv_fp, kv_sf, weights, metadata, logits,
        static_cast<uint32_t>(logits_stride), static_cast<uint32_t>(sparse_block_kv),
        static_cast<uint32_t>(num_q_tokens), static_cast<uint32_t>(kv_fp.size(0)),
        static_cast<uint32_t>(num_max_sparse_blocks), use_unaligned_ks);
    return logits.slice(1, 0, num_output_tokens);
}

// INT8 counterpart with the dense INT8 scale contract: Q scales have already been folded into
// the bf16 weights; kv_s.second contains positive float32 per-token K scales. The result retains
// the sparse slot order and 512-element row padding. Invalid slots and padding are unspecified.
torch::Tensor int8_sparse_mqa_logits(const torch::Tensor& q,
                                     const std::pair<torch::Tensor, torch::Tensor>& kv_s,
                                     const torch::Tensor& weights, const torch::Tensor& metadata,
                                     int num_max_sparse_blocks, int sparse_block_kv,
                                     bool use_unaligned_ks = false) {
    const auto& k = kv_s.first;
    const auto& k_scales = kv_s.second;
    const int num_q_tokens = check_int8_sparse_mqa_inputs(
        q, weights, metadata, num_max_sparse_blocks, sparse_block_kv, /*is_paged=*/false);
    TORCH_CHECK(k.scalar_type() == torch::kInt8 and k.is_contiguous() and
                k.dim() == 2 and k.size(1) == sparse_mqa_logits::kHeadDim,
                "kv_s[0] must be contiguous INT8 with shape [num_kv_tokens, 128]");
    TORCH_CHECK(k.size(0) > 0 and k.size(0) <= std::numeric_limits<int>::max(),
                "num_kv_tokens must be in [1, INT_MAX]");
    TORCH_CHECK(k_scales.scalar_type() == torch::kFloat32 and k_scales.is_contiguous() and
                k_scales.dim() == 1 and k_scales.size(0) == k.size(0),
                "kv_s[1] must be contiguous float32 with shape [num_kv_tokens]");
    check_sparse_mqa_alignment(k, "kv_s[0]");
    check_sparse_mqa_alignment(k_scales, "kv_s[1]");

    check_int8_sparse_mqa_metadata(
        metadata, num_q_tokens, num_max_sparse_blocks, sparse_block_kv, /*is_paged=*/false);
    const int logits_stride = align(num_max_sparse_blocks * sparse_block_kv, 512);
    auto logits = torch::empty({align(num_q_tokens, static_cast<int>(sparse_mqa_logits::kBlockQ)), logits_stride},
                               q.options().dtype(torch::kBFloat16)).slice(0, 0, num_q_tokens);
    sparse_mqa_logits::launch_int8_sparse_mqa_logits(
        q, k, k_scales, weights, metadata, logits, static_cast<uint32_t>(logits_stride),
        static_cast<uint32_t>(sparse_block_kv), static_cast<uint32_t>(num_q_tokens),
        static_cast<uint32_t>(k.size(0)), static_cast<uint32_t>(num_max_sparse_blocks), use_unaligned_ks);
    return logits;
}

// Native paged INT8 storage uses a uint8 container of shape [pages, page_kv, 1, 132].
// Each page is SoA: page_kv * 128 signed K bytes, then page_kv float32 K scales.
// Q scales are already folded into BF16 weights. The scale values must be positive and
// finite; their device contents are not inspected here. Metadata must come from the paged
// builder with matching page/block/slot settings. Invalid slots and row padding are unspecified.
torch::Tensor int8_paged_sparse_mqa_logits(const torch::Tensor& q, const torch::Tensor& kv_cache,
                                           const torch::Tensor& weights, const torch::Tensor& metadata,
                                           int num_max_sparse_blocks, int sparse_block_kv) {
    const int num_q_tokens = check_int8_sparse_mqa_inputs(
        q, weights, metadata, num_max_sparse_blocks, sparse_block_kv, /*is_paged=*/true);
    constexpr int64_t kTokenBytes = sparse_mqa_logits::kHeadDim + sizeof(float);
    TORCH_CHECK(kv_cache.scalar_type() == torch::kUInt8 and kv_cache.dim() == 4 and
                kv_cache.size(0) > 0 and kv_cache.size(2) == 1 and kv_cache.size(3) == kTokenBytes,
                "kv_cache must be uint8 with shape [num_pages, page_kv, 1, 132]");
    const int64_t page_kv = kv_cache.size(1);
    TORCH_CHECK(page_kv > 0 and page_kv <= std::numeric_limits<int>::max() and page_kv % sparse_block_kv == 0,
                "page_kv must be positive, fit int32 and be divisible by sparse_block_kv");
    TORCH_CHECK(kv_cache.stride(1) == kTokenBytes and kv_cache.stride(3) == 1 and
                kv_cache.stride(0) >= page_kv * kTokenBytes and kv_cache.stride(0) % kSparseKVPageStrideAlignment == 0 and
                kv_cache.stride(0) <= std::numeric_limits<uint32_t>::max(),
                "kv_cache must use contiguous page contents and a non-overlapping, 128-byte-aligned uint32 page stride");
    TORCH_CHECK(kv_cache.size(0) <= std::numeric_limits<uint32_t>::max() / page_kv,
                "num_pages * page_kv must fit uint32");
    const uint32_t num_kv_tokens = static_cast<uint32_t>(kv_cache.size(0) * page_kv);
    check_sparse_mqa_alignment(kv_cache, "kv_cache");

    check_int8_sparse_mqa_metadata(
        metadata, num_q_tokens, num_max_sparse_blocks, sparse_block_kv, /*is_paged=*/true);
    const int logits_stride = align(num_max_sparse_blocks * sparse_block_kv, 512);
    auto logits = torch::empty({align(num_q_tokens, static_cast<int>(sparse_mqa_logits::kBlockQ)), logits_stride},
                               q.options().dtype(torch::kBFloat16)).slice(0, 0, num_q_tokens);
    sparse_mqa_logits::launch_int8_paged_sparse_mqa_logits(
        q, kv_cache, weights, metadata, logits, static_cast<uint32_t>(logits_stride),
        static_cast<uint32_t>(sparse_block_kv), static_cast<uint32_t>(num_q_tokens),
        num_kv_tokens, static_cast<uint32_t>(num_max_sparse_blocks));
    return logits;
}

// Paged counterpart of `fp8_fp4_sparse_mqa_logits`: `kv_cache` is the fused fp4 cache viewed as
// `[num_pages, page_kv, 1, head_dim/2 + 4]` uint8. Each physical page contains all packed K rows,
// then all 4B scale words, with 128B-aligned page stride. Consumes the metadata built by
// `get_paged_sparse_mqa_logits_metadata`.
torch::Tensor fp8_fp4_paged_sparse_mqa_logits(const std::pair<torch::Tensor, torch::Tensor>& q,
                                              const torch::Tensor& kv_cache, const torch::Tensor& weights_input,
                                              const torch::Tensor& metadata,
                                              int num_max_sparse_blocks, int sparse_block_kv) {
    check_indexer_arch(torch::kInt8, true);
    DG_HOST_ASSERT(num_max_sparse_blocks > 0 and num_max_sparse_blocks % 4 == 0 and num_max_sparse_blocks <= 4096);
    DG_HOST_ASSERT(sparse_block_kv == 8 or sparse_block_kv == 16);
    const auto& q_fp = q.first;
    check_sparse_mqa_alignment(weights_input, "weights");
    const auto weights = checked_weights(weights_input, q_fp, torch::kBFloat16);
    const auto& q_sf = q.second;
    DG_HOST_ASSERT(q_fp.dim() == 4);
    const auto [num_q_tokens, next_n, num_heads, head_dim_packed] = get_shape<4>(q_fp);
    TORCH_CHECK(num_heads == sparse_mqa_logits::kNumHeads, "sparse indexer requires num_heads=32");
    check_indexer_head_dim(head_dim_packed, true);
    DG_HOST_ASSERT(num_q_tokens > 0 and next_n == 1 and
                   num_heads == sparse_mqa_logits::kNumHeads and
                   head_dim_packed == sparse_mqa_logits::kHeadDim / 2);
    DG_HOST_ASSERT(q_fp.scalar_type() == torch::kInt8 and q_fp.is_contiguous());
    DG_HOST_ASSERT(q_sf.scalar_type() == torch::kInt32 and q_sf.is_contiguous() and
                   q_sf.dim() == 3 and q_sf.size(0) == num_q_tokens and
                   q_sf.size(1) == 1 and q_sf.size(2) == num_heads);
    const int64_t head_dim_with_sf = sparse_mqa_logits::kHeadDim / 2 + sizeof(uint32_t);
    DG_HOST_ASSERT(kv_cache.scalar_type() == torch::kUInt8 and kv_cache.dim() == 4 and
                   kv_cache.size(0) > 0 and kv_cache.size(2) == 1 and kv_cache.size(3) == head_dim_with_sf and
                   kv_cache.stride(1) == head_dim_with_sf and kv_cache.stride(3) == 1);
    const int64_t page_kv = kv_cache.size(1);
    DG_HOST_ASSERT(page_kv > 0 and page_kv <= std::numeric_limits<int>::max() and page_kv % sparse_block_kv == 0);
    TORCH_CHECK(kv_cache.stride(0) >= page_kv * head_dim_with_sf and
                kv_cache.stride(0) % kSparseKVPageStrideAlignment == 0 and
                kv_cache.stride(0) <= std::numeric_limits<int>::max(),
                "kv_cache must use a non-overlapping, 128-byte-aligned int32 page stride");
    TORCH_CHECK(kv_cache.size(0) <= std::numeric_limits<uint32_t>::max() / page_kv,
                "num_pages * page_kv must fit uint32");
    DG_HOST_ASSERT(weights.scalar_type() == torch::kBFloat16 and weights.is_contiguous() and
                   weights.dim() == 2 and weights.size(0) == num_q_tokens and
                   weights.size(1) == static_cast<int64_t>(sparse_mqa_logits::kNumHeads));
    DG_HOST_ASSERT(metadata.scalar_type() == torch::kUInt8 and metadata.is_contiguous() and metadata.dim() == 1 and
                   metadata.numel() >= static_cast<int64_t>(sizeof(sparse_mqa_logits::MetadataHeader)));
    check_sparse_mqa_alignment(q_fp, "q[0]");
    check_sparse_mqa_alignment(q_sf, "q[1]");
    check_sparse_mqa_alignment(kv_cache, "kv_cache");
    check_sparse_mqa_alignment(metadata, "metadata");
    const int num_output_tokens = num_max_sparse_blocks * sparse_block_kv;
    const int logits_stride = align(num_output_tokens, 512);  // 1024B row alignment for bf16
    // The FP4 epilogue computes element offsets in uint32_t (not byte offsets).
    TORCH_CHECK(q_fp.size(0) <= (int64_t{1} << 32) / logits_stride,
                "MXFP4 sparse MQA requires Q * logits_stride <= 2^32 for uint32 output addressing; ",
                "got Q=", q_fp.size(0), ", logits_stride=", logits_stride);
    auto logits = torch::empty({align<int64_t>(num_q_tokens, sparse_mqa_logits::kBlockQ), logits_stride},
                               q_fp.options().dtype(torch::kBFloat16));
    logits = logits.slice(0, 0, num_q_tokens);
    sparse_mqa_logits::launch_fp4_paged_sparse_mqa_logits(
        q_fp, q_sf, kv_cache, weights, metadata, logits,
        static_cast<uint32_t>(logits_stride), static_cast<uint32_t>(sparse_block_kv),
        static_cast<uint32_t>(num_q_tokens), /*seq_len_kv=*/static_cast<uint32_t>(kv_cache.size(0) * page_kv),
        static_cast<uint32_t>(num_max_sparse_blocks));
    return logits.slice(1, 0, num_output_tokens);
}

}

// MoBA uses signed logits after pooling the 32 query heads. Its cache
// stores one D256 key per four tokens. DSA and AVG use different reductions.
static void check_moba_tensors(const torch::Tensor& q, const torch::Tensor& fused_kv_cache) {
    TORCH_CHECK(q.is_cuda() and q.dim() == 3 and q.size(1) == 32 and q.size(2) == 256 and
                q.scalar_type() == torch::kBFloat16 and q.is_contiguous(), "expected BF16 Q [rows, 32, 256]");
    check_indexer_arch(q.scalar_type(), true);
    const auto& cache = fused_kv_cache;
    TORCH_CHECK(cache.device() == q.device() and cache.scalar_type() == torch::kUInt8 and cache.dim() == 3 and
                cache.size(0) > 0 and cache.size(1) == 16 and cache.size(2) == 136 and cache.stride(1) == 136 and
                cache.stride(2) == 1 and cache.stride(0) >= 2176 and cache.stride(0) % 8 == 0 and
                uintptr_t(cache.data_ptr()) % 8 == 0, "expected paged MoBA MXFP4 cache [pages, 16, 136]");
}

static void check_paged_mqa_moba_inputs(const torch::Tensor& q, const torch::Tensor& fused_kv_cache,
                                         const torch::Tensor& block_table, int64_t start_pos) {
    check_moba_tensors(q, fused_kv_cache);
    constexpr int64_t limit = paged_mqa_moba_logits::MaxContext;
    TORCH_CHECK(q.size(0) > 0 && q.size(0) <= limit && start_pos >= 0 && start_pos <= limit - q.size(0),
                "invalid MoBA query span");
    TORCH_CHECK(block_table.device() == q.device() and block_table.scalar_type() == torch::kInt32 and
                block_table.dim() == 1 and block_table.is_contiguous() and
                block_table.numel() >= (start_pos + q.size(0) + 63) / 64, "invalid MoBA block_table");
}

using paged_mqa_moba_logits::RaggedMobaPlan;

static void check_moba_page_table(const torch::Tensor& q, const torch::Tensor& table, int64_t batch, int64_t pages) {
    TORCH_CHECK(table.device() == q.device() && table.scalar_type() == torch::kInt32 && table.dim() == 2 &&
                    table.size(0) == batch && table.size(1) >= pages && table.stride(1) == 1,
                "expected MoBA block_table [batch, max_pages]");
}

using paged_mqa_moba_logits::DynamicMobaPlan;

static std::tuple<torch::Tensor, torch::Tensor>
run_dynamic_moba(const DynamicMobaPlan& plan, const torch::Tensor& q, const torch::Tensor& cache,
                 const torch::Tensor& table, const torch::Tensor& offsets, const torch::Tensor& starts,
                 const std::optional<torch::Tensor>& slots, const std::optional<torch::Tensor>& anchors,
                 const std::optional<torch::Tensor>& reuse, const torch::Tensor& history) {
    const c10::DeviceGuard guard(q.device());
    check_moba_tensors(q, cache);
    TORCH_CHECK(q.device() == plan.positions.device() && q.size(0) == plan.rows, "invalid dynamic MoBA query batch");
    int64_t capacity = plan.check_history(history, slots.has_value());
    check_moba_page_table(q, table, capacity, (plan.limit + 63) / 64);
    plan.launch(q, cache, table, plan.metadata(offsets, 1), plan.metadata(starts), slots ? plan.metadata(*slots) : nullptr,
                anchors ? plan.metadata(*anchors) : nullptr, reuse ? plan.metadata(*reuse) : nullptr,
                history.data_ptr<int>());
    return {plan.indices, plan.positions};
}

static std::tuple<torch::Tensor, torch::Tensor> run_ragged_moba(const RaggedMobaPlan& plan, const torch::Tensor& q,
                                                              const torch::Tensor& cache, const torch::Tensor& table,
                                                              bool refine = false) {
    const c10::DeviceGuard guard(q.device());
    check_moba_tensors(q, cache);
    TORCH_CHECK(q.device() == plan.positions.device() && q.size(0) == plan.total, "invalid MoBA query batch");
    check_moba_page_table(q, table, plan.batch_size, plan.max_pages);
    plan.launch(q, cache, table, nullptr, 0, refine);
    return {plan.indices, plan.positions};
}

// The one-shot ordered API accepts the same host spans as the original
// API. Fill device metadata on the caller stream, including during capture.
// Repeated callers can instead reuse a DynamicMobaPlan and their own vectors.
static std::tuple<torch::Tensor, torch::Tensor>
ordered_moba(const torch::Tensor& q, const torch::Tensor& cache, const torch::Tensor& table,
             const std::vector<int64_t>& offsets, const std::vector<int64_t>& starts, int64_t tile_size) {
    const c10::DeviceGuard guard(q.device());
    check_moba_tensors(q, cache);
    auto pages = RaggedMobaPlan::validate_spans(offsets, starts);
    int64_t batch = starts.size(), limit = 0, max_q = 0;
    check_moba_page_table(q, table, batch, pages);
    for (int64_t b = 0; b < batch; ++b) {
        int64_t len = offsets[b + 1] - offsets[b];
        if (len) limit = std::max(limit, starts[b] + len);
        max_q = std::max(max_q, len);
    }
    DynamicMobaPlan plan(q.size(0), batch, limit, max_q, tile_size, q.device());
    auto spans = torch::empty({2 * batch + 1}, q.options().dtype(torch::kInt32));
    if (!is_compile_only()) {
        spans[0].fill_(0);
        for (int64_t b = 0; b < batch; ++b) {
            spans[b + 1].fill_(offsets[b + 1]);
            spans[b + batch + 1].fill_(starts[b]);
        }
    }
    auto* data = spans.data_ptr<int>();
    plan.launch(q, cache, table, data, data + batch + 1, nullptr, nullptr, nullptr, nullptr);
    return {plan.indices, plan.positions};
}

static std::tuple<torch::Tensor, torch::Tensor> fp8_fp4_paged_mqa_moba_logits_topk_ragged(
    const torch::Tensor& q, const torch::Tensor& cache, const torch::Tensor& table,
    const std::vector<int64_t>& cu_seqlens_q, const std::vector<int64_t>& start_positions, int64_t tile_size,
    bool sorted) {
    TORCH_CHECK(!cu_seqlens_q.empty() && cu_seqlens_q.back() == q.size(0), "invalid MoBA query offsets");
    auto profiling_guard = paged_mqa_moba_logits::profile_spans(
        q.size(0), 0, cache.stride(0), tile_size, true, sorted, &cu_seqlens_q, &start_positions);
    if (sorted) return ordered_moba(q, cache, table, cu_seqlens_q, start_positions, tile_size);
    RaggedMobaPlan plan(cu_seqlens_q, start_positions, q.device(), tile_size);
    return run_ragged_moba(plan, q, cache, table);
}

// Explicit logits for callers needing all scores. The fused selector below
// can stream the same query span without retaining the FP32 matrix.
static torch::Tensor fp8_fp4_paged_mqa_moba_logits(const torch::Tensor& q, const torch::Tensor& fused_kv_cache,
                                                    const torch::Tensor& block_table, int64_t start_pos) {
    using namespace paged_mqa_moba_logits;
    const c10::DeviceGuard guard(q.device());
    check_paged_mqa_moba_inputs(q, fused_kv_cache, block_table, start_pos);
    if (start_pos + q.size(0) > ShardTokens) {
        auto profiling_guard = profile_spans(q.size(0), start_pos, fused_kv_cache.stride(0), 128, false, false);
        const auto width = (start_pos + q.size(0) - 1) / 4;
        // Early query tiles leave the unseen suffix untouched.
        auto scores = torch::full({q.size(0), width}, -std::numeric_limits<float>::infinity(),
                                  q.options().dtype(torch::kFloat32));
        RaggedMobaPlan plan({0, q.size(0)}, {start_pos}, q.device(), 128, true);
        plan.launch(q, fused_kv_cache, block_table, scores.data_ptr<float>(), width);
        return scores;
    }
    const WorkspaceLayout layout(q.size(0), start_pos, 4096, Pipeline);
    auto work = layout.allocate(q.options(), /*retain=*/true, /*select=*/false);
    auto profiling_guard = profile_moba(layout, start_pos, fused_kv_cache.stride(0));
    launch_paged_mqa_moba_logits(q, fused_kv_cache, block_table, work, layout, start_pos, 1, false);
    return work[4].slice(1, 0, (start_pos + q.size(0) - 1) / 4);
}

// Keep the logical width of each request instead of padding to the longest one.
static std::vector<torch::Tensor> fp8_fp4_paged_mqa_moba_logits_ragged(
    const torch::Tensor& q, const torch::Tensor& cache, const torch::Tensor& table,
    const std::vector<int64_t>& cu_seqlens_q, const std::vector<int64_t>& start_positions) {
    const c10::DeviceGuard guard(q.device());
    check_moba_tensors(q, cache);
    auto pages = RaggedMobaPlan::validate_spans(cu_seqlens_q, start_positions);
    TORCH_CHECK(cu_seqlens_q.back() == q.size(0), "invalid MoBA query offsets");
    check_moba_page_table(q, table, start_positions.size(), pages);
    std::vector<torch::Tensor> result;
    result.reserve(start_positions.size());
    for (size_t i = 0; i < start_positions.size(); ++i) {
        auto lo = cu_seqlens_q[i], hi = cu_seqlens_q[i + 1];
        if (lo == hi)
            result.push_back(torch::empty({0, 0}, q.options().dtype(torch::kFloat32)));
        else
            result.push_back(fp8_fp4_paged_mqa_moba_logits(q.slice(0, lo, hi), cache, table[i], start_positions[i]));
    }
    return result;
}

static std::tuple<torch::Tensor, torch::Tensor> fp8_fp4_paged_mqa_moba_logits_topk(
        const torch::Tensor& q, const torch::Tensor& fused_kv_cache, const torch::Tensor& block_table,
        int64_t start_pos, int64_t tile_size, bool sorted) {
    using namespace paged_mqa_moba_logits;
    const c10::DeviceGuard guard(q.device());
    check_paged_mqa_moba_inputs(q, fused_kv_cache, block_table, start_pos);
    if (sorted || start_pos + q.size(0) > ShardTokens) {
        auto profiling_guard = profile_spans(q.size(0), start_pos, fused_kv_cache.stride(0), tile_size, true, sorted);
        if (sorted)
            return ordered_moba(q, fused_kv_cache, block_table.unsqueeze(0), {0, q.size(0)}, {start_pos}, tile_size);
        RaggedMobaPlan plan({0, q.size(0)}, {start_pos}, q.device(), tile_size);
        plan.launch(q, fused_kv_cache, block_table);
        return {plan.indices, plan.positions};
    }
    const WorkspaceLayout layout(q.size(0), start_pos, tile_size, Row);
    auto work = layout.allocate(q.options(), /*retain=*/false);
    auto profiling_guard = profile_moba(layout, start_pos, fused_kv_cache.stride(0));
    launch_paged_mqa_moba_logits(q, fused_kv_cache, block_table, work, layout, start_pos, 0, true);
    return {work[1], work[0]};
}

// Internal entry points for reusable workspaces and separate phase timings.
static auto get_paged_mqa_moba_logits_workspace(int64_t rows, int64_t start_pos, int64_t tile_size,
                                                 int64_t mode, bool retain, const torch::Device& device) {
    const paged_mqa_moba_logits::WorkspaceLayout layout(rows, start_pos, tile_size, mode, retain);
    return std::make_tuple(layout.tile, layout.width, layout.windowed,
                           layout.allocate(torch::TensorOptions().device(device), retain));
}

static void run_paged_mqa_moba_logits(const torch::Tensor& q, const torch::Tensor& fused_kv_cache,
                                       const torch::Tensor& block_table, const std::vector<torch::Tensor>& work,
                                       int64_t start_pos, int64_t tile_size, int64_t stage, bool fuse, int64_t mode) {
    const c10::DeviceGuard guard(q.device());
    check_paged_mqa_moba_inputs(q, fused_kv_cache, block_table, start_pos);
    const paged_mqa_moba_logits::WorkspaceLayout layout(q.size(0), start_pos, tile_size, mode);
    launch_paged_mqa_moba_logits(q, fused_kv_cache, block_table, work, layout, start_pos, stage, fuse);
}

static torch::Tensor moba_topk_verify4(
    const torch::Tensor& q, const torch::Tensor& route_keys, const torch::Tensor* route_scales,
    const torch::Tensor& req_to_token, const torch::Tensor& slots, const torch::Tensor& lengths, int64_t topk,
    int64_t max_context_len, std::optional<torch::Tensor> scan_order, bool compressed,
    const std::optional<torch::Tensor>& workspace, const std::optional<torch::Tensor>& out) {
    TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.size(1) == 32 && q.size(2) == 256 &&
                    q.scalar_type() == torch::kBFloat16 && q.stride(2) == 1 && q.stride(1) % 4 == 0 &&
                    q.stride(0) % 4 == 0 && uintptr_t(q.data_ptr()) % 8 == 0,
                "expected BF16 q [4*B, 32, 256] with contiguous features and 8-byte aligned heads and rows");
    const c10::DeviceGuard guard(q.device());
    TORCH_CHECK(get_ppu_arch() == AC_PPU0015 && topk == 511, "Verify4 requires PPU0015 and topk=511");
    const int64_t rows = q.size(0);
    auto matches = [&](const torch::Tensor& x, torch::ScalarType type) {
        return x.device() == q.device() && x.scalar_type() == type && x.is_contiguous();
    };
    if (route_scales) {
        TORCH_CHECK((matches(route_keys, torch::kUInt8) || matches(route_keys, torch::kFloat8_e4m3fn)) &&
                        route_keys.dim() == 2 && route_keys.size(0) > 0 && route_keys.size(0) <= INT_MAX &&
                        route_keys.size(1) == 256 && uintptr_t(route_keys.data_ptr()) % 16 == 0,
                    "expected row-aligned E4M3 keys [N, 256]");
        TORCH_CHECK(matches(*route_scales, torch::kFloat) && route_scales->dim() == 1 &&
                        route_scales->numel() == route_keys.size(0), "expected contiguous FP32 route scales [N]");
    } else {
        const bool flat = route_keys.dim() == 2 && route_keys.size(1) == 136 && route_keys.is_contiguous();
        const bool paged = route_keys.dim() == 3 && route_keys.size(1) == 16 && route_keys.size(2) == 136 &&
                           route_keys.stride(2) == 1 && route_keys.stride(1) == 136 &&
                           route_keys.stride(0) >= 16 * 136 && route_keys.stride(0) % 8 == 0;
        TORCH_CHECK((flat || paged) && route_keys.device() == q.device() &&
                        route_keys.scalar_type() == torch::kUInt8 && route_keys.numel() > 0 &&
                        route_keys.numel() / 136 <= INT_MAX && uintptr_t(route_keys.data_ptr()) % 8 == 0,
                    "expected 8-byte aligned MXFP4 keys [N, 136] or [pages, 16, 136]");
    }
    TORCH_CHECK(matches(slots, torch::kLong) && matches(lengths, torch::kInt) && slots.dim() == 1 &&
                    lengths.dim() == 1 && slots.numel() == rows && lengths.numel() == rows,
                "expected contiguous int64 slots and int32 lengths, one per query");
    TORCH_CHECK(req_to_token.device() == q.device() && req_to_token.scalar_type() == torch::kInt &&
                    req_to_token.dim() == 2 && req_to_token.size(0) > 0 && req_to_token.size(0) <= INT_MAX &&
                    req_to_token.stride(1) == 1 && req_to_token.stride(0) >= req_to_token.size(1),
                "expected int32 req_to_token with contiguous rows");
    if (!max_context_len) max_context_len = std::min<int64_t>(req_to_token.size(1), 196608);
    TORCH_CHECK(max_context_len <= req_to_token.size(1), "context exceeds request table capacity");
    const paged_mqa_moba_logits::Verify4Layout layout(rows, max_context_len, compressed);
    if (!scan_order) {
        scan_order = py::module_::import("deep_gemm.moba_native").attr("_verify4_scan_order")(
            rows, (layout.width + 511) / 512, q.get_device()).cast<torch::Tensor>();
    }
    TORCH_CHECK(matches(*scan_order, torch::kInt) && scan_order->dim() == 1 &&
                    scan_order->numel() == (layout.width + 511) / 512,
                "scan_order must contain one int32 entry per 512 columns");
    TORCH_CHECK(!out || (matches(*out, torch::kInt) && out->dim() == 2 && out->size(0) == rows && out->size(1) == 511),
                "expected contiguous int32 out [4*B, 511]");
    TORCH_CHECK(!workspace || (matches(*workspace, torch::kUInt8) && workspace->numel() >= layout.bytes &&
                               uintptr_t(workspace->data_ptr()) % 16 == 0), "invalid Verify4 workspace");
    auto result = out ? *out : torch::empty({rows, 511}, q.options().dtype(torch::kInt));
    auto work = workspace ? *workspace : torch::empty({layout.bytes}, q.options().dtype(torch::kUInt8));
    if (workspace || out) {
        at::assert_no_overlap(result, work);
        // Include padding when checking overlap of strided tables or cache pages.
        auto check_input = [&](const torch::Tensor& x) {
            int64_t span = 1;
            for (int d = 0; d < x.dim(); ++d) span += (x.size(d) - 1) * x.stride(d);
            const auto storage = x.as_strided({span}, {1});
            if (workspace) at::assert_no_overlap(work, storage);
            if (out) at::assert_no_overlap(result, storage);
        };
        for (auto input : {&q, &route_keys, &req_to_token, &slots, &lengths}) check_input(*input);
        if (route_scales) check_input(*route_scales);
        at::assert_no_overlap(result, *scan_order);
        at::assert_no_overlap(work, *scan_order);
    }
    auto launch = [&](auto meta) {
        layout.launch(q, route_keys, meta, req_to_token, slots, lengths,
                      scan_order->data_ptr<int>(), result.data_ptr<int>(), work, compressed);
    };
    if (route_scales)
        launch(route_scales->data_ptr<float>());
    else
        launch(int64_t(route_keys.dim() == 3 ? route_keys.stride(0) / 8 : 16 * 17));
    return result;
}

static torch::Tensor fp8_split_paged_mqa_moba_topk_verify4(
    const torch::Tensor& q, const torch::Tensor& route_keys, const torch::Tensor& route_scales,
    const torch::Tensor& req_to_token, const torch::Tensor& slots, const torch::Tensor& lengths, int64_t topk,
    int64_t max_context_len, const std::optional<torch::Tensor>& scan_order, bool compressed,
    const std::optional<torch::Tensor>& workspace, const std::optional<torch::Tensor>& out) {
    return moba_topk_verify4(q, route_keys, &route_scales, req_to_token, slots, lengths, topk,
                             max_context_len, scan_order, compressed, workspace, out);
}

static torch::Tensor fp8_fp4_paged_mqa_moba_topk_verify4(
    const torch::Tensor& q, const torch::Tensor& route_keys,
    const torch::Tensor& req_to_token, const torch::Tensor& slots, const torch::Tensor& lengths, int64_t topk,
    int64_t max_context_len, const std::optional<torch::Tensor>& scan_order, bool compressed,
    const std::optional<torch::Tensor>& workspace, const std::optional<torch::Tensor>& out) {
    return moba_topk_verify4(q, route_keys, nullptr, req_to_token, slots, lengths, topk,
                             max_context_len, scan_order, compressed, workspace, out);
}

static void register_apis(pybind11::module_& m) {
    m.def("fp8_split_paged_mqa_moba_topk_verify4", &fp8_split_paged_mqa_moba_topk_verify4,
          py::arg("q"), py::arg("route_keys"), py::arg("route_scales"), py::arg("req_to_token"),
          py::arg("slots"), py::arg("lengths"), py::arg("topk") = 511, py::kw_only(),
          py::arg("max_context_len") = 0, py::arg("scan_order") = py::none(), py::arg("compressed") = true,
          py::arg("workspace") = py::none(), py::arg("out") = py::none());
    m.def("fp8_fp4_paged_mqa_moba_topk_verify4", &fp8_fp4_paged_mqa_moba_topk_verify4,
          py::arg("q"), py::arg("route_keys"), py::arg("req_to_token"),
          py::arg("slots"), py::arg("lengths"), py::arg("topk") = 511, py::kw_only(),
          py::arg("max_context_len") = 0, py::arg("scan_order") = py::none(), py::arg("compressed") = true,
          py::arg("workspace") = py::none(), py::arg("out") = py::none());
    m.def("get_moba_verify4_workspace_size", [](int64_t rows, int64_t max_context_len, bool compressed) {
        return paged_mqa_moba_logits::Verify4Layout(rows, max_context_len, compressed).bytes;
    }, py::arg("rows"), py::arg("max_context_len"), py::arg("compressed") = true);
    py::class_<DynamicMobaPlan>(m, "_DynamicMobaPlan", py::module_local())
        .def(py::init<int64_t, int64_t, int64_t, int64_t, int64_t, const torch::Device&>())
        .def("run", &run_dynamic_moba)
        .def("reuse_anchors", &DynamicMobaPlan::reuse_anchors)
        .def_readonly("blocks", &DynamicMobaPlan::indices)
        .def_readonly("positions", &DynamicMobaPlan::positions)
        .def_property_readonly("workspace_bytes", &DynamicMobaPlan::workspace_bytes);
    py::class_<RaggedMobaPlan>(m, "_RaggedMobaPlan", py::module_local())
        .def(py::init<const std::vector<int64_t>&, const std::vector<int64_t>&, const torch::Device&, int64_t>())
        .def(py::init([](const std::vector<int64_t>& offsets, const std::vector<int64_t>& starts,
                         const torch::Device& device, int64_t tile, int fusion) {
            return std::make_unique<RaggedMobaPlan>(offsets, starts, device, tile, false, fusion);
        }))
        .def_readonly("fused_queries", &RaggedMobaPlan::fused_q)
        .def_readonly("resident", &RaggedMobaPlan::resident)
        .def_readonly("candidate_capacity", &RaggedMobaPlan::fused_capacity)
        .def_property_readonly("decode_stats", [](const RaggedMobaPlan& plan) {
            // Device view only. The kernel never blocks to inspect these counters.
            return plan.fused_q ? plan.packed.slice(1, 201, 204) : torch::Tensor{};
        })
        .def("run", &run_ragged_moba, py::arg("q"), py::arg("cache"), py::arg("table"),
             py::arg("refine") = false)
        .def_readonly("blocks", &RaggedMobaPlan::indices)
        .def_readonly("positions", &RaggedMobaPlan::positions)
        .def_property_readonly("workspace_bytes", &RaggedMobaPlan::workspace_bytes);
    m.def("fp8_fp4_paged_mqa_moba_logits_ragged", &fp8_fp4_paged_mqa_moba_logits_ragged,
          py::arg("q"), py::arg("fused_kv_cache"), py::arg("block_table"), py::arg("cu_seqlens_q"),
          py::arg("start_positions"));
    m.def("fp8_fp4_paged_mqa_moba_logits_topk_ragged", &fp8_fp4_paged_mqa_moba_logits_topk_ragged,
          py::arg("q"), py::arg("fused_kv_cache"), py::arg("block_table"), py::arg("cu_seqlens_q"),
          py::arg("start_positions"), py::arg("tile_size") = 0, py::arg("sorted") = false);
    m.def("fp8_fp4_paged_mqa_moba_logits", &fp8_fp4_paged_mqa_moba_logits,
          py::arg("q"), py::arg("fused_kv_cache"), py::arg("block_table"), py::arg("start_pos"));
    m.def("fp8_fp4_paged_mqa_moba_logits_topk", &fp8_fp4_paged_mqa_moba_logits_topk,
          py::arg("q"), py::arg("fused_kv_cache"), py::arg("block_table"), py::arg("start_pos"),
          py::arg("tile_size") = 0, py::arg("sorted") = false);
    m.def("_get_paged_mqa_moba_logits_workspace", &get_paged_mqa_moba_logits_workspace);
    m.def("_run_paged_mqa_moba_logits", &run_paged_mqa_moba_logits);

    m.def("int8_mqa_avg_logits", &int8_mqa_avg_logits, py::arg("q"), py::arg("kv"),
          py::arg("cu_seq_len_k_start"), py::arg("cu_seq_len_k_end"), py::arg("max_seqlen_k"));
    m.def("int8_paged_mqa_avg_logits", &int8_paged_mqa_avg_logits, py::arg("q"), py::arg("fused_kv_cache"),
          py::arg("context_lens"), py::arg("block_table"), py::arg("schedule_meta"), py::arg("max_context_len"));
    m.def("get_mqa_logits_metadata", &get_mqa_logits_metadata,
          py::arg("cu_seq_len_k_start"), py::arg("cu_seq_len_k_end"), py::arg("num_kv_tokens"), py::arg("num_heads"));
    m.def("fp8_mqa_logits", &fp8_mqa_logits, py::arg("q"), py::arg("kv"), py::arg("weights"),
          py::arg("cu_seq_len_k_start"), py::arg("cu_seq_len_k_end"), py::arg("clean_logits") = false,
          py::arg("max_seqlen_k") = 0);
    m.def("int8_mqa_logits", &int8_mqa_logits, py::arg("q"), py::arg("kv"), py::arg("weights"),
          py::arg("cu_seq_len_k_start"), py::arg("cu_seq_len_k_end"), py::arg("clean_logits") = false,
          py::arg("max_seqlen_k") = 0);
    m.def("fp8_fp4_mqa_logits", &fp8_fp4_mqa_logits, py::arg("q"), py::arg("kv"), py::arg("weights"),
          py::arg("cu_seq_len_k_start"), py::arg("cu_seq_len_k_end"), py::arg("max_seqlen_k"),
          py::arg("schedule_meta") = std::nullopt);
    // Sparse MQA logits (contiguous + paged)
    m.def("get_sparse_mqa_logits_metadata", &get_sparse_mqa_logits_metadata,
          py::arg("cu_seq_len_k_start"), py::arg("cu_seq_len_k_end"), py::arg("num_kv_tokens"),
          py::arg("sparse_kv_block_indices"), py::arg("qk_dtype"), py::arg("sparse_block_kv"),
          py::arg("use_unaligned_ks") = false);
    m.def("fp8_fp4_sparse_mqa_logits", &fp8_fp4_sparse_mqa_logits,
          py::arg("q"), py::arg("kv"), py::arg("weights"), py::arg("metadata"),
          py::arg("num_max_sparse_blocks"), py::arg("sparse_block_kv"),
          py::arg("use_unaligned_ks") = false);
    m.def("int8_sparse_mqa_logits", &int8_sparse_mqa_logits,
          py::arg("q"), py::arg("kv_s"), py::arg("weights"), py::arg("metadata"),
          py::arg("num_max_sparse_blocks"), py::arg("sparse_block_kv"),
          py::arg("use_unaligned_ks") = false);
    m.def("get_paged_sparse_mqa_logits_metadata", &get_paged_sparse_mqa_logits_metadata,
          py::arg("context_lens"), py::arg("block_table"), py::arg("indices"), py::arg("page_kv"),
          py::arg("sparse_kv_block_indices"), py::arg("qk_dtype"), py::arg("sparse_block_kv"));
    m.def("fp8_fp4_paged_sparse_mqa_logits", &fp8_fp4_paged_sparse_mqa_logits,
          py::arg("q"), py::arg("kv_cache"), py::arg("weights"), py::arg("metadata"),
          py::arg("num_max_sparse_blocks"), py::arg("sparse_block_kv"));
    m.def("int8_paged_sparse_mqa_logits", &int8_paged_sparse_mqa_logits,
          py::arg("q"), py::arg("kv_cache"), py::arg("weights"), py::arg("metadata"),
          py::arg("num_max_sparse_blocks"), py::arg("sparse_block_kv"));
    m.def("fp8_fp4_mqa_avg_logits", &fp8_fp4_mqa_avg_logits, py::arg("q"), py::arg("kv"),
          py::arg("cu_seq_len_k_start"), py::arg("cu_seq_len_k_end"), py::arg("max_seqlen_k"), py::arg("q_scale") = std::nullopt);
    m.def("fp8_mqa_avg_logits", &fp8_mqa_avg_logits, py::arg("q"), py::arg("kv_s"),
          py::arg("cu_seq_len_k_start"), py::arg("cu_seq_len_k_end"), py::arg("max_seqlen_k"), py::arg("q_scale") = std::nullopt,
          py::arg("logits_dtype") = torch::kBFloat16);
    // Paged MQA logits
    m.def("get_paged_mqa_logits_metadata", &get_paged_mqa_logits_metadata, py::arg("context_lens"),
          py::arg("block_kv"), py::arg("num_sms"), py::arg("indices") = std::nullopt,
          py::arg("metadata_extra") = std::nullopt);
    m.def("fp8_paged_mqa_logits", &fp8_paged_mqa_logits, py::arg("q"), py::arg("kv_cache"), py::arg("weights"),
          py::arg("context_lens"), py::arg("block_table"), py::arg("schedule_meta"), py::arg("max_context_len"),
          py::arg("clean_logits") = false, py::arg("indices") = std::nullopt);
    m.def("int8_paged_mqa_logits", &int8_paged_mqa_logits, py::arg("q"), py::arg("kv_cache"), py::arg("weights"),
          py::arg("context_lens"), py::arg("block_table"), py::arg("schedule_meta"), py::arg("max_context_len"),
          py::arg("clean_logits") = false, py::arg("indices") = std::nullopt);
    m.def("fp8_fp4_paged_mqa_logits", &fp8_fp4_paged_mqa_logits, py::arg("q"), py::arg("kv_cache"), py::arg("weights"),
          py::arg("context_lens"), py::arg("block_table"), py::arg("schedule_meta"), py::arg("max_context_len"),
          py::arg("indices") = std::nullopt);
    m.def("fp8_paged_mqa_avg_logits", &fp8_paged_mqa_avg_logits, py::arg("q"), py::arg("fused_kv_cache"),
          py::arg("context_lens"), py::arg("block_table"), py::arg("schedule_meta"), py::arg("max_context_len"),
          py::arg("indices") = std::nullopt, py::arg("logits_dtype") = torch::kBFloat16);
    m.def("fp8_fp4_paged_mqa_avg_logits", &fp8_fp4_paged_mqa_avg_logits, py::arg("q"), py::arg("fused_kv_cache"),
          py::arg("context_lens"), py::arg("block_table"), py::arg("schedule_meta"), py::arg("max_context_len"),
          py::arg("indices") = std::nullopt);
}

} // namespace deep_gemm::attention
