#pragma once

#include "../utils/compatibility.hpp"
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>

#include <limits>
#include <mutex>
#include <set>
#include <string>

#include "../jit_kernels/impls/ppu0010/mqa_logits.hpp"
#include "../jit_kernels/impls/ppu0010/paged_mqa_logits.hpp"
#include "../jit_kernels/impls/ppu0010/sparse_mqa_logits.hpp"
#include "fp4_physical_union_schedule.hpp"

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

// Four consecutive queries share an eight-token physical block union. Inputs are
// built together on device by the grouped plan and the physical-union publisher.
// Scores beyond a group's union length are unspecified.
torch::Tensor fp4_physical_union_mqa_logits(const std::pair<torch::Tensor, torch::Tensor>& q,
                                             const torch::Tensor& kv, const torch::Tensor& weights,
                                             const torch::Tensor& blocks, const torch::Tensor& lengths,
                                             const torch::Tensor& owners, const torch::Tensor& schedule) {
    const auto& [packed, sf] = q;
    TORCH_CHECK(packed.is_cuda(), "physical-union MXFP4 requires device tensors");
    const c10::DeviceGuard guard(packed.device());
    check_indexer_arch(torch::kInt8, true);
    for (const auto* tensor : {&sf, &kv, &weights, &blocks, &lengths, &owners, &schedule})
        TORCH_CHECK(tensor->device() == packed.device(), "physical-union tensors must share a device");
    auto require_shape = [](const torch::Tensor& tensor, torch::ScalarType dtype, at::IntArrayRef shape) {
        TORCH_CHECK(tensor.scalar_type() == dtype && tensor.sizes() == shape && tensor.is_contiguous(),
                    "unexpected physical-union tensor shape, dtype or strides: ", tensor.sizes());
    };
    require_shape(packed, torch::kInt8, {1024, 1, 32, 64});
    require_shape(sf, torch::kInt32, {1024, 1, 32});
    require_shape(weights, torch::kBFloat16, {1024, 32});
    require_shape(blocks, torch::kInt32, {256, 8192});
    require_shape(lengths, torch::kInt32, {1024, 1});
    require_shape(owners, torch::kInt32, {1024});
    const int num_sms = get_num_sms();
    // Resolve the producer's single plan using its current geometry selector.
    // The scatter/gather tile below remains specific to physical blocks.
    const auto metadata = deep_gemm_mqa_common::get_paged_mqa_logits_metadata_config(
        1, 128, 32, 64, packed.scalar_type(), 1024, num_sms, /*is_fp4=*/true, /*has_indices=*/true);
    const auto& plan = metadata.mqa.tile;
    TORCH_CHECK(metadata.mqa.grouped && metadata.mqa.next_n == 4 && metadata.mqa.compact_workers == 0 &&
                plan.split_kv == 128 && (plan.stage_q == 1 || plan.stage_q == 2),
                "unsupported H32 P128 physical-union plan");
    const int workers_per_cu = plan.tb_per_cu;
    const int workers = metadata.num_workers;
    TORCH_CHECK(schedule.scalar_type() == torch::kInt32 && schedule.is_contiguous() &&
                schedule.dim() == 2 && schedule.size(1) == 2,
                "physical-union schedule must match the H32 grouped MXFP4 worker plan");
    TORCH_CHECK(fp4_physical_union_schedule_matches(schedule.size(0), num_sms, workers_per_cu),
                "physical-union schedule must contain one H32 P128 MXFP4 plan");
    const auto* schedule_ptr = static_cast<const uint32_t*>(schedule.data_ptr());
    TORCH_CHECK(kv.scalar_type() == torch::kUInt8 && kv.dim() == 4 &&
                kv.size(0) > 0 && kv.size(0) <= UINT32_MAX / 16 && kv.size(1) == 128 &&
                kv.size(2) == 1 && kv.size(3) == 68 && kv.stride(1) == 68 && kv.stride(3) == 1 &&
                kv.stride(0) >= 128 * 68 && kv.stride(0) % 128 == 0,
                "physical-union cache requires aligned 128-token MXFP4 pages");
    check_sparse_mqa_alignment(packed, "q");
    check_sparse_mqa_alignment(sf, "q scales");
    check_sparse_mqa_alignment(weights, "weights");
    check_sparse_mqa_alignment(kv, "kv");
    auto logits = torch::empty({1024, 65536}, packed.options().dtype(torch::kBFloat16));
    struct UnionArguments {
        PagedMqaLogitsFP4Arguments<uint32_t> base;
        uint32_t physical_block_limit;
    };
    const auto* bytes = kv.data_ptr<uint8_t>();
    UnionArguments params{{packed.data_ptr(), static_cast<const uint32_t*>(sf.data_ptr()), bytes,
        reinterpret_cast<const uint32_t*>(bytes + 128 * 64), weights.data_ptr(), 1024, 65536,
        static_cast<uint64_t>(kv.stride(0)), 8192, static_cast<const uint32_t*>(lengths.data_ptr()),
        logits.data_ptr(), static_cast<const uint32_t*>(blocks.data_ptr()),
        schedule_ptr, static_cast<const uint32_t*>(owners.data_ptr())},
        static_cast<uint32_t>(kv.size(0) * 16)};
    using Runtime = PagedMqaLogitsRuntime<UnionArguments>;
    constexpr char name[] = "ppu0015_attention_paged_mqa_logits_fp4_physical_union";
    const Runtime::Args args{
        {"deep_gemm/impls/ppu0015_fp4_paged_mqa_logits.cuh", "PPU0015_PhysicalUnionPagedMqaLogitsFP4",
         "uint8_t", "float", "__ppu_bfloat16", "__ppu_bfloat16", 4, 32, 64, 128, 128, 64, 64,
         1, 2, true, "deep_gemm::kScaleModeWeights", 25872, 256, name,
         ", " + std::to_string(workers_per_cu) + ", " + std::to_string(plan.stage_q)},
        LaunchArgs{dim3(workers), dim3(256), 25872}, params};
    auto runtime = compiler->build(name, Runtime::generate(args));
    Runtime::launch(runtime, args);
    return logits;
}

}

static void register_apis(pybind11::module_& m) {
    m.def("fp4_physical_union_mqa_logits", &fp4_physical_union_mqa_logits,
          py::arg("q"), py::arg("kv"), py::arg("weights"), py::arg("blocks"),
          py::arg("lengths"), py::arg("owners"), py::arg("schedule"));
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
