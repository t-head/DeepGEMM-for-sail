#pragma once

#include <climits>
#include <cmath>
#include <cstdint>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAFunctions.h>

#include "../jit_kernels/impls/ppu0015/v41f_qkv_lora.hpp"

namespace deep_gemm::experimental {

template <bool UniformFP8, bool PacketQB = false>
static void v41f_qkv_lora_impl(const ScaledTensor& x, const ScaledTensor& qkv_weight,
                         const ScaledTensor& q_b_weight, const torch::Tensor& q_norm_weight,
                         const torch::Tensor& kv_norm_weight, const torch::Tensor& positions,
                         const torch::Tensor& cos_sin, const torch::Tensor& slots,
                         const torch::Tensor& q, const torch::Tensor& cache, float eps, bool skip_slot_zero,
                         const std::optional<torch::Tensor>& index_q = std::nullopt) {
    TORCH_CHECK(x.first.is_cuda() && x.first.dim() == 2 &&
                x.first.size(0) > 0 && x.first.size(0) <= INT_MAX,
                "x must be a device matrix with 0 < M <= INT_MAX");
    TORCH_CHECK(x.first.get_device() == c10::cuda::current_device(), "x must be on the current device");
    TORCH_CHECK(is_ppu1v5_device(), "v41f_qkv_lora requires PPU1.5");
    const int m = static_cast<int>(x.first.size(0));
    TORCH_CHECK(q_b_weight.first.dim() == 2, "q_b_weight must be a matrix");
    const auto n64 = q_b_weight.first.size(0);
    static_assert(!PacketQB || UniformFP8);
    const bool native_q8 = UniformFP8 && q.scalar_type() == torch::kFloat8_e4m3fn;
    if (PacketQB || native_q8) {
        TORCH_CHECK(n64 == (index_q ? 36864 : 32768),
                    "Direct Q-B needs 32768 main rows and 4096 additional rows only when index_q is supplied");
    } else {
        TORCH_CHECK(!index_q || (UniformFP8 && m == 256 && n64 == 36864),
                    "Separate projected Indexer Q requires uniform FP8, M=256 and N=36864");
        TORCH_CHECK(n64 == 32768 || n64 == 36864, "q_b_weight must have 32768 or 36864 rows");
    }
    const int n = static_cast<int>(n64);
    TORCH_CHECK(std::isfinite(eps) && eps > 0, "eps must be finite and positive");

    const auto check_dense = [&](const torch::Tensor& tensor, at::IntArrayRef shape,
                                 torch::ScalarType dtype, int alignment, const char* name) {
        TORCH_CHECK(tensor.device() == x.first.device() && tensor.scalar_type() == dtype &&
                    tensor.sizes() == shape && tensor.is_contiguous() &&
                    reinterpret_cast<uintptr_t>(tensor.data_ptr()) % alignment == 0,
                    name, " must be contiguous, have shape ", shape, ", dtype ", dtype,
                    ", be on x's device, and be ", alignment, "-byte aligned");
    };
    const auto check_scaled = [&](const ScaledTensor& input, int rows, int cols, const char* name) {
        check_dense(input.first, {rows, cols}, torch::kFloat8_e4m3fn, 16, name);
        check_dense(input.second, {rows, 1}, torch::kFloat, 16, name);
    };
    check_scaled(x, m, kV41Hidden, "x");
    check_scaled(qkv_weight, kV41QRank + kV41KVRank, kV41Hidden, "qkv_weight");
    check_scaled(q_b_weight, n, kV41QRank, "q_b_weight");
    check_dense(q_norm_weight, {kV41QRank}, torch::kBFloat16, 16, "q_norm_weight");
    check_dense(kv_norm_weight, {kV41KVRank}, torch::kBFloat16, 16, "kv_norm_weight");
    check_dense(positions, {m}, torch::kInt32, 4, "positions");
    check_dense(slots, {m}, torch::kInt32, 4, "slots");
    TORCH_CHECK(cos_sin.dim() == 2 && cos_sin.size(0) > 0, "cos_sin must be a nonempty table");
    check_dense(cos_sin, {cos_sin.size(0), 64}, torch::kFloat, 4, "cos_sin");
    check_dense(q, {m, (PacketQB || index_q) ? 32768 : n},
                native_q8 ? torch::kFloat8_e4m3fn : torch::kBFloat16, 16, "q");
    if (index_q) {
        check_dense(*index_q, {m, 4096}, torch::kBFloat16, 16, "index_q");
        // Do not allow two individually contiguous views to overlap.
        const auto q_start = reinterpret_cast<uintptr_t>(q.data_ptr());
        const auto i_start = reinterpret_cast<uintptr_t>(index_q->data_ptr());
        TORCH_CHECK(q_start + q.nbytes() <= i_start || i_start + index_q->nbytes() <= q_start,
                    "q and index_q must not overlap");
    }

    constexpr int slot_bytes = UniformFP8 ? kV41KVRank : kV41SlotBytes;
    constexpr auto cache_dtype = UniformFP8 ? torch::kFloat8_e4m3fn : torch::kUInt8;
    TORCH_CHECK(cache.device() == x.first.device() && cache.scalar_type() == cache_dtype &&
                cache.dim() == 4 && cache.size(0) > 0 && cache.size(1) > 0 &&
                cache.size(2) == 1 && cache.size(3) == slot_bytes &&
                cache.stride(3) == 1 && cache.stride(1) == slot_bytes &&
                cache.stride(0) / slot_bytes >= cache.size(1) &&
                cache.stride(0) % 4 == 0 && reinterpret_cast<uintptr_t>(cache.data_ptr()) % 4 == 0,
                "cache must be a [pages, slots_per_page, 1, ", slot_bytes,
                "] view of dtype ", cache_dtype, " with aligned pages");

    const auto* properties = at::cuda::getCurrentDeviceProperties();
    const bool tuned = !get_env<int>("DG_V41F_QKV_LORA_GENERAL", 0);
    const int num_sms = get_num_sms();
    const bool cooperative_supported = properties->cooperativeLaunch && properties->multiProcessorCount >= num_sms;
    auto plan = select_v41f_qkv_plan(m, n, num_sms, cooperative_supported, tuned);
    // The split store needs a tile wholly inside one output and a fused scale store.
    if (!PacketQB && !native_q8 && index_q &&
        (plan.q_b.schedule.pipeline != V41fProjectionSchedule::Pipeline::PrefetchAndFuseScaleStore ||
         32768 % plan.q_b.tile.n != 0 || 4096 % plan.q_b.tile.n != 0))
        plan.q_b = plan_v41f_q_b_general(m, n, num_sms);
    run_v41f_qkv_lora(plan, x, qkv_weight, q_b_weight, q_norm_weight, kv_norm_weight,
                     positions, cos_sin, slots, q, cache, eps, UniformFP8, skip_slot_zero,
                     PacketQB, index_q ? &*index_q : nullptr, tuned);
}

static void v41f_qkv_lora(const ScaledTensor& x, const ScaledTensor& qkv_weight,
                         const ScaledTensor& q_b_weight, const torch::Tensor& q_norm_weight,
                         const torch::Tensor& kv_norm_weight, const torch::Tensor& positions,
                         const torch::Tensor& cos_sin, const torch::Tensor& slots,
                         const torch::Tensor& q, const torch::Tensor& cache, float eps) {
    v41f_qkv_lora_impl<false>(x, qkv_weight, q_b_weight, q_norm_weight, kv_norm_weight,
                              positions, cos_sin, slots, q, cache, eps, false);
}

} // namespace deep_gemm::experimental
