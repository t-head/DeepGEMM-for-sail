#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <torch/torch.h>
#include "../../jit/compiler.hpp"
#include "../../jit/device_runtime.hpp"
#include "../../jit/kernel_runtime.hpp"

namespace deep_gemm::mega {

struct MegaMoEStagedScratchLayout {
    int64_t l1_acts, l1_sf, l2_acts, l2_sf, src_info, copy_ready, tasks_l1, tasks_l2, total_bytes;
};

struct MegaMoEStagedSymLayout {
    int64_t off_staging_cnt, off_staging_tok, off_staging_sf, off_dispatch, off_scatter, total_bytes;
};

static inline int64_t align_up_256(int64_t x, int64_t a = 256) {
    return ((x + a - 1) / a) * a;
}

static inline int64_t align_up_512(int64_t x) {
    return align_up_256(x, 512);
}

static inline MegaMoEStagedScratchLayout make_mega_moe_staged_scratch_layout(
    int ranks, int experts, int cap, int topk, int hidden, int inter) {
    const int e_local = experts / ranks;
    const int borrowed = (ranks == 4 || ranks == 8 || ranks == 16 || ranks == 32 || ranks == 64) &&
                         (experts + 8 * ranks <= 1024) && (e_local + 8 <= 256) &&
                         (int64_t(cap) * ranks * topk >= 768) ? 8 : 0;
    const int physical_local = e_local + borrowed;
    const int64_t max_local_rows = int64_t(ranks) * cap * std::min(topk, e_local);
    const int64_t max_padded_rows = max_local_rows + int64_t(physical_local) * 256;
    const int64_t max_m_blks = physical_local + (max_local_rows / 16) + 32;
    const int64_t max_n_blks = std::max((inter * 2) / 64, hidden / 64);
    const int64_t max_tasks = max_m_blks * max_n_blks;
    int64_t off = 0;
    auto take = [&](int64_t bytes) {
        const int64_t cur = off;
        off = align_up_256(off + bytes);
        return cur;
    };
    MegaMoEStagedScratchLayout l{};
    l.l1_acts = take(max_padded_rows * (hidden / 2));
    l.l1_sf = take(max_padded_rows * (hidden / 64) * 2);
    l.l2_acts = take(max_padded_rows * (inter / 2));
    l.l2_sf = take(max_padded_rows * (inter / 64) * 2);
    l.src_info = take(max_padded_rows * 4);
    l.copy_ready = take(max_m_blks * 2 * 4);
    l.tasks_l1 = take(max_tasks * 4 * 4);
    l.tasks_l2 = take(max_tasks * 4 * 4);
    l.total_bytes = align_up_256(off);
    return l;
}

static inline MegaMoEStagedSymLayout make_mega_moe_staged_sym_layout(
    int ranks, int experts, int cap, int topk, int hidden) {
    const int e_local = experts / ranks;
    int64_t off = 16384;
    MegaMoEStagedSymLayout l{};
    l.off_staging_cnt = align_up_512(off);
    off = l.off_staging_cnt + int64_t(2) * ranks * e_local * 4;
    l.off_staging_tok = align_up_512(off);
    off = l.off_staging_tok + int64_t(2) * e_local * ranks * cap * 4;
    l.off_staging_sf = align_up_512(off);
    off = l.off_staging_sf + int64_t(2) * ranks * cap * (hidden / 32);
    l.off_dispatch = align_up_512(off);
    off = l.off_dispatch + int64_t(2) * ranks * cap * (hidden / 2);
    l.off_scatter = align_up_512(off);
    const int64_t n_blks256 = hidden / 256;
    l.total_bytes = align_up_512(l.off_scatter + int64_t(2) * cap * n_blks256 * topk * 512);
    return l;
}

// The staged path is opt-in through DG_MEGAMOE_STAGED=1; any other value
// (including unset or invalid values) keeps the original DeepGEMM path.
static inline bool mega_moe_staged_env_enabled() {
    const char* value = std::getenv("DG_MEGAMOE_STAGED");
    if (value != nullptr && std::string(value) == "1")
        return true;
    const char* fp4_value = std::getenv("DG_MEGAMOE_FP4_STAGED");
    return fp4_value != nullptr && std::string(fp4_value) == "1";
}

static inline std::string mega_moe_staged_support_reason(
    int num_ranks, int num_experts_per_rank, int num_topk, int hidden,
    int intermediate_hidden, int num_max_tokens_per_rank, int num_sms) {
    if (num_ranks < 1 || num_ranks > 64 || (num_ranks & (num_ranks - 1)) != 0 ||
        (num_ranks > 32 && num_ranks != 64))
        return "requires power-of-two EP in [1, 32] or 64";
    if (num_experts_per_rank < 1 || num_experts_per_rank > 256 ||
        int64_t(num_ranks) * num_experts_per_rank > 1024)
        return "requires at most 256 experts per rank and 1024 total experts";
    if (num_topk < 1 || num_topk > 32)
        return "requires top-k in [1, 32]";
    if (hidden != 5120)
        return "requires hidden 5120";
    if (intermediate_hidden <= 0 || intermediate_hidden % 256 != 0)
        return "requires intermediate hidden divisible by 256";
    if (num_sms != 39)
        return "requires 39 SMs";
    if (num_max_tokens_per_rank <= 0 || num_max_tokens_per_rank % 16 != 0)
        return "requires token capacity aligned to 16";
    const int64_t packed_limit = (int64_t(1) << 21) -
        ((num_ranks == 64 && num_topk == 32) ? 1 : 0);
    if (num_max_tokens_per_rank > packed_limit)
        return "token capacity exceeds packed token index limit";
    if (int64_t(num_ranks) * num_max_tokens_per_rank * num_topk >
        std::numeric_limits<int32_t>::max())
        return "token capacity exceeds 32-bit routing indexing";
    const int e_local = num_experts_per_rank;
    const int64_t max_local_rows =
        int64_t(num_ranks) * num_max_tokens_per_rank * std::min(num_topk, e_local);
    if (max_local_rows > std::numeric_limits<int32_t>::max())
        return "token capacity exceeds 32-bit row indexing";
    const auto scratch = make_mega_moe_staged_scratch_layout(
        num_ranks, num_ranks * num_experts_per_rank, num_max_tokens_per_rank,
        num_topk, hidden, intermediate_hidden);
    if (scratch.total_bytes <= 0)
        return "invalid staged workspace layout";
    const auto sym = make_mega_moe_staged_sym_layout(
        num_ranks, num_ranks * num_experts_per_rank, num_max_tokens_per_rank, num_topk, hidden);
    if (sym.total_bytes <= 0)
        return "invalid staged symmetric workspace layout";
    return {};
}

static inline std::string mega_moe_staged_schedule_reason(
    int num_tokens, int num_experts_per_rank, int num_topk, int num_ranks) {
    // The staged kernels support unequal per-rank token counts (including 0),
    // so dispatch must not depend on local num_tokens/topk: all ranks in the
    // collective must select the same staged or non-staged protocol.
    (void)num_tokens;
    (void)num_topk;
    if (num_ranks != 4 && num_ranks != 8)
        return "original provider selects split L1/L2 only for EP 4 or 8";
    if (num_experts_per_rank < 40)
        return "original provider selects non-split tile below 40 local experts";
    return {};
}

template <typename Args>
static inline std::string mega_moe_staged_macro_defs(const Args& a) {
    char clamp_literal[64];
    std::snprintf(clamp_literal, sizeof(clamp_literal), "%.9ef", a.clamp_val);
    return std::string("") +
        "#define MEGA_MOE_STAGED_HIDDEN " + std::to_string(a.hidden) + "\n" +
        "#define MEGA_MOE_STAGED_INTER " + std::to_string(a.inter) + "\n" +
        "#define MEGA_MOE_STAGED_NUM_EXPERTS " + std::to_string(a.num_experts) + "\n" +
        "#define MEGA_MOE_STAGED_TOPK " + std::to_string(a.topk) + "\n" +
        "#define MEGA_MOE_STAGED_EP_SIZE " + std::to_string(a.ep_size) + "\n" +
        "#define MEGA_MOE_STAGED_NUM_CTAS " + std::to_string(a.num_ctas) + "\n" +
        "#define MEGA_MOE_STAGED_ALLOW_HELPERS " + std::to_string(a.allow_helpers) + "\n" +
        "#define MEGA_MOE_STAGED_CLAMP_VAL " + std::string(clamp_literal) + "\n";
}

struct MegaMoEStagedGeometryArgs {
    int hidden, inter, num_experts, topk, ep_size, num_ctas, allow_helpers;
    float clamp_val;
};

class MegaMoEStagedL1Runtime final : public LaunchRuntime<MegaMoEStagedL1Runtime> {
public:
    static constexpr const char* kName = "mega_moe_staged_l1";
    struct Args {
        LaunchArgs launch_args;
        const unsigned long long* peer_bases;
        const unsigned char* x_fp4;
        const unsigned char* x_sf;
        const long long* ids;
        int* recv_stats;
        unsigned int* copy_ready;
        unsigned int* tasks_l1;
        unsigned int* tasks_l2;
        unsigned int* src_info;
        unsigned char* l1acts;
        unsigned short* l1sf;
        const unsigned char* w1;
        const unsigned short* w1sf;
        unsigned char* l2acts;
        unsigned short* l2sf;
        const unsigned char* w2;
        const unsigned short* w2sf;
        int num_tokens, raw_stride, has_recv_stats, my_rank;
        long long off_staging_cnt, off_staging_tok, off_staging_sf, off_dispatch, off_scatter;
        int push_disp;
        unsigned int* dg_arrival;
        int hidden, inter, num_experts, topk, ep_size, num_ctas, allow_helpers;
        float clamp_val;
    };
    static std::string generate_impl(const Args& a) {
        return mega_moe_staged_macro_defs(a) + R"(
#define MEGA_MOE_STAGED_DEFINE_L1
#include <deep_gemm/impls/sm89_fp4_fp4_mega_moe_staged.cuh>
static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&mega_moe_staged_l1_kernel);
}
)";
    }
    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args a) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config,
            a.peer_bases, a.x_fp4, a.x_sf, a.ids, a.recv_stats, a.copy_ready,
            a.tasks_l1, a.tasks_l2, a.src_info, a.l1acts, a.l1sf,
            a.w1, a.w1sf, a.l2acts, a.l2sf, a.w2, a.w2sf,
            a.num_tokens, a.raw_stride, a.has_recv_stats, a.my_rank,
            a.off_staging_cnt, a.off_staging_tok, a.off_staging_sf,
            a.off_dispatch, a.off_scatter, a.push_disp, a.dg_arrival));
    }
};

class MegaMoEStagedL2Runtime final : public LaunchRuntime<MegaMoEStagedL2Runtime> {
public:
    static constexpr const char* kName = "mega_moe_staged_l2";
    struct Args {
        LaunchArgs launch_args;
        const unsigned long long* peer_bases;
        const unsigned long long* ctrl_peer_bases;
        const unsigned int* tasks_l2;
        const unsigned int* src_info;
        const unsigned char* l2acts;
        const unsigned short* l2sf;
        const unsigned char* w2;
        const unsigned short* w2sf;
        int raw_stride, my_rank;
        long long off_scatter;
        int hidden, inter, num_experts, topk, ep_size, num_ctas, allow_helpers;
        float clamp_val;
    };
    static std::string generate_impl(const Args& a) {
        return mega_moe_staged_macro_defs(a) + R"(
#define MEGA_MOE_STAGED_DEFINE_L2
#include <deep_gemm/impls/sm89_fp4_fp4_mega_moe_staged.cuh>
static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&mega_moe_staged_l2_kernel);
}
)";
    }
    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args a) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config,
            a.peer_bases, a.ctrl_peer_bases, a.tasks_l2, a.src_info,
            a.l2acts, a.l2sf, a.w2, a.w2sf, a.raw_stride, a.my_rank, a.off_scatter));
    }
};

class MegaMoEStagedReduceRuntime final : public LaunchRuntime<MegaMoEStagedReduceRuntime> {
public:
    static constexpr const char* kName = "mega_moe_staged_reduce";
    struct Args {
        LaunchArgs launch_args;
        const unsigned long long* peer_bases;
        const unsigned long long* ctrl_peer_bases;
        const long long* ids;
        const float* wts;
        void* y;
        int num_tokens, raw_stride, my_rank;
        long long off_scatter;
        int hidden, inter, num_experts, topk, ep_size, num_ctas, allow_helpers;
        float clamp_val;
    };
    static std::string generate_impl(const Args& a) {
        return mega_moe_staged_macro_defs(a) + R"(
#define MEGA_MOE_STAGED_DEFINE_REDUCE
#include <deep_gemm/impls/sm89_fp4_fp4_mega_moe_staged.cuh>
static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&mega_moe_staged_reduce_kernel);
}
)";
    }
    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args a) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config,
            a.peer_bases, a.ctrl_peer_bases, a.ids, a.wts, a.y,
            a.num_tokens, a.raw_stride, a.my_rank, a.off_scatter));
    }
};

class MegaMoEStagedReduceSharedRuntime final : public LaunchRuntime<MegaMoEStagedReduceSharedRuntime> {
public:
    static constexpr const char* kName = "mega_moe_staged_reduce_shared";
    struct Args {
        LaunchArgs launch_args;
        const unsigned long long* peer_bases;
        const unsigned long long* ctrl_peer_bases;
        const long long* ids;
        const float* wts;
        void* y;
        const void* shared;
        int num_tokens, raw_stride, my_rank;
        long long off_scatter;
        int hidden, inter, num_experts, topk, ep_size, num_ctas, allow_helpers;
        float clamp_val;
    };
    static std::string generate_impl(const Args& a) {
        return mega_moe_staged_macro_defs(a) + R"(
#define MEGA_MOE_STAGED_DEFINE_REDUCE_SHARED
#include <deep_gemm/impls/sm89_fp4_fp4_mega_moe_staged.cuh>
static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&mega_moe_staged_reduce_shared_kernel);
}
)";
    }
    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args a) {
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config,
            a.peer_bases, a.ctrl_peer_bases, a.ids, a.wts, a.y, a.shared,
            a.num_tokens, a.raw_stride, a.my_rank, a.off_scatter));
    }
};

static constexpr int kMegaMoEStagedSmemBytes = 242816;
static constexpr int kMegaMoEStagedReduceGrid = 312;
static constexpr int kMegaMoEStagedReduceBlock = 128;
static constexpr int kMegaMoEStagedAllowHelpers = 0;

static inline void launch_mega_moe_staged(
    uint8_t* base, const layout::MegaMoEBuffer& mega_buffer,
    const torch::Tensor& l1_weights, const torch::Tensor& l1_weights_sf,
    const torch::Tensor& l2_weights, const torch::Tensor& l2_weights_sf,
    const std::optional<torch::Tensor>& recv_stats, void* y_ptr,
    int num_tokens, int num_ranks, int rank_idx, int num_experts_per_rank,
    int num_topk, int hidden, int intermediate_hidden, int raw_stride,
    const unsigned long long* staged_peer_bases, uint8_t* staged_scratch,
    const void* shared_ptr, int num_sms, float clamp_val) {
    const int total_experts = num_ranks * num_experts_per_rank;
    const auto scratch = make_mega_moe_staged_scratch_layout(
        num_ranks, total_experts, raw_stride, num_topk, hidden, intermediate_hidden);
    const auto sym = make_mega_moe_staged_sym_layout(
        num_ranks, total_experts, raw_stride, num_topk, hidden);
    auto* l1acts = staged_scratch + scratch.l1_acts;
    auto* l1sf = reinterpret_cast<unsigned short*>(staged_scratch + scratch.l1_sf);
    auto* l2acts = staged_scratch + scratch.l2_acts;
    auto* l2sf = reinterpret_cast<unsigned short*>(staged_scratch + scratch.l2_sf);
    auto* src_info = reinterpret_cast<unsigned int*>(staged_scratch + scratch.src_info);
    auto* copy_ready = reinterpret_cast<unsigned int*>(staged_scratch + scratch.copy_ready);
    auto* tasks_l1 = reinterpret_cast<unsigned int*>(staged_scratch + scratch.tasks_l1);
    auto* tasks_l2 = reinterpret_cast<unsigned int*>(staged_scratch + scratch.tasks_l2);
    auto* dg_signals = reinterpret_cast<layout::MegaMoESignals*>(base);
    auto* x_fp4 = mega_buffer.dispatch_data.data(base);
    auto* x_sf = reinterpret_cast<const unsigned char*>(mega_buffer.staging_scales[0].data(base));
    auto* ids = mega_buffer.topk_idx.data<int64_t>(base);

    const int has_stats = recv_stats.has_value() ? 1 : 0;
    int* stats_ptr = has_stats ? recv_stats->data_ptr<int32_t>() : nullptr;

    const auto geom = MegaMoEStagedGeometryArgs{
        hidden, intermediate_hidden, total_experts, num_topk, num_ranks,
        num_sms, kMegaMoEStagedAllowHelpers, clamp_val};
    auto fill_geometry = [&](auto& args) {
        args.hidden = geom.hidden;
        args.inter = geom.inter;
        args.num_experts = geom.num_experts;
        args.topk = geom.topk;
        args.ep_size = geom.ep_size;
        args.num_ctas = geom.num_ctas;
        args.allow_helpers = geom.allow_helpers;
        args.clamp_val = geom.clamp_val;
    };

    MegaMoEStagedL1Runtime::Args l1_args{
        {dim3(static_cast<unsigned int>(num_sms)), dim3(512), kMegaMoEStagedSmemBytes},
        staged_peer_bases, x_fp4, x_sf, reinterpret_cast<const long long*>(ids), stats_ptr,
        copy_ready, tasks_l1, tasks_l2, src_info,
        l1acts, l1sf,
        l1_weights.data_ptr<uint8_t>(), l1_weights_sf.data_ptr<uint16_t>(),
        l2acts, l2sf,
        l2_weights.data_ptr<uint8_t>(), l2_weights_sf.data_ptr<uint16_t>(),
        num_tokens, raw_stride, has_stats, rank_idx,
        sym.off_staging_cnt, sym.off_staging_tok, sym.off_staging_sf,
        sym.off_dispatch, sym.off_scatter, 0,
        &dg_signals->scatter_arrivals[rank_idx],
        0, 0, 0, 0, 0, 0, 0, 0.0f};
    fill_geometry(l1_args);
    {
        const auto runtime = compiler->build(MegaMoEStagedL1Runtime::kName, MegaMoEStagedL1Runtime::generate(l1_args));
        MegaMoEStagedL1Runtime::launch(runtime, l1_args);
    }

    MegaMoEStagedL2Runtime::Args l2_args{
        {dim3(static_cast<unsigned int>(num_sms)), dim3(512), kMegaMoEStagedSmemBytes},
        staged_peer_bases, staged_peer_bases, tasks_l2, src_info,
        l2acts, l2sf,
        l2_weights.data_ptr<uint8_t>(), l2_weights_sf.data_ptr<uint16_t>(),
        raw_stride, rank_idx, sym.off_scatter,
        0, 0, 0, 0, 0, 0, 0, 0.0f};
    fill_geometry(l2_args);
    {
        const auto runtime = compiler->build(MegaMoEStagedL2Runtime::kName, MegaMoEStagedL2Runtime::generate(l2_args));
        MegaMoEStagedL2Runtime::launch(runtime, l2_args);
    }

    if (shared_ptr != nullptr) {
        MegaMoEStagedReduceSharedRuntime::Args red_args{
            {dim3(kMegaMoEStagedReduceGrid), dim3(kMegaMoEStagedReduceBlock), 0},
            staged_peer_bases, staged_peer_bases,
            reinterpret_cast<const long long*>(ids), mega_buffer.topk_weights.data<float>(base),
            y_ptr, shared_ptr,
            num_tokens, raw_stride, rank_idx, sym.off_scatter,
            0, 0, 0, 0, 0, 0, 0, 0.0f};
        fill_geometry(red_args);
        const auto runtime = compiler->build(
            MegaMoEStagedReduceSharedRuntime::kName, MegaMoEStagedReduceSharedRuntime::generate(red_args));
        MegaMoEStagedReduceSharedRuntime::launch(runtime, red_args);
    } else {
        MegaMoEStagedReduceRuntime::Args red_args{
            {dim3(kMegaMoEStagedReduceGrid), dim3(kMegaMoEStagedReduceBlock), 0},
            staged_peer_bases, staged_peer_bases,
            reinterpret_cast<const long long*>(ids), mega_buffer.topk_weights.data<float>(base),
            y_ptr,
            num_tokens, raw_stride, rank_idx, sym.off_scatter,
            0, 0, 0, 0, 0, 0, 0, 0.0f};
        fill_geometry(red_args);
        const auto runtime = compiler->build(
            MegaMoEStagedReduceRuntime::kName, MegaMoEStagedReduceRuntime::generate(red_args));
        MegaMoEStagedReduceRuntime::launch(runtime, red_args);
    }
}

}  // namespace deep_gemm::mega
