#pragma once

#include <algorithm>
#include <cstdint>

#include "../../../utils/math.hpp"
#include <deep_gemm/common/fused_gemm_common.cuh>
#include <deep_gemm/common/gemm_occ_model.cuh>

namespace deep_gemm_ppu15_fused {

// Hardware-resource + Pareto-dominance N-tile refinement for PPU0015 MGroupedFused:
// Because the baseline search only enumerates power-of-two BN, non-power-of-two N
// (e.g. N=192, 384, 576, 380) can incur 25-33% padded-column waste. A narrower hardware-
// aligned BN candidate (multiple of warps_n * 16) replaces BN_base only when it strictly
// reduces padded FLOPs (n_tiles * bn), does not increase total A+B memory traffic
// (n_tiles * (bm + bn)), and preserves both pipeline depth and device occupancy.
// Never changes block_m so moe_align_block_size routing alignment stays invariant.
inline void refine_a8w8_grouped_fused_config(
    int bm, int bk, int n, int k,
    int& bn, int& wm, int& wn, int& num_stages) {
    if (bm <= 0 || bn <= 64 || bk <= 0 || wm <= 0 || wn <= 0 || num_stages <= 0) {
        return;
    }
    if (n <= 0 || k < bk || (n % bn == 0) || (bn % wn != 0)) {
        return;
    }

    const deep_gemm::PpuHwParams& hw = deep_gemm::PpuHwParams::instance();
    if (hw.tsm_per_cu <= 0 || hw.max_threads_per_cta <= 0 ||
        hw.max_warps_per_cu <= 0 || hw.total_vreg_per_cu <= 0) {
        return;
    }

    const int warps_n = bn / wn;
    const int base_smem = static_cast<int>(
        deep_gemm::gemm_smem_total_size(1, static_cast<uint32_t>(num_stages),
                                        static_cast<uint32_t>(bm),
                                        static_cast<uint32_t>(bn),
                                        static_cast<uint32_t>(bk)));
    const auto occ_base = deep_gemm::estimate_gemm_occupancy(
        bm, bn, bk, wm, wn, bk, base_smem,
        /*bits_a=*/8, /*bits_b=*/8, /*bits_acc=*/32,
        hw.tsm_per_cu, hw.max_threads_per_cta, hw.max_warps_per_cu, hw.total_vreg_per_cu,
        /*is_blockwise=*/false, /*vreg_overhead=*/6);
    if (occ_base.occ <= 0) {
        return;
    }

    const int n_tiles_base = deep_gemm::ceil_div(n, bn);
    int best_padded_n = n_tiles_base * bn;
    int best_traffic = n_tiles_base * (bm + bn);
    int best_bn = bn;
    int best_wn = wn;
    int best_stages = num_stages;

    const int max_stage_cand = std::min(k / bk, std::max(num_stages, 4));
    constexpr int kBnCandidates[] = {192, 128, 64};

    for (int bn_cand : kBnCandidates) {
        if (bn_cand >= bn) {
            continue;
        }
        if (bn_cand % (warps_n * 16) != 0) {
            continue;
        }
        const int wn_cand = bn_cand / warps_n;

        const int n_tiles_cand = deep_gemm::ceil_div(n, bn_cand);
        const int padded_n_cand = n_tiles_cand * bn_cand;
        const int traffic_cand = n_tiles_cand * (bm + bn_cand);
        // Pareto dominance: strictly less padded compute and no increase in A+B traffic.
        if (padded_n_cand >= best_padded_n) {
            continue;
        }
        if (traffic_cand > best_traffic) {
            continue;
        }

        // Verify hardware TSM & occupancy sustain at least the baseline pipeline depth and occ.
        int cand_stages = 0;
        for (int st = max_stage_cand; st >= num_stages; --st) {
            const int smem_bytes = static_cast<int>(
                deep_gemm::gemm_smem_total_size(1, static_cast<uint32_t>(st),
                                                static_cast<uint32_t>(bm),
                                                static_cast<uint32_t>(bn_cand),
                                                static_cast<uint32_t>(bk)));
            if (smem_bytes > hw.tsm_per_cu) {
                continue;
            }
            const auto occ_cand = deep_gemm::estimate_gemm_occupancy(
                bm, bn_cand, bk, wm, wn_cand, bk, smem_bytes,
                /*bits_a=*/8, /*bits_b=*/8, /*bits_acc=*/32,
                hw.tsm_per_cu, hw.max_threads_per_cta, hw.max_warps_per_cu, hw.total_vreg_per_cu,
                /*is_blockwise=*/false, /*vreg_overhead=*/6);
            if (occ_cand.occ >= occ_base.occ) {
                cand_stages = st;
                break;
            }
        }
        if (cand_stages == 0) {
            continue;
        }

        best_padded_n = padded_n_cand;
        best_traffic = traffic_cand;
        best_bn = bn_cand;
        best_wn = wn_cand;
        best_stages = cand_stages;
    }

    bn = best_bn;
    wn = best_wn;
    num_stages = best_stages;
}

// Admission gate for the standalone PPU0015 per-channel fused MoE fast-path kernel:
// Selects single-CTA/CU tiles that saturate all warp engines on their own
// (occ == 1 && warps_per_cta >= 2 * we_per_cu) with exact K divisibility and
// enough K-tiles to fill the >= 3-stage pipeline.
inline bool should_use_a8w8_grouped_fused_ppu15(
    int bm, int bn, int bk, int wm, int wn,
    int num_stages, int n, int k, int smem_bytes) {
    if (bm <= 0 || bn <= 0 || bk < 64 || (bk % 32 != 0)) {
        return false;
    }
    if (wm <= 0 || wn <= 0 || (bm % wm != 0) || (bn % wn != 0)) {
        return false;
    }
    if (n <= 0 || k <= 0 || num_stages < 3) {
        return false;
    }
    if ((k % bk != 0) || (k / bk < num_stages)) {
        return false;
    }

    // Require complete A-copy M-tiling so cached-offset prefetch_A_token_offsets never
    // reads past the logical BLOCK_M routing slice or sorted_token_ids allocation.
    const int block_size = (bm / wm) * (bn / wn) * 32;
    const int elem_in_line = std::min(bk, 128);
    if (elem_in_line < 16 || (elem_in_line % 16 != 0) || (bk % elem_in_line != 0)) {
        return false;
    }
    const int thread_k = std::min(block_size, elem_in_line / 16);
    if (thread_k <= 0 || (block_size % thread_k != 0)) {
        return false;
    }
    const int tiler_m = block_size / thread_k;
    if (tiler_m <= 0 || ((bm > tiler_m) && (bm % tiler_m != 0))) {
        return false;
    }

    const deep_gemm::PpuHwParams& hw = deep_gemm::PpuHwParams::instance();
    if (hw.tsm_per_cu <= 0 || hw.max_threads_per_cta <= 0 ||
        hw.max_warps_per_cu <= 0 || hw.total_vreg_per_cu <= 0) {
        return false;
    }
    if (smem_bytes <= 0 || smem_bytes > hw.tsm_per_cu) {
        return false;
    }

    const auto occ_est = deep_gemm::estimate_gemm_occupancy(
        bm, bn, bk, wm, wn, bk, smem_bytes,
        /*bits_a=*/8, /*bits_b=*/8, /*bits_acc=*/32,
        hw.tsm_per_cu, hw.max_threads_per_cta, hw.max_warps_per_cu, hw.total_vreg_per_cu,
        /*is_blockwise=*/false, /*vreg_overhead=*/6);
    if (occ_est.occ != 1) {
        return false;
    }
    if (occ_est.warps_per_cta < occ_est.we_per_cu * 2) {
        return false;
    }
    return true;
}

} // namespace deep_gemm_ppu15_fused
