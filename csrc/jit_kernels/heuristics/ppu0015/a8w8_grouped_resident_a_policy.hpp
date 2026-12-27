#pragma once

#include <cmath>
#include <cstddef>
#include <optional>
#include <vector>

#include <deep_gemm/common/gemm_occ_model.cuh>

namespace deep_gemm_ppu15_resident_a {

struct ResidentAConfig {
    int block_m = 0;
    int block_n = 0;
    int block_k = 0;
    int warp_m = 0;
    int warp_n = 0;
    int num_stages = 3;
    int smem_bytes = 0;
};

// Exact TSM footprint for PPU0015 MGroupedNoPad Resident-A + 3-Slot Ring-B:
// Resident-A (bm * k) + Ring-B (stages * bn * bk) + 128B-aligned double-buffered scales.
// Matches A8W8GroupedResidentAKernel::SharedStorageSize on the device.
constexpr size_t resident_a_smem_bytes(int bm, int bn, int bk, int k, int stages) {
    const size_t scale_bytes =
        ((static_cast<size_t>(bm) + 2u * static_cast<size_t>(bn)) * sizeof(float) + 127u) & ~size_t(127u);
    return static_cast<size_t>(bm) * static_cast<size_t>(k) +
           static_cast<size_t>(stages) * static_cast<size_t>(bn) * static_cast<size_t>(bk) +
           scale_bytes;
}

constexpr bool can_use_resident_a(int bm, int bn, int bk, int wm, int wn,
                                  int k, int n, int stages,
                                  bool is_a8w4, bool is_nopad_preprocess,
                                  size_t max_smem) {
    if (is_a8w4 || !is_nopad_preprocess) {
        return false;
    }
    if ((bm != 64 && bm != 128) || bn <= 0 || bk != 128) {
        return false;
    }
    if (wm <= 0 || wn <= 0 || (wm % 16 != 0) || (wn % 16 != 0)) {
        return false;
    }
    if ((bm % wm != 0) || (bn % wn != 0)) {
        return false;
    }
    if (stages != 3 || (k % bk != 0) || (k / bk < 3)) {
        return false;
    }
    if (n < bn || (n % bn != 0) || (bn % 2 != 0)) {
        return false;
    }
    if ((bm / wm) * (bn / wn) < 4) {
        return false;
    }
    if ((wm / 16) * (wn / 16) > 12) {
        return false;
    }
    return resident_a_smem_bytes(bm, bn, bk, k, stages) <= max_smem;
}

// Hardware-resource-driven tile search for PPU0015 MGroupedNoPad Resident-A:
// Evaluates aligned CTA N-widths and warp decompositions against live device TSM,
// VREG, and warp-engine limits (PpuHwParams + estimate_gemm_occupancy). Keeps baseline BM
// when baseline BM in {64, 128}, and evaluates BM=128 when baseline BM>128 is capped at
// 1 CTA/CU by TSM; requires >= 2 CTAs/CU and >= 2 resident warps per warp engine,
// selecting the widest N-tile with maximum warp arithmetic intensity (wm * wn) / (wm + wn).
inline std::optional<ResidentAConfig> select_resident_a_config(
    int base_bm, int base_bk, int base_smem_bytes, int n, int k, int num_groups) {
    if (num_groups < 128 || base_bm < 64 || base_bk != 128 ||
        (k % base_bk != 0) || (k / base_bk < 3)) {
        return std::nullopt;
    }
    const deep_gemm::PpuHwParams& hw = deep_gemm::PpuHwParams::instance();
    if (hw.tsm_per_cu <= 0 || hw.max_threads_per_cta <= 0 ||
        hw.max_warps_per_cu <= 0 || hw.total_vreg_per_cu <= 0) {
        return std::nullopt;
    }
    if (num_groups > hw.max_threads_per_cta) {
        return std::nullopt;
    }
    const size_t max_smem_for_2cta = static_cast<size_t>(hw.tsm_per_cu / 2);

    std::vector<int> bm_candidates;
    if (base_bm == 64 || base_bm == 128) {
        bm_candidates.push_back(base_bm);
    } else if (base_bm > 128 && base_smem_bytes > hw.tsm_per_cu / 2) {
        bm_candidates.push_back(128);
    }
    if (bm_candidates.empty()) {
        return std::nullopt;
    }

    bool found = false;
    ResidentAConfig best{};
    double best_warp_ai = -1.0;

    constexpr int kBnCandidates[] = {256, 192, 128};
    constexpr int kWarpCounts[] = {1, 2, 4, 8};

    for (int bm : bm_candidates) {
        for (int bn : kBnCandidates) {
            // Require >= 2 N-tiles per M-block so keeping A resident amortizes A loads,
            // and exact N divisibility for zero-waste packed bf16x2 stores.
            if (n < 2 * bn || (n % bn != 0)) {
                continue;
            }
            const size_t smem_bytes = resident_a_smem_bytes(bm, bn, base_bk, k, /*stages=*/3);
            if (smem_bytes > max_smem_for_2cta) {
                continue;
            }

            for (int warps_m : kWarpCounts) {
                if (bm % (warps_m * 16) != 0) {
                    continue;
                }
                const int wm = bm / warps_m;
                for (int warps_n : kWarpCounts) {
                    const int warps_per_cta = warps_m * warps_n;
                    if (warps_per_cta < 4 || warps_per_cta * 32 > hw.max_threads_per_cta) {
                        continue;
                    }
                    if (bn % (warps_n * 16) != 0) {
                        continue;
                    }
                    const int wn = bn / warps_n;

                    if (!can_use_resident_a(bm, bn, base_bk, wm, wn, k, n, /*stages=*/3,
                                            /*is_a8w4=*/false, /*is_nopad_preprocess=*/true,
                                            max_smem_for_2cta)) {
                        continue;
                    }
                    const auto occ = deep_gemm::estimate_gemm_occupancy(
                        bm, bn, base_bk, wm, wn, base_bk, static_cast<int>(smem_bytes),
                        /*bits_a=*/8, /*bits_b=*/8, /*bits_acc=*/32,
                        hw.tsm_per_cu, hw.max_threads_per_cta, hw.max_warps_per_cu, hw.total_vreg_per_cu,
                        /*is_blockwise=*/false, /*vreg_overhead=*/6);
                    if (occ.occ < 2) {
                        continue;
                    }
                    if (occ.occ * occ.warps_per_cta < occ.we_per_cu * 2) {
                        continue;
                    }

                    const double warp_ai = static_cast<double>(wm * wn) / static_cast<double>(wm + wn);
                    const bool better = !found ||
                                        (bn > best.block_n) ||
                                        (bn == best.block_n && warp_ai > best_warp_ai + 1e-6) ||
                                        (bn == best.block_n && std::abs(warp_ai - best_warp_ai) <= 1e-6 && wm > best.warp_m);
                    if (better) {
                        found = true;
                        best = ResidentAConfig{bm, bn, base_bk, wm, wn, 3, static_cast<int>(smem_bytes)};
                        best_warp_ai = warp_ai;
                    }
                }
            }
            if (found) {
                break;
            }
        }
        if (found) {
            break;
        }
    }

    if (!found) {
        return std::nullopt;
    }
    return best;
}

} // namespace deep_gemm_ppu15_resident_a
