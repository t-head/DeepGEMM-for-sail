#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

#include <deep_gemm/common/gemm_occ_model.cuh>

namespace deep_gemm_int8 {

struct Dense810eTile {
    int bm, bn, bk, wm, wn, stages, smem;
    bool overlap;
    bool persistent;
};

inline constexpr int dense_810e_smem(int bm, int bn, int bk, int wm, int stages) {
    const int mainloop = stages * (bm + bn) * bk;
    const int epilogue = (bm / wm) * 16 * bn * sizeof(float) + 128;
    return std::max(mainloop, epilogue);
}

inline bool keep_dense_810e_legacy(int m, int n, int num_cus, int bm, int bn, int bk,
                                   int wm, int wn, int smem, const deep_gemm::PpuHwParams& hw) {
    const auto resources = deep_gemm::estimate_gemm_occupancy(
        bm, bn, bk, wm, wn, bk, smem, 8, 8, 32, hw.tsm_per_cu,
        hw.max_threads_per_cta, hw.max_warps_per_cu, hw.total_vreg_per_cu, false, 6);
    if (num_cus <= 0 || resources.occ == 0)
        return false;

    const int tiles_m = (m - 1) / bm + 1;
    const int64_t tiles = int64_t(tiles_m) * ((n - 1) / bn + 1);
    const int slots = num_cus * resources.occ;
    const int64_t waves = (tiles - 1) / slots + 1;
    // For shallow, nearly full launches the legacy tile's pipeline can
    // outweigh streaming each B tile only once.
    return waves <= 2 * tiles_m && 10 * tiles >= 9 * waves * slots;
}

inline std::optional<Dense810eTile> select_dense_810e_tile(
        int m, int n, int k, int max_bm, int tensor_cus, int l2_bytes, int max_smem,
        const deep_gemm::PpuHwParams& hw) {
    if (m <= 32 || m > 128 || n <= 0 || n % 8 || k < 256 || k % 128 || tensor_cus <= 0)
        return std::nullopt;

    const bool large_m = m > 96;
    std::optional<Dense810eTile> best;
    double best_cost = std::numeric_limits<double>::infinity();
    const int64_t bytes_a = int64_t(m) * k, bytes_b = int64_t(n) * k;
    const bool streaming_b = bytes_a + bytes_b + 2 * int64_t(m) * n > l2_bytes;
    for (int bm : {48, 64, 80, 96, 128}) {
        // A single M tile lets each CTA stream B once in the non-persistent kernel.
        if (bm < m || bm > max_bm || (bm == 128) != large_m)
            continue;
        for (int bn : {64, 128, 256}) {
            const int tiles_n = (n - 1) / bn + 1;
            // The two-warp M tile needs less independent N work than the
            // smaller M tiles to keep the warp engines occupied.
            if (tiles_n < ((bn == 256 || streaming_b || bn == 64) ? 2 : 1) * tensor_cus)
                continue;
            for (int bk : {128, 256}) {
                // For narrower streaming tiles, keeping the third stage and
                // its resident CTAs is preferable to doubling the K tile.
                if (k % bk || (bk == 256 && (large_m || (streaming_b && bn < 256))))
                    continue;
                const int deepest = std::min(k / bk, bk == 128 ? 3 : 2);
                for (int stages = 2; stages <= deepest; ++stages) {
                    for (int warp_m_count : {1, 2}) {
                        if (bm % (warp_m_count * 16) || (large_m && warp_m_count != 2))
                            continue;
                        const int wm = bm / warp_m_count;
                        for (int wn : {large_m ? 32 : 16, large_m ? 64 : 32}) {
                            const int smem = dense_810e_smem(bm, bn, bk, wm, stages);
                            if (smem > max_smem)
                                continue;
                            // Two-stage large-M kernels keep fewer K fragments
                            // live. The measured overhead grows with warp N.
                            const int vreg_overhead = large_m && stages == 2 ? wn / 2 : 16 + wm / 4;
                            const auto resources = deep_gemm::estimate_gemm_occupancy(
                                bm, bn, bk, wm, wn, bk, smem, 8, 8, 32, hw.tsm_per_cu,
                                hw.max_threads_per_cta, hw.max_warps_per_cu, hw.total_vreg_per_cu, false,
                                vreg_overhead);
                            if (resources.occ == 0)
                                continue;

                            const int ctas_per_cu = (tiles_n + tensor_cus - 1) / tensor_cus;
                            const int slots = tensor_cus * resources.occ;
                            const int waves = (tiles_n + slots - 1) / slots;
                            // Streaming B also pays for underfilling the first
                            // wave. Cached weights can reuse a smaller launch.
                            const int wave_slots = streaming_b ? slots : std::min(slots, tiles_n);
                            const double tail = double(waves * wave_slots) / tiles_n;
                            const int resident_ctas = std::min(ctas_per_cu, resources.occ);
                            const int resident_warps = resident_ctas * resources.warps_per_cta;
                            const double occupancy_cost = std::max(1.0, 2.0 * resources.we_per_cu / resident_warps);
                            // Independent CTAs can overlap separate AIU loads
                            // when large tiles stream weights beyond L2.
                            const double pipeline_cost = large_m && streaming_b ? 1 + 0.35 / resident_ctas : 1;
                            const double padded_m = double(bm) / m;
                            const double padded_n = double(int64_t(tiles_n) * bn) / n;
                            // Reissuing A loads still costs bandwidth at the AIU even
                            // when the small activation matrix is resident in L2.
                            const double a_repeat_cost = bytes_a <= l2_bytes ? 0.125 : 1.0;
                            const double memory = 1 + double(bytes_a) / bytes_b *
                                (1 + a_repeat_cost * (tiles_n - 1));
                            // Each prefetched tile extends the K work available to
                            // overlap the next AIU transfer. Residency limits the
                            // benefit when a deeper pipeline consumes more SMEM.
                            const double handoff_cost = 1 + 40.0 / (bk * (stages - 1));
                            // A warp reads WM/16 A and WN/16 B fragments to issue
                            // (WM/16)*(WN/16) tensor operations per MMA K atom.
                            const double operand_issue_cost = 1 + 16.0 / wm + 16.0 / wn;
                            // Account for extra live accumulators in wide
                            // large-M warp tiles even without a residency drop.
                            const double register_cost = large_m ?
                                1 + std::max(0, resources.vreg_per_warp - 160) / 512.0 : 1;
                            for (bool persistent : {false, true}) {
                                if (persistent && tiles_n <= slots)
                                    continue;
                                // Persistent blocks trade a synchronization for
                                // keeping the pipeline resident across a partial wave.
                                const double schedule_cost = persistent ?
                                    (large_m ? 1.01 : 1.04) + 0.55 * (tail - 1) : tail;
                                const double cost = std::max(padded_m * padded_n, memory) *
                                    schedule_cost * occupancy_cost * pipeline_cost * handoff_cost *
                                    operand_issue_cost * register_cost;
                                if (cost < best_cost) {
                                    best_cost = cost;
                                    best = Dense810eTile{bm, bn, bk, wm, wn, stages, smem,
                                        bk == 256, persistent};
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return best;
}

}  // namespace deep_gemm_int8
