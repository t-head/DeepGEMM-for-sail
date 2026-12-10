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

inline std::optional<Dense810eTile> select_dense_810e_tile(
        int m, int n, int k, int tensor_cus, int l2_bytes, int max_smem,
        const deep_gemm::PpuHwParams& hw) {
    if (m <= 32 || m > 128 || n <= 0 || n % 8 || k < 256 || k % 32 || tensor_cus <= 0)
        return std::nullopt;

    const bool large_m = m > 96;
    std::optional<Dense810eTile> best;
    double best_cost = std::numeric_limits<double>::infinity();
    const int64_t bytes_a = int64_t(m) * k, bytes_b = int64_t(n) * k;
    const bool streaming_b = bytes_a + bytes_b + 2 * int64_t(m) * n > l2_bytes;
    const int wide_tiles = n / 256;
    const bool compact_stream = !large_m && streaming_b && n % 256 == 0 && k % 128 == 0 &&
        k / 128 >= 3 && wide_tiles >= 2 * tensor_cus && wide_tiles < 4 * tensor_cus;
    const bool wide_large_m = large_m && n / 128 >= 4 * tensor_cus;
    for (int bm : {48, 64, 80, 96, 128}) {
        // A single M tile lets each CTA stream B once in the non-persistent kernel.
        if (bm < m || (bm == 128) != large_m)
            continue;
        for (int bn : {64, 128, 256}) {
            if ((compact_stream && bn != 256) || (wide_large_m && bn != 128))
                continue;
            const int tiles_n = (n - 1) / bn + 1;
            // The two-warp M tile needs less independent N work than the
            // smaller M tiles to keep the warp engines occupied.
            if ((large_m && bn == 64) || tiles_n < (large_m ? 1 : 2) * tensor_cus)
                continue;
            // Wider warp tiles save shared-to-register issues. They use
            // more SMEM per CTA, so require enough N work for several waves.
            if (bn == 256 && !compact_stream && tiles_n < (large_m ? 2 : 4) * tensor_cus)
                continue;
            for (int bk : {128, 256}) {
                // For narrower streaming tiles, keeping the third stage and
                // its resident CTAs is preferable to doubling the K tile.
                if (k % bk || (bk == 256 && (large_m || compact_stream || (streaming_b && bn < 256))))
                    continue;
                const int deepest = std::min(k / bk, !large_m && bk == 128 ? 3 : 2);
                for (int stages = compact_stream ? 3 : 2; stages <= deepest; ++stages) {
                    for (int warp_m_count : {1, 2, 4}) {
                        if (bm % (warp_m_count * 16) || (large_m && warp_m_count != 2))
                            continue;
                        const int wm = bm / warp_m_count;
                        const bool cached_one_wave = !streaming_b && bn == 128 && tiles_n == 2 * tensor_cus;
                        const int wn = wide_large_m ? 32 :
                            (large_m ? 64 : ((bn == 256 || cached_one_wave) ? 32 : 16));
                        const int smem = dense_810e_smem(bm, bn, bk, wm, stages);
                        if (smem > max_smem)
                            continue;
                        const auto resources = deep_gemm::estimate_gemm_occupancy(
                            bm, bn, bk, wm, wn, bk, smem, 8, 8, 32, hw.tsm_per_cu,
                            hw.max_threads_per_cta, hw.max_warps_per_cu, hw.total_vreg_per_cu, false, 6);
                        if (resources.occ == 0)
                            continue;

                        const int ctas_per_cu = (tiles_n + tensor_cus - 1) / tensor_cus;
                        const int slots = tensor_cus * resources.occ;
                        const int waves = (tiles_n + slots - 1) / slots;
                        const int last_wave = tiles_n % slots;
                        // Persistent CTAs distribute a partial streaming wave
                        // and reuse the wider tile's resident pipeline.
                        const bool persistent = tiles_n > slots &&
                            (compact_stream || wide_large_m || (last_wave > 0 && 2 * last_wave <= slots));
                        // Streaming B also pays for underfilling the first
                        // wave. Cached weights can reuse a smaller launch.
                        const int wave_slots = streaming_b ? slots : std::min(slots, tiles_n);
                        const double tail = double(waves * wave_slots) / tiles_n;
                        const int resident_warps = std::min(ctas_per_cu, resources.occ) * resources.warps_per_cta;
                        const double occupancy_cost = std::max(1.0, 2.0 * resources.we_per_cu / resident_warps);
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
                        const double handoff_cost = 1 + 16.0 / (bk * (stages - 1));
                        // A warp reads WM/16 A and WN/16 B fragments to issue
                        // (WM/16)*(WN/16) tensor operations per MMA K atom.
                        const double operand_issue_cost = 1 + 16.0 / wm + 16.0 / wn;
                        const double cost = std::max(padded_m * padded_n, memory) *
                            tail * occupancy_cost * handoff_cost * operand_issue_cost;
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
    return best;
}

}  // namespace deep_gemm_int8
