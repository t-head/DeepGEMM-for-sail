#pragma once

#include "../ppu0010/common_int8.hpp"

namespace deep_gemm::q_b_detail {

struct Plan {
    std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>> tile;
    bool dense_s2, packet, split_index_fallback, prefetch_next;
    int tail_factor;
    bool full_rows, short_tail;
    int prefill_alignment;
    bool unroll_k, vector_rope;
    int prefetch_cols;
};

inline Plan select_plan(int m, bool native_q8, bool split_index, bool aligned_rope,
                        int num_sms, bool tuned, const std::optional<decltype(Plan::tile)>& configs) {
    const int n = split_index ? 36864 : 32768;
    constexpr int k = 1280;
    TORCH_CHECK(!split_index || !configs, "Combined packet Q-B requires automatic tiling");

    bool from_lut = false;
    // Calling get_best_configs without a runtime LUT kind still consults its
    // built-in LUT. Call the PPU heuristic directly for general-mode packet Q-B.
    auto [ns, bm, bn, bk, wm, wn, stages, smem] = tuned
        ? deep_gemm_int8::get_best_configs(
              m, n, k, 1, num_sms, GemmType::Normal, 256,
              deep_gemm_int8::get_a8w8_lut_kind(torch::kFloat8_e4m3fn), &from_lut)
        : deep_gemm_int8::get_best_configs_ppu1v5(m, n, k, 1, num_sms, GemmType::Normal, 256);
    // Tile shape is independent of the number of persistent workers.
    // Up to 48 rows the general tile wins; 49..127 round to a WM32 grid.
    const bool standalone_q8 = tuned && native_q8 && !split_index;
    const bool full_q8 = standalone_q8 && m % 256 == 0;
    // One masked S4 tile can reuse the M=256 tail prefetch without padding.
    const bool aligned_q8 = !configs && standalone_q8 && aligned_rope;
    // Above 128 rows a single masked tile is profitable up to the full tile.
    const bool partial_q8 = aligned_q8 && m > 128 && m < 256;
    // Leave at most 128 rows to the half-sized mainloop, so all 256-row
    // tiles in this specialization can use the unmasked epilogue.
    const bool short_tail = aligned_q8 && m > 512 && m % 256 != 0 && m % 256 <= 128;
    const bool small_q8 = standalone_q8 && m > 48 && m < 128;
    // Three 128-row tiles cover 384 rows; split output was tuned only through 256.
    const bool mid_q8 = tuned && native_q8 && !full_q8 && !partial_q8 &&
                        m > 128 && m <= (split_index ? 256 : 384);
    bool packet = (tuned && m >= 192) || partial_q8;
    bool dense_s2 = false;
    if (configs) {
        std::tie(ns, bm, bn, bk, wm, wn, stages, smem) = configs.value();
        TORCH_CHECK(bm > 0 && bn > 0 && bk > 0 && wm > 0 && wn > 0 && stages >= 2 &&
                    bm % wm == 0 && bn % wn == 0 && bk % 32 == 0 &&
                    wm % 16 == 0 && wn % 16 == 0 && ns > 0,
                    "Invalid Q_B GEMM configuration");
        TORCH_CHECK((bm / wm) * (bn / wn) * 32 <= 1024,
                    "Q_B GEMM configuration exceeds the thread limit");
        packet = bn == 256 && wn == 64;
        smem = deep_gemm_int8::get_smem_config(stages, k, bm, bn, bk, 1);
        dense_s2 = deep_gemm_adaptive::int8_adaptive_enabled(m, n, k);
    } else if (small_q8 || mid_q8 || (tuned && m == 128)) {
        // Round small Q8 tiles to whole WM32 warps. Three 128-row S2 tiles
        // cover M=257..384 before the 256-row S4 path takes over.
        ns = num_sms; bm = small_q8 ? ceil_div(m, 32) * 32 : 128; bn = 256;
        bk = 128; wm = 32; wn = 64; stages = bm == 64 ? 3 : 2;
        packet = true; dense_s2 = true;
        smem = deep_gemm_int8::get_smem_config(stages, k, bm, bn, bk, 1);
    } else if (packet) {
        ns = num_sms; bm = bn = 256;
        bk = 128; wm = wn = 64; stages = 4;
        smem = deep_gemm_int8::get_smem_config(stages, k, bm, bn, bk, 1);
    } else if (tuned && !from_lut && deep_gemm_adaptive::int8_adaptive_enabled(m, n, k)) {
        dense_s2 = true;
    }
    if (tuned && !configs && bn == 256 && wn == 64) {
        packet = true;
    }
    // The main query uses packet column order; the indexer tail keeps plain
    // row order. Do not let one CTA tile cross that layout boundary.
    const bool split_index_fallback = split_index && 32768 % bn != 0;
    if (split_index_fallback) {
        ns = num_sms; bm = 128; bn = 128; bk = 128; wm = 32; wn = 64; stages = 3;
        smem = deep_gemm_int8::get_smem_config(stages, k, bm, bn, bk, 1);
        packet = false;
        dense_s2 = false;
    }
    const int num_blocks = ceil_div(m, bm) * ceil_div(n, bn);
    const int rem = ns > 0 ? (num_blocks % ns) : 0;
    const int default_factor = native_q8 ? 2 : 4;
    const int tail_factor = (rem > 0 && rem * default_factor > ns && rem * 2 <= ns) ? 2 : default_factor;
    const bool use_prefetch_next =
        packet && (m >= 192 || partial_q8) && bm == 256 && bn == 256 && bk == 128 &&
        wm == 64 && wn == 64 && stages == 4;
    // The full-tile scheduler excludes the last short Q8 tile. Key the JIT
    // by the guaranteed M grouping, so different lengths can reuse one kernel.
    int prefill_alignment = 0;
    if (tuned && !configs && !split_index && use_prefetch_next &&
        m >= 2048 && (!native_q8 || aligned_q8)) {
        const int rows = short_tail ? m / bm : ceil_div(m, bm);
        prefill_alignment = rows % 2 == 0 ? 2 : 1;
    }
    // The packet layout and aligned angle loads are mandatory for vector RoPE.
    // Use the selected grid (including explicit overrides) for wave heuristics.
    const bool vector_rope = native_q8 && packet && !split_index && aligned_rope;
    const bool full_rows = use_prefetch_next && full_q8;
    const bool unroll_k = (full_rows && m >= 1024) ||
                          (use_prefetch_next && m > 384 && vector_rope);
    // Prefetch only if every tail half has its own worker in the last
    // complete wave. Otherwise keep the last tiles in the ordinary mainloop.
    const bool single_tile = use_prefetch_next && m <= 256 && vector_rope &&
                             num_blocks > ns && rem > 0 && rem * tail_factor <= ns;
    return {{ns, bm, bn, bk, wm, wn, stages, smem}, dense_s2, packet, split_index_fallback,
            use_prefetch_next, tail_factor, full_rows, short_tail, prefill_alignment,
            unroll_k, vector_rope, single_tile ? rem : 0};
}

} // namespace deep_gemm::q_b_detail
