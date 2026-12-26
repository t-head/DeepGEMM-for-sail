#pragma once

namespace deep_gemm_bf16_common {

// AIU loads require whole 64-element K tiles. The epilogue writes eight
// BF16 values per vector, including the last (possibly partial) N tile.
constexpr int buffered_output_shape_stages(int m, int n, int k) {
    if (m <= 0 || n <= 0 || n % 8 || k < 192 || k % 64) return 0;
    // Prefer a complete ring for cross-tile prefetch. Otherwise drain and
    // restart the three-stage pipeline between output tiles.
    return (k / 64) % 3 == 0 ? 3 : (k / 64) % 4 == 0 ? 4 : 3;
}

// The 256x256 buffered kernel uses 39 persistent CTAs on M890P. Keep
// the existing tile selector unless there are at least three full tile
// columns and two full waves of complete tiles to amortize startup and tails.
constexpr bool buffered_output_grid(int m, int n) {
    constexpr int tile_size = 256;
    constexpr int buffered_ctas = 39;
    return m >= 1024 && n / tile_size >= 3 &&
           1LL * (m / tile_size) * (n / tile_size) >= 2 * buffered_ctas;
}

constexpr bool buffered_output_automatic(int m, int n, int k) {
    return k <= m && buffered_output_grid(m, n);
}

constexpr int buffered_output_stages(int m, int n, int k, int scheduled_cus,
                                    int physical_cus, bool m890, bool eligible) {
    return eligible && m890 && scheduled_cus == 39 && physical_cus == 39
        ? buffered_output_shape_stages(m, n, k) : 0;
}

} // namespace deep_gemm_bf16_common
