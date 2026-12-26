#pragma once

namespace deep_gemm_bf16_common {

constexpr int buffered_ctas = 39;

// Four full stages can carry an entire weight panel across output tiles.
constexpr bool wide_nt_pipeline(int m, int n, int k) {
    // Buffered NT can run a standalone M tail with four 48-row warps.
    const int tail = m % (2 * 256);
    if (tail > 0 && tail <= 192 && m / 256 + 1 < buffered_ctas && k % 512 == 0) return false;
    return k >= 4096 && k % 256 == 0 && n % 256 == 0 && n >= 4LL * k;
}

// TN masks the final K tile along the row dimension. The epilogue writes eight
// BF16 values per vector, including the last (possibly partial) N tile.
constexpr int buffered_output_shape_stages(int m, int n, int k, bool tn = false) {
    if (m <= 0 || n <= 0 || n % 8 || (tn && (m % 256 || n % 256)) || k < 192 || (!tn && k % 64)) return 0;
    // Prefer a complete ring for cross-tile prefetch. Otherwise drain and
    // restart the three-stage pipeline between output tiles.
    const int tiles = 1 + (k - 1) / 64;
    return tiles % 3 == 0 ? 3 : tiles % 4 == 0 ? 4 : 3;
}

// The 256x256 buffered kernel uses 39 persistent CTAs on M890P. Keep
// the existing tile selector unless there are at least three full tile
// columns and two full waves of complete tiles to amortize startup and tails.
constexpr bool buffered_output_grid(int m, int n) {
    constexpr int tile_size = 256;
    return m >= 1024 && n / tile_size >= 3 &&
           1LL * (m / tile_size) * (n / tile_size) >= 2 * buffered_ctas;
}

constexpr bool buffered_output_automatic(int m, int n, int k, bool tn = false) {
    return (tn || k <= m) && buffered_output_grid(m, n);
}

constexpr int buffered_output_stages(int m, int n, int k, int scheduled_cus,
                                    int physical_cus, bool m890, bool eligible, bool tn = false) {
    return eligible && m890 && scheduled_cus == buffered_ctas && physical_cus == buffered_ctas
        ? buffered_output_shape_stages(m, n, k, tn) : 0;
}

} // namespace deep_gemm_bf16_common
