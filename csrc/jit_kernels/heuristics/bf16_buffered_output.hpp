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

// Small/skinny outputs waste the fixed 256x256 tile; high-K, small-M
// problems retain the existing tile selector. Mode 2 can exercise the
// buffered kernel independently of this automatic performance policy.
constexpr bool buffered_output_automatic(int m, int n, int k) {
    return m >= 1024 && n >= 256 && k <= m;
}

constexpr int buffered_output_stages(int m, int n, int k, int scheduled_cus,
                                    int physical_cus, bool m890, bool eligible) {
    return eligible && m890 && scheduled_cus == 39 && physical_cus == 39
        ? buffered_output_shape_stages(m, n, k) : 0;
}

} // namespace deep_gemm_bf16_common
