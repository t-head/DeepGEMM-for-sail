#pragma once

namespace deep_gemm_bf16_common {

// Qualified BF16 overwrite plans. A partial M tile is handled separately using
// 48-row warp tiles; do not infer support for nearby shapes or other CU counts.
constexpr int buffered_output_shape_stages(int m, int n, int k) {
    if (m != 27280) return 0;
    if (n == 14336 && k == 3072) return 3;
    if (n == 3072 && k == 14336) return 4;
    return 0;
}

constexpr int buffered_output_stages(int m, int n, int k, int scheduled_cus,
                                    int physical_cus, bool m890, bool eligible) {
    return eligible && m890 && scheduled_cus == 39 && physical_cus == 39
        ? buffered_output_shape_stages(m, n, k) : 0;
}

} // namespace deep_gemm_bf16_common
