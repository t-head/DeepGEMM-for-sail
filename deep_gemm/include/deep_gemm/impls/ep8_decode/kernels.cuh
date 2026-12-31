#pragma once
#include <deep_gemm/impls/ep8_decode/experts.cuh>
namespace deep_gemm::ep8_decode {
// Each HGGC compilation instantiates a single stage. Keep the entry points
// separate so streams and profilers see the actual four kernel boundaries.
template <int Rows, int K> __global__ __launch_bounds__(256, 1) void route(DispatchArgs args) {
    dispatch<Rows, K>(args);
}
template <bool Up, int K>
__global__ __launch_bounds__(64, 1) void expert(const uint8_t *x, const uint16_t *xs, const int *counts,
                                                const uint8_t *w, const uint16_t *ws, uint8_t *act,
                                                uint16_t *as, const int64_t *spec) {
    Experts<Up, K>::run(x, xs, counts, w, ws, act, as, spec);
}
template <int K>
__global__ __launch_bounds__(384, 1) void combine(uint8_t *buffer, const int64_t *peers, const int *epoch,
                                                  int rank, const int64_t *ids, const float *weights,
                                                  __ppu_bfloat16 *out, int n) {
    constexpr int Segments = K == 8 ? 2 : K == 6 ? 4 : 3;
    if (blockIdx.x >= Segments * n)
        return;
    prefix_reduce<K>(buffer, peers, epoch, rank, ids, weights, out);
}
} // namespace deep_gemm::ep8_decode
