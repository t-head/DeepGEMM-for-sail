#pragma once
#include <deep_gemm/impls/ep8_decode/experts.cuh>
namespace deep_gemm::ep8_decode {
// Each HGGC compilation instantiates a single stage. Keep the entry points
// separate so streams and profilers see the actual four kernel boundaries.
template <int Rows> __global__ __launch_bounds__(256, 1) void route(DispatchArgs args) {
    dispatch<Rows>(args);
}
template <bool Up>
__global__ __launch_bounds__(64, 1) void expert(const uint8_t *x, const uint16_t *xs, const int *counts,
                                                const uint8_t *w, const uint16_t *ws, uint8_t *act,
                                                uint16_t *as, const int64_t *spec) {
    Experts<Up>::run(x, xs, counts, w, ws, act, as, spec);
}
template <int First>
__global__ __launch_bounds__(384, 1) void combine(uint8_t *buffer, const int64_t *peers, const int *epoch,
                                                  int rank, const int64_t *ids, const float *weights,
                                                  __ppu_bfloat16 *out, int n) {
    if (blockIdx.x >= 2 * n)
        return;
    prefix_reduce<First, 12>(buffer, peers, epoch, rank, ids, weights, out);
}
} // namespace deep_gemm::ep8_decode
