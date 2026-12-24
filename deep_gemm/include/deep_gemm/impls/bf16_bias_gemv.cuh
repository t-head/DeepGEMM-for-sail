#pragma once

#include <deep_gemm/impls/ppu0010_gemv_dense.cuh>

namespace deep_gemm {

template <typename Src, typename Dst, typename Acc, typename LoadA, typename LoadX,
          int BlockX, int BlockY, int KPerThread, int RowsPerThread, bool Broadcast>
__device__ void gemv_bias(const GemvDenseArgs args, int block, const void* bias) {
    const auto* w = static_cast<const Src*>(args.w_ptr);
    const auto* x = static_cast<const Src*>(args.x_ptr);
    auto* y = static_cast<Dst*>(args.y_ptr);
    const auto add = [=](int column, auto&... values) {
        const Acc value = Acc(static_cast<const Dst*>(bias)[Broadcast ? 0 : column]);
        ((values += value), ...);
    };
    if constexpr (RowsPerThread == 0) {
        gemv_dense_op<Src, Acc, Dst, LoadA, LoadX, BlockX, BlockY, 1, KPerThread, 1, 1>(
            args.N, args.K, Acc(1), w, int(args.stride_wn), x, 1, Acc(0), nullptr, y, 1, block, add);
    } else {
        gemv_dense_op_m2<Src, Acc, Dst, LoadA, LoadX, BlockX, BlockY, KPerThread, RowsPerThread>(
            args.N, args.K, w, args.stride_wn, x, x + args.K, y, args.N, block, add);
    }
}

}  // namespace deep_gemm
