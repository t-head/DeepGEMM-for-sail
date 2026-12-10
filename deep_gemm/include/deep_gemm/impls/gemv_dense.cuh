#pragma once
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

#ifndef WARP_SIZE
#define WARP_SIZE 32
#endif
#ifndef HGGC_PRAGMA_UNROLL
#define HGGC_PRAGMA_UNROLL _Pragma("unroll")
#endif
#ifndef HGGC_DEVICE_ONLY
#define HGGC_DEVICE_ONLY __forceinline__ __device__
#endif

#include <hggc_bf16.h>

namespace deep_gemm {

// Dense GEMV kernels for decode shapes: y[M,N] = x[M,K] @ W[N,K]^T, M in {1,2},
// all contiguous. m == 2 ops load W once for both rows (dual accumulators).
//
// Two properties below are load-bearing (measured; do not "simplify" without
// re-benchmarking):
//   - The main-loop guard keeps the trip count independent of tid_x: every
//     thread runs the same number of unrolled iterations and the residual
//     loop only mops up the shared `k % (ksize_ept * k_per_thread)` tail.
//     A flat `id_k + stride <= K` guard pushes high-tid_x tails into the
//     non-unrolled residual loop as divergent serial iterations.
//   - The compiler's register allocator is sensitive to this source form
//     (scalar params, results[] epilogue, NUM_X import stride, tid_x
//     addressing): structurally equivalent rewrites land at 48 VRegs vs
//     32-40 here (~9 occupancy points).
//
// Correctness notes:
//   - dot_op converts operands to acc_type before the multiply (fp32
//     accumulation, matching the tile path).
//   - Out-of-range rows: BlockX >= WARP_SIZE early-returns whole warps
//     (exited threads are discounted from the block barrier); BlockX <
//     WARP_SIZE clamps the row instead so every lane stays alive for the
//     0xffffffff shuffle below. The store is guarded either way.

template <typename src_type, typename acc_type, int ept>
HGGC_DEVICE_ONLY void gemv_dense_dot_op(const src_type* src_a, const src_type* src_x, acc_type& val) {
    HGGC_PRAGMA_UNROLL
    for (int i = 0; i < ept; i++) {
        val = val + acc_type(src_a[i]) * acc_type(src_x[i]);
    }
}

template <typename src_type, typename load_type, int Num>
HGGC_DEVICE_ONLY void gemv_dense_import_data(load_type* vreg, const src_type* v, int load_size) {
    HGGC_PRAGMA_UNROLL
    for (int i = 0; i < Num; i++) {
        vreg[i] = *(reinterpret_cast<const load_type*>(v + i * load_size));
    }
}

struct GemvDenseArgs {
    int N;
    int K;
    const void* x_ptr;   // lhs [1, K]
    const void* w_ptr;   // rhs [N, K] row-major
    void* y_ptr;         // out [1, N]
    int64_t stride_wn;   // W row stride (elements, == K for contiguous rhs)
    const void* bias;
};

// Core GEMV loop, specialized to m_per_thread == k_slices == batch_xy == 1.
template <typename src_type, typename acc_type, typename dst_type, typename load_atype,
          typename load_xtype, int BlockX, int BlockY, int m_per_thread, int k_per_thread,
          int k_slices, int batch_xy, bool AddResidual = false>
__device__ void gemv_dense_op(int m, int k, acc_type alpha, const src_type* A, int lda,
                              const src_type* x, int incx, acc_type beta, const dst_type* c, int bias_stride,
                              dst_type* y, int incy, int blockIndex) {
    acc_type results[m_per_thread * batch_xy];

    int tid = threadIdx.y * BlockX + threadIdx.x;

    constexpr int BlockSize = BlockX * BlockY;
    constexpr int WarpCount = BlockSize / WARP_SIZE;
    constexpr int WarpsPerN = BlockX / WARP_SIZE;
    __shared__ acc_type shared[WarpCount];

    constexpr int alignment_a = sizeof(load_atype) / sizeof(src_type);
    constexpr int alignment_x = sizeof(load_xtype) / sizeof(src_type);
    constexpr int alignmentMax = alignment_a;

    constexpr int NUM_X = alignment_a / alignment_x;

    constexpr int ksize_ept = BlockX * alignmentMax * k_slices;

    int tid_x = k_slices > 1 ? blockIdx.y * BlockX + threadIdx.x : threadIdx.x;
    int id_m = BlockY > 1 ? blockIndex * BlockY + threadIdx.y : blockIndex;
    int id_k = tid_x * alignmentMax;

    // Keep tail rows participating in both the reduction and the persistent
    // wrapper's barriers. Loads clamp to a valid row; stores remain guarded.
    const int id_m_row = (BlockY > 1 && id_m >= m) ? m - 1 : id_m;

    const src_type* a = A + id_m_row * (long)lda;
    dst_type* yy = y + id_m * incy;
    const src_type* xx = x + id_k * incx;
    const src_type* a1 = a + id_k;

    load_atype vreg_a[k_per_thread];
    load_xtype vreg_x[NUM_X * k_per_thread];
    acc_type accum = 0.0;

    if (k_per_thread > 1) {
        for (; (id_k - tid_x * alignmentMax + ksize_ept * k_per_thread) <= k;
             id_k += ksize_ept * k_per_thread) {
            HGGC_PRAGMA_UNROLL
            for (int loop = 0; loop < k_per_thread; loop++) {
                gemv_dense_import_data<src_type, load_xtype, NUM_X>(vreg_x + loop, xx,
                                                                    alignment_x * incx);
                gemv_dense_import_data<src_type, load_atype, 1>(vreg_a + loop, a1, alignment_a);
                xx += ksize_ept * incx;
                a1 += ksize_ept;

                gemv_dense_dot_op<src_type, acc_type, alignmentMax>(
                    (const src_type*)(vreg_a + loop), (const src_type*)(vreg_x + loop), accum);
            }
        }
    }

    // process the residual k
    for (; id_k < k; id_k += ksize_ept) {
        gemv_dense_import_data<src_type, load_xtype, NUM_X>(vreg_x, xx, alignment_x * incx);
        gemv_dense_import_data<src_type, load_atype, 1>(vreg_a, a1, alignment_a);
        xx += ksize_ept * incx;
        a1 += ksize_ept;

        gemv_dense_dot_op<src_type, acc_type, alignmentMax>((const src_type*)vreg_a,
                                                            (const src_type*)vreg_x, accum);
    }

    // warp reduce
    constexpr int SHFL_THREAD = BlockX > WARP_SIZE ? WARP_SIZE : BlockX;
    HGGC_PRAGMA_UNROLL
    for (int offset = (SHFL_THREAD >> 1); offset > 0; offset >>= 1) {
        acc_type temp = __shfl_down_sync(0xffffffff, accum, offset);
        accum += temp;
    }

    if (WarpsPerN > 1) {
        if (tid % WARP_SIZE == 0) {
            shared[tid / WARP_SIZE] = accum;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0 && id_m < m) {
        if (WarpsPerN > 1) {
            HGGC_PRAGMA_UNROLL
            for (int i = 1; i < WarpsPerN; i++) {
                accum += shared[tid / WARP_SIZE + i];
            }
        }

        if (beta == acc_type(0)) {
            results[0] = acc_type(alpha * accum);
        } else {
            results[0] = acc_type(alpha * accum + beta * acc_type(c[id_m * bias_stride]));
        }
        if constexpr (AddResidual) results[0] += acc_type(*yy);
        *yy = results[0];
    }
}

// Fold the optional row bias and residual into the single final store.
template <typename src_type, typename dst_type, typename acc_type, typename load_atype,
          typename load_xtype, int BlockX, int BlockY, int k_per_thread,
          bool RowBias = false, bool ScalarBias = false, bool AddResidual = false>
__device__ void gemv_dense_kernel_impl(const GemvDenseArgs args, int blockIndex) {
    gemv_dense_op<src_type, acc_type, dst_type, load_atype, load_xtype, BlockX, BlockY,
                  /*m_per_thread=*/1, k_per_thread, /*k_slices=*/1, /*batch_xy=*/1, AddResidual>(
        args.N, args.K, acc_type(1), (const src_type*)args.w_ptr, (int)args.stride_wn,
        (const src_type*)args.x_ptr, /*incx=*/1, acc_type(RowBias), static_cast<const dst_type*>(args.bias),
        /*bias_stride=*/ScalarBias ? 0 : 1, (dst_type*)args.y_ptr, /*incy=*/1, blockIndex);
}

// m == 2 core loop, templated on NPT (W rows per thread). One (x0,x1) pair feeds
// 2*NPT dots: NPT=1 is one W row / two tokens; NPT=2 walks two W rows sharing the
// same x pair (halves x's L1 flow, rows/block double so the grid halves). x handling
// is NPT-invariant; only the W-row dimension is looped. Mirrors gemv_dense_op's form.
template <typename src_type, typename acc_type, typename dst_type, typename load_atype,
          typename load_xtype, int BlockX, int BlockY, int k_per_thread, int NPT, bool RowBias, bool AddResidual>
__device__ void gemv_dense_op_m2(int n, int k, const src_type* A, int64_t lda,
                                 const src_type* x0, const src_type* x1, dst_type* y,
                                 int64_t stride_ym, const dst_type* bias, int blockIndex) {
    acc_type results[NPT * 2];

    int tid = threadIdx.y * BlockX + threadIdx.x;

    constexpr int BlockSize = BlockX * BlockY;
    constexpr int WarpCount = BlockSize / WARP_SIZE;
    constexpr int WarpsPerN = BlockX / WARP_SIZE;
    __shared__ acc_type shared[NPT * 2][WarpCount];

    constexpr int alignment_a = sizeof(load_atype) / sizeof(src_type);
    constexpr int alignment_x = sizeof(load_xtype) / sizeof(src_type);
    constexpr int alignmentMax = alignment_a;

    constexpr int NUM_X = alignment_a / alignment_x;

    constexpr int ksize_ept = BlockX * alignmentMax;

    int tid_x = threadIdx.x;
    int id_m = BlockY > 1 ? blockIndex * (BlockY * NPT) + threadIdx.y * NPT : blockIndex * NPT;
    int id_k = tid_x * alignmentMax;

    // Per-row clamped index + W pointer. Odd tail: a later row may be OOR while row
    // 0 is not -- clamp it for the loads, guard its store below.
    const int id_m_row0 = (BlockY > 1 && id_m >= n) ? n - 1 : id_m;
    int id_m_row[NPT];
    const src_type* aw[NPT];
    HGGC_PRAGMA_UNROLL
    for (int r = 0; r < NPT; r++) {
        id_m_row[r] = (id_m_row0 + r < n) ? id_m_row0 + r : n - 1;
        aw[r] = A + (int64_t)id_m_row[r] * lda + id_k;
    }
    const src_type* xx0 = x0 + id_k;
    const src_type* xx1 = x1 + id_k;

    load_atype vreg_a[NPT][k_per_thread];
    load_xtype vreg_x0[NUM_X * k_per_thread];
    load_xtype vreg_x1[NUM_X * k_per_thread];
    acc_type accum[NPT][2];
    HGGC_PRAGMA_UNROLL
    for (int r = 0; r < NPT; r++) {
        accum[r][0] = 0.0;
        accum[r][1] = 0.0;
    }

    if (k_per_thread > 1) {
        for (; (id_k - tid_x * alignmentMax + ksize_ept * k_per_thread) <= k;
             id_k += ksize_ept * k_per_thread) {
            HGGC_PRAGMA_UNROLL
            for (int loop = 0; loop < k_per_thread; loop++) {
                gemv_dense_import_data<src_type, load_xtype, NUM_X>(vreg_x0 + loop, xx0,
                                                                    alignment_x);
                gemv_dense_import_data<src_type, load_xtype, NUM_X>(vreg_x1 + loop, xx1,
                                                                    alignment_x);
                HGGC_PRAGMA_UNROLL
                for (int r = 0; r < NPT; r++)
                    gemv_dense_import_data<src_type, load_atype, 1>(vreg_a[r] + loop, aw[r],
                                                                    alignment_a);
                xx0 += ksize_ept;
                xx1 += ksize_ept;
                HGGC_PRAGMA_UNROLL
                for (int r = 0; r < NPT; r++)
                    aw[r] += ksize_ept;

                HGGC_PRAGMA_UNROLL
                for (int r = 0; r < NPT; r++) {
                    gemv_dense_dot_op<src_type, acc_type, alignmentMax>(
                        (const src_type*)(vreg_a[r] + loop), (const src_type*)(vreg_x0 + loop),
                        accum[r][0]);
                    gemv_dense_dot_op<src_type, acc_type, alignmentMax>(
                        (const src_type*)(vreg_a[r] + loop), (const src_type*)(vreg_x1 + loop),
                        accum[r][1]);
                }
            }
        }
    }

    // process the residual k
    for (; id_k < k; id_k += ksize_ept) {
        gemv_dense_import_data<src_type, load_xtype, NUM_X>(vreg_x0, xx0, alignment_x);
        gemv_dense_import_data<src_type, load_xtype, NUM_X>(vreg_x1, xx1, alignment_x);
        HGGC_PRAGMA_UNROLL
        for (int r = 0; r < NPT; r++)
            gemv_dense_import_data<src_type, load_atype, 1>(vreg_a[r], aw[r], alignment_a);
        xx0 += ksize_ept;
        xx1 += ksize_ept;
        HGGC_PRAGMA_UNROLL
        for (int r = 0; r < NPT; r++)
            aw[r] += ksize_ept;

        HGGC_PRAGMA_UNROLL
        for (int r = 0; r < NPT; r++) {
            gemv_dense_dot_op<src_type, acc_type, alignmentMax>((const src_type*)vreg_a[r],
                                                                (const src_type*)vreg_x0,
                                                                accum[r][0]);
            gemv_dense_dot_op<src_type, acc_type, alignmentMax>((const src_type*)vreg_a[r],
                                                                (const src_type*)vreg_x1,
                                                                accum[r][1]);
        }
    }

    // warp reduce
    constexpr int SHFL_THREAD = BlockX > WARP_SIZE ? WARP_SIZE : BlockX;
    HGGC_PRAGMA_UNROLL
    for (int offset = (SHFL_THREAD >> 1); offset > 0; offset >>= 1) {
        HGGC_PRAGMA_UNROLL
        for (int r = 0; r < NPT; r++) {
            acc_type temp0 = __shfl_down_sync(0xffffffff, accum[r][0], offset);
            acc_type temp1 = __shfl_down_sync(0xffffffff, accum[r][1], offset);
            accum[r][0] += temp0;
            accum[r][1] += temp1;
        }
    }

    if (WarpsPerN > 1) {
        if (tid % WARP_SIZE == 0) {
            HGGC_PRAGMA_UNROLL
            for (int r = 0; r < NPT; r++) {
                shared[r * 2 + 0][tid / WARP_SIZE] = accum[r][0];
                shared[r * 2 + 1][tid / WARP_SIZE] = accum[r][1];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0 && id_m < n) {
        if (WarpsPerN > 1) {
            HGGC_PRAGMA_UNROLL
            for (int i = 1; i < WarpsPerN; i++) {
                HGGC_PRAGMA_UNROLL
                for (int r = 0; r < NPT; r++) {
                    accum[r][0] += shared[r * 2 + 0][tid / WARP_SIZE + i];
                    accum[r][1] += shared[r * 2 + 1][tid / WARP_SIZE + i];
                }
            }
        }

        HGGC_PRAGMA_UNROLL
        for (int r = 0; r < NPT; r++) {
            results[r * 2 + 0] = acc_type(accum[r][0]);
            results[r * 2 + 1] = acc_type(accum[r][1]);
            if (id_m + r < n) {
                if constexpr (RowBias) {
                    const acc_type value = acc_type(bias[id_m + r]);
                    results[r * 2 + 0] += value;
                    results[r * 2 + 1] += value;
                }
                if constexpr (AddResidual) {
                    results[r * 2 + 0] += acc_type(y[id_m + r]);
                    results[r * 2 + 1] += acc_type(y[stride_ym + id_m + r]);
                }
                y[id_m + r] = results[r * 2 + 0];
                y[stride_ym + id_m + r] = results[r * 2 + 1];
            }
        }
    }
}

// Both output rows use the same column bias for either NPT specialization.
template <typename src_type, typename dst_type, typename acc_type, typename load_atype,
          typename load_xtype, int BlockX, int BlockY, int k_per_thread, int NPT,
          bool RowBias = false, bool AddResidual = false>
__device__ void gemv_dense_m2_kernel_impl(const GemvDenseArgs args, int blockIndex) {
    const src_type* x = (const src_type*)args.x_ptr;
    gemv_dense_op_m2<src_type, acc_type, dst_type, load_atype, load_xtype, BlockX, BlockY,
                     k_per_thread, NPT, RowBias, AddResidual>(args.N, args.K, (const src_type*)args.w_ptr,
                        (int64_t)args.stride_wn, x, x + (int64_t)args.K, (dst_type*)args.y_ptr,
                        (int64_t)args.N, static_cast<const dst_type*>(args.bias), blockIndex);
}

}  // namespace deep_gemm

#pragma clang diagnostic pop
