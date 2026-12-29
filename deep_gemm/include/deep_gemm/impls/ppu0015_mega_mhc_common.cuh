#pragma once

#include <cstdint>
#include <type_traits>
#include <hggc_runtime.h>
#include <hggc_bf16.h>
#include <hggc_fp8.h>
#include <deep_gemm/common/api_builtin.cuh>

namespace deep_gemm::mhc {

struct Args {
    const __ppu_bfloat16 *x, *residual, *weight;
    const float *pre, *post, *comb, *fn, *scales, *bases;
    __ppu_bfloat16 *new_residual, *y;
    float *new_pre, *new_post, *new_comb, *partials;
    int *counters;
    int tokens;
    float hc_eps, pre_eps, post_scale, sink_eps, norm_eps, norm_scale;
    uint8_t* y_fp8;
    int32_t *primary_sf, *shared_sf;
    int64_t sf_stride_token, sf_stride_word, shared_sf_stride_word;
    __ppu_bfloat16* fn_bf16 = nullptr;
    float* weight_scaled = nullptr;
    uint8_t* y_fp4 = nullptr;
    uint32_t* y_fp4_sf = nullptr;
    int8_t* y_int8 = nullptr;
    float* y_int8_sf = nullptr;
    int* split_counters = nullptr;
    int stagger_cycles = 0;
    const __ppu_bfloat16* shared_expert = nullptr;
};

} // namespace deep_gemm::mhc

#ifndef DG_MHC_ARGS_ONLY

#include <deep_gemm/tix/cp_async.cuh>
#include <deep_gemm/tix/cvt.cuh>
#include <deep_gemm/tix/ld_st.cuh>

namespace deep_gemm::mhc::primitives {

#ifdef DG_MHC_SHARED_ADD
// Round x + shared to BF16 before applying the post-mix, as in a separate BF16 add.
__device__ __forceinline__ uint4 add_bf16x8(uint4 x, const uint4& shared) {
    auto* xp = reinterpret_cast<__ppu_bfloat162*>(&x);
    const auto* sp = reinterpret_cast<const __ppu_bfloat162*>(&shared);
    #pragma unroll
    for (int i = 0; i < 4; ++i) xp[i] = __hadd2(xp[i], sp[i]);
    return x;
}

template <int H, bool TailRows>
__device__ __forceinline__ uint4 add_shared(uint4 x, const Args& a, int row, int col) {
    if (TailRows && row >= a.tokens) return x;
    return add_bf16x8(x, *reinterpret_cast<const uint4*>(a.shared_expert + int64_t(row) * H + col));
}
#endif

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    asm volatile(
        "ppu.tc02.mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "0, 0, 0;\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3));
#endif
}

__device__ __forceinline__ uint4 ld_smem_v4(uint32_t addr) {
    return tix::ld_shared_v4(addr);
}

__device__ __forceinline__ void st_smem_v4(uint32_t addr, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    tix::st_shared_v4(addr, x, y, z, w);
}

#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
namespace tc02 {

// Batched 3D/policy-specialized AIU bulk-tensor loads (not covered by 2D n=1 PPU0015_AIU_LOAD).
template<int H>
__device__ __forceinline__ void aiu_load_fn_quad_f32(float* dst, const float* fn, int k_col) {
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b32"
        "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
        :: "r"((void*)dst), "l"(fn),
           "r"(H), "r"(24), "r"(4), "r"(32), "r"(24), "r"(4),
           "l"(uint64_t(4 * H * 4)), "l"(uint64_t(H * 4)),
           "r"(k_col), "r"(0), "r"(0), "r"(0));
}

template<int H, int ResidualRows, int K, int ASwizzle>
__device__ __forceinline__ void aiu_load_res_quad_bf16(__ppu_bfloat16* dst, const __ppu_bfloat16* res,
                                                       int tokens, int k_col, int row_off) {
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.LLC::128B.padz.swzl.b16"
        "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
        :: "r"((void*)dst), "l"(res),
           "r"(H), "r"(tokens), "r"(4), "r"(K), "r"(ResidualRows), "r"(4),
           "l"(uint64_t(4 * H * 2)), "l"(uint64_t(H * 2)),
           "r"(k_col), "r"(row_off), "r"(0), "r"(ASwizzle));
}

template<int H, int M, int K, int ASwizzle>
__device__ __forceinline__ void aiu_load_res_all_k64(__ppu_bfloat16* dst, const __ppu_bfloat16* res_tile,
                                                     int rem_rows, int k_col) {
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.ba.LLC::256B.padz.swzl.b16"
        "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
        :: "r"((void*)dst), "l"(res_tile),
           "r"(H), "r"(rem_rows), "r"(4), "r"(K), "r"(M), "r"(4),
           "l"(uint64_t(4 * H * 2)), "l"(uint64_t(H * 2)),
           "r"(k_col), "r"(0), "r"(0), "r"(ASwizzle));
}

template<int H, int M, int K, int ASwizzle>
__device__ __forceinline__ void aiu_load_x_k64(__ppu_bfloat16* dst, const __ppu_bfloat16* x_tile,
                                               int rem_rows, int k_col) {
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.ba.LLC::256B.padz.swzl.b16"
        "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
        :: "r"((void*)dst), "l"(x_tile),
           "r"(H), "r"(rem_rows), "r"(1), "r"(K), "r"(M), "r"(1),
           "l"(uint64_t(H * 2)), "l"(uint64_t(H) * 2 * uint64_t(rem_rows)),
           "r"(k_col), "r"(0), "r"(0), "r"(ASwizzle));
}

template<int H, int K, int ASwizzle, bool LLC256B>
__device__ __forceinline__ void aiu_load_fn_pair_k64(__ppu_bfloat16* dst, const __ppu_bfloat16* fn_ptr, int k_off) {
    if constexpr (LLC256B) {
        const __ppu_bfloat16* fp = fn_ptr;
        int b_w = 4 * H;
        asm volatile("" : "+l"(fp), "+r"(b_w));
        asm volatile(
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::256B.padz.swzl.b16"
            "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
            :: "r"((void*)dst), "l"(fp),
               "r"(b_w), "r"(16), "r"(3), "r"(K), "r"(16), "r"(3),
               "l"(uint64_t(4 * H * 2)), "l"(uint64_t(16 * 4 * H * 2)),
               "r"(k_off), "r"(0), "r"(0), "r"(ASwizzle));
    } else {
        asm volatile(
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b16"
            "[%0], [%1], {%2,%3,%4}, {%5,%6,%7}, {%8,%9}, {%10,%11,%12}, %13;"
            :: "r"((void*)dst), "l"(fn_ptr),
               "r"(4 * H), "r"(16), "r"(3), "r"(K), "r"(16), "r"(3),
               "l"(uint64_t(4 * H * 2)), "l"(uint64_t(16 * 4 * H * 2)),
               "r"(k_off), "r"(0), "r"(0), "r"(ASwizzle));
    }
}

} // namespace tc02
#endif

} // namespace deep_gemm::mhc::primitives

namespace deep_gemm::mhc {

// Lightweight LLC-coherent group barrier (for LLC-bypassed __stbl/__ldbl transfers).
template<int S = 0>
__device__ __forceinline__ void phase_barrier_llc_u64(int* counters, int tid, int flag_idx, bool wait_stores, int n_ctas = S) {
    if constexpr (S == 0) { if (n_ctas <= 1) return; }
    if (wait_stores) __ppu_threadfence_uncache();
    __syncthreads();
    if (tid == 0) {
        auto* ptr = reinterpret_cast<unsigned long long*>(counters) + flag_idx;
        const unsigned long long prev = atomicAdd(ptr, 1ULL);
        const unsigned long long step = static_cast<unsigned long long>(S > 0 ? S : n_ctas);
        const unsigned long long tgt = (prev / step + 1ULL) * step;
        if (prev + 1ULL != tgt) {
            const volatile unsigned long long* vptr =
                reinterpret_cast<const volatile unsigned long long*>(counters) + flag_idx;
            #pragma unroll 1
            while (*vptr < tgt) { __nanosleep(2); }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ uint32_t bf16x8_amax_u16(uint4 v) {
    const auto* words = reinterpret_cast<const uint32_t*>(&v);
    const uint32_t m = __vmaxu2(__vmaxu2(words[0] & 0x7fff7fffu, words[1] & 0x7fff7fffu),
                                __vmaxu2(words[2] & 0x7fff7fffu, words[3] & 0x7fff7fffu));
    return max(m & 0xffffu, m >> 16);
}

__device__ __forceinline__ __ppu_bfloat16 bf16x8_amax_bf16(uint4 v) {
    const auto* p = reinterpret_cast<const __ppu_bfloat162*>(&v);
    const __ppu_bfloat162 m0 = __hmax2(__habs2(p[0]), __habs2(p[1]));
    const __ppu_bfloat162 m1 = __hmax2(__habs2(p[2]), __habs2(p[3]));
    const __ppu_bfloat162 m = __hmax2(m0, m1);
    return __hmax(m.x, m.y);
}

__device__ __forceinline__ __ppu_bfloat16 bf16_shfl_xor(__ppu_bfloat16 v, int mask) {
    return DG_USHORT_AS_BF16(static_cast<uint16_t>(
        __shfl_xor_sync(0xffffffff, static_cast<uint32_t>(DG_BF16_AS_USHORT(v)), mask)));
}

__device__ __forceinline__ uint32_t mxfp4_biased_exp_from_amax_u32(uint32_t local_amax) {
    uint32_t g_amax = max(local_amax, __shfl_xor_sync(0xffffffff, local_amax, 1));
    g_amax = max(g_amax, __shfl_xor_sync(0xffffffff, g_amax, 2));
    const __ppu_bfloat16 scale_inv_bf16 = __hmul(DG_USHORT_AS_BF16(static_cast<uint16_t>(g_amax)), DG_FLOAT2BF16(0.16666667f));
    return (static_cast<uint32_t>(DG_BF16_AS_USHORT(scale_inv_bf16)) + 0x7fu) >> 7;
}

__device__ __forceinline__ uint32_t mxfp4_biased_exp_from_amax(__ppu_bfloat16 local_amax) {
    return mxfp4_biased_exp_from_amax_u32(static_cast<uint32_t>(DG_BF16_AS_USHORT(local_amax)));
}

__device__ __forceinline__ void quantize_mxfp4_word(uint4 output, uint32_t local_amax,
                                                      uint32_t& fp4_word, uint32_t& sf_word) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    const uint32_t biased_exp = mxfp4_biased_exp_from_amax_u32(local_amax);
    const __ppu_bfloat162 scale_bf16x2 =
        DG_BF162BF162(DG_USHORT_AS_BF16(static_cast<uint16_t>((254u - biased_exp) << 7)));
    const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&output);
    const float2 f0 = DG_BF1622FLOAT2(__hmul2(pairs[0], scale_bf16x2));
    const float2 f1 = DG_BF1622FLOAT2(__hmul2(pairs[1], scale_bf16x2));
    const float2 f2 = DG_BF1622FLOAT2(__hmul2(pairs[2], scale_bf16x2));
    const float2 f3 = DG_BF1622FLOAT2(__hmul2(pairs[3], scale_bf16x2));
    fp4_word = tix::cvt_rte_fp4x8_f32_packed(f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y);
    const uint32_t pair = __byte_perm(biased_exp, __shfl_xor_sync(0xffffffff, biased_exp, 4), 0x1140);
    sf_word = __byte_perm(pair, __shfl_xor_sync(0xffffffff, pair, 8), 0x5410);
#else
    fp4_word = 0u;
    sf_word = 0u;
#endif
}

__device__ __forceinline__ void compute_token_fp8_scale(float maximum, float& scale, float& inverse) {
    const float amax = fmaxf(maximum, 1e-10f);
    scale = amax * (1.0f / 448.0f);
    inverse = __fdividef(448.0f, amax);
}

__device__ __forceinline__ float2 prefill_bf162_to_float2(const __ppu_bfloat162 p) {
    const uint32_t u = *reinterpret_cast<const uint32_t*>(&p);
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}

// Pre-convert fn [24, 4*H] FP32 weights into two BF16 halves (hi + lo residual)
// for lossless BF16 MMA projection, and pre-scale FP32 rmsnorm weights once.
// LaneContig=false keeps the bank-swizzled layout consumed by prefill/mid kernels;
// LaneContig=true writes the lane-contiguous [iter=H/256][half=0/1][lane=0..31][4 floats]
// layout consumed by the persistent large_tsm kernels (32-lane 16B reads = 512B/warp lines).
template<int H, bool LaneContig = false>
__device__ __forceinline__ void ppu0015_mega_mhc_fn_bf16_device(Args a) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    constexpr int TotalElems = 24 * 4 * H;
    constexpr int TotalVec8 = TotalElems / 8;
    const int gid = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int stride = int(gridDim.x) * int(blockDim.x);
    const float max_finite_bf16 = __uint_as_float(0x7f7f0000u);
    constexpr int RowVec8 = H / 2;
    for (int idx = gid; idx < TotalVec8; idx += stride) {
        const float4 fv0 = __ldbl(reinterpret_cast<const float4*>(a.fn + idx * 8));
        const float4 fv1 = __ldbl(reinterpret_cast<const float4*>(a.fn + idx * 8 + 4));
        uint4 hi4, lo4;
        auto* ph = reinterpret_cast<__ppu_bfloat162*>(&hi4);
        auto* pl = reinterpret_cast<__ppu_bfloat162*>(&lo4);
        auto conv4 = [&](float4 fv, int k) {
            const float cx = fminf(fmaxf(fv.x, -max_finite_bf16), max_finite_bf16);
            const float cy = fminf(fmaxf(fv.y, -max_finite_bf16), max_finite_bf16);
            const float cz = fminf(fmaxf(fv.z, -max_finite_bf16), max_finite_bf16);
            const float cw = fminf(fmaxf(fv.w, -max_finite_bf16), max_finite_bf16);
            ph[k]     = DG_FLOATS2BF162_RN(cx, cy);
            ph[k + 1] = DG_FLOATS2BF162_RN(cz, cw);
            const float2 fh0 = DG_BF1622FLOAT2(ph[k]);
            const float2 fh1 = DG_BF1622FLOAT2(ph[k + 1]);
            pl[k]     = DG_FLOATS2BF162_RN(fv.x - fh0.x, fv.y - fh0.y);
            pl[k + 1] = DG_FLOATS2BF162_RN(fv.z - fh1.x, fv.w - fh1.y);
        };
        conv4(fv0, 0);
        conv4(fv1, 2);
        const int row = idx / RowVec8;
        const int col8 = idx - row * RowVec8;
        const int dst_hi_row = (row < 16) ? row : (row + 16);
        const int dst_lo_row = (row < 16) ? (row + 16) : (row + 24);
        __stbl(reinterpret_cast<uint4*>(a.fn_bf16 + (dst_hi_row * RowVec8 + col8) * 8), hi4);
        __stbl(reinterpret_cast<uint4*>(a.fn_bf16 + (dst_lo_row * RowVec8 + col8) * 8), lo4);
    }
    if (a.weight_scaled != nullptr && gid < H / 8) {
        const int wi = gid * 8;
        const uint4 raw = *reinterpret_cast<const uint4*>(a.weight + wi);
        const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&raw);
        const float ns = a.norm_scale;
        float sc[8];
        #pragma unroll
        for (int z = 0; z < 4; ++z) {
            const float2 f2 = DG_BF1622FLOAT2(pairs[z]);
            sc[z * 2]     = f2.x * ns;
            sc[z * 2 + 1] = f2.y * ns;
        }
        if constexpr (LaneContig) {
            const int iter = gid >> 5;
            const int lane = gid & 31;
            const int base = iter * 256 + lane * 4;
            *reinterpret_cast<float4*>(a.weight_scaled + base) = *reinterpret_cast<const float4*>(sc);
            *reinterpret_cast<float4*>(a.weight_scaled + base + 128) = *reinterpret_cast<const float4*>(sc + 4);
        } else {
            const int swz = (wi >> 3) & 4;
            *reinterpret_cast<float4*>(a.weight_scaled + (wi ^ swz)) = *reinterpret_cast<const float4*>(sc);
            *reinterpret_cast<float4*>(a.weight_scaled + ((wi + 4) ^ swz)) = *reinterpret_cast<const float4*>(sc + 4);
        }
    }
#endif
}

#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
__device__ __forceinline__ float mhc_sinkhorn_row_norm(float c, float sink_eps) {
    float sum = c + __shfl_xor_sync(0xffffffff, c, 1, 16);
    sum += __shfl_xor_sync(0xffffffff, sum, 2, 16);
    return c * __ppu_rcpf(sum + sink_eps);
}

__device__ __forceinline__ float mhc_sinkhorn_col_norm(float c, float sink_eps) {
    float sum = c + __shfl_xor_sync(0xffffffff, c, 4, 16);
    sum += __shfl_xor_sync(0xffffffff, sum, 8, 16);
    return c * __ppu_rcpf(sum + sink_eps);
}

__device__ __forceinline__ float mhc_sinkhorn_init_1tok(
    float v, float sq, int lane, int t, bool valid, int H, const Args& a) {
    const float coeff_inv = rsqrtf(sq / float(4 * H) + a.hc_eps);
    float vs = 0.f;
    if (lane < 24) {
        const float sc = a.scales[lane < 4 ? 0 : lane < 8 ? 1 : 2];
        vs = fmaf(v * coeff_inv, sc, a.bases[lane]);
    }
    if (lane < 8 && valid) {
        const float sig = __ppu_sgmdf(vs);
        if (lane < 4) a.new_pre[int64_t(t) * 4 + lane] = sig + a.pre_eps;
        else a.new_post[int64_t(t) * 4 + lane - 4] = sig * a.post_scale;
    }
    float c = __shfl_sync(0xffffffff, vs, (lane & 15) + 8);
    float mx = fmaxf(c, __shfl_xor_sync(0xffffffff, c, 1, 16));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2, 16));
    c = expf(c - mx);
    float sum = c + __shfl_xor_sync(0xffffffff, c, 1, 16);
    sum += __shfl_xor_sync(0xffffffff, sum, 2, 16);
    return fmaf(c, __ppu_rcpf(sum), a.sink_eps);
}

__device__ __forceinline__ uint4 mhc_rmsnorm_vec8(uint4 input, float norm_inv, float4 w0, float4 w1) {
    const auto* uv = reinterpret_cast<const __ppu_bfloat162*>(&input);
    const float2 u0 = DG_BF1622FLOAT2(uv[0]);
    const float2 u1 = DG_BF1622FLOAT2(uv[1]);
    const float2 u2 = DG_BF1622FLOAT2(uv[2]);
    const float2 u3 = DG_BF1622FLOAT2(uv[3]);
    uint4 output;
    auto* ov = reinterpret_cast<__ppu_bfloat162*>(&output);
    ov[0] = DG_FLOATS2BF162_RN(__fmul_rn(__fmul_rn(u0.x, norm_inv), w0.x), __fmul_rn(__fmul_rn(u0.y, norm_inv), w0.y));
    ov[1] = DG_FLOATS2BF162_RN(__fmul_rn(__fmul_rn(u1.x, norm_inv), w0.z), __fmul_rn(__fmul_rn(u1.y, norm_inv), w0.w));
    ov[2] = DG_FLOATS2BF162_RN(__fmul_rn(__fmul_rn(u2.x, norm_inv), w1.x), __fmul_rn(__fmul_rn(u2.y, norm_inv), w1.y));
    ov[3] = DG_FLOATS2BF162_RN(__fmul_rn(__fmul_rn(u3.x, norm_inv), w1.z), __fmul_rn(__fmul_rn(u3.y, norm_inv), w1.w));
    return output;
}

template<int H>
__device__ __forceinline__ void mhc_store_fp4_sf_full(uint32_t* y_fp4_sf, const uint8_t* sf_row, int t, int lane) {
    __syncwarp();
    uint32_t* sf_dst = y_fp4_sf + int64_t(t) * (H / 128);
    tix::st_global_cs_u32(sf_dst + lane, *reinterpret_cast<const uint32_t*>(sf_row + lane * 4));
    if (lane < 8) {
        tix::st_global_cs_u32(sf_dst + 32 + lane, *reinterpret_cast<const uint32_t*>(sf_row + (32 + lane) * 4));
    }
}
#endif

} // namespace deep_gemm::mhc

#endif // DG_MHC_ARGS_ONLY
